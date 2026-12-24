//! Diffusion filter stage of the film chain.

use super::gaussian_blur::{BlurBuffers, SeparableBlur};
use super::{CachedPipelineRef, DispatchJob, WgpuBackend};

/// A 16×16-workgroup compute pass that writes an `out_w × out_h` image
/// (downsample / upsample).
struct GridJob {
    pipeline: CachedPipelineRef,
    bg: wgpu::BindGroup,
    out_w: u32,
    out_h: u32,
}

/// Pre-built camera diffusion-filter passes for the resident chain. Operates
/// on `buf_b` (raw film exposure, after hanatos / before halation):
/// downsample buf_b → small, blur the small image at each Gaussian component
/// accumulating per-channel, upsample the scattered field, then mix
/// `buf_b = (1-p_s)·buf_b + p_s·scattered`. Owns all scratch buffers so they
/// outlive the encoder. CPU equivalent: `apply_diffusion_filter_blur`.
pub(super) struct DiffusionState {
    n_full: u32,
    n_small: u32,
    // Owned buffers (keepalive for the bind groups + clear/copy targets).
    _small_in: wgpu::Buffer,
    _small_mid: wgpu::Buffer,
    _small_out: wgpu::Buffer,
    small_acc: wgpu::Buffer,
    _upsampled: wgpu::Buffer,
    buf_mix: wgpu::Buffer,
    downsample: GridJob,
    blurs: Vec<SeparableBlur>,
    accumulate: Vec<DispatchJob>,
    upsample: GridJob,
    mix1: DispatchJob,
    mix2: DispatchJob,
}

pub(super) fn build_diffusion_state(
    device: &wgpu::Device,
    plan: &crate::DiffusionGpuPlan,
    width: u32,
    height: u32,
    buf_b: &wgpu::Buffer,
    backend: &WgpuBackend,
) -> DiffusionState {
    let small_w = plan.small_w;
    let small_h = plan.small_h;
    let n_full = (width as usize) * (height as usize);
    let n_small = (small_w as usize) * (small_h as usize);
    let full_bytes = (n_full * 3 * 4) as u64;
    let small_bytes = (n_small * 3 * 4) as u64;

    let mk = |label: &str, bytes: u64| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    };
    let small_in = mk("diff_small_in", small_bytes);
    let small_mid = mk("diff_small_mid", small_bytes);
    let small_out = mk("diff_small_out", small_bytes);
    let small_acc = mk("diff_small_acc", small_bytes);
    let upsampled = mk("diff_upsampled", full_bytes);
    let buf_mix = mk("diff_mix", full_bytes);

    // ── Downsample buf_b → small_in ───────────────────────────────────
    let grid_layout = &[
        wgpu::BufferBindingType::Uniform,
        wgpu::BufferBindingType::Storage { read_only: true },
        wgpu::BufferBindingType::Storage { read_only: false },
    ];
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct DownParams {
        in_w: u32,
        in_h: u32,
        out_w: u32,
        out_h: u32,
        factor: u32,
        _p0: u32,
        _p1: u32,
        _p2: u32,
    }
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct UpParams {
        in_w: u32,
        in_h: u32,
        out_w: u32,
        out_h: u32,
        inv_factor: f32,
        _p0: u32,
        _p1: u32,
        _p2: u32,
    }
    let down_pipe = backend.cached_pipeline(
        include_str!("../../../spektrafilm-shaders/wgsl/downsample_area.wgsl"),
        grid_layout,
    );
    let down_params = backend.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("diff_down_params"),
        contents: bytemuck::bytes_of(&DownParams {
            in_w: width,
            in_h: height,
            out_w: small_w,
            out_h: small_h,
            factor: plan.d,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let down_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("diff_down_bg"),
        layout: &down_pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: down_params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_b.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: small_in.as_entire_binding(),
            },
        ],
    });
    let downsample = GridJob {
        pipeline: down_pipe,
        bg: down_bg,
        out_w: small_w,
        out_h: small_h,
    };

    // ── Per-component blurs (small_in → small_out via small_mid) ──────
    let add_pc_pipe = backend.cached_pipeline(
        include_str!("../../../spektrafilm-shaders/wgsl/add_scaled_per_channel.wgsl"),
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct AddPcParams {
        n_pixels: u32,
        _p0: u32,
        _p1: u32,
        _p2: u32,
        scale: [f32; 4],
    }

    let blur_buffers = BlurBuffers {
        source: &small_in,
        scratch: &small_mid,
        output: &small_out,
    };
    let mut blurs = Vec::with_capacity(plan.sigmas.len());
    let mut accumulate = Vec::with_capacity(plan.sigmas.len());
    for (i, (&sigma, coeff)) in plan.sigmas.iter().zip(plan.coeffs.iter()).enumerate() {
        blurs.push(backend.separable_blur("diff", sigma, (small_w, small_h), &blur_buffers));

        // Accumulate small_out (per-channel coeff) → small_acc.
        let ap = backend.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("diff_acc_params_{i}")),
            contents: bytemuck::bytes_of(&AddPcParams {
                n_pixels: n_small as u32,
                _p0: 0,
                _p1: 0,
                _p2: 0,
                scale: [coeff[0], coeff[1], coeff[2], 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let abg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("diff_acc_bg_{i}")),
            layout: &add_pc_pipe.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ap.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: small_out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: small_acc.as_entire_binding(),
                },
            ],
        });
        accumulate.push(DispatchJob {
            _params_buf: ap,
            pipeline: add_pc_pipe.clone(),
            bg: abg,
        });
    }

    // ── Upsample small_acc → upsampled (full res) ────────────────────
    let up_pipe = backend.cached_pipeline(
        include_str!("../../../spektrafilm-shaders/wgsl/upsample_bilinear.wgsl"),
        grid_layout,
    );
    let up_params = backend.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("diff_up_params"),
        contents: bytemuck::bytes_of(&UpParams {
            in_w: small_w,
            in_h: small_h,
            out_w: width,
            out_h: height,
            inv_factor: 1.0 / plan.d as f32,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let up_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("diff_up_bg"),
        layout: &up_pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: up_params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: small_acc.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: upsampled.as_entire_binding(),
            },
        ],
    });
    let upsample = GridJob {
        pipeline: up_pipe,
        bg: up_bg,
        out_w: width,
        out_h: height,
    };

    // ── Mix: buf_mix = (1-p_s)*buf_b + p_s*upsampled (then copied to buf_b)
    let add_pipe = backend.cached_pipeline(
        include_str!("../../../spektrafilm-shaders/wgsl/add_scaled.wgsl"),
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct AddScaledParams {
        n_pixels: u32,
        scale: f32,
        clear_first: u32,
        _pad: u32,
    }
    let mk_add = |label: &str, src: &wgpu::Buffer, scale: f32, clear: u32| -> DispatchJob {
        let pb = backend.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::bytes_of(&AddScaledParams {
                n_pixels: n_full as u32,
                scale,
                clear_first: clear,
                _pad: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &add_pipe.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pb.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buf_mix.as_entire_binding(),
                },
            ],
        });
        DispatchJob {
            _params_buf: pb,
            pipeline: add_pipe.clone(),
            bg,
        }
    };
    let mix1 = mk_add("diff_mix1", buf_b, 1.0 - plan.p_s, 1);
    let mix2 = mk_add("diff_mix2", &upsampled, plan.p_s, 0);

    DiffusionState {
        n_full: n_full as u32,
        n_small: n_small as u32,
        _small_in: small_in,
        _small_mid: small_mid,
        _small_out: small_out,
        small_acc,
        _upsampled: upsampled,
        buf_mix,
        downsample,
        blurs,
        accumulate,
        upsample,
        mix1,
        mix2,
    }
}

impl DiffusionState {
    /// Encode the diffusion onto `buf_b` (in place: result copied back).
    pub(super) fn encode_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        workgroup_size: u32,
        buf_b: &wgpu::Buffer,
    ) {
        let grid = |g: &GridJob, enc: &mut wgpu::CommandEncoder| {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("diff_grid"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&g.pipeline.pipeline);
            pass.set_bind_group(0, &g.bg, &[]);
            pass.dispatch_workgroups(g.out_w.div_ceil(16), g.out_h.div_ceil(16), 1);
        };
        let linear = |job: &DispatchJob, n: u32, enc: &mut wgpu::CommandEncoder| {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("diff_linear"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&job.pipeline.pipeline);
            pass.set_bind_group(0, &job.bg, &[]);
            pass.dispatch_workgroups(n.div_ceil(workgroup_size), 1, 1);
        };

        // Zero the accumulator (add_scaled_per_channel has no clear).
        encoder.clear_buffer(&self.small_acc, 0, None);
        grid(&self.downsample, encoder);
        for (blur, a) in self.blurs.iter().zip(self.accumulate.iter()) {
            blur.encode(encoder);
            linear(a, self.n_small, encoder);
        }
        grid(&self.upsample, encoder);
        linear(&self.mix1, self.n_full, encoder);
        linear(&self.mix2, self.n_full, encoder);
        encoder.copy_buffer_to_buffer(&self.buf_mix, 0, buf_b, 0, (self.n_full as u64) * 3 * 4);
    }
}
