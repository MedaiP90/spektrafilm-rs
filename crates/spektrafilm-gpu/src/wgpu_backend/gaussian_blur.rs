//! Gaussian blur of an image, with its own upload and readback.

use spektrafilm_math::image::ImageBuf;

use super::{
    CachedPipelineRef, GpuError, WgpuBackend, f32_to_scalars, image_bytes, scalars_to_f32,
};

/// FIR Gaussian-blur half-width `ceil(3σ)`, hard-capped so a pathological σ
/// can never build a multi-thousand-tap kernel that hangs the GPU (a
/// monster kernel froze the display once). Callers that need a blur wider
/// than this must downsample first (the diffusion filter does). 256 → at
/// most a 513-tap separable kernel. Halation and the DIR couplers do not have
/// this limit, because they use the recursive filter for a large σ.
const MAX_BLUR_RADIUS: u32 = 256;

/// The standard deviation of a blur that changes nothing in 32-bit precision. A
/// smaller value would divide by zero in the kernel.
const MIN_BLUR_SIGMA: f32 = 0.01;

/// Workgroup size of the blur shaders on each axis.
const BLUR_WORKGROUP_SIZE: u32 = 16;

/// Kernel of `gaussian_blur_h.wgsl` and `gaussian_blur_v.wgsl`, with a sum of 1.
/// It has `2 * radius + 1` values.
fn gaussian_kernel(sigma: f32, radius: u32) -> Vec<f32> {
    let two_sigma_sq = 2.0 * f64::from(sigma) * f64::from(sigma);
    let radius = radius as i32;
    let kernel: Vec<f64> = (-radius..=radius)
        .map(|offset| {
            let x = f64::from(offset);
            (-x * x / two_sigma_sq).exp()
        })
        .collect();
    let sum: f64 = kernel.iter().sum();
    kernel.into_iter().map(|v| (v / sum) as f32).collect()
}

/// Buffers of one separable blur. All have the size of the image. `output` can
/// be the same buffer as `source`, because each pass uses only two of the three.
pub(super) struct BlurBuffers<'a> {
    pub(super) source: &'a wgpu::Buffer,
    /// Receives the horizontal pass. Its content is lost.
    pub(super) scratch: &'a wgpu::Buffer,
    pub(super) output: &'a wgpu::Buffer,
}

/// The two passes of a separable Gaussian blur. The bind groups keep the
/// buffers alive.
pub(super) struct SeparableBlur {
    horizontal: BlurPass,
    vertical: BlurPass,
    workgroups: (u32, u32),
}

struct BlurPass {
    label: String,
    pipeline: CachedPipelineRef,
    bind_group: wgpu::BindGroup,
}

impl SeparableBlur {
    pub(super) fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        for blur_pass in [&self.horizontal, &self.vertical] {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(&blur_pass.label),
                timestamp_writes: None,
            });
            pass.set_pipeline(&blur_pass.pipeline.pipeline);
            pass.set_bind_group(0, &blur_pass.bind_group, &[]);
            pass.dispatch_workgroups(self.workgroups.0, self.workgroups.1, 1);
        }
    }
}

impl WgpuBackend {
    /// Prepare the blur of a `width` × `height` image. `label` names the passes in
    /// GPU debug tools.
    pub(super) fn separable_blur(
        &self,
        label: &str,
        sigma: f32,
        (width, height): (u32, u32),
        buffers: &BlurBuffers<'_>,
    ) -> SeparableBlur {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct BlurParams {
            width: u32,
            height: u32,
            radius: u32,
            _pad: u32,
        }
        let sigma = sigma.max(MIN_BLUR_SIGMA);
        let radius = ((3.0 * sigma).ceil() as u32).min(MAX_BLUR_RADIUS);
        let kernel = self.storage_buffer(label, &gaussian_kernel(sigma, radius));
        let params = self.uniform_buffer(
            label,
            &BlurParams {
                width,
                height,
                radius,
                _pad: 0,
            },
        );
        let blur_pass = |axis, shader, input: &wgpu::Buffer, output: &wgpu::Buffer| {
            let label = format!("{label}_blur_{axis}");
            let pipeline = self.cached_pipeline(
                shader,
                &[
                    wgpu::BufferBindingType::Uniform,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    wgpu::BufferBindingType::Storage { read_only: true },
                    wgpu::BufferBindingType::Storage { read_only: false },
                ],
            );
            let entries: Vec<_> = (0..)
                .zip([&params, input, &kernel, output])
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&label),
                layout: &pipeline.layout,
                entries: &entries,
            });
            BlurPass {
                label,
                pipeline,
                bind_group,
            }
        };
        SeparableBlur {
            horizontal: blur_pass(
                "h",
                include_str!("../../../spektrafilm-shaders/wgsl/gaussian_blur_h.wgsl"),
                buffers.source,
                buffers.scratch,
            ),
            vertical: blur_pass(
                "v",
                include_str!("../../../spektrafilm-shaders/wgsl/gaussian_blur_v.wgsl"),
                buffers.scratch,
                buffers.output,
            ),
            workgroups: (
                width.div_ceil(BLUR_WORKGROUP_SIZE),
                height.div_ceil(BLUR_WORKGROUP_SIZE),
            ),
        }
    }

    /// Blur `img` with one sigma. See [`WgpuBackend::gaussian_blur_multi_gpu`].
    pub fn gaussian_blur_gpu(&self, img: &ImageBuf, sigma: f32) -> Result<ImageBuf, GpuError> {
        Ok(self.gaussian_blur_multi_gpu(img, &[sigma])?.remove(0))
    }

    /// Blur `img` with every sigma in `sigmas`, all within a single command
    /// buffer. One upload, N pairs of H/V dispatches, one submit, one
    /// readback that fans out into N output `ImageBuf`s.
    ///
    /// Used by halation (multi-bounce blurs of the same source) and any
    /// caller that needs the same input at several radii.
    pub fn gaussian_blur_multi_gpu(
        &self,
        img: &ImageBuf,
        sigmas: &[f32],
    ) -> Result<Vec<ImageBuf>, GpuError> {
        assert!(!sigmas.is_empty(), "gaussian_blur_multi_gpu: empty sigmas");
        self.check_buffer_size(image_bytes(img))?;
        let errors_before = self.begin_operation()?;

        let w = img.width;
        let h = img.height;
        let n_pixels = (w as usize) * (h as usize);
        let img_bytes = n_pixels * 3 * 4;

        let make_buf = |label: &str| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: img_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };

        // Input is uploaded once. Mid is shared between the H and V passes
        // of each sigma — wgpu inserts a barrier between compute passes so
        // pass N's H write of `mid` waits on pass N-1's V read.
        let buf_in = make_buf("blur_multi_in");
        let buf_mid = make_buf("blur_multi_mid");

        let input_f32 = scalars_to_f32(&img.data);
        self.queue
            .write_buffer(&buf_in, 0, bytemuck::cast_slice(&input_f32));

        // One output buffer per sigma.
        let bufs_out: Vec<_> = (0..sigmas.len())
            .map(|i| make_buf(&format!("blur_multi_out_{i}")))
            .collect();

        let blurs: Vec<_> = sigmas
            .iter()
            .zip(&bufs_out)
            .map(|(&sigma, output)| {
                let buffers = BlurBuffers {
                    source: &buf_in,
                    scratch: &buf_mid,
                    output,
                };
                self.separable_blur("blur_multi", sigma, (w, h), &buffers)
            })
            .collect();

        // One readback buffer per sigma — wgpu caps a single buffer at
        // ~256 MB on Metal, so a 4×6 MP combined readback would overflow.
        // Per-sigma buffers stay well under the cap (72 MB at 6 MP).
        let readbacks: Vec<_> = (0..sigmas.len())
            .map(|i| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("blur_multi_readback_{i}")),
                    size: img_bytes as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();

        let mut encoder = self.device.create_command_encoder(&Default::default());
        for ((blur, output), readback) in blurs.iter().zip(&bufs_out).zip(&readbacks) {
            blur.encode(&mut encoder);
            encoder.copy_buffer_to_buffer(output, 0, readback, 0, img_bytes as u64);
        }
        self.queue.submit(Some(encoder.finish()));

        let readback_refs: Vec<_> = readbacks.iter().collect();
        let blurred = self.read_back(&readback_refs, errors_before)?;
        Ok(blurred
            .into_iter()
            .map(|data| ImageBuf::from_data(w, h, f32_to_scalars(data)))
            .collect())
    }
}
