//! Film grain stage of the film chain.

use super::gaussian_blur::{BlurBuffers, SeparableBlur};
use super::{DispatchJob, WgpuBackend};

/// Pre-built grain pass — owns the grain compute bind group plus the
/// optional post-blur pipeline state.
///
/// CPU equivalent: `spektrafilm_model::grain::apply_grain_to_density`.
/// Operates in place on `buf_a` (density_cmy). When `grain_blur > 0.4`,
/// follows up with a separable Gaussian blur that uses `buf_b` as mid
/// (free at this point — DIR's `density_curve_0` already overwrote
/// buf_b's role).
pub(super) struct GrainState {
    grain_dispatch: DispatchJob,
    blur: Option<SeparableBlur>,
}

pub(super) fn build_grain_state(
    device: &wgpu::Device,
    gp: &crate::GrainGpuParams,
    width: u32,
    height: u32,
    buf_a: &wgpu::Buffer,
    buf_b: &wgpu::Buffer,
    backend: &WgpuBackend,
) -> GrainState {
    let n_pixels = (width as usize) * (height as usize);

    let grain_pipe = backend.cached_pipeline(
        include_str!("../../../spektrafilm-shaders/wgsl/grain.wgsl"),
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct GrainParams {
        n_pixels: u32,
        base_seed: u32,
        n_sub_layers: u32,
        monochrome: u32,
        density_min: [f32; 4],
        density_max: [f32; 4],
        n_particles_per_pixel: [f32; 4],
        grain_uniformity: [f32; 4],
    }
    let params = GrainParams {
        n_pixels: n_pixels as u32,
        base_seed: gp.base_seed,
        n_sub_layers: gp.n_sub_layers.max(1),
        monochrome: gp.monochrome as u32,
        density_min: [gp.density_min[0], gp.density_min[1], gp.density_min[2], 0.0],
        density_max: [gp.density_max[0], gp.density_max[1], gp.density_max[2], 0.0],
        n_particles_per_pixel: [
            gp.n_particles_per_pixel[0],
            gp.n_particles_per_pixel[1],
            gp.n_particles_per_pixel[2],
            0.0,
        ],
        grain_uniformity: [
            gp.grain_uniformity[0],
            gp.grain_uniformity[1],
            gp.grain_uniformity[2],
            0.0,
        ],
    };
    let params_buf = backend.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("grain_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("grain_bg"),
        layout: &grain_pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_a.as_entire_binding(),
            },
        ],
    });
    let grain_dispatch = DispatchJob {
        _params_buf: params_buf,
        pipeline: grain_pipe,
        bg,
    };

    // Optional post-blur: blur buf_a → buf_a in place (H writes mid=buf_b,
    // V reads buf_b writes buf_a, separate compute passes so no aliasing).
    let blur = (gp.grain_blur > 0.4).then(|| {
        let buffers = BlurBuffers {
            source: buf_a,
            scratch: buf_b,
            output: buf_a,
        };
        backend.separable_blur("grain", gp.grain_blur, (width, height), &buffers)
    });

    GrainState {
        grain_dispatch,
        blur,
    }
}

impl GrainState {
    pub(super) fn encode_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        n_pixels: u32,
        workgroup_size: u32,
    ) {
        // Grain compute.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("grain_compute"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.grain_dispatch.pipeline.pipeline);
            pass.set_bind_group(0, &self.grain_dispatch.bg, &[]);
            pass.dispatch_workgroups((n_pixels + workgroup_size - 1) / workgroup_size, 1, 1);
        }
        // Optional post-blur.
        if let Some(blur) = &self.blur {
            blur.encode(encoder);
        }
    }
}
