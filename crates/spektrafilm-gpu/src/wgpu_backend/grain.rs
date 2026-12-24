//! Film grain stage of the film chain.

use super::WgpuBackend;
use super::chain_images::ChainImages;
use super::compute_pass::{ComputePass, vec4};
use super::gaussian_blur::SeparableBlur;

/// A narrower grain blur has no visible effect.
const MIN_GRAIN_BLUR_PX: f32 = 0.4;

impl WgpuBackend {
    /// Grain in place on buf_a (density_cmy), with an optional blur. buf_b is
    /// free at this point, so it is the blur scratch.
    ///
    /// CPU equivalent: `spektrafilm_model::grain::apply_grain_to_density`.
    pub(super) fn encode_grain(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        grain: &crate::GrainGpuParams,
        images: &ChainImages,
    ) {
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
            n_pixels: images.n_pixels(),
            base_seed: grain.base_seed,
            n_sub_layers: grain.n_sub_layers.max(1),
            monochrome: u32::from(grain.monochrome),
            density_min: vec4(grain.density_min),
            density_max: vec4(grain.density_max),
            n_particles_per_pixel: vec4(grain.n_particles_per_pixel),
            grain_uniformity: vec4(grain.grain_uniformity),
        };
        ComputePass {
            label: "grain",
            shader: include_str!("../../../spektrafilm-shaders/wgsl/grain.wgsl"),
            params: &self.uniform_buffer("grain_params", &params),
            inputs: &[],
            outputs: &[&images.buf_a],
            workgroups: self.item_workgroups(images.n_pixels()),
        }
        .encode(self, encoder);

        if grain.grain_blur > MIN_GRAIN_BLUR_PX {
            SeparableBlur {
                label: "grain",
                sigma: grain.grain_blur,
                size: images.size(),
                source: &images.buf_a,
                scratch: &images.buf_b,
                output: &images.buf_a,
            }
            .encode(self, encoder);
        }
    }
}
