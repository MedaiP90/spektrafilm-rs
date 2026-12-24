//! Viewing glare stage of the film chain.

use super::WgpuBackend;
use super::chain_images::ChainImages;
use super::compute_pass::{ComputePass, vec4};
use super::gaussian_blur::SeparableBlur;

impl WgpuBackend {
    /// Add lognormal noise, with an optional blur, to buf_b (the scan output).
    /// buf_a is the blur scratch.
    ///
    /// CPU equivalent:
    /// `spektrafilm_model::glare::{compute_random_glare_amount,
    /// add_glare_with_amount}`.
    pub(super) fn encode_glare(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        glare: &crate::GlareGpuParams,
        images: &ChainImages,
    ) {
        let amount = self.scratch_buffer("glare_amount", images.size_bytes());
        self.encode_glare_noise(encoder, glare, images, &amount);
        if glare.blur_px > 0.0 {
            SeparableBlur {
                label: "glare",
                sigma: glare.blur_px,
                size: images.size(),
                source: &amount,
                scratch: &images.buf_a,
                output: &amount,
            }
            .encode(self, encoder);
        }
        self.encode_glare_offset(encoder, glare, images, &amount);
    }

    fn encode_glare_noise(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        glare: &crate::GlareGpuParams,
        images: &ChainImages,
        amount: &wgpu::Buffer,
    ) {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct NoiseParams {
            n_pixels: u32,
            base_seed: u32,
            mu: f32,
            sigma: f32,
        }
        let params = NoiseParams {
            n_pixels: images.n_pixels(),
            base_seed: glare.base_seed,
            mu: glare.mu,
            sigma: glare.sigma,
        };
        ComputePass {
            label: "glare_noise",
            shader: include_str!("../../../spektrafilm-shaders/wgsl/glare_gen.wgsl"),
            params: &self.uniform_buffer("glare_noise_params", &params),
            inputs: &[],
            outputs: &[amount],
            workgroups: self.item_workgroups(images.n_pixels()),
        }
        .encode(self, encoder);
    }

    /// `image[c] += amount * rgb_offset[c]`
    fn encode_glare_offset(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        glare: &crate::GlareGpuParams,
        images: &ChainImages,
        amount: &wgpu::Buffer,
    ) {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct OffsetParams {
            n_pixels: u32,
            _pad: [u32; 3],
            offset: [f32; 4],
        }
        let params = OffsetParams {
            n_pixels: images.n_pixels(),
            _pad: [0; 3],
            offset: vec4(glare.rgb_offset),
        };
        ComputePass {
            label: "glare_apply",
            shader: include_str!("../../../spektrafilm-shaders/wgsl/glare_apply.wgsl"),
            params: &self.uniform_buffer("glare_apply_params", &params),
            inputs: &[amount],
            outputs: &[&images.buf_b],
            workgroups: self.item_workgroups(images.n_pixels()),
        }
        .encode(self, encoder);
    }
}
