//! Unsharp mask stage of the film chain.

use super::WgpuBackend;
use super::chain_images::ChainImages;
use super::compute_pass::ComputePass;
use super::gaussian_blur::SeparableBlur;

impl WgpuBackend {
    /// Sharpen buf_b, with buf_a as blur scratch.
    ///
    /// CPU equivalent: `spektrafilm_model::diffusion::apply_unsharp_mask`.
    pub(super) fn encode_unsharp(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        unsharp: &crate::UnsharpGpuParams,
        images: &ChainImages,
    ) {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct CombineParams {
            n_pixels: u32,
            amount: f32,
            _pad: [u32; 2],
        }
        let blurred = self.scratch_buffer("unsharp_blurred", images.size_bytes());
        SeparableBlur {
            label: "unsharp",
            sigma: unsharp.sigma_px,
            size: images.size(),
            source: &images.buf_b,
            scratch: &images.buf_a,
            output: &blurred,
        }
        .encode(self, encoder);

        // sharpened = (1 + amount) * original - amount * blurred. A shader cannot
        // read and write buf_b through two bindings, so the result is copied back.
        let sharpened = self.scratch_buffer("unsharp_sharpened", images.size_bytes());
        let params = CombineParams {
            n_pixels: images.n_pixels(),
            amount: unsharp.amount,
            _pad: [0; 2],
        };
        ComputePass {
            label: "unsharp_combine",
            shader: include_str!("../../../spektrafilm-shaders/wgsl/unsharp_combine.wgsl"),
            params: &self.uniform_buffer("unsharp_combine_params", &params),
            inputs: &[&images.buf_b, &blurred],
            outputs: &[&sharpened],
            workgroups: self.item_workgroups(images.n_pixels()),
        }
        .encode(self, encoder);
        encoder.copy_buffer_to_buffer(&sharpened, 0, &images.buf_b, 0, images.size_bytes());
    }
}
