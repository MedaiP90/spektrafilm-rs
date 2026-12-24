//! Diffusion filter stage of the film chain.

use super::chain_images::ChainImages;
use super::compute_pass::{ComputePass, tile_workgroups, vec4};
use super::gaussian_blur::SeparableBlur;
use super::{BYTES_PER_PIXEL, WgpuBackend};

impl WgpuBackend {
    /// Diffusion filter in place on buf_b (linear raw): blur a small copy of the
    /// image with each Gaussian, add the results with a weight for each channel,
    /// enlarge the sum, and mix it into the image.
    ///
    /// CPU equivalent: `apply_diffusion_filter_blur`.
    pub(super) fn encode_diffusion(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        plan: &crate::DiffusionGpuPlan,
        images: &ChainImages,
    ) {
        let small_bytes = small_pixels(plan) as u64 * BYTES_PER_PIXEL;
        let small_image = self.scratch_buffer("diffusion_small_image", small_bytes);
        let small_scatter = self.scratch_buffer("diffusion_small_scatter", small_bytes);
        let scatter = self.scratch_buffer("diffusion_scatter", images.size_bytes());

        self.encode_downsample(encoder, plan, images, &small_image);
        self.encode_scatter(encoder, plan, &small_image, &small_scatter);
        self.encode_upsample(encoder, plan, images, &small_scatter, &scatter);
        self.encode_scatter_mix(encoder, plan.p_s, images, &scatter);
    }

    fn encode_downsample(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        plan: &crate::DiffusionGpuPlan,
        images: &ChainImages,
        small_image: &wgpu::Buffer,
    ) {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct DownsampleParams {
            input_size: [u32; 2],
            output_size: [u32; 2],
            factor: u32,
            _pad: [u32; 3],
        }
        let params = DownsampleParams {
            input_size: [images.width, images.height],
            output_size: [plan.small_w, plan.small_h],
            factor: plan.d,
            _pad: [0; 3],
        };
        ComputePass {
            label: "diffusion_downsample",
            shader: include_str!("../../../spektrafilm-shaders/wgsl/downsample_area.wgsl"),
            params: &self.uniform_buffer("diffusion_downsample_params", &params),
            inputs: &[&images.buf_b],
            outputs: &[small_image],
            workgroups: tile_workgroups((plan.small_w, plan.small_h)),
        }
        .encode(self, encoder);
    }

    /// Add the weighted blurs of `small_image` to `small_scatter`.
    fn encode_scatter(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        plan: &crate::DiffusionGpuPlan,
        small_image: &wgpu::Buffer,
        small_scatter: &wgpu::Buffer,
    ) {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct AccumulateParams {
            n_pixels: u32,
            _pad: [u32; 3],
            scale: [f32; 4],
        }
        let n_pixels = small_pixels(plan);
        let scratch = self.scratch_buffer("diffusion_blur_scratch", small_image.size());
        let blurred = self.scratch_buffer("diffusion_blurred", small_image.size());
        encoder.clear_buffer(small_scatter, 0, None);
        for (&sigma, &weight) in plan.sigmas.iter().zip(&plan.coeffs) {
            SeparableBlur {
                label: "diffusion",
                sigma,
                size: (plan.small_w, plan.small_h),
                source: small_image,
                scratch: &scratch,
                output: &blurred,
            }
            .encode(self, encoder);
            let params = AccumulateParams {
                n_pixels,
                _pad: [0; 3],
                scale: vec4(weight),
            };
            ComputePass {
                label: "diffusion_accumulate",
                shader: include_str!(
                    "../../../spektrafilm-shaders/wgsl/add_scaled_per_channel.wgsl"
                ),
                params: &self.uniform_buffer("diffusion_accumulate_params", &params),
                inputs: &[&blurred],
                outputs: &[small_scatter],
                workgroups: self.item_workgroups(n_pixels),
            }
            .encode(self, encoder);
        }
    }

    fn encode_upsample(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        plan: &crate::DiffusionGpuPlan,
        images: &ChainImages,
        small_scatter: &wgpu::Buffer,
        scatter: &wgpu::Buffer,
    ) {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct UpsampleParams {
            input_size: [u32; 2],
            output_size: [u32; 2],
            inverse_factor: f32,
            _pad: [u32; 3],
        }
        let params = UpsampleParams {
            input_size: [plan.small_w, plan.small_h],
            output_size: [images.width, images.height],
            inverse_factor: 1.0 / plan.d as f32,
            _pad: [0; 3],
        };
        ComputePass {
            label: "diffusion_upsample",
            shader: include_str!("../../../spektrafilm-shaders/wgsl/upsample_bilinear.wgsl"),
            params: &self.uniform_buffer("diffusion_upsample_params", &params),
            inputs: &[small_scatter],
            outputs: &[scatter],
            workgroups: images.tile_workgroups(),
        }
        .encode(self, encoder);
    }

    /// `buf_b = (1 - scatter_fraction) * buf_b + scatter_fraction * scatter`
    fn encode_scatter_mix(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        scatter_fraction: f32,
        images: &ChainImages,
        scatter: &wgpu::Buffer,
    ) {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct AddParams {
            n_pixels: u32,
            scale: f32,
            clear_first: u32,
            _pad: u32,
        }
        let mixed = self.scratch_buffer("diffusion_mixed", images.size_bytes());
        for (source, scale, clear_first) in [
            (&images.buf_b, 1.0 - scatter_fraction, 1),
            (scatter, scatter_fraction, 0),
        ] {
            let params = AddParams {
                n_pixels: images.n_pixels(),
                scale,
                clear_first,
                _pad: 0,
            };
            ComputePass {
                label: "diffusion_mix",
                shader: include_str!("../../../spektrafilm-shaders/wgsl/add_scaled.wgsl"),
                params: &self.uniform_buffer("diffusion_mix_params", &params),
                inputs: &[source],
                outputs: &[&mixed],
                workgroups: self.item_workgroups(images.n_pixels()),
            }
            .encode(self, encoder);
        }
        encoder.copy_buffer_to_buffer(&mixed, 0, &images.buf_b, 0, images.size_bytes());
    }
}

fn small_pixels(plan: &crate::DiffusionGpuPlan) -> u32 {
    plan.small_w * plan.small_h
}
