//! DIR coupler stage of the film chain.

use super::WgpuBackend;
use super::chain_images::ChainImages;
use super::compute_pass::{ComputePass, vec4};
use super::gaussian_mixture::{Blend, MixtureBuffers, core_and_tail};
use super::pixel_passes::DensityCurves;

impl WgpuBackend {
    /// Correct buf_b (log_raw) with the couplers and develop it again to buf_a
    /// (density_cmy): matmul → blur of the correction (core + exponential
    /// tail) → subtract from log_raw → interpolation of `density_curves_0`.
    ///
    /// CPU equivalent: `spektrafilm_model::couplers::apply_density_correction`.
    pub(super) fn encode_couplers(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        couplers: &crate::DirCouplersGpuParams<'_>,
        images: &ChainImages,
    ) {
        let correction = self.scratch_buffer("dir_correction", images.size_bytes());
        self.encode_coupler_matrix(encoder, couplers, images, &correction);

        // buf_a can be the scratch, because the matrix pass consumed the density.
        let blurred = self.scratch_buffer("dir_blurred", images.size_bytes());
        self.encode_gaussian_mixture(
            encoder,
            images,
            MixtureBuffers {
                source: &correction,
                scratch: &images.buf_a,
                blurred: &blurred,
            },
            &core_and_tail(
                [couplers.diffusion_size_px; 3],
                [couplers.diffusion_tail_px; 3],
                [couplers.diffusion_tail_weight; 3],
            ),
        );
        let subtract = Blend {
            keep: [1.0; 3],
            gain: [-1.0; 3],
        };
        self.encode_blend(
            encoder,
            images.n_pixels(),
            &blurred,
            &images.buf_b,
            &subtract,
        );

        let curves = DensityCurves {
            log_exposure: couplers.log_exposure,
            densities: couplers.density_curves_0,
            gamma: couplers.gamma_factor,
        };
        self.encode_density_curves(
            encoder,
            images.size(),
            &curves,
            &images.buf_b,
            &images.buf_a,
        );
    }

    /// Multiply the density in buf_a by the coupler matrix.
    fn encode_coupler_matrix(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        couplers: &crate::DirCouplersGpuParams<'_>,
        images: &ChainImages,
        correction: &wgpu::Buffer,
    ) {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct MatrixParams {
            n_pixels: u32,
            positive: u32,
            _pad: [u32; 2],
            density_max: [f32; 4],
            rows: [[f32; 4]; 3],
        }
        let params = MatrixParams {
            n_pixels: images.n_pixels(),
            positive: u32::from(couplers.is_positive),
            _pad: [0; 2],
            density_max: vec4(couplers.density_max),
            rows: couplers.couplers_matrix_scaled.map(vec4),
        };
        ComputePass {
            label: "dir_matmul",
            shader: include_str!("../../../spektrafilm-shaders/wgsl/dir_matmul.wgsl"),
            params: &self.uniform_buffer("dir_matmul_params", &params),
            inputs: &[&images.buf_a],
            outputs: &[correction],
            workgroups: self.item_workgroups(images.n_pixels()),
        }
        .encode(self, encoder);
    }
}
