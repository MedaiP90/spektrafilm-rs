//! Stages of the film chain that change each pixel in place, without other inputs.

use super::WgpuBackend;
use super::chain_images::ChainImages;
use super::compute_pass::{ComputePass, CountParams};

impl WgpuBackend {
    /// Film raw → log10.
    pub(super) fn encode_log10(&self, encoder: &mut wgpu::CommandEncoder, images: &ChainImages) {
        self.encode_in_place(
            encoder,
            images,
            wgsl!("workgroup_size", "convert_in_place", "log10_inplace"),
            &CountParams::new(images.n_pixels()),
        );
    }

    /// Print log_raw → linear raw, multiplied by `scale`.
    pub(super) fn encode_log_to_linear(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        images: &ChainImages,
        scale: f32,
    ) {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct Params {
            n_pixels: u32,
            scale: f32,
            _pad: [u32; 2],
        }
        self.encode_in_place(
            encoder,
            images,
            wgsl!("workgroup_size", "convert_in_place", "log_to_linear_scaled"),
            &Params {
                n_pixels: images.n_pixels(),
                scale,
                _pad: [0; 2],
            },
        );
    }

    /// Linear print raw → log10.
    pub(super) fn encode_linear_to_log(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        images: &ChainImages,
    ) {
        self.encode_in_place(
            encoder,
            images,
            wgsl!(
                "workgroup_size",
                "convert_in_place",
                "linear_to_log10_outer"
            ),
            &CountParams::new(images.n_pixels()),
        );
    }

    /// Clamp the final RGB and optionally encode it as sRGB.
    pub(super) fn encode_post_scan(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        images: &ChainImages,
        output_cctf_encoding: bool,
    ) {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct Params {
            n_pixels: u32,
            output_cctf_encoding: u32,
            _pad: [u32; 2],
        }
        self.encode_in_place(
            encoder,
            images,
            wgsl!("workgroup_size", "convert_in_place", "post_scan"),
            &Params {
                n_pixels: images.n_pixels(),
                output_cctf_encoding: u32::from(output_cctf_encoding),
                _pad: [0; 2],
            },
        );
    }

    fn encode_in_place<T: bytemuck::Pod>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        images: &ChainImages,
        shader: &'static str,
        params: &T,
    ) {
        ComputePass {
            label: "inplace_unary",
            shader,
            params: &self.uniform_buffer("inplace_unary_params", params),
            inputs: &[],
            outputs: &[&images.buf_b],
            workgroups: self.item_workgroups(images.n_pixels()),
        }
        .encode(self, encoder);
    }
}
