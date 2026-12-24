//! Output gamut compression stage of the film chain.

use super::WgpuBackend;
use super::chain_images::ChainImages;
use super::compute_pass::{ComputePass, vec4};
use super::pixel_passes::std140_columns;
use crate::gpu_data::narrow_to_f32;

impl WgpuBackend {
    /// Gamut compression in place on buf_b (the scan output), between glare and
    /// unsharp, as in the CPU scanning order.
    ///
    /// CPU equivalent: `OutputGamutCompress::compress`.
    pub(super) fn encode_gamut_compression(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        gamut: &crate::GamutGpuParams<'_>,
        images: &ChainImages,
    ) {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct GamutParams {
            n_pixels: u32,
            mode: u32,
            n_l: u32,
            n_h: u32,
            knee: [f32; 4],
            lightness: [f32; 4],
            lspace: [f32; 4],
            rgb_to_xyz: [[f32; 4]; 3],
            xyz_to_rgb: [[f32; 4]; 3],
        }
        let params = GamutParams {
            n_pixels: images.n_pixels(),
            mode: gamut.mode,
            n_l: gamut.n_l,
            n_h: gamut.n_h,
            knee: vec4(gamut.knee),
            // The last value enables the lightness compression.
            lightness: match gamut.lightness {
                Some([threshold, limit, power]) => [threshold, limit, power, 1.0],
                None => [0.0, 1.0, 1.0, 0.0],
            },
            lspace: vec4([gamut.l_white, gamut.l_min, gamut.l_max]),
            rgb_to_xyz: std140_columns(gamut.rgb_to_xyz),
            xyz_to_rgb: std140_columns(gamut.xyz_to_rgb),
        };
        // aces_rgc has no table, and its shader mode does not read it. wgpu does
        // not permit an empty binding.
        let cmax = if gamut.cmax.is_empty() {
            vec![0.0]
        } else {
            narrow_to_f32(gamut.cmax)
        };
        ComputePass {
            label: "gamut_compress",
            shader: include_str!("../../../spektrafilm-shaders/wgsl/gamut_compress.wgsl"),
            params: &self.uniform_buffer("gamut_params", &params),
            inputs: &[&self.storage_buffer("gamut_cmax", &cmax)],
            outputs: &[&images.buf_b],
            workgroups: self.item_workgroups(images.n_pixels()),
        }
        .encode(self, encoder);
    }
}
