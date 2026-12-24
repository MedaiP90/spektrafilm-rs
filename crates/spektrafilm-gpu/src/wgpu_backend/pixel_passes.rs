//! Per-pixel passes of the film model. The film chain and the single operations
//! of the backend share them.

use spektrafilm_math::spectral::{CMF_X, CMF_Y, CMF_Z, TcLut};

use super::WgpuBackend;
use super::chain_images::ChainImages;
use super::compute_pass::ComputePass;
use crate::gpu_data::{
    DensityCurves, Scan, flatten_without_nan, inverse_gamma, is_uniform, narrow_to_f32,
    sanitize_spectral_density,
};
use crate::{PrintExposure, SpectralDensity};

/// Uniform buffer of the shaders that convert RGB to film raw. `lut_size` is
/// padding in the mallett shader.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct RgbToRawParams {
    width: u32,
    height: u32,
    lut_size: u32,
    _pad: u32,
    columns: [[f32; 4]; 3],
}

impl WgpuBackend {
    /// RGB → film raw with the spectral LUT: buf_a → buf_b.
    pub(super) fn encode_hanatos(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        images: &ChainImages,
        tc_lut: &TcLut,
        rgb_to_adapted_xyz: &[[f64; 3]; 3],
    ) {
        ComputePass {
            label: "hanatos",
            shader: wgsl!("workgroup_size", "hanatos2025_rgb_to_raw"),
            params: &self.rgb_to_raw_params(images, rgb_to_adapted_xyz, tc_lut.size as u32),
            inputs: &[
                &images.buf_a,
                &self.storage_buffer("tc_lut", &narrow_to_f32(&tc_lut.data)),
            ],
            outputs: &[&images.buf_b],
            workgroups: self.item_workgroups(images.n_pixels()),
        }
        .encode(self, encoder);
    }

    /// RGB → film raw with one matrix: buf_a → buf_b.
    pub(super) fn encode_mallett(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        images: &ChainImages,
        matrix: &[[f64; 3]; 3],
    ) {
        ComputePass {
            label: "mallett",
            shader: wgsl!("workgroup_size", "mallett_rgb_to_raw"),
            params: &self.rgb_to_raw_params(images, matrix, 0),
            inputs: &[&images.buf_a],
            outputs: &[&images.buf_b],
            workgroups: self.item_workgroups(images.n_pixels()),
        }
        .encode(self, encoder);
    }

    fn rgb_to_raw_params(
        &self,
        images: &ChainImages,
        matrix: &[[f64; 3]; 3],
        lut_size: u32,
    ) -> wgpu::Buffer {
        self.uniform_buffer(
            "rgb_to_raw_params",
            &RgbToRawParams {
                width: images.width,
                height: images.height,
                lut_size,
                _pad: 0,
                columns: std140_columns(matrix),
            },
        )
    }

    /// Density curve interpolation: `log_raw` → `density`.
    pub(super) fn encode_density_curves(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        (width, height): (u32, u32),
        curves: &DensityCurves<'_>,
        log_raw: &wgpu::Buffer,
        density: &wgpu::Buffer,
    ) {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct DensityParams {
            width: u32,
            height: u32,
            k: u32,
            uniform_grid: u32,
            gamma_inv: [f32; 3],
            _pad: f32,
        }
        let params = DensityParams {
            width,
            height,
            k: curves.log_exposure.len() as u32,
            uniform_grid: u32::from(is_uniform(curves.log_exposure)),
            gamma_inv: [inverse_gamma(curves.gamma); 3],
            _pad: 0.0,
        };
        ComputePass {
            label: "density_curves",
            shader: wgsl!("workgroup_size", "density_curve_interp"),
            params: &self.uniform_buffer("density_params", &params),
            inputs: &[
                log_raw,
                &self.storage_buffer("log_exposure", &narrow_to_f32(curves.log_exposure)),
                &self.storage_buffer("density_curves", &flatten_without_nan(curves.densities)),
            ],
            outputs: &[density],
            workgroups: self.item_workgroups(width * height),
        }
        .encode(self, encoder);
    }

    /// The spectra that `spectral_light.wgsl` binds after the image.
    fn lit_medium_buffers(
        &self,
        medium: &SpectralDensity<'_>,
        illuminant: &[f64],
    ) -> [wgpu::Buffer; 3] {
        let (channel_density, base_density) = sanitize_spectral_density(medium);
        [
            self.storage_buffer("channel_density", &channel_density),
            self.storage_buffer("base_density", &base_density),
            self.storage_buffer("illuminant", &narrow_to_f32(illuminant)),
        ]
    }

    /// Print exposure: buf_a (film density) → buf_b (log_raw_print).
    pub(super) fn encode_print_exposure(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        images: &ChainImages,
        print: &PrintExposure<'_>,
    ) {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct PrintParams {
            width: u32,
            height: u32,
            n_wavelengths: u32,
            normalization_factor: f32,
            preflash: [f32; 3],
            _pad: f32,
        }
        let params = PrintParams {
            width: images.width,
            height: images.height,
            n_wavelengths: print.film.channels.len() as u32,
            normalization_factor: print.normalization_factor as f32,
            preflash: print.preflash.map(|v| v as f32),
            _pad: 0.0,
        };
        let [channel_density, base_density, illuminant] =
            self.lit_medium_buffers(&print.film, print.illuminant);
        ComputePass {
            label: "print",
            shader: wgsl!("workgroup_size", "spectral_light", "print_spectral"),
            params: &self.uniform_buffer("print_params", &params),
            inputs: &[
                &images.buf_a,
                &channel_density,
                &base_density,
                &illuminant,
                &self.storage_buffer("print_sens", &flatten_without_nan(print.sensitivity)),
            ],
            outputs: &[&images.buf_b],
            workgroups: self.item_workgroups(images.n_pixels()),
        }
        .encode(self, encoder);
    }

    /// Scan: buf_a (density) → buf_b (linear rgb).
    pub(super) fn encode_scan(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        images: &ChainImages,
        scan: &Scan<'_>,
    ) {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct ScanParams {
            width: u32,
            height: u32,
            n_wavelengths: u32,
            normalization: f32,
            columns: [[f32; 4]; 3],
            /// Remap factors, 1 to enable the remap, and 1 to skip the clamp.
            bw: [f32; 4],
        }
        let skip_clamp = if scan.clamp { 0.0 } else { 1.0 };
        let bw = match scan.bw_xyz_remap {
            Some((m, q)) => [m as f32, q as f32, 1.0, skip_clamp],
            None => [1.0, 0.0, 0.0, skip_clamp],
        };
        let params = ScanParams {
            width: images.width,
            height: images.height,
            n_wavelengths: scan.medium.channels.len() as u32,
            normalization: scan.normalization as f32,
            columns: std140_columns(scan.xyz_to_rgb),
            bw,
        };
        let [channel_density, base_density, illuminant] =
            self.lit_medium_buffers(&scan.medium, scan.illuminant);
        ComputePass {
            label: "scan",
            shader: wgsl!("workgroup_size", "spectral_light", "scan_spectral"),
            params: &self.uniform_buffer("scan_params", &params),
            inputs: &[
                &images.buf_a,
                &channel_density,
                &base_density,
                &illuminant,
                &self.storage_buffer("cmf_x", &CMF_X),
                &self.storage_buffer("cmf_y", &CMF_Y),
                &self.storage_buffer("cmf_z", &CMF_Z),
            ],
            outputs: &[&images.buf_b],
            workgroups: self.item_workgroups(images.n_pixels()),
        }
        .encode(self, encoder);
    }
}

/// Convert a row-major matrix to the std140 layout of a WGSL `mat3x3`: three
/// columns, each padded to a vec4.
pub(super) fn std140_columns(m: &[[f64; 3]; 3]) -> [[f32; 4]; 3] {
    [0, 1, 2].map(|c| [m[0][c] as f32, m[1][c] as f32, m[2][c] as f32, 0.0])
}
