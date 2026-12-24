//! Per-pixel passes of the film model. The film chain and the single operations
//! of the backend share them.

use spektrafilm_math::spectral::{CMF_X, CMF_Y, CMF_Z, TcLut};

use super::chain_images::ChainImages;
use super::compute_pass::ComputePass;
use super::{WgpuBackend, narrow_to_f32};

/// Density added at a wavelength without data. `pow(10, -density)` is then 0.
const OPAQUE_DENSITY: f32 = 1000.0;

/// Characteristic curves of a film or a print.
pub(super) struct DensityCurves<'a> {
    pub(super) log_exposure: &'a [f64],
    pub(super) densities: &'a [[f64; 3]],
    pub(super) gamma: f64,
}

/// Spectral density of the dyes and of the base.
pub(super) struct SpectralDensity<'a> {
    pub(super) channels: &'a [[f64; 3]],
    pub(super) base: &'a [f64],
}

pub(super) struct PrintExposure<'a> {
    pub(super) film: SpectralDensity<'a>,
    pub(super) illuminant: &'a [f64],
    pub(super) sensitivity: &'a [[f64; 3]],
    pub(super) normalization_factor: f64,
    pub(super) preflash: [f64; 3],
}

pub(super) struct Scan<'a> {
    pub(super) medium: SpectralDensity<'a>,
    pub(super) illuminant: &'a [f64],
    pub(super) normalization: f64,
    pub(super) xyz_to_rgb: &'a [[f64; 3]; 3],
    /// B&W/slide luminance remap `(m, q)`.
    pub(super) bw_xyz_remap: Option<(f64, f64)>,
    /// Clamp the result to 0..1. The gamut compression needs the values outside.
    pub(super) clamp: bool,
}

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
            shader: include_str!("../../../spektrafilm-shaders/wgsl/hanatos2025_rgb_to_raw.wgsl"),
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
            shader: include_str!("../../../spektrafilm-shaders/wgsl/mallett_rgb_to_raw.wgsl"),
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
            shader: include_str!("../../../spektrafilm-shaders/wgsl/density_curve_interp.wgsl"),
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
        let (channel_density, base_density) = sanitize_spectral_density(&print.film);
        ComputePass {
            label: "print",
            shader: include_str!("../../../spektrafilm-shaders/wgsl/print_spectral.wgsl"),
            params: &self.uniform_buffer("print_params", &params),
            inputs: &[
                &images.buf_a,
                &self.storage_buffer("film_cd", &channel_density),
                &self.storage_buffer("film_bd", &base_density),
                &self.storage_buffer("print_illu", &narrow_to_f32(print.illuminant)),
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
        let (channel_density, base_density) = sanitize_spectral_density(&scan.medium);
        ComputePass {
            label: "scan",
            shader: include_str!("../../../spektrafilm-shaders/wgsl/scan_spectral.wgsl"),
            params: &self.uniform_buffer("scan_params", &params),
            inputs: &[
                &images.buf_a,
                &self.storage_buffer("scan_cd", &channel_density),
                &self.storage_buffer("scan_bd", &base_density),
                &self.storage_buffer("view_illu", &narrow_to_f32(scan.illuminant)),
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

/// A gamma of 0 has no inverse. The curves then keep their shape.
fn inverse_gamma(gamma: f64) -> f32 {
    if gamma.abs() > 1e-12 {
        (1.0 / gamma) as f32
    } else {
        1.0
    }
}

/// Flatten per-channel rows to f32. NaN becomes 0, because Metal compiles
/// shaders without NaN support.
fn flatten_without_nan(rows: &[[f64; 3]]) -> Vec<f32> {
    rows.iter()
        .flatten()
        .map(|&v| if v.is_nan() { 0.0 } else { v as f32 })
        .collect()
}

/// Replace the NaN values of a profile before the GPU upload.
///
/// The profiles have NaN at UV/IR wavelengths where the density was not
/// measured. Python's `density_to_light` removes those wavelengths from the sum.
/// WGSL on Metal compiles with fast-math semantics and removes `x != x` checks,
/// so the shader cannot do this. An opaque base density gives the same result: a
/// NaN in any value of a wavelength sets its contribution to 0.
fn sanitize_spectral_density(density: &SpectralDensity<'_>) -> (Vec<f32>, Vec<f32>) {
    let base = density.base.iter().chain(std::iter::repeat(&f64::NAN));
    let base = density
        .channels
        .iter()
        .zip(base)
        .map(|(channels, base)| {
            if base.is_nan() || channels.iter().any(|v| v.is_nan()) {
                OPAQUE_DENSITY
            } else {
                *base as f32
            }
        })
        .collect();
    (flatten_without_nan(density.channels), base)
}

/// Detects whether a 1D sequence is uniformly spaced (within tight tolerance).
fn is_uniform(xs: &[f64]) -> bool {
    if xs.len() < 3 {
        return true;
    }
    let step = (xs[xs.len() - 1] - xs[0]) / (xs.len() as f64 - 1.0);
    let tolerance = step.abs() * 1e-9 + 1e-12;
    xs.iter()
        .enumerate()
        .all(|(i, x)| (x - (xs[0] + i as f64 * step)).abs() <= tolerance)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wavelength_with_a_missing_value_is_opaque() {
        let channels = [
            [0.1, 0.2, 0.3],
            [0.1, f64::NAN, 0.3],
            [0.1, 0.2, 0.3],
            [0.1, 0.2, 0.3],
        ];
        // The last wavelength has no base density at all.
        let base = [0.5, 0.5, f64::NAN];

        let (flat, sanitized) = sanitize_spectral_density(&SpectralDensity {
            channels: &channels,
            base: &base,
        });

        assert_eq!(
            sanitized,
            [0.5, OPAQUE_DENSITY, OPAQUE_DENSITY, OPAQUE_DENSITY]
        );
        assert_eq!(flat[3..6], [0.1, 0.0, 0.3]);
    }
}
