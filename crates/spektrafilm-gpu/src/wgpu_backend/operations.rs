//! The single operations of the [`ComputeBackend`] trait.

use spektrafilm_math::colorspace::ColorSpace;
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::spectral::{TcLut, build_rgb_to_adapted_xyz};

use super::WgpuBackend;
use super::pixel_passes::{DensityCurves, PrintExposure, Scan, SpectralDensity};
use crate::cpu_backend::CpuBackend;
use crate::{ComputeBackend, FilmChainParams, Lut3D};

fn matrix_product(left: &[[f64; 3]; 3], right: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    left.map(|row| {
        [0, 1, 2].map(|c| row[0] * right[0][c] + row[1] * right[1][c] + row[2] * right[2][c])
    })
}

impl ComputeBackend for WgpuBackend {
    fn colorspace_convert(&self, img: &ImageBuf, matrix: &[[f32; 3]; 3]) -> ImageBuf {
        CpuBackend.colorspace_convert(img, matrix)
    }
    fn cctf_encode_srgb(&self, img: &ImageBuf) -> ImageBuf {
        CpuBackend.cctf_encode_srgb(img)
    }
    fn cctf_decode_srgb(&self, img: &ImageBuf) -> ImageBuf {
        CpuBackend.cctf_decode_srgb(img)
    }
    fn gaussian_blur(&self, img: &ImageBuf, sigma: f32) -> ImageBuf {
        if sigma <= 0.0 {
            return img.clone();
        }
        // For very small sigmas the FIR overhead dominates; CPU path is fine.
        // For practical halation/glare sigmas (1-40 pixels) the GPU is much faster.
        self.ok_or_warn("gaussian_blur", self.gaussian_blur_gpu(img, sigma))
            .unwrap_or_else(|| CpuBackend.gaussian_blur(img, sigma))
    }
    fn gaussian_blur_multi(&self, img: &ImageBuf, sigmas: &[f32]) -> Vec<ImageBuf> {
        if sigmas.is_empty() {
            return Vec::new();
        }
        self.ok_or_warn(
            "gaussian_blur_multi",
            self.gaussian_blur_multi_gpu(img, sigmas),
        )
        .unwrap_or_else(|| CpuBackend.gaussian_blur_multi(img, sigmas))
    }
    fn table_lookup(&self, img: &ImageBuf, table_x: &[f32], table_y: &[[f32; 3]]) -> ImageBuf {
        CpuBackend.table_lookup(img, table_x, table_y)
    }
    fn lut3d_interp(&self, img: &ImageBuf, lut: &Lut3D) -> ImageBuf {
        CpuBackend.lut3d_interp(img, lut)
    }

    fn scan_spectral(
        &self,
        density_cmy: &ImageBuf,
        channel_density: &[[f64; 3]],
        base_density: &[f64],
        illuminant: &[f64],
        normalization: f64,
        cat: &[[f64; 3]; 3],
        xyz_to_rgb: &[[f64; 3]; 3],
    ) -> ImageBuf {
        let scan = Scan {
            medium: SpectralDensity {
                channels: channel_density,
                base: base_density,
            },
            illuminant,
            normalization,
            // GPU live-preview path collapses CAT and XYZ→RGB into a single
            // matrix — small precision drop acceptable for preview, matches
            // the same trade-off as `hanatos2025_rgb_to_raw`.
            xyz_to_rgb: &matrix_product(xyz_to_rgb, cat),
            // Only the resident chain sets the B&W remap.
            bw_xyz_remap: None,
            // The per-stage CPU callers (glare, gamut compression, blur/unsharp)
            // expect the unclamped scan RGB, exactly like `scan_spectral_cpu`
            // returns; the final encode+clip happens at the end of the scanning
            // stage.
            clamp: false,
        };
        let result = self.render(density_cmy, |encoder, images| {
            self.encode_scan(encoder, images, &scan);
        });
        self.ok_or_warn("scan_spectral", result).unwrap_or_else(|| {
            CpuBackend.scan_spectral(
                density_cmy,
                channel_density,
                base_density,
                illuminant,
                normalization,
                cat,
                xyz_to_rgb,
            )
        })
    }

    fn print_spectral(
        &self,
        density_cmy: &ImageBuf,
        channel_density: &[[f64; 3]],
        base_density: &[f64],
        illuminant: &[f64],
        sensitivity: &[[f64; 3]],
        normalization_factor: f64,
        preflash: [f64; 3],
    ) -> ImageBuf {
        let exposure = PrintExposure {
            film: SpectralDensity {
                channels: channel_density,
                base: base_density,
            },
            illuminant,
            sensitivity,
            normalization_factor,
            preflash,
        };
        let result = self.render(density_cmy, |encoder, images| {
            self.encode_print_exposure(encoder, images, &exposure);
        });
        self.ok_or_warn("print_spectral", result)
            .unwrap_or_else(|| {
                CpuBackend.print_spectral(
                    density_cmy,
                    channel_density,
                    base_density,
                    illuminant,
                    sensitivity,
                    normalization_factor,
                    preflash,
                )
            })
    }

    fn hanatos2025_rgb_to_raw(
        &self,
        image: &ImageBuf,
        tc_lut: &TcLut,
        color_space: ColorSpace,
        ref_illuminant: &[f32],
        cat16: bool,
    ) -> ImageBuf {
        // GPU live-preview path collapses the two-step CAT02 adaptation
        // into a single matmul — small visible-spectrum precision drop
        // that's acceptable for preview. The CPU path keeps the two-step
        // for export bit-parity with Python.
        let rgb_to_adapted_xyz = build_rgb_to_adapted_xyz(color_space, ref_illuminant, cat16);
        let result = self.render(image, |encoder, images| {
            self.encode_hanatos(encoder, images, tc_lut, &rgb_to_adapted_xyz);
        });
        self.ok_or_warn("hanatos2025_rgb_to_raw", result)
            .unwrap_or_else(|| {
                CpuBackend.hanatos2025_rgb_to_raw(image, tc_lut, color_space, ref_illuminant, cat16)
            })
    }

    fn density_curve_interp(
        &self,
        log_raw: &ImageBuf,
        log_exposure: &[f64],
        density_curves: &[[f64; 3]],
        gamma_factor: f64,
    ) -> ImageBuf {
        let curves = DensityCurves {
            log_exposure,
            densities: density_curves,
            gamma: gamma_factor,
        };
        let result = self.render(log_raw, |encoder, images| {
            self.encode_density_curves(
                encoder,
                images.size(),
                &curves,
                &images.buf_a,
                &images.buf_b,
            );
        });
        self.ok_or_warn("density_curve_interp", result)
            .unwrap_or_else(|| {
                CpuBackend.density_curve_interp(log_raw, log_exposure, density_curves, gamma_factor)
            })
    }

    fn try_run_film_chain(&self, params: &FilmChainParams<'_>) -> Option<ImageBuf> {
        self.ok_or_warn("film_chain", self.run_film_chain(params))
    }

    fn resident_chain_applies_post_scan(&self) -> bool {
        true
    }

    fn is_gpu(&self) -> bool {
        true
    }

    fn name(&self) -> &str {
        "wgpu (GPU)"
    }
}
