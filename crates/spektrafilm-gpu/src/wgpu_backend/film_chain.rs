//! The full film chain on the GPU, with one upload and one readback.

use spektrafilm_math::image::ImageBuf;

use super::chain_images::ChainImages;
use super::gaussian_blur::SeparableBlur;
use super::pixel_passes::{DensityCurves, PrintExposure, Scan, SpectralDensity};
use super::{GpuError, WgpuBackend, pixel_count};
use crate::{FilmChainParams, FrontPass};

/// The highlight boost processes each channel value and not each pixel.
const BOOST_ITEMS_PER_PIXEL: u64 = 3;

impl WgpuBackend {
    /// GPU-resident pipeline: runs the front pass (hanatos LUT lookup or
    /// mallett matmul), highlight boost, camera diffusion/lens blur,
    /// halation, density curves, DIR, grain, print spectral, enlarger
    /// diffusion, scan spectral, glare, gamut compression, scanner lens blur,
    /// and unsharp as a single command buffer with ping-pong image storage.
    /// Only one upload at the start and one readback at the end.
    pub fn run_film_chain(&self, p: &FilmChainParams<'_>) -> Result<ImageBuf, GpuError> {
        if p.highlight_boost.is_some() {
            self.check_dispatch_size(pixel_count(p.image) * BOOST_ITEMS_PER_PIXEL)?;
        }
        self.render(p.image, |encoder, images| {
            self.encode_exposure(encoder, p, images);
            self.encode_development(encoder, p, images);
            // For scan_film, the scan pass consumes the film density already in
            // buf_a.
            if !p.scan_film {
                self.encode_printing(encoder, p, images);
            }
            self.encode_scanning(encoder, p, images);
        })
    }

    /// Camera stage: buf_a (rgb in) → buf_b (raw film exposure). The optional
    /// passes follow the CPU filming order.
    fn encode_exposure(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        p: &FilmChainParams<'_>,
        images: &ChainImages,
    ) {
        match &p.front {
            FrontPass::Hanatos2025 {
                tc_lut,
                rgb_to_adapted_xyz,
            } => self.encode_hanatos(encoder, images, tc_lut, rgb_to_adapted_xyz),
            FrontPass::Mallett2019 { matrix } => self.encode_mallett(encoder, images, matrix),
        }
        // buf_a is free for the next passes, because the input RGB image is no
        // longer needed.
        if let Some(boost) = &p.highlight_boost {
            self.encode_highlight_boost(encoder, boost, images);
        }
        if let Some(plan) = &p.diffusion {
            self.encode_diffusion(encoder, plan, images);
        }
        self.encode_lens_blur(encoder, images, p.camera_lens_blur_px, "camera_lens");
        if let Some(halation) = &p.halation {
            self.encode_halation(encoder, halation, images);
        }
    }

    /// Film development: buf_b (raw) → buf_a (density_cmy).
    fn encode_development(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        p: &FilmChainParams<'_>,
        images: &ChainImages,
    ) {
        // The front pass outputs raw (not log_raw), so a small log10 shader
        // transforms buf_b in place first.
        self.encode_log10(encoder, images);
        let curves = DensityCurves {
            log_exposure: p.film_log_exposure,
            densities: p.film_density_curves_normalized,
            gamma: p.film_gamma,
        };
        self.encode_density_curves(
            encoder,
            images.size(),
            &curves,
            &images.buf_b,
            &images.buf_a,
        );
        if let Some(couplers) = &p.dir_couplers {
            self.encode_couplers(encoder, couplers, images);
        }
        if let Some(grain) = &p.grain {
            self.encode_grain(encoder, grain, images);
        }
    }

    /// Print exposure and development: buf_a (film density) → buf_a (print
    /// density), through buf_b (log_raw_print).
    fn encode_printing(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        p: &FilmChainParams<'_>,
        images: &ChainImages,
    ) {
        // With enlarger diffusion, the log-to-linear pass applies the scale.
        let scale_is_separate =
            p.enlarger_diffusion.is_some() && p.print_exposure_scale as f32 != 0.0;
        let normalization_factor = if scale_is_separate {
            p.print_normalization_factor / p.print_exposure_scale
        } else {
            p.print_normalization_factor
        };
        let exposure = PrintExposure {
            film: SpectralDensity {
                channels: p.film_channel_density,
                base: p.film_base_density,
            },
            illuminant: p.print_illuminant,
            sensitivity: p.print_sensitivity,
            normalization_factor,
            preflash: p.preflash,
        };
        self.encode_print_exposure(encoder, images, &exposure);
        // The diffusion filter needs linear raw, not log_raw.
        if let Some(plan) = &p.enlarger_diffusion {
            self.encode_log_to_linear(encoder, images, p.print_exposure_scale as f32);
            self.encode_diffusion(encoder, plan, images);
            self.encode_linear_to_log(encoder, images);
        }
        // Raw curves: the print path has no normalization.
        let curves = DensityCurves {
            log_exposure: p.print_log_exposure,
            densities: p.print_density_curves,
            gamma: p.print_gamma,
        };
        self.encode_density_curves(
            encoder,
            images.size(),
            &curves,
            &images.buf_b,
            &images.buf_a,
        );
    }

    /// Scanner stage: buf_a (density) → buf_b (final rgb). The optional passes
    /// follow the CPU scanning order.
    fn encode_scanning(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        p: &FilmChainParams<'_>,
        images: &ChainImages,
    ) {
        // For scan_film we scan the developed film directly, so feed the
        // film's spectral densities; otherwise the print's.
        let medium = if p.scan_film {
            SpectralDensity {
                channels: p.film_channel_density,
                base: p.film_base_density,
            }
        } else {
            SpectralDensity {
                channels: p.print_channel_density,
                base: p.print_base_density,
            }
        };
        let scan = Scan {
            medium,
            illuminant: p.viewing_illuminant,
            normalization: p.scan_normalization,
            xyz_to_rgb: p.scan_xyz_to_rgb,
            bw_xyz_remap: p.bw_xyz_remap,
            clamp: p.gamut.is_none(),
        };
        self.encode_scan(encoder, images, &scan);
        // buf_a is free after the scan pass consumed the density.
        if let Some(glare) = &p.glare {
            self.encode_glare(encoder, glare, images);
        }
        if let Some(gamut) = &p.gamut {
            self.encode_gamut_compression(encoder, gamut, images);
        }
        self.encode_lens_blur(encoder, images, p.scanner_lens_blur_px, "scanner_lens");
        if let Some(unsharp) = &p.unsharp {
            self.encode_unsharp(encoder, unsharp, images);
        }
        // Final clamp + optional sRGB encode. This mirrors
        // Pipeline::apply_post_scan so the resident WGSL path can return
        // display-ready pixels without a CPU full-frame post pass.
        self.encode_post_scan(encoder, images, p.output_cctf_encoding);
    }

    /// Lens blur in place on buf_b, with buf_a as blur scratch. No-op without a
    /// positive sigma.
    fn encode_lens_blur(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        images: &ChainImages,
        sigma_px: Option<f32>,
        label: &str,
    ) {
        if let Some(sigma) = sigma_px.filter(|sigma| *sigma > 0.0) {
            SeparableBlur {
                label,
                sigma,
                size: images.size(),
                source: &images.buf_b,
                scratch: &images.buf_a,
                output: &images.buf_b,
            }
            .encode(self, encoder);
        }
    }
}
