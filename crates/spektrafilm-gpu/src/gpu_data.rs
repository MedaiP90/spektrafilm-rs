//! Input data of the shaders and kernels. The wgpu and CUDA backends share it, so
//! that they calculate the same tables.

use std::borrow::Cow;

use spektrafilm_math::precision::Scalar;

use crate::{
    DirCouplersGpuParams, FilmChainParams, HalationGpuParams, PrintExposure, SpectralDensity,
};

/// Density added at a wavelength without data. `pow(10, -density)` is then 0.
const OPAQUE_DENSITY: f32 = 1000.0;

/// A narrower grain blur has no visible effect.
pub(crate) const MIN_GRAIN_BLUR_PX: f32 = 0.4;

/// FIR Gaussian-blur half-width `ceil(3σ)`, hard-capped so a pathological σ
/// can never build a multi-thousand-tap kernel that hangs the GPU (a
/// monster kernel froze the display once). Callers that need a blur wider
/// than this must downsample first (the diffusion filter does). 256 → at
/// most a 513-tap separable kernel. On wgpu, halation and the DIR couplers do
/// not have this limit, because they use the recursive filter for a large σ.
const MAX_BLUR_RADIUS: u32 = 256;

/// The standard deviation of a blur that changes nothing in 32-bit precision. A
/// smaller value would divide by zero in the kernel.
const MIN_BLUR_SIGMA: f32 = 0.01;

/// Characteristic curves of a film or a print.
pub(crate) struct DensityCurves<'a> {
    pub(crate) log_exposure: &'a [f64],
    pub(crate) densities: &'a [[f64; 3]],
    pub(crate) gamma: f64,
}

pub(crate) struct Scan<'a> {
    pub(crate) medium: SpectralDensity<'a>,
    pub(crate) illuminant: &'a [f64],
    pub(crate) normalization: f64,
    pub(crate) xyz_to_rgb: &'a [[f64; 3]; 3],
    /// B&W/slide luminance remap `(m, q)`.
    pub(crate) bw_xyz_remap: Option<(f64, f64)>,
    /// Clamp the result to 0..1. The gamut compression needs the values outside.
    pub(crate) clamp: bool,
}

impl FilmChainParams<'_> {
    pub(crate) fn film_curves(&self) -> DensityCurves<'_> {
        DensityCurves {
            log_exposure: self.film_log_exposure,
            densities: self.film_density_curves_normalized,
            gamma: self.film_gamma,
        }
    }

    /// The print path has no normalization, so these are the raw curves.
    pub(crate) fn print_curves(&self) -> DensityCurves<'_> {
        DensityCurves {
            log_exposure: self.print_log_exposure,
            densities: self.print_density_curves,
            gamma: self.print_gamma,
        }
    }

    pub(crate) fn print_exposure(&self) -> PrintExposure<'_> {
        // With enlarger diffusion, the log-to-linear pass applies the scale.
        let scale_is_separate =
            self.enlarger_diffusion.is_some() && self.print_exposure_scale as f32 != 0.0;
        let normalization_factor = if scale_is_separate {
            self.print_normalization_factor / self.print_exposure_scale
        } else {
            self.print_normalization_factor
        };
        PrintExposure {
            film: self.film_density(),
            illuminant: self.print_illuminant,
            sensitivity: self.print_sensitivity,
            normalization_factor,
            preflash: self.preflash,
        }
    }

    /// Scan of the print, or of the developed film if `scan_film` is on.
    pub(crate) fn scan(&self) -> Scan<'_> {
        let medium = if self.scan_film {
            self.film_density()
        } else {
            SpectralDensity {
                channels: self.print_channel_density,
                base: self.print_base_density,
            }
        };
        Scan {
            medium,
            illuminant: self.viewing_illuminant,
            normalization: self.scan_normalization,
            xyz_to_rgb: self.scan_xyz_to_rgb,
            bw_xyz_remap: self.bw_xyz_remap,
            clamp: self.gamut.is_none(),
        }
    }

    fn film_density(&self) -> SpectralDensity<'_> {
        SpectralDensity {
            channels: self.film_channel_density,
            base: self.film_base_density,
        }
    }
}

impl DirCouplersGpuParams<'_> {
    /// The curves for the corrected log exposure.
    pub(crate) fn curves(&self) -> DensityCurves<'_> {
        DensityCurves {
            log_exposure: self.log_exposure,
            densities: self.density_curves_0,
            gamma: self.gamma_factor,
        }
    }
}

impl HalationGpuParams {
    /// Weight of each bounce. The weights decay and have a sum of 1.
    pub(crate) fn bounce_weights(&self) -> Vec<f32> {
        let decay: Vec<f32> = (0..self.halation_n_bounces)
            .map(|bounce| self.halation_bounce_decay.powi(bounce as i32))
            .collect();
        let sum: f32 = decay.iter().sum();
        if sum > 0.0 {
            decay.into_iter().map(|weight| weight / sum).collect()
        } else {
            decay
        }
    }
}

/// Borrow a `&[Scalar]` as `&[f32]` for GPU upload.
/// Zero-copy in f32 mode; allocates a converted Vec in f64 mode.
#[cfg(not(feature = "precision-f64"))]
pub(crate) fn scalars_to_f32(v: &[Scalar]) -> Cow<'_, [f32]> {
    Cow::Borrowed(v)
}

#[cfg(feature = "precision-f64")]
pub(crate) fn scalars_to_f32(v: &[Scalar]) -> Cow<'_, [f32]> {
    Cow::Owned(v.iter().map(|&s| s as f32).collect())
}

/// Convert a `Vec<f32>` from GPU readback into `Vec<Scalar>`.
/// Zero-copy (identity) in f32 mode; allocates in f64 mode.
#[cfg(not(feature = "precision-f64"))]
pub(crate) fn f32_to_scalars(v: Vec<f32>) -> Vec<Scalar> {
    v
}

#[cfg(feature = "precision-f64")]
pub(crate) fn f32_to_scalars(v: Vec<f32>) -> Vec<Scalar> {
    v.into_iter().map(|x| x as f64).collect()
}

pub(crate) fn narrow_to_f32(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&v| v as f32).collect()
}

/// A gamma of 0 has no inverse. The curves then keep their shape.
pub(crate) fn inverse_gamma(gamma: f64) -> f32 {
    if gamma.abs() > 1e-12 {
        (1.0 / gamma) as f32
    } else {
        1.0
    }
}

/// Flatten per-channel rows to f32. NaN becomes 0, because Metal compiles
/// shaders without NaN support.
pub(crate) fn flatten_without_nan(rows: &[[f64; 3]]) -> Vec<f32> {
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
pub(crate) fn sanitize_spectral_density(density: &SpectralDensity<'_>) -> (Vec<f32>, Vec<f32>) {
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

/// Radius and weights of the blur kernel of the shaders. The `2 * radius + 1`
/// weights have a sum of 1.
pub(crate) fn blur_kernel(sigma: f32) -> (u32, Vec<f32>) {
    let sigma = sigma.max(MIN_BLUR_SIGMA);
    let kernel_radius = ((3.0 * sigma).ceil() as u32).min(MAX_BLUR_RADIUS);
    let two_sigma_sq = 2.0 * f64::from(sigma) * f64::from(sigma);
    let radius = kernel_radius as i32;
    let kernel: Vec<f64> = (-radius..=radius)
        .map(|offset| {
            let x = f64::from(offset);
            (-x * x / two_sigma_sq).exp()
        })
        .collect();
    let sum: f64 = kernel.iter().sum();
    let weights = kernel.into_iter().map(|v| (v / sum) as f32).collect();
    (kernel_radius, weights)
}

/// Detects whether a 1D sequence is uniformly spaced (within tight tolerance).
pub(crate) fn is_uniform(xs: &[f64]) -> bool {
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
