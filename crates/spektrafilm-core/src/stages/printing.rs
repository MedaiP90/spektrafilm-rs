/// Printing stage: enlarge the film negative onto virtual paper.
///
/// Uses the pre-computed enlarger illuminant and exposure normalization factor.
use rayon::prelude::*;
use spektrafilm_gpu::{ComputeBackend, PrintExposure, SpectralDensity};
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::pchip3d::prepare_pchip_3d;
use spektrafilm_math::precision::from_f64;
use spektrafilm_math::vforce::exp10_inplace;

use crate::color_reference::nanmax_per_channel;
use crate::params::RuntimeParams;
use crate::profile::Profile;
use crate::stages::cmy_lut::{LutRange, apply_pchip_lut, build_lut_grid};
use crate::stages::filming::pixel_size_um;

/// What the printing stage needs, in addition to the film density and the backend.
#[derive(Clone, Copy)]
pub struct PrintInputs<'a> {
    pub film: &'a Profile,
    pub print: &'a Profile,
    pub params: &'a RuntimeParams,
    /// Filtered light of the enlarger.
    pub print_illuminant: &'a [f64],
    /// Calibrated factor that gives a gray card the correct exposure.
    pub exposure_factor: f64,
    /// Constant exposure of the enlarger preflash. `[0; 3]` is off.
    pub preflash: [f64; 3],
    /// Exposure factor of the scanner correction for B&W and prints. 1.0 is
    /// no correction.
    pub exposure_correction: f64,
}

/// Run `print_spectral` on a `steps³` grid of CMY inputs that covers
/// `range`, then PCHIP-interpolate the full image against that LUT.
/// Port of Python's `_lut_service.spectral_compute_enlarger(use_lut=True)` path.
fn print_spectral_via_lut(
    cmy_film: &ImageBuf,
    exposure: &PrintExposure<'_>,
    range: &LutRange,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    let lut_image = backend.print_spectral(&build_lut_grid(range), exposure);
    // Convert Scalar storage to f64 — no-op cast in precision-f64 mode,
    // a widening in f32 mode. The PCHIP slopes are computed in f64
    // regardless to match Python's f64 LUT type.
    let lut_f64: Vec<f64> = lut_image.data.iter().map(|&v| v as f64).collect();
    let prepared = prepare_pchip_3d(lut_f64, range.steps);
    apply_pchip_lut(cmy_film, &prepared, range, |raw| raw)
}

/// Range of the enlarger LUT: `data_min = -grain.density_min` and
/// `data_max = nanmax(film.density_curves, axis=0)` per channel.
/// Mirrors Python `PrintingStage.expose`.
fn enlarger_lut_range(film: &Profile, params: &RuntimeParams) -> LutRange {
    let gmin = params.film_render.grain.density_min;
    let data_min = [-gmin[0], -gmin[1], -gmin[2]];
    let mut data_max = nanmax_per_channel(&film.density_curves_f64());
    // Guard against an all-NaN column (shouldn't happen with real profiles).
    for c in 0..3 {
        if !data_max[c].is_finite() {
            data_max[c] = 1.0;
        }
        if data_max[c] <= data_min[c] {
            data_max[c] = data_min[c] + 1.0;
        }
    }
    LutRange {
        min: data_min,
        max: data_max,
        steps: params.settings.lut_resolution as usize,
    }
}

/// Expose with pre-calibrated illuminant and exposure factor.
///
/// Mirrors Python's `printing.expose` *exactly*, including the
/// double-log roundtrip:
///   log_raw_print = log10(max(raw_p * factor_midgray + preflash, 0) + 1e-10)
///   raw           = 10^log_raw_print * print_exposure * bw_correction
///   raw           = apply_diffusion_filter_um(raw, ...)   // no-op when inactive
///   return         log10(max(raw, 0) + 1e-10)
/// The +1e-10 floor is applied at *both* log10s — collapsing them to a
/// single log10 of `max(raw_p * factor_midgray * print_exposure, 0) + 1e-10`
/// looks equivalent but doubles the epsilon contribution (the inner
/// 1e-10 survives the 10^x roundtrip and gets multiplied by
/// print_exposure before the outer 1e-10 is added). The discrepancy
/// is on the order of 1e-8 in log-space and is the seed of the print
/// stage's remaining parity drift.
pub fn expose_calibrated(
    cmy_film: &ImageBuf,
    inputs: &PrintInputs<'_>,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    let params = inputs.params;
    let mut raw = integrate_print_exposure(cmy_film, inputs, backend);

    // With print_exposure=1 and no correction the operations still matter
    // because of the floor-and-add roundtrip noise.
    if params.enlarger.diffusion_filter.active {
        // The filter operates on the *linear* print raw (Python:
        // raw = 10^log_raw_print * print_exposure * bw; raw = diffusion(raw); log10).
        scale_print_exposure(&mut raw, inputs, |linear| linear);
        diffuse_print_exposure(&raw, params, backend)
    } else {
        // One pass does 10^x → ×exposure → log10.
        scale_print_exposure(&mut raw, inputs, floor_log10);
        raw
    }
}

/// `log10(max(value, 0) + 1e-10)`, as in Python.
fn floor_log10(value: f64) -> f64 {
    (value.max(0.0) + 1e-10).log10()
}

/// Spectral integration of the film light → `log_raw_print` (Python parity).
///
/// `print_spectral` applies factor_midgray (exposure_factor) and the
/// inner log10(max(., 0) + 1e-10).
///
/// If `use_enlarger_lut` is set, evaluate the spectral function on
/// a `lut_resolution³` grid of cmy values (4913 nodes at the
/// default resolution=17) and PCHIP-interpolate per pixel.
/// Matches Python's `_lut_service.spectral_compute_enlarger`.
fn integrate_print_exposure(
    cmy_film: &ImageBuf,
    inputs: &PrintInputs<'_>,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    let PrintInputs { film, params, .. } = *inputs;
    let exposure = PrintExposure {
        film: SpectralDensity {
            channels: &film.channel_density_f64(),
            base: &film.data.base_density,
        },
        illuminant: inputs.print_illuminant,
        sensitivity: &inputs.print.sensitivity_f64(),
        normalization_factor: inputs.exposure_factor,
        preflash: inputs.preflash,
    };
    if params.settings.use_enlarger_lut {
        let range = enlarger_lut_range(film, params);
        print_spectral_via_lut(cmy_film, &exposure, &range, backend)
    } else {
        backend.print_spectral(cmy_film, &exposure)
    }
}

/// Calculate `convert(10^log_raw * print_exposure * correction)` for each value.
///
/// Calculate `10^x` for a chunk in an f64 buffer, then walk the buffer
/// once for the other operations. `exp10_inplace` is much faster
/// than `f64::powf` for each element.
fn scale_print_exposure(
    log_raw: &mut ImageBuf,
    inputs: &PrintInputs<'_>,
    convert: impl Fn(f64) -> f64 + Sync,
) {
    const BLOCK: usize = 1 << 16;
    let print_exposure = inputs.params.enlarger.print_exposure as f64;
    // Python applies the correction as a second in-place multiply after
    // print_exposure, so we keep the two multiplies separate (left-to-right)
    // rather than pre-combining the scalars.
    let correction = inputs.exposure_correction;
    log_raw.data.par_chunks_mut(BLOCK).for_each(|chunk| {
        let mut linear: Vec<f64> = chunk.iter().map(|&v| v as f64).collect();
        exp10_inplace(&mut linear);
        for (out, &raw) in chunk.iter_mut().zip(&linear) {
            *out = from_f64(convert(raw * print_exposure * correction));
        }
    });
}

/// Apply the diffusion filter of the enlarger to the linear exposure, then log10.
fn diffuse_print_exposure(
    linear: &ImageBuf,
    params: &RuntimeParams,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    let pix_um = pixel_size_um(params.camera.film_format_mm, linear.width, linear.height);
    let mut raw = spektrafilm_model::diffusion::apply_diffusion_filter(
        linear,
        &params.enlarger.diffusion_filter.to_model(),
        pix_um as f64,
        backend,
    );
    raw.data
        .par_iter_mut()
        .for_each(|v| *v = from_f64(floor_log10(*v as f64)));
    raw
}

/// Select the print density curves and the gamma that goes with them.
///
/// Mirrors Python `develop_print_morph`: when the profile carries a fitted
/// `density_curves_model`, the print density curves always come from
/// evaluating it (identity evaluation when the morph is inactive, the s023
/// coupled-gamma morph when active), interpolated at gamma 1. Upstream
/// 0.3.4 has no stored-curve print path at all; the fallback covers
/// model-less custom profiles and evaluation errors. It uses the RAW
/// (un-normalized) curves, with no nanmin subtraction.
pub(crate) fn print_density_curves(
    print: &Profile,
    params: &RuntimeParams,
    log_exposure: &[f64],
) -> (Vec<[f64; 3]>, f64) {
    if let Some(model) = print.data.density_curves_model.as_ref() {
        match crate::print_morph::morph_density_curves(
            log_exposure,
            model,
            &params.print_render.density_curves_morph,
            print.is_positive(),
        ) {
            Ok(curves) => return (curves, 1.0),
            Err(e) => {
                tracing::error!(error = %e, "print-curve model eval failed; using stored curves")
            }
        }
    }
    (
        print.density_curves_f64(),
        params.print_render.density_curve_gamma as f64,
    )
}

pub fn develop(
    log_raw_print: &ImageBuf,
    print: &Profile,
    params: &RuntimeParams,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    let log_exposure = print.log_exposure_f64();
    let (curves, gamma) = print_density_curves(print, params, &log_exposure);
    backend.density_curve_interp(log_raw_print, &log_exposure, &curves, gamma)
}

/// Full printing stage with pre-calibrated enlarger.
pub fn process_with_calibration(
    cmy_film: &ImageBuf,
    inputs: &PrintInputs<'_>,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    let log_raw = expose_calibrated(cmy_film, inputs, backend);
    develop(&log_raw, inputs.print, inputs.params, backend)
}

pub(crate) fn compute_single_pixel_raw(
    density_cmy: &[f64; 3],
    channel_density: &[[f64; 3]],
    base_density: &[f64],
    has_base: bool,
    n_wl: usize,
    illuminant: &[f64],
    sensitivity: &[[f64; 3]],
) -> [f64; 3] {
    let mut raw = [0.0f64; 3];
    for wl in 0..n_wl {
        let mut d = density_cmy[0] * channel_density[wl][0]
            + density_cmy[1] * channel_density[wl][1]
            + density_cmy[2] * channel_density[wl][2];
        if has_base && wl < base_density.len() {
            d += base_density[wl];
        }
        let t = 10.0f64.powf(-d) * illuminant[wl];
        let light = if t.is_nan() { 0.0 } else { t };
        for c in 0..3 {
            raw[c] += light * sensitivity[wl][c];
        }
    }
    raw
}
