/// Printing stage: enlarge the film negative onto virtual paper.
///
/// Uses the pre-computed enlarger illuminant and exposure normalization factor.
use rayon::prelude::*;
use spektrafilm_gpu::ComputeBackend;
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::pchip3d::prepare_pchip_3d;

use crate::color_reference::nanmax_per_channel;
use crate::params::RuntimeParams;
use crate::profile::Profile;
use crate::stages::cmy_lut::{apply_pchip_lut, build_lut_grid};

/// Run `print_spectral` on a `steps³` grid of CMY inputs spanning
/// `[data_min, data_max]` per channel, then PCHIP-interpolate the
/// full image against that LUT. Bit-parity with Python's
/// `_lut_service.spectral_compute_enlarger(use_lut=True)` path.
#[allow(clippy::too_many_arguments)]
fn print_spectral_via_lut(
    cmy_film: &ImageBuf,
    channel_density: &[[f64; 3]],
    base_density: &[f64],
    print_illuminant: &[f64],
    print_sensitivity: &[[f64; 3]],
    exposure_factor: f64,
    preflash: [f64; 3],
    backend: &dyn ComputeBackend,
    data_min: [f64; 3],
    data_max: [f64; 3],
    steps: usize,
) -> ImageBuf {
    let grid = build_lut_grid(steps, data_min, data_max);
    let lut_image = backend.print_spectral(
        &grid,
        channel_density,
        base_density,
        print_illuminant,
        print_sensitivity,
        exposure_factor,
        preflash,
    );
    // Convert Scalar storage to f64 — no-op cast in precision-f64 mode,
    // a widening in f32 mode. The PCHIP slopes are computed in f64
    // regardless to match Python's f64 LUT type.
    let lut_f64: Vec<f64> = lut_image.data.iter().map(|&v| v as f64).collect();
    let prepared = prepare_pchip_3d(lut_f64, steps);
    apply_pchip_lut(cmy_film, &prepared, data_min, data_max, |raw| raw)
}

/// Bounds for the enlarger LUT: `data_min = -grain.density_min` and
/// `data_max = nanmax(film.density_curves, axis=0)` per channel.
/// Mirrors Python `PrintingStage.expose`.
fn enlarger_lut_bounds(film: &Profile, params: &RuntimeParams) -> ([f64; 3], [f64; 3]) {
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
    (data_min, data_max)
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
#[allow(clippy::too_many_arguments)]
pub fn expose_calibrated(
    cmy_film: &ImageBuf,
    film: &Profile,
    print: &Profile,
    params: &RuntimeParams,
    backend: &dyn ComputeBackend,
    print_illuminant: &[f64],
    exposure_factor: f64,
    preflash: [f64; 3],
    bw_print_correction: f64,
) -> ImageBuf {
    let channel_density = film.channel_density_f64();
    let base_density: Vec<f64> = film.data.base_density.clone();
    let print_sensitivity = print.sensitivity_f64();

    // Stage 1: spectral integration → `log_raw_print` (Python parity).
    // print_spectral applies factor_midgray (exposure_factor) and the
    // inner log10(max(., 0) + 1e-10).
    //
    // If `use_enlarger_lut` is set, evaluate the spectral function on
    // a `lut_resolution³` grid of cmy values (4913 nodes at the
    // default resolution=17) and PCHIP-interpolate per pixel.
    // Matches Python's `_lut_service.spectral_compute_enlarger`.
    let mut log_raw_print = if params.settings.use_enlarger_lut {
        let (data_min, data_max) = enlarger_lut_bounds(film, params);
        print_spectral_via_lut(
            cmy_film,
            &channel_density,
            &base_density,
            print_illuminant,
            &print_sensitivity,
            exposure_factor,
            preflash,
            backend,
            data_min,
            data_max,
            params.settings.lut_resolution as usize,
        )
    } else {
        backend.print_spectral(
            cmy_film,
            &channel_density,
            &base_density,
            print_illuminant,
            &print_sensitivity,
            exposure_factor,
            preflash,
        )
    };

    // Stage 2: 10^log_raw_print, scale by print_exposure × bw, then
    // the outer log10. With print_exposure=1 and bw=1 the operations
    // still matter because of the floor-and-add roundtrip noise.
    //
    // vForce path: bulk `10^x` into a chunk-local f64 buffer, then
    // walk it once to multiply, floor and log10. The scalar
    // `f64::powf` per element was the dominant export bottleneck
    // (~38s of a 60s run on a 20MP image) — Accelerate's vvexp10
    // is what numpy invokes for the same expression, so this path
    // closes the perf gap without changing the math (vForce wraps
    // the same IEEE 754 pow algorithm as libm).
    const BLOCK: usize = 1 << 16;
    let print_exposure = params.enlarger.print_exposure as f64;
    // B&W/print scanner exposure correction — Python applies it as a second
    // in-place multiply after print_exposure, so we keep the two multiplies
    // separate (left-to-right) rather than pre-combining the scalars. 1.0 = no-op.
    let bw = bw_print_correction;

    // Enlarger diffusion filter operates on the *linear* print raw (Python:
    // raw = 10^log_raw_print * print_exposure * bw; raw = diffusion(raw); log10).
    // When active we materialise that linear buffer, diffuse, then log10;
    // otherwise the 10^x → ×exposure → log10 collapse into one pass.
    let edf = &params.enlarger.diffusion_filter;
    if edf.active {
        let mut lin = log_raw_print;
        lin.data.par_chunks_mut(BLOCK).for_each(|chunk| {
            let mut tmp: Vec<f64> = chunk.iter().map(|&v| v as f64).collect();
            spektrafilm_math::vforce::exp10_inplace(&mut tmp);
            for (out, &raw) in chunk.iter_mut().zip(tmp.iter()) {
                *out = spektrafilm_math::precision::from_f64(raw * print_exposure * bw);
            }
        });
        let pix_um = crate::stages::filming::pixel_size_um(
            params.camera.film_format_mm,
            lin.width,
            lin.height,
        );
        let dm = edf.to_model();
        lin = if backend.is_gpu() {
            spektrafilm_model::diffusion::apply_diffusion_filter_blur(
                &lin,
                &dm,
                pix_um as f64,
                backend,
            )
        } else {
            spektrafilm_model::diffusion::apply_diffusion_filter_um(&lin, &dm, pix_um as f64)
        };
        lin.data.par_iter_mut().for_each(|v| {
            let x = *v as f64;
            *v = spektrafilm_math::precision::from_f64((x.max(0.0) + 1e-10).log10());
        });
        return lin;
    }

    log_raw_print.data.par_chunks_mut(BLOCK).for_each(|chunk| {
        let mut tmp: Vec<f64> = chunk.iter().map(|&v| v as f64).collect();
        spektrafilm_math::vforce::exp10_inplace(&mut tmp);
        for (out, &raw) in chunk.iter_mut().zip(tmp.iter()) {
            let v = raw * print_exposure * bw;
            *out = spektrafilm_math::precision::from_f64((v.max(0.0) + 1e-10).log10());
        }
    });
    log_raw_print
}

pub fn develop(
    log_raw_print: &ImageBuf,
    print: &Profile,
    params: &RuntimeParams,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    let log_exposure = print.log_exposure_f64();

    // Mirrors Python `develop_print_morph`: when the profile carries a fitted
    // `density_curves_model`, the print density curves always come from
    // evaluating it (identity evaluation when the morph is inactive, the s023
    // coupled-gamma morph when active), interpolated at gamma 1. Upstream
    // 0.3.4 has no stored-curve print path at all; the fallback below covers
    // model-less custom profiles and evaluation errors.
    let morph = &params.print_render.density_curves_morph;
    if let Some(model) = print.data.density_curves_model.as_ref() {
        match crate::print_morph::morph_density_curves(
            &log_exposure,
            model,
            morph,
            print.is_positive(),
        ) {
            Ok(curves) => {
                return backend.density_curve_interp(log_raw_print, &log_exposure, &curves, 1.0);
            }
            Err(e) => {
                tracing::error!(error = %e, "print-curve model eval failed; using stored curves")
            }
        }
    }

    // Stored-curve fallback (profiles without a fitted model). Python parity
    // note for this path: print's `develop` uses `develop_simple` directly with
    // RAW (un-normalized) density curves — no nanmin subtraction.
    backend.density_curve_interp(
        log_raw_print,
        &log_exposure,
        &print.density_curves_f64(),
        params.print_render.density_curve_gamma as f64,
    )
}

/// Full printing stage with pre-calibrated enlarger.
#[allow(clippy::too_many_arguments)]
pub fn process_with_calibration(
    cmy_film: &ImageBuf,
    film: &Profile,
    print: &Profile,
    params: &RuntimeParams,
    backend: &dyn ComputeBackend,
    print_illuminant: &[f64],
    exposure_factor: f64,
    preflash: [f64; 3],
    bw_print_correction: f64,
) -> ImageBuf {
    let log_raw = expose_calibrated(
        cmy_film,
        film,
        print,
        params,
        backend,
        print_illuminant,
        exposure_factor,
        preflash,
        bw_print_correction,
    );
    develop(&log_raw, print, params, backend)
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
