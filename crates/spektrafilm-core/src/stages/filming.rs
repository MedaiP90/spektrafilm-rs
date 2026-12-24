/// Filming stage: expose the digital image onto virtual film.
///
/// Full Hanatos2025 path: RGB → XYZ → xy chromaticity → tc coordinates →
/// 2D LUT lookup (spectra × sensitivity) → per-channel film raw exposure.
use rayon::prelude::*;
use spektrafilm_gpu::ComputeBackend;
use spektrafilm_math::colorspace::ColorSpace;
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::matrix::matrix_vector_product;
use spektrafilm_math::precision::{Scalar, from_f32, from_f64};
use spektrafilm_math::spectral::TcLut;
use spektrafilm_math::timing::{print_stage_timing, stage_timings_enabled};
use std::borrow::Cow;
use std::time::Instant;

use spektrafilm_model::couplers::DensityCorrection;
use spektrafilm_model::density_curves::{max_density_f64, normalize_density_curves_f64};

use crate::params::{FilmRenderingParams, RuntimeParams};
use crate::profile::Profile;

pub use super::metering::{measure_autoexposure_ev, metering_matrix};

/// Compute pixel size in micrometers from film format and image dimensions.
pub fn pixel_size_um(film_format_mm: f32, width: u32, height: u32) -> f32 {
    film_format_mm * 1000.0 / width.max(height) as f32
}

/// Per-pixel `raw = m · rgb` for the Mallett2019 path (f64 matmul, rayon-parallel).
fn apply_mallett_matrix(image: &ImageBuf, m: &[[f64; 3]; 3]) -> ImageBuf {
    let mut out = ImageBuf::new(image.width, image.height);
    out.data
        .par_chunks_exact_mut(3)
        .zip(image.data.par_chunks_exact(3))
        .for_each(|(dst, src)| {
            let rgb = [src[0] as f64, src[1] as f64, src[2] as f64];
            let v = matrix_vector_product(m, rgb);
            dst[0] = from_f64(v[0]);
            dst[1] = from_f64(v[1]);
            dst[2] = from_f64(v[2]);
        });
    out
}

/// Multiply all values by `factor`. Makes no copy if `factor` is exactly 1.
fn scale_exposure(image: Cow<'_, ImageBuf>, factor: Scalar) -> Cow<'_, ImageBuf> {
    if factor == 1.0 {
        return image;
    }
    let scaled = image.data.par_iter().map(|v| v * factor).collect();
    Cow::Owned(ImageBuf::from_data(image.width, image.height, scaled))
}

/// What the film exposure needs, in addition to the image and the backend.
#[derive(Clone, Copy)]
pub struct ExposeInputs<'a> {
    pub params: &'a RuntimeParams,
    /// Table of the Hanatos2025 upsampler.
    pub tc_lut: Option<&'a TcLut>,
    /// Matrix of the Mallett2019 upsampler. It has priority over `tc_lut`.
    pub mallett_core: Option<&'a [[f64; 3]; 3]>,
    /// Light source of the Hanatos2025 upsampler.
    pub front_illuminant: &'a [f32],
    pub input_color_space: ColorSpace,
    /// Exposure factor of the scanner correction for B&W and slide film. 1.0 is
    /// no correction.
    pub exposure_correction: f64,
}

/// Expose: convert RGB to film raw exposure.
///
/// Dispatches on the configured upsampler: the Mallett2019 per-pixel matrix
/// (when `mallett_core` is set), the full Hanatos2025 spectral path (when a
/// TC LUT is provided), or a simplified RGB → log10 fallback.
pub fn expose(
    image: &ImageBuf,
    inputs: &ExposeInputs<'_>,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    let params = inputs.params;
    let rgb = apply_camera_exposure(image, params, inputs.input_color_space);
    let raw = upsample_to_raw(rgb, inputs, backend);
    let mut raw = apply_optical_effects(raw, params, backend);

    // B&W / slide scanner exposure correction (Python applies this last,
    // before the log10). No-op at factor 1.0.
    if inputs.exposure_correction != 1.0 {
        let factor = from_f64(inputs.exposure_correction);
        raw.data.par_iter_mut().for_each(|v| *v *= factor);
    }
    to_log_exposure(&mut raw);
    raw
}

/// Apply the auto-exposure and the exposure compensation of the camera.
fn apply_camera_exposure<'a>(
    image: &'a ImageBuf,
    params: &RuntimeParams,
    input_color_space: ColorSpace,
) -> Cow<'a, ImageBuf> {
    let camera = &params.camera;
    let mut rgb = Cow::Borrowed(image);
    if camera.auto_exposure {
        let auto_exposure_ev = measure_autoexposure_ev(
            image,
            &metering_matrix(input_color_space),
            &camera.auto_exposure_method,
        );
        rgb = scale_exposure(rgb, from_f32(2.0f32.powf(auto_exposure_ev)));
    }
    scale_exposure(rgb, from_f32(2.0f32.powf(camera.exposure_compensation_ev)))
}

/// Convert RGB to film raw exposure with the configured upsampler.
fn upsample_to_raw(
    rgb: Cow<'_, ImageBuf>,
    inputs: &ExposeInputs<'_>,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    if let Some(core) = inputs.mallett_core {
        // Mallett2019: per-pixel `raw = (core · M_cs) · rgb`, a single 3×3
        // matrix folding the input-colour-space → linear-sRGB conversion.
        let matrix = crate::mallett::film_matrix(core, inputs.input_color_space);
        apply_mallett_matrix(&rgb, &matrix)
    } else if let Some(lut) = inputs.tc_lut {
        // Full Hanatos2025 spectral upsampling with CAT02 adaptation.
        backend.hanatos2025_rgb_to_raw(
            &rgb,
            lut,
            inputs.input_color_space,
            inputs.front_illuminant,
            inputs.params.settings.use_cat16,
        )
    } else {
        // Simplified fallback: treat RGB values as proportional to raw exposure
        rgb.into_owned()
    }
}

/// Apply the effects of the camera lens and of the film base on the linear exposure.
///
/// Order mirrors Python filming: boost → diffusion → lens_blur → halation.
fn apply_optical_effects(
    mut raw: ImageBuf,
    params: &RuntimeParams,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    let camera = &params.camera;
    let halation = &params.film_render.halation;
    let pix_um = pixel_size_um(camera.film_format_mm, raw.width, raw.height);

    // Reconstruct pre-clip highlight irradiance before the optical-scatter
    // effects. No-op when boost_ev == 0.
    if halation.boost_ev != 0.0 {
        raw = spektrafilm_model::diffusion::boost_highlights(
            &raw,
            halation.boost_ev as f64,
            halation.boost_range as f64,
            halation.protect_ev as f64,
        );
    }
    if camera.diffusion_filter.active {
        raw = spektrafilm_model::diffusion::apply_diffusion_filter(
            &raw,
            &camera.diffusion_filter.to_model(),
            pix_um as f64,
            backend,
        );
    }
    if camera.lens_blur_um > 0.0 {
        raw = spektrafilm_model::diffusion::apply_gaussian_blur_um(
            &raw,
            camera.lens_blur_um,
            pix_um,
            backend,
        );
    }
    if halation.active {
        raw = spektrafilm_model::diffusion::apply_halation_um(&raw, pix_um, &halation.to_model());
    }
    raw
}

/// Convert to log10 exposure. Mirror Python's
/// `np.log10(np.fmax(raw, 0.0) + 1e-10)` exactly — adding 1e-10
/// after the floor-at-zero shifts every value by a constant in
/// log-space and is *not* the same as `log10(max(raw, 1e-10))`.
fn to_log_exposure(raw: &mut ImageBuf) {
    let zero = from_f64(0.0);
    let eps = from_f64(1e-10);
    raw.data.par_iter_mut().for_each(|v| {
        *v = ((*v).max(zero) + eps).log10();
    });
}

/// Develop: log_raw → density_cmy via density curves + DIR couplers + grain.
pub fn develop(
    log_raw: &ImageBuf,
    film: &Profile,
    params: &RuntimeParams,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    let stage_timings = stage_timings_enabled();
    let pix_um = pixel_size_um(params.camera.film_format_mm, log_raw.width, log_raw.height);
    // f64 chain for Python parity — curves are f64 in the profile JSON.
    // Filming.develop uses NORMALIZED curves (Python `develop` subtracts nanmin).
    let norm_curves = normalize_density_curves_f64(&film.density_curves_f64());
    let t = Instant::now();
    let mut density_cmy = backend.density_curve_interp(
        log_raw,
        &film.log_exposure_f64(),
        &norm_curves,
        params.film_render.density_curve_gamma as f64,
    );
    print_stage_timing(stage_timings, "filming_develop.density_interp", t);

    if params.film_render.dir_couplers.active {
        let t = Instant::now();
        density_cmy = apply_dir_couplers(
            &density_cmy,
            log_raw,
            film,
            &params.film_render,
            pix_um,
            backend,
        );
        print_stage_timing(stage_timings, "filming_develop.dir_couplers", t);
    }

    let grain = &params.film_render.grain;
    if grain.active {
        let t = Instant::now();
        density_cmy = spektrafilm_model::grain::apply_grain_to_density(
            &density_cmy,
            pix_um,
            &grain.to_model(),
            max_density_f64(&norm_curves),
            backend,
        );
        print_stage_timing(stage_timings, "filming_develop.grain", t);
    }

    density_cmy
}

/// Correct the density for the inhibitor that each layer releases.
fn apply_dir_couplers(
    density_cmy: &ImageBuf,
    log_raw: &ImageBuf,
    film: &Profile,
    film_render: &FilmRenderingParams,
    pix_um: f32,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    let dir = &film_render.dir_couplers;
    let correction = DensityCorrection {
        log_exposure: &film.log_exposure_f32(),
        density_curves: &film.density_curves_f32(),
        couplers_matrix: spektrafilm_model::couplers::compute_dir_couplers_matrix(
            dir.gamma_samelayer_rgb,
            dir.gamma_interlayer_r_to_gb,
            dir.gamma_interlayer_g_to_rb,
            dir.gamma_interlayer_b_to_rg,
            dir.inhibition_samelayer,
            dir.inhibition_interlayer,
        ),
        amount: dir.amount,
        diffusion_size_um: dir.diffusion_size_um,
        diffusion_tail_um: dir.diffusion_tail_um,
        diffusion_tail_weight: dir.diffusion_tail_weight,
        positive: film.is_positive(),
        gamma_factor: film_render.density_curve_gamma,
    };
    spektrafilm_model::couplers::apply_density_correction(
        density_cmy,
        log_raw,
        pix_um,
        &correction,
        backend,
    )
}
