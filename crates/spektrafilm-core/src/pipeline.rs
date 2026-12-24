//! 3-stage simulation pipeline: Filming → Printing → Scanning.
//!
//! Full calibration chain:
//!   1. Load spectra LUT → compute TC LUT for film sensitivity
//!   2. Process virtual gray card through filming to get midgray spectral density
//!   3. Compute print exposure normalization factor from midgray spectral density
//!   4. Pass all calibration data to the pipeline stages

mod resident;

use std::path::Path;
use std::time::Instant;

use spektrafilm_gpu::ComputeBackend;
use spektrafilm_math::colorspace::{ColorSpace, find_color_space};
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::matrix::matrix_vector_product;
use spektrafilm_math::spectral::{Illuminant, MID_GRAY, TcLut, find_illuminant};
use spektrafilm_math::timing::{print_stage_timing, stage_timings_enabled};

/// Resize `image` by `factor` (bicubic), as Python's
/// `ResizingService.crop_and_rescale` does. `None` if the size does not change.
pub fn resized(image: &ImageBuf, factor: f32) -> Option<ImageBuf> {
    use rayon::prelude::*;
    use spektrafilm_math::precision::{Scalar, from_f32, to_f32};
    if factor <= 0.0 || (factor - 1.0).abs() < 1e-6 {
        return None;
    }
    let new_w = (((image.width as f32) * factor).round() as u32).max(1);
    let new_h = (((image.height as f32) * factor).round() as u32).max(1);
    if new_w == image.width && new_h == image.height {
        return None;
    }
    let f32buf: Vec<f32> = image.data.par_iter().map(|&v| to_f32(v)).collect();
    let src = image::ImageBuffer::<image::Rgb<f32>, _>::from_raw(image.width, image.height, f32buf)
        .expect("ImageBuf dims match its data length");
    let dst = image::imageops::resize(&src, new_w, new_h, image::imageops::FilterType::CatmullRom);
    let data: Vec<Scalar> = dst.into_raw().into_par_iter().map(from_f32).collect();
    Some(ImageBuf::from_data(new_w, new_h, data))
}

/// Diagnostic helper: when env var `$var` is set, dump the image's f64
/// pixel data to that path as a raw little-endian f64 blob. Used to
/// bisect the Python ↔ Rust drift one stage at a time without
/// modifying call sites. Silent no-op when the env var is unset.
fn dump_if_env(var: &str, image: &ImageBuf) {
    let Ok(path) = std::env::var(var) else {
        return;
    };
    let bytes: Vec<u8> = image
        .data
        .iter()
        .flat_map(|&v| (v as f64).to_le_bytes())
        .collect();
    match std::fs::write(&path, &bytes) {
        Ok(()) => tracing::info!(
            path = %path,
            count = image.data.len(),
            "dumped f64 buffer for {}",
            var
        ),
        Err(e) => tracing::error!("dump {var} → {path}: {e}"),
    }
}

use crate::Error;
use crate::color_reference::{ColorReference, ColorReferenceInputs};
use crate::data_source::{DataSource, DirSource};
use crate::enlarger;
use crate::params::{EnlargerParams, RgbToRawMethod, RuntimeParams};
use crate::profile::Profile;
use crate::spectral_service;
use crate::stages;

fn apply_film_specific_params(film: &Profile, params: &mut RuntimeParams) {
    if film.is_positive() {
        params.film_render.dir_couplers.gamma_samelayer_rgb = [0.12, 0.08, 0.06];
        params.film_render.dir_couplers.gamma_interlayer_r_to_gb = [0.12, 0.06];
        params.film_render.dir_couplers.gamma_interlayer_g_to_rb = [0.08, 0.06];
        params.film_render.dir_couplers.gamma_interlayer_b_to_rg = [0.06, 0.06];

        // The Python reference sets different coupler values for these two
        // films in `_apply_film_specifics`. All other slide films keep the
        // general values above.
        let dir = &mut params.film_render.dir_couplers;
        match film.info.stock.as_deref() {
            Some("fujifilm_velvia_100") => {
                dir.gamma_samelayer_rgb = [0.108, 0.072, 0.054];
                dir.gamma_interlayer_r_to_gb = [0.108, 0.054];
                dir.gamma_interlayer_g_to_rb = [0.072, 0.054];
                dir.gamma_interlayer_b_to_rg = [0.054, 0.054];
            }
            Some("fujifilm_provia_100f") => {
                dir.gamma_samelayer_rgb = [0.156, 0.104, 0.078];
                dir.gamma_interlayer_r_to_gb = [0.156, 0.078];
                dir.gamma_interlayer_g_to_rb = [0.104, 0.078];
                dir.gamma_interlayer_b_to_rg = [0.078, 0.078];
            }
            _ => {}
        }
    } else if film.is_negative() {
        params.film_render.dir_couplers.gamma_samelayer_rgb = [0.336, 0.319, 0.273];
        params.film_render.dir_couplers.gamma_interlayer_r_to_gb = [0.353, 0.302];
        params.film_render.dir_couplers.gamma_interlayer_g_to_rb = [0.154, 0.353];
        params.film_render.dir_couplers.gamma_interlayer_b_to_rg = [0.168, 0.226];
    }

    // Monochrome grain is derived from the film, never user-set — clear it
    // for colour so a stray params file can't correlate the colour channels'
    // noise.
    params.film_render.grain.monochrome = film.is_bw();
    if film.is_bw() {
        // Upstream n_channels==1 semantics (`match_channels` keeps channel 0
        // of every per-channel tuple; the DIR matrix is 1×1 self-inhibition
        // with no interlayer terms). Forcing the arrays to channel-0 keeps the
        // broadcast 3-channel engine numerically identical to the upstream
        // single-channel run.
        let dir = &mut params.film_render.dir_couplers;
        dir.gamma_samelayer_rgb = [dir.gamma_samelayer_rgb[0]; 3];
        dir.gamma_interlayer_r_to_gb = [0.0, 0.0];
        dir.gamma_interlayer_g_to_rb = [0.0, 0.0];
        dir.gamma_interlayer_b_to_rg = [0.0, 0.0];
        let g = &mut params.film_render.grain;
        g.agx_particle_scale = [g.agx_particle_scale[0]; 3];
        g.density_min = [g.density_min[0]; 3];
        g.uniformity = [g.uniformity[0]; 3];
        let h = &mut params.film_render.halation;
        h.halation_strength = [h.halation_strength[0]; 3];
        h.scatter_core_um = [h.scatter_core_um[0]; 3];
        h.scatter_tail_um = [h.scatter_tail_um[0]; 3];
        h.scatter_tail_weight = [h.scatter_tail_weight[0]; 3];
        h.halation_first_sigma_um = [h.halation_first_sigma_um[0]; 3];
    }
}

/// The profile that the scanner reads.
fn scanned_profile<'a>(
    film: &'a Profile,
    print: &'a Profile,
    params: &RuntimeParams,
) -> &'a Profile {
    if params.io.scan_film { film } else { print }
}

/// Find the viewing light source of the profile that the scanner reads.
fn find_viewing_illuminant(
    film: &Profile,
    print: &Profile,
    params: &RuntimeParams,
) -> Result<Illuminant, Error> {
    let name = &scanned_profile(film, print, params).info.viewing_illuminant;
    Ok(find_illuminant(name)?)
}

/// Set the neutral filters of the enlarger from the database, and return them.
///
/// The filters in `params` stay when the database does not have the combination.
/// `params` holds f32. The returned values keep the f64 precision of the
/// database, because f32 costs about 4e-8 in the filtered light.
fn resolve_neutral_filters(
    film: &Profile,
    print: &Profile,
    params: &mut RuntimeParams,
    source: &dyn DataSource,
) -> [f64; 3] {
    let enlarger = &mut params.enlarger;
    if params.settings.neutral_print_filters_from_database {
        let database = crate::neutral_filters::NeutralFilters::load_from(source);
        let print_stock = print.info.stock.as_deref().unwrap_or("");
        let film_stock = film.info.stock.as_deref().unwrap_or("");
        if let Some([c, m, y]) = database.lookup(print_stock, &enlarger.illuminant, film_stock) {
            enlarger.c_filter_neutral = c as f32;
            enlarger.m_filter_neutral = m as f32;
            enlarger.y_filter_neutral = y as f32;
            return [c, m, y];
        }
    }
    [
        enlarger.c_filter_neutral as f64,
        enlarger.m_filter_neutral as f64,
        enlarger.y_filter_neutral as f64,
    ]
}

/// The active RGB to film exposure method. One of the two tables is always present.
struct Upsampler {
    tc_lut: Option<TcLut>,
    mallett_core: Option<[[f64; 3]; 3]>,
    front_illuminant: Illuminant,
}

impl Upsampler {
    /// Load the method that `settings.rgb_to_raw_method` selects.
    fn load(
        film: &Profile,
        params: &RuntimeParams,
        source: &dyn DataSource,
    ) -> Result<Self, Error> {
        let reference_illuminant = find_illuminant(&film.info.reference_illuminant)?;
        match params.settings.rgb_to_raw_method {
            RgbToRawMethod::Hanatos2025 => Ok(Self {
                tc_lut: Some(load_hanatos_tc_lut(
                    film,
                    params,
                    reference_illuminant,
                    source,
                )?),
                mallett_core: None,
                front_illuminant: reference_illuminant,
            }),
            RgbToRawMethod::Arctic2026alpha02 => {
                let front_illuminant = find_illuminant("D65")?;
                let tc_lut = load_arctic_tc_lut(
                    film,
                    params,
                    reference_illuminant,
                    front_illuminant,
                    source,
                )?;
                Ok(Self {
                    tc_lut: Some(tc_lut),
                    mallett_core: None,
                    front_illuminant,
                })
            }
            RgbToRawMethod::Mallett2019 => Ok(Self {
                tc_lut: None,
                mallett_core: Some(crate::mallett::compute_core_matrix(
                    &film.sensitivity_f64(),
                    reference_illuminant.spd_f64,
                )),
                front_illuminant: reference_illuminant,
            }),
        }
    }

    /// Film exposure of a gray card, multiplied by `scale`.
    ///
    /// The gray card is always in sRGB, as in the Python `_rgb_to_film_raw`.
    fn midgray_raw(&self, use_cat16: bool, scale: f64) -> [f64; 3] {
        if let Some(lut) = &self.tc_lut {
            return enlarger::midgray_raw_hanatos(lut, self.front_illuminant.spd, use_cat16, scale);
        }
        let core = self
            .mallett_core
            .as_ref()
            .expect("one upsampler is always built");
        let matrix = crate::mallett::film_matrix(core, ColorSpace::Srgb);
        matrix_vector_product(&matrix, [MID_GRAY * scale; 3])
    }
}

/// Build the Hanatos2025 table for the film.
///
/// The table is not normalized, because the profile sensitivities already give
/// about 1.0 for mid-gray. It includes the input gamut compression, so the code
/// for each pixel does not need it.
fn load_hanatos_tc_lut(
    film: &Profile,
    params: &RuntimeParams,
    reference_illuminant: Illuminant,
    source: &dyn DataSource,
) -> Result<TcLut, Error> {
    let spectra_lut = spectral_service::load_spectra_lut_from(source)?;
    let sensitivity = film.sensitivity_f64();
    let window_params = &film.data.hanatos2025_adaptation_window_params;
    let tc_lut = if params.settings.apply_hanatos2025_adaptation_window && window_params.len() >= 4
    {
        spectral_service::compute_tc_lut_with_window(
            &spectra_lut,
            &sensitivity,
            window_params,
            reference_illuminant.spd_f64,
        )
    } else {
        spectral_service::compute_tc_lut(&spectra_lut, &sensitivity)
    };
    crate::input_gamut::compress_tc_lut(
        tc_lut,
        &params.io.input_gamut_compress,
        reference_illuminant.spd,
    )
}

/// Build the Arctic2026alpha02 table for the film.
///
/// The table recovers reflectance in the coordinates of `front_illuminant`, and
/// lights it with `reference_illuminant`.
fn load_arctic_tc_lut(
    film: &Profile,
    params: &RuntimeParams,
    reference_illuminant: Illuminant,
    front_illuminant: Illuminant,
    source: &dyn DataSource,
) -> Result<TcLut, Error> {
    let reflectance_lut = spectral_service::load_arctic2026alpha02_lut_from(source)?;
    let tc_lut = spectral_service::compute_reflectance_tc_lut(
        &reflectance_lut,
        &film.sensitivity_f64(),
        reference_illuminant.spd_f64,
    );
    crate::input_gamut::compress_tc_lut(
        tc_lut,
        &params.io.input_gamut_compress,
        front_illuminant.spd,
    )
}

/// The light of the enlarger for the active filters.
struct EnlargerLight {
    print_illuminant: Vec<f64>,
    preflash_raw: [f64; 3],
}

impl EnlargerLight {
    /// Filter the light, and calculate the exposure of the preflash.
    fn prepare(
        params: &EnlargerParams,
        neutral_cmy: [f64; 3],
        film_base_density: &[f64],
        print_sensitivity: &[[f64; 3]],
    ) -> Result<Self, Error> {
        let [c_neutral, m_neutral, y_neutral] = neutral_cmy;
        let print_illuminant = enlarger::enlarger_filtered_illuminant_f64(
            &params.illuminant,
            c_neutral,
            m_neutral + params.m_filter_shift as f64,
            y_neutral + params.y_filter_shift as f64,
        )?;
        let preflash_raw = enlarger::compute_preflash_raw(
            params,
            c_neutral,
            m_neutral,
            y_neutral,
            film_base_density,
            print_sensitivity,
        )?;
        Ok(Self {
            print_illuminant,
            preflash_raw,
        })
    }
}

/// Calculate the factor that gives a gray card the correct print exposure.
///
/// Mirrors the Python `_compute_exposure_factor_midgray`. One factor is for the
/// gray card, and one is for the gray card with the exposure compensation of the
/// camera. Two flags of the enlarger select how to use them.
fn calibrate_print_exposure(
    upsampler: &Upsampler,
    film: &Profile,
    print_sensitivity: &[[f64; 3]],
    print_illuminant: &[f64],
    params: &RuntimeParams,
) -> f64 {
    let factor_for_scale = |scale: f64| {
        let raw = upsampler.midgray_raw(params.settings.use_cat16, scale);
        let density_spectral = enlarger::midgray_density_spectral_from_raw(raw, film, params);
        enlarger::compute_exposure_factor(&density_spectral, print_illuminant, print_sensitivity)
    };
    let factor_midgray = factor_for_scale(1.0);
    let compensation_ev = params.camera.exposure_compensation_ev;
    // Without compensation this is the gray card factor, not 1.0. The default
    // flags use this value, so 1.0 gives a wrong print exposure.
    let factor_midgray_compensated = if compensation_ev == 0.0 {
        factor_midgray
    } else {
        factor_for_scale(2.0f64.powf(compensation_ev as f64))
    };
    match (
        params.enlarger.normalize_print_exposure,
        params.enlarger.print_exposure_compensation,
    ) {
        (true, true) => factor_midgray_compensated,
        (true, false) => factor_midgray,
        (false, true) => factor_midgray_compensated / factor_midgray,
        (false, false) => 1.0,
    }
}

#[derive(Clone)]
pub struct Pipeline {
    // Private, so that `with_params` checks each change of the parameters.
    film: Profile,
    print: Profile,
    params: RuntimeParams,
    tc_lut: Option<TcLut>,
    /// Mallett2019 reflectance-basis core matrix (linear-sRGB → raw), when that
    /// upsampler is selected instead of the hanatos2025 tc LUT. Mutually
    /// exclusive with `tc_lut`.
    mallett_core: Option<[[f64; 3]; 3]>,
    /// Illuminant used by the RGB→tc projection before TC LUT lookup.
    /// Most methods use the film reference illuminant; arctic2026alpha02
    /// recovers reflectance in D65 coordinates and relights separately.
    front_illuminant: Illuminant,
    /// Viewing light source of the profile that the scanner reads.
    viewing_illuminant: Illuminant,
    input_color_space: ColorSpace,
    output_color_space: ColorSpace,
    /// Print exposure normalization factor (1/geomean of midgray raw through enlarger).
    print_exposure_factor: f64,
    /// Filtered enlarger illuminant for printing stage (f64 for Python parity).
    print_illuminant: Vec<f64>,
    /// Constant preflash raw 3-vector added to the print exposure before the
    /// inner log10. `[0; 3]` unless the enlarger preflash is active.
    preflash_raw: [f64; 3],
    /// Output gamut compressor (built once; identity unless oklch is enabled).
    output_gamut: crate::gamut_compression::OutputGamutCompress,
}

impl Pipeline {
    /// The film, after the development time is resolved.
    pub fn film(&self) -> &Profile {
        &self.film
    }
    /// The print material, after the development time is resolved.
    pub fn print(&self) -> &Profile {
        &self.print
    }
    /// The active parameters. Use `with_params` to change them.
    pub fn params(&self) -> &RuntimeParams {
        &self.params
    }
    /// Accessor for the pre-computed TC LUT (used by parity tests).
    pub fn tc_lut(&self) -> Option<&TcLut> {
        self.tc_lut.as_ref()
    }
    /// Accessor for the print exposure factor (parity tests).
    pub fn print_exposure_factor(&self) -> f64 {
        self.print_exposure_factor
    }
    /// Accessor for the constant preflash raw vector (parity tests / debug).
    pub fn preflash_raw(&self) -> [f64; 3] {
        self.preflash_raw
    }

    /// Return a copy of this calibrated pipeline with updated runtime params.
    /// Callers must only use this when the calibration-affecting inputs match
    /// the pipeline that was originally built.
    ///
    /// # Errors
    ///
    /// Returns an error if the name of a light source or of a color space
    /// is unknown.
    pub fn with_params(mut self, params: RuntimeParams) -> Result<Self, Error> {
        enlarger::find_enlarger_illuminant(&params.enlarger.illuminant)?;
        self.viewing_illuminant = find_viewing_illuminant(&self.film, &self.print, &params)?;
        self.input_color_space = find_color_space(&params.io.input_color_space)?;
        self.output_color_space = find_color_space(&params.io.output_color_space)?;
        let mut params = params;
        apply_film_specific_params(&self.film, &mut params);
        self.output_gamut = crate::gamut_compression::OutputGamutCompress::build(
            &params.io.output_gamut_compress,
            self.output_color_space,
        );
        self.params = params;
        Ok(self)
    }
}

impl Pipeline {
    /// Create pipeline with full Hanatos2025 spectral upsampling and calibration.
    ///
    /// # Errors
    ///
    /// Returns an error if the name of a light source, of a color space,
    /// or of the upsampling method is unknown, or if the spectral data cannot be loaded.
    pub fn new_with_spectral(
        film: Profile,
        print: Profile,
        params: RuntimeParams,
        data_dir: &Path,
    ) -> Result<Self, Error> {
        Self::new_with_source(film, print, params, &DirSource::new(data_dir))
    }

    /// Create the same pipeline as `new_with_spectral`, with the data files from `source`.
    ///
    /// # Errors
    ///
    /// Returns an error in the same conditions as `new_with_spectral`.
    pub fn new_with_source(
        film: Profile,
        print: Profile,
        mut params: RuntimeParams,
        source: &dyn DataSource,
    ) -> Result<Self, Error> {
        params.warn_about_ignored();
        // B&W profiles: collapse the development-time family to the selected
        // time and broadcast the single channel onto the 3-channel engine
        // layout. Must happen before anything reads the profile data.
        let film = crate::profile::resolve_for_render(film, params.film_render.development_time);
        let print = crate::profile::resolve_for_render(print, params.print_render.development_time);

        // Python parity: mirror `_apply_film_specifics` in
        // `spektrafilm/runtime/params_builder.py`. Python applies these
        // overrides inside `digest_params()` before the pipeline runs,
        // so a fresh `RuntimeParams::default()` does NOT match what
        // Python uses. The DIR-coupler gammas in particular differ
        // between positive and negative films.
        apply_film_specific_params(&film, &mut params);

        let neutral_cmy = resolve_neutral_filters(&film, &print, &mut params, source);
        let viewing_illuminant = find_viewing_illuminant(&film, &print, &params)?;
        let input_color_space = find_color_space(&params.io.input_color_space)?;
        let output_color_space = find_color_space(&params.io.output_color_space)?;

        let upsampler = Upsampler::load(&film, &params, source)?;
        let print_sensitivity = print.sensitivity_f64();
        let enlarger_light = EnlargerLight::prepare(
            &params.enlarger,
            neutral_cmy,
            &film.data.base_density,
            &print_sensitivity,
        )?;
        let print_exposure_factor = calibrate_print_exposure(
            &upsampler,
            &film,
            &print_sensitivity,
            &enlarger_light.print_illuminant,
            &params,
        );

        tracing::info!(
            method = %params.settings.rgb_to_raw_method,
            lut_size = upsampler.tc_lut.as_ref().map_or(0, |l| l.size),
            film = film.info.stock.as_deref().unwrap_or("unknown"),
            print_exposure_factor = print_exposure_factor,
            "pipeline calibrated"
        );

        let output_gamut = crate::gamut_compression::OutputGamutCompress::build(
            &params.io.output_gamut_compress,
            output_color_space,
        );
        Ok(Self {
            film,
            print,
            params,
            tc_lut: upsampler.tc_lut,
            mallett_core: upsampler.mallett_core,
            front_illuminant: upsampler.front_illuminant,
            viewing_illuminant,
            input_color_space,
            output_color_space,
            print_exposure_factor,
            print_illuminant: enlarger_light.print_illuminant,
            preflash_raw: enlarger_light.preflash_raw,
            output_gamut,
        })
    }

    /// Exposure correction of the scanner for the active stocks and parameters.
    pub(crate) fn color_reference(&self) -> ColorReference {
        ColorReference::compute(&ColorReferenceInputs {
            film: &self.film,
            print: &self.print,
            params: &self.params,
            print_illuminant: &self.print_illuminant,
            print_exposure_factor: self.print_exposure_factor,
            viewing_illuminant: self.viewing_illuminant.spd_f64,
        })
    }

    /// Scan the developed film or print.
    fn scan(
        &self,
        density_cmy: &ImageBuf,
        backend: &dyn ComputeBackend,
        color_ref: &ColorReference,
    ) -> ImageBuf {
        let inputs = stages::scanning::ScanInputs {
            profile: scanned_profile(&self.film, &self.print, &self.params),
            params: &self.params,
            color_ref,
            gamut: &self.output_gamut,
            illuminant: self.viewing_illuminant.spd_f64,
            output_color_space: self.output_color_space,
        };
        stages::scanning::scan(density_cmy, &inputs, backend)
    }

    pub fn process(&self, image: ImageBuf, backend: &dyn ComputeBackend) -> ImageBuf {
        let stage_timings = stage_timings_enabled();
        // Working-resolution rescale (io.upscale_factor) — mirrors Python's
        // ResizingService.crop_and_rescale. Done first so the whole pipeline
        // (and the diffusion-filter kernel size, which scales with the image)
        // runs at the chosen resolution. pixel_size_um is derived per-stage
        // from the image dims, so it follows automatically.
        let t = Instant::now();
        let image = self.rescale_working(image);
        print_stage_timing(stage_timings, "rescale", t);
        tracing::info!(backend = backend.name(), "pipeline: start");

        // Scanner B&W/slide exposure correction (no-op unless scanner
        // white/black correction is on for a slide or print scan). Computed
        // up front so both the GPU-resident and per-stage paths share it.
        let t = Instant::now();
        let color_ref = self.color_reference();
        print_stage_timing(stage_timings, "color_reference", t);

        // GPU fast path: dispatch the whole filming→printing→scanning chain
        // (or filming→scanning when scan_film) as a single GPU command
        // buffer — one upload + one readback total. CUDA and WGSL run the
        // extended resident chain, including camera/scanner lens blur,
        // highlight boost, and enlarger diffusion. Backends that do not
        // implement the resident chain return `None` and fall through.
        if let Some(out) = self.try_gpu_resident(&image, backend, &color_ref) {
            tracing::info!("pipeline: gpu-resident fast path complete");
            if backend.resident_chain_applies_post_scan() {
                return out;
            }
            return self.apply_post_scan(out);
        }

        let t = Instant::now();
        let log_raw = stages::filming::expose(
            &image,
            &stages::filming::ExposeInputs {
                params: &self.params,
                tc_lut: self.tc_lut.as_ref(),
                mallett_core: self.mallett_core.as_ref(),
                front_illuminant: self.front_illuminant.spd,
                input_color_space: self.input_color_space,
                exposure_correction: color_ref.filming_exposure_correction,
            },
            backend,
        );
        print_stage_timing(stage_timings, "filming_expose", t);
        dump_if_env("SPEKTRAFILM_DUMP_FILM_LOG_RAW", &log_raw);
        let t = Instant::now();
        let filmed = stages::filming::develop(&log_raw, &self.film, &self.params, backend);
        print_stage_timing(stage_timings, "filming_develop", t);
        tracing::info!("pipeline: filming complete");
        dump_if_env("SPEKTRAFILM_DUMP_FILM_DENSITY", &filmed);

        if self.params.io.scan_film {
            let t = Instant::now();
            let result = self.scan(&filmed, backend, &color_ref);
            print_stage_timing(stage_timings, "scanning", t);
            tracing::info!("pipeline: scanning complete (film scan)");
            result
        } else {
            let t = Instant::now();
            let printed = stages::printing::process_with_calibration(
                &filmed,
                &stages::printing::PrintInputs {
                    film: &self.film,
                    print: &self.print,
                    params: &self.params,
                    print_illuminant: &self.print_illuminant,
                    exposure_factor: self.print_exposure_factor,
                    preflash: self.preflash_raw,
                    exposure_correction: color_ref.printing_exposure_correction,
                },
                backend,
            );
            print_stage_timing(stage_timings, "printing", t);
            tracing::info!("pipeline: printing complete");
            dump_if_env("SPEKTRAFILM_DUMP_PRINT_DENSITY", &printed);
            let t = Instant::now();
            let result = self.scan(&printed, backend, &color_ref);
            print_stage_timing(stage_timings, "scanning", t);
            tracing::info!("pipeline: scanning complete");
            result
        }
    }

    /// Run only the GPU-resident path from a borrowed image. This is used by
    /// the live GUI when it has already decided the working resolution, so a
    /// full-resolution preview does not need to deep-clone the loaded image
    /// just to satisfy `process(ImageBuf)`.
    pub fn process_resident_borrowed(
        &self,
        image: &ImageBuf,
        backend: &dyn ComputeBackend,
    ) -> Option<ImageBuf> {
        tracing::info!(
            backend = backend.name(),
            "pipeline: borrowed resident start"
        );
        let color_ref = self.color_reference();
        let out = self.try_gpu_resident(image, backend, &color_ref)?;
        if backend.resident_chain_applies_post_scan() {
            Some(out)
        } else {
            Some(self.apply_post_scan(out))
        }
    }

    /// Resize the working image by `io.upscale_factor`. This lets callers trade
    /// resolution for speed (the whole pipeline, and the diffusion-filter kernel,
    /// scale with the image).
    fn rescale_working(&self, image: ImageBuf) -> ImageBuf {
        let Some(resized) = resized(&image, self.params.io.upscale_factor) else {
            return image;
        };
        tracing::info!(
            from = format!("{}x{}", image.width, image.height),
            to = format!("{}x{}", resized.width, resized.height),
            "pipeline: rescaled working image"
        );
        resized
    }

    /// After the GPU fast path returns linear RGB, apply sRGB encoding + clip
    /// (the only post-scan op when no scanner blur/unsharp/glare is active).
    fn apply_post_scan(&self, mut rgb: ImageBuf) -> ImageBuf {
        use rayon::prelude::*;
        use spektrafilm_math::precision::from_f64;
        let zero = from_f64(0.0);
        let one = from_f64(1.0);
        if self.params.io.output_cctf_encoding {
            rgb.data.par_iter_mut().for_each(|v| {
                *v = spektrafilm_math::precision::srgb_encode((*v).clamp(zero, one));
            });
        } else {
            rgb.data
                .par_iter_mut()
                .for_each(|v| *v = (*v).clamp(zero, one));
        }
        rgb
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::load_profile_by_name;
    use spektrafilm_math::Error as MathError;

    type CouplerGammas = ([f64; 3], [f64; 2], [f64; 2], [f64; 2]);

    /// Coupler values of each slide film: same layer, R to GB, G to RB, B to RG.
    /// The values come from `_apply_film_specifics` in the Python reference.
    const GENERAL_SLIDE: CouplerGammas =
        ([0.12, 0.08, 0.06], [0.12, 0.06], [0.08, 0.06], [0.06, 0.06]);
    const SLIDE_FILMS: [(&str, CouplerGammas); 4] = [
        (
            "fujifilm_provia_100f",
            (
                [0.156, 0.104, 0.078],
                [0.156, 0.078],
                [0.104, 0.078],
                [0.078, 0.078],
            ),
        ),
        (
            "fujifilm_velvia_100",
            (
                [0.108, 0.072, 0.054],
                [0.108, 0.054],
                [0.072, 0.054],
                [0.054, 0.054],
            ),
        ),
        ("kodak_ektachrome_100", GENERAL_SLIDE),
        ("kodak_kodachrome_64", GENERAL_SLIDE),
    ];

    #[test]
    fn slide_films_use_python_coupler_values() {
        let data_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        for (stock, expected) in SLIDE_FILMS {
            let film = load_profile_by_name(&data_dir, stock).unwrap();
            let mut params = RuntimeParams::default();

            apply_film_specific_params(&film, &mut params);

            let dir = &params.film_render.dir_couplers;
            let actual = (
                dir.gamma_samelayer_rgb,
                dir.gamma_interlayer_r_to_gb,
                dir.gamma_interlayer_g_to_rb,
                dir.gamma_interlayer_b_to_rg,
            );
            assert_eq!(actual, expected, "wrong coupler values for {stock}");
        }
    }
    fn data_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data")
    }

    fn all_profiles() -> Vec<Profile> {
        let mut profiles = Vec::new();
        for entry in std::fs::read_dir(data_dir().join("profiles")).unwrap() {
            let path = entry.unwrap().path();
            if path
                .extension()
                .is_some_and(|extension| extension == "json")
            {
                profiles.push(crate::profile::load_profile(&path).unwrap());
            }
        }
        assert!(!profiles.is_empty(), "no profiles found");
        profiles
    }

    #[test]
    fn all_profile_light_sources_are_known() {
        for profile in all_profiles() {
            let info = &profile.info;
            find_illuminant(&info.viewing_illuminant).unwrap();
            if profile.is_filming() {
                find_illuminant(&info.reference_illuminant).unwrap();
            } else {
                enlarger::find_enlarger_illuminant(&info.reference_illuminant).unwrap();
            }
        }
    }

    const UNKNOWN_NAME: &str = "candle";

    fn portra_and_endura() -> (Profile, Profile) {
        let load = |stock| load_profile_by_name(&data_dir(), stock).unwrap();
        (load("kodak_portra_400"), load("kodak_portra_endura"))
    }

    fn build_error(film: Profile, print: Profile, params: RuntimeParams) -> Error {
        let result = Pipeline::new_with_spectral(film, print, params, &data_dir());
        result.err().expect("the name is unknown")
    }

    fn assert_unknown_light_source(error: Error) {
        assert!(
            matches!(&error, Error::Math(MathError::UnknownIlluminant { name }) if name == UNKNOWN_NAME),
            "{error}"
        );
    }

    fn assert_unknown_color_space(error: Error) {
        assert!(
            matches!(&error, Error::Math(MathError::UnknownColorSpace { name }) if name == UNKNOWN_NAME),
            "{error}"
        );
    }

    #[test]
    fn constructor_rejects_unknown_film_light_source() {
        let (mut film, print) = portra_and_endura();
        film.info.reference_illuminant = UNKNOWN_NAME.into();
        assert_unknown_light_source(build_error(film, print, RuntimeParams::default()));
    }

    #[test]
    fn constructor_rejects_unknown_viewing_light_source() {
        let (film, mut print) = portra_and_endura();
        print.info.viewing_illuminant = UNKNOWN_NAME.into();
        assert_unknown_light_source(build_error(film, print, RuntimeParams::default()));
    }

    #[test]
    fn constructor_rejects_unknown_enlarger_light_source() {
        let (film, print) = portra_and_endura();
        let mut params = RuntimeParams::default();
        params.enlarger.illuminant = UNKNOWN_NAME.into();
        assert_unknown_light_source(build_error(film, print, params));
    }

    #[test]
    fn constructor_rejects_unknown_input_color_space() {
        let (film, print) = portra_and_endura();
        let mut params = RuntimeParams::default();
        params.io.input_color_space = UNKNOWN_NAME.into();
        assert_unknown_color_space(build_error(film, print, params));
    }

    #[test]
    fn with_params_rejects_unknown_input_color_space() {
        let (film, print) = portra_and_endura();
        let mut params = RuntimeParams::default();
        let pipeline =
            Pipeline::new_with_spectral(film, print, params.clone(), &data_dir()).unwrap();
        params.io.input_color_space = UNKNOWN_NAME.into();

        let error = pipeline.with_params(params).err().unwrap();

        assert_unknown_color_space(error);
    }

    #[test]
    fn constructor_rejects_unknown_output_color_space() {
        let (film, print) = portra_and_endura();
        let mut params = RuntimeParams::default();
        params.io.output_color_space = UNKNOWN_NAME.into();
        assert_unknown_color_space(build_error(film, print, params));
    }

    #[test]
    fn with_params_rejects_unknown_output_color_space() {
        let (film, print) = portra_and_endura();
        let mut params = RuntimeParams::default();
        let pipeline =
            Pipeline::new_with_spectral(film, print, params.clone(), &data_dir()).unwrap();
        params.io.output_color_space = UNKNOWN_NAME.into();

        let error = pipeline.with_params(params).err().unwrap();

        assert_unknown_color_space(error);
    }

    #[test]
    fn with_params_rejects_unknown_enlarger_light_source() {
        let (film, print) = portra_and_endura();
        let mut params = RuntimeParams::default();
        let pipeline =
            Pipeline::new_with_spectral(film, print, params.clone(), &data_dir()).unwrap();
        params.enlarger.illuminant = UNKNOWN_NAME.into();

        let error = pipeline.with_params(params).err().unwrap();

        assert_unknown_light_source(error);
    }

    #[test]
    fn with_params_rejects_unknown_viewing_light_source() {
        let (mut film, print) = portra_and_endura();
        film.info.viewing_illuminant = UNKNOWN_NAME.into();
        let mut params = RuntimeParams::default();
        let pipeline =
            Pipeline::new_with_spectral(film, print, params.clone(), &data_dir()).unwrap();
        // The film becomes the scanned profile only now.
        params.io.scan_film = true;

        let error = pipeline.with_params(params).err().unwrap();

        assert_unknown_light_source(error);
    }

    /// Render a mid-gray pixel on the default path of the film, as 8-bit levels.
    /// All output spaces use the sRGB curve here, only to measure the gray in levels.
    fn render_mid_gray(film: Profile, output_color_space: &str) -> [f64; 3] {
        let mut params = RuntimeParams::default();
        params.io.output_color_space = output_color_space.into();
        params.io.scan_film = film.info.target_print.is_none();
        params.camera.auto_exposure = false;
        params.film_render.grain.active = false;
        params.film_render.halation.active = false;
        params.film_render.glare.active = false;
        params.print_render.glare.active = false;
        let print = match &film.info.target_print {
            Some(stock) => load_profile_by_name(&data_dir(), stock).unwrap(),
            None => film.clone(),
        };
        let mid_gray = spektrafilm_math::precision::from_f64(0.18);
        let image = ImageBuf::from_data(1, 1, vec![mid_gray; 3]);

        let output = Pipeline::new_with_spectral(film, print, params, &data_dir())
            .unwrap()
            .process(image, &spektrafilm_gpu::cpu_backend::CpuBackend);

        output.get(0, 0).map(|value| value as f64 * 255.0)
    }

    /// Largest difference between the channels of a printed gray, in 8-bit levels.
    /// Python gives (115, 116, 116) for the tungsten films. Rounded values that
    /// differ by 1 come from values that differ by less than 2.
    const PRINT_GRAY_TOLERANCE: f64 = 2.0;
    /// Slide films have no print step that balances the gray, so the film keeps
    /// its own small color cast. The largest is about 5 levels (Kodachrome 64).
    /// The port agrees with Python for the slide films, so this is not a defect.
    const SLIDE_GRAY_TOLERANCE: f64 = 6.0;

    #[test]
    fn mid_gray_stays_neutral_on_each_color_film() {
        for film in all_profiles() {
            if !(film.is_filming() && film.is_color()) {
                continue;
            }
            let stock = film.info.stock.clone().unwrap();
            let tolerance = if film.is_positive() {
                SLIDE_GRAY_TOLERANCE
            } else {
                PRINT_GRAY_TOLERANCE
            };

            let levels = render_mid_gray(film, "sRGB");

            println!("{stock}: {levels:.2?}");
            let highest = levels.into_iter().fold(f64::MIN, f64::max);
            let lowest = levels.into_iter().fold(f64::MAX, f64::min);
            assert!(
                highest - lowest < tolerance,
                "{stock} must keep a neutral gray, but gives {levels:.2?}"
            );
        }
    }

    #[test]
    fn mid_gray_stays_neutral_in_each_output_space() {
        for output_color_space in ["sRGB", "Display P3", "Adobe RGB (1998)"] {
            let (film, _) = portra_and_endura();

            let levels = render_mid_gray(film, output_color_space);

            let highest = levels.into_iter().fold(f64::MIN, f64::max);
            let lowest = levels.into_iter().fold(f64::MAX, f64::min);
            assert!(
                highest - lowest < PRINT_GRAY_TOLERANCE,
                "{output_color_space} must keep a neutral gray, but gives {levels:.2?}"
            );
        }
    }
}
