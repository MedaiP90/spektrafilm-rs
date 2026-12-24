//! The GPU-resident path: prepares the data of each pass and sends the full
//! chain to the backend in one call.

use spektrafilm_gpu::{
    ComputeBackend, DiffusionGpuPlan, DirCouplersGpuParams, FilmChainParams, FrontPass,
    GlareGpuParams, GrainGpuParams, HalationGpuParams, HighlightBoostGpuParams, UnsharpGpuParams,
};
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::matrix::{matrix_product, matrix_vector_product};
use spektrafilm_model::couplers::{PreparedDirCouplers, prepare_dir_couplers};
use spektrafilm_model::density_curves::{
    max_density, normalize_density_curves, normalize_density_curves_f64,
};

use super::Pipeline;
use crate::color_reference::ColorReference;
use crate::params::{DiffusionFilterParams, FilmRenderingParams, GrainParams, HalationParams};
use crate::profile::Profile;
use crate::stages;

/// First seed of the grain noise.
const GRAIN_BASE_SEED: u32 = 0;
/// First seed of the glare noise.
const GLARE_BASE_SEED: u32 = 42;

impl Pipeline {
    /// Try the GPU-resident fast path. Builds all the per-stage data and
    /// hands it to the backend's `try_run_film_chain`. The output is linear RGB
    /// (clipped to [0,1]) — sRGB encoding is applied by `apply_post_scan`.
    pub(super) fn try_gpu_resident(
        &self,
        image: &ImageBuf,
        backend: &dyn ComputeBackend,
        color_ref: &ColorReference,
    ) -> Option<ImageBuf> {
        let params = &self.params;
        let film_render = &params.film_render;
        let scan_film = params.io.scan_film;
        let pixel_size_um =
            stages::filming::pixel_size_um(params.camera.film_format_mm, image.width, image.height);

        let film_log_exposure = self.film.log_exposure_f64();
        // Filming subtracts the minimum of each curve.
        let film_curves = normalize_density_curves_f64(&self.film.density_curves_f64());
        let film_channel_density = self.film.channel_density_f64();
        let print_log_exposure = self.print.log_exposure_f64();
        // Computed once on the CPU, so the resident print density pass needs no
        // shader change.
        let (print_curves, print_gamma) =
            stages::printing::print_density_curves(&self.print, params, &print_log_exposure);
        let print_channel_density = self.print.channel_density_f64();

        // A film scan reads the film, so the film gives the wavelength count.
        let scan_light = self.scan_light(if scan_film {
            film_channel_density.len()
        } else {
            print_channel_density.len()
        });
        // The CPU applies the correction as a further multiplication of the raw
        // exposure. It is 1.0 except on a corrected print scan.
        let print_exposure_scale =
            params.enlarger.print_exposure as f64 * color_ref.printing_exposure_correction;
        let dir_couplers = film_render
            .dir_couplers
            .active
            .then(|| DirCouplerInputs::new(&self.film, film_render, pixel_size_um));
        let enlarger_diffusion = if scan_film {
            None
        } else {
            diffusion_plan(&params.enlarger.diffusion_filter, pixel_size_um, image)
        };

        backend.try_run_film_chain(&FilmChainParams {
            image,
            front: self.front_pass(self.exposure_scale(image, color_ref))?,
            film_log_exposure: &film_log_exposure,
            film_density_curves_normalized: &film_curves,
            film_gamma: film_render.density_curve_gamma as f64,
            film_channel_density: &film_channel_density,
            film_base_density: &self.film.data.base_density,
            print_illuminant: &self.print_illuminant,
            print_sensitivity: &self.print.sensitivity_f64(),
            print_normalization_factor: self.print_exposure_factor * print_exposure_scale,
            print_log_exposure: &print_log_exposure,
            print_density_curves: &print_curves,
            print_gamma,
            print_channel_density: &print_channel_density,
            print_base_density: &self.print.data.base_density,
            preflash: self.preflash_raw,
            viewing_illuminant: &scan_light.illuminant,
            scan_normalization: scan_light.normalization,
            scan_xyz_to_rgb: &scan_light.xyz_to_rgb,
            bw_xyz_remap: color_ref.xyz_remap(),
            scan_film,
            halation: halation_params(&film_render.halation, pixel_size_um),
            dir_couplers: dir_couplers
                .as_ref()
                .map(|inputs| inputs.gpu_params(&film_log_exposure)),
            grain: grain_params(&film_render.grain, &self.film, pixel_size_um),
            glare: self.glare_params(&scan_light),
            gamut: self.output_gamut.gpu_params(),
            unsharp: unsharp_params(params.scanner.unsharp_mask),
            camera_lens_blur_px: (params.camera.lens_blur_um > 0.0)
                .then(|| params.camera.lens_blur_um / pixel_size_um),
            scanner_lens_blur_px: (params.scanner.lens_blur > 0.0)
                .then_some(params.scanner.lens_blur),
            highlight_boost: highlight_boost_params(&film_render.halation),
            diffusion: diffusion_plan(&params.camera.diffusion_filter, pixel_size_um, image),
            enlarger_diffusion,
            print_exposure_scale,
            output_cctf_encoding: params.io.output_cctf_encoding,
        })
    }

    /// Auto-exposure × manual compensation × filming correction of the scanner.
    ///
    /// The metering stays on the CPU (about 30 ms at 6 MP). Its result is one number.
    fn exposure_scale(&self, image: &ImageBuf, color_ref: &ColorReference) -> f64 {
        let camera = &self.params.camera;
        let mut scale = 1.0f64;
        if camera.auto_exposure {
            let auto_exposure_ev = stages::filming::measure_autoexposure_ev(
                image,
                &stages::filming::metering_matrix(self.input_color_space),
                &camera.auto_exposure_method,
            );
            scale *= 2.0f64.powf(auto_exposure_ev as f64);
        }
        if camera.exposure_compensation_ev != 0.0 {
            scale *= 2.0f64.powf(camera.exposure_compensation_ev as f64);
        }
        scale * color_ref.filming_exposure_correction
    }

    /// Build the RGB to film exposure pass of the active upsampler.
    ///
    /// The two upsamplers are homogeneous in the input RGB. Thus the matrix can
    /// hold `exposure_scale`, and the chain needs no separate scale pass.
    fn front_pass(&self, exposure_scale: f64) -> Option<FrontPass<'_>> {
        if let Some(tc_lut) = self.tc_lut.as_ref() {
            let rgb_to_adapted_xyz = spektrafilm_math::spectral::build_rgb_to_adapted_xyz(
                self.input_color_space,
                self.front_illuminant.spd,
                self.params.settings.use_cat16,
            );
            return Some(FrontPass::Hanatos2025 {
                tc_lut,
                rgb_to_adapted_xyz: fold_exposure(rgb_to_adapted_xyz, exposure_scale),
            });
        }
        let core = self.mallett_core.as_ref()?;
        let matrix = crate::mallett::film_matrix(core, self.input_color_space);
        Some(FrontPass::Mallett2019 {
            matrix: fold_exposure(matrix, exposure_scale),
        })
    }

    /// Prepare the viewing light of the scanner for `wavelength_count` samples.
    fn scan_light(&self, wavelength_count: usize) -> ScanLight {
        let spd = self.viewing_illuminant.spd;
        let illuminant: Vec<f64> = spd.iter().map(|&v| v as f64).collect();
        let normalization = (0..wavelength_count)
            .map(|i| illuminant[i] * spektrafilm_math::spectral::CMF_Y[i] as f64)
            .sum();
        let adaptation = spektrafilm_math::colorspace::chromatic_adaptation_matrix_f64(
            spektrafilm_math::spectral::illuminant_xyz_f64(spd),
            self.output_color_space.white_xyz(),
        );
        ScanLight {
            illuminant,
            wavelength_count,
            normalization,
            xyz_to_rgb: matrix_product(&self.output_color_space.xyz_to_rgb(), &adaptation),
        }
    }

    /// Viewing glare on the final RGB. As on the CPU, a direct film scan gets none.
    fn glare_params(&self, scan_light: &ScanLight) -> Option<GlareGpuParams> {
        let glare = &self.params.print_render.glare;
        if self.params.io.scan_film || !glare.active || glare.percent <= 0.0 {
            return None;
        }
        let (mu, sigma) =
            spektrafilm_model::glare::glare_distribution(glare.percent, glare.roughness);
        let illuminant_xyz = stages::scanning::glare_illuminant_xyz(
            &scan_light.illuminant,
            scan_light.wavelength_count,
            scan_light.normalization,
        );
        Some(GlareGpuParams {
            mu: mu as f32,
            sigma: sigma as f32,
            blur_px: glare.blur,
            base_seed: GLARE_BASE_SEED,
            rgb_offset: matrix_vector_product(&scan_light.xyz_to_rgb, illuminant_xyz)
                .map(|v| (v / 100.0) as f32),
        })
    }
}

/// The viewing light of the scanner and its conversion to the output RGB.
struct ScanLight {
    illuminant: Vec<f64>,
    wavelength_count: usize,
    normalization: f64,
    /// Includes the adaptation from the viewing light to the output white.
    xyz_to_rgb: [[f64; 3]; 3],
}

/// Owns the DIR coupler data that `DirCouplersGpuParams` borrows.
struct DirCouplerInputs {
    prepared: PreparedDirCouplers,
    is_positive: bool,
    diffusion_size_px: f32,
    diffusion_tail_px: f32,
    diffusion_tail_weight: f32,
    gamma_factor: f64,
}

impl DirCouplerInputs {
    fn new(film: &Profile, film_render: &FilmRenderingParams, pixel_size_um: f32) -> Self {
        let dir = &film_render.dir_couplers;
        let matrix = spektrafilm_model::couplers::compute_dir_couplers_matrix(
            dir.gamma_samelayer_rgb,
            dir.gamma_interlayer_r_to_gb,
            dir.gamma_interlayer_g_to_rb,
            dir.gamma_interlayer_b_to_rg,
            dir.inhibition_samelayer,
            dir.inhibition_interlayer,
        );
        // As on the CPU, a size of 0 also disables the tail.
        let diffusion_tail_weight = if dir.diffusion_size_um > 0.0 {
            dir.diffusion_tail_weight
        } else {
            0.0
        };
        Self {
            prepared: prepare_dir_couplers(
                &film.density_curves_f32(),
                &film.log_exposure_f32(),
                &matrix,
                dir.amount,
                film.is_positive(),
            ),
            is_positive: film.is_positive(),
            diffusion_size_px: (dir.diffusion_size_um / pixel_size_um as f64) as f32,
            diffusion_tail_px: (dir.diffusion_tail_um / pixel_size_um as f64) as f32,
            diffusion_tail_weight: diffusion_tail_weight as f32,
            gamma_factor: film_render.density_curve_gamma as f64,
        }
    }

    fn gpu_params<'a>(&'a self, log_exposure: &'a [f64]) -> DirCouplersGpuParams<'a> {
        DirCouplersGpuParams {
            couplers_matrix_scaled: self.prepared.matrix_scaled.map(narrow),
            density_max: self.prepared.density_max,
            is_positive: self.is_positive,
            diffusion_size_px: self.diffusion_size_px,
            diffusion_tail_px: self.diffusion_tail_px,
            diffusion_tail_weight: self.diffusion_tail_weight,
            density_curves_0: &self.prepared.density_curves_0,
            log_exposure,
            gamma_factor: self.gamma_factor,
        }
    }
}

/// Convert to f32, the type of the shaders.
fn narrow(values: [f64; 3]) -> [f32; 3] {
    values.map(|v| v as f32)
}

/// Multiply `matrix` by `exposure_scale`, unless the scale has no effect.
fn fold_exposure(matrix: [[f64; 3]; 3], exposure_scale: f64) -> [[f64; 3]; 3] {
    if (exposure_scale - 1.0).abs() > 1e-9 {
        matrix.map(|row| row.map(|v| v * exposure_scale))
    } else {
        matrix
    }
}

/// Mirrors `apply_halation_um`, with the widths converted from µm to pixels.
fn halation_params(halation: &HalationParams, pixel_size_um: f32) -> Option<HalationGpuParams> {
    if !halation.active {
        return None;
    }
    let to_px = |widths_um: [f64; 3], spatial_scale: f64| {
        widths_um.map(|width| (width * spatial_scale / pixel_size_um as f64) as f32)
    };
    Some(HalationGpuParams {
        scatter_amount: halation.scatter_amount as f32,
        scatter_core_px: to_px(halation.scatter_core_um, halation.scatter_spatial_scale),
        scatter_tail_px: to_px(halation.scatter_tail_um, halation.scatter_spatial_scale),
        scatter_tail_weight: narrow(halation.scatter_tail_weight),
        halation_a_tot: halation
            .halation_strength
            .map(|strength| (strength * halation.halation_amount) as f32),
        halation_first_sigma_px: to_px(
            halation.halation_first_sigma_um,
            halation.halation_spatial_scale,
        ),
        halation_n_bounces: halation.halation_n_bounces,
        halation_bounce_decay: halation.halation_bounce_decay as f32,
        halation_renormalize: halation.halation_renormalize,
    })
}

/// The boost is independent of `halation.active`.
fn highlight_boost_params(halation: &HalationParams) -> Option<HighlightBoostGpuParams> {
    (halation.boost_ev != 0.0).then(|| HighlightBoostGpuParams {
        boost_ev: halation.boost_ev as f32,
        boost_range: halation.boost_range as f32,
        protect_ev: halation.protect_ev as f32,
    })
}

/// Same particle math for each channel as `apply_grain_to_density`.
///
/// The GPU samples a normal approximation. The CPU does the same when
/// λ > 30 and the variance > 9, which is usual for images of 1 MP or more.
fn grain_params(grain: &GrainParams, film: &Profile, pixel_size_um: f32) -> Option<GrainGpuParams> {
    if !grain.active {
        return None;
    }
    let pixel_area_um2 = pixel_size_um * pixel_size_um;
    let n_sub_layers = grain.n_sub_layers.max(1);
    let n_particles_per_pixel = grain.agx_particle_scale.map(|scale| {
        let particle_area_um2 = grain.agx_particle_area_um2 * scale;
        ((pixel_area_um2 as f64 / particle_area_um2) / n_sub_layers as f64) as f32
    });
    let density_min = narrow(grain.density_min);
    let mut density_max = max_density(&normalize_density_curves(&film.density_curves_f32()));
    for (maximum, minimum) in density_max.iter_mut().zip(density_min) {
        *maximum += minimum;
    }
    Some(GrainGpuParams {
        density_min,
        density_max,
        n_particles_per_pixel,
        grain_uniformity: narrow(grain.uniformity),
        n_sub_layers,
        base_seed: GRAIN_BASE_SEED,
        grain_blur: grain.blur,
        monochrome: grain.monochrome,
    })
}

/// `unsharp_mask` holds the blur width in pixels and the amount.
fn unsharp_params(unsharp_mask: [f32; 2]) -> Option<UnsharpGpuParams> {
    let [sigma_px, amount] = unsharp_mask;
    (sigma_px > 0.0 && amount > 0.0).then_some(UnsharpGpuParams { sigma_px, amount })
}

/// Plan a diffusion filter for the size of `image`. `None` when it has no effect.
fn diffusion_plan(
    filter: &DiffusionFilterParams,
    pixel_size_um: f32,
    image: &ImageBuf,
) -> Option<DiffusionGpuPlan> {
    if !filter.active {
        return None;
    }
    spektrafilm_model::diffusion::diffusion_gpu_plan(
        &filter.to_model(),
        pixel_size_um as f64,
        image.width,
        image.height,
    )
}
