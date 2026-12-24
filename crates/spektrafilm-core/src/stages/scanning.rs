/// Scanning stage: convert print/film density back to RGB.
///
/// Dispatches the spectral integration to the GPU backend when available.
use rayon::prelude::*;
use spektrafilm_gpu::{ComputeBackend, SpectralDensity, SpectralScan};
use spektrafilm_math::colorspace::{self, ColorSpace};
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::matrix::{matrix_product, matrix_vector_product};
use spektrafilm_math::pchip3d::prepare_pchip_3d;
use spektrafilm_math::precision::{from_f64, srgb_encode};
use spektrafilm_math::spectral;
use spektrafilm_math::vforce::exp10;

use crate::color_reference::{ColorReference, nanmax_per_channel};
use crate::gamut_compression::OutputGamutCompress;
use crate::params::{GlareParams, RuntimeParams};
use crate::profile::Profile;
use crate::stages::cmy_lut::{LutRange, apply_pchip_lut, build_lut_grid};

/// Scanner LUT range. When scan_film=true: `-grain.density_min` to
/// `nanmax(film.density_curves)`. Else: `nanmin..nanmax` of
/// `print.density_curves`. Mirrors Python `ScanningStage._density_to_rgb`.
fn scanner_lut_range(profile: &Profile, params: &RuntimeParams) -> LutRange {
    let curves = profile.density_curves_f64();
    let mut dm = if params.io.scan_film {
        params.film_render.grain.density_min.map(|v| -v)
    } else {
        // `f64::min` ignores NaN, as `numpy.nanmin` does.
        curves.iter().fold([f64::INFINITY; 3], |min, row| {
            std::array::from_fn(|c| min[c].min(row[c]))
        })
    };
    let mut dx = nanmax_per_channel(&curves);
    for c in 0..3 {
        if !dm[c].is_finite() {
            dm[c] = 0.0;
        }
        if !dx[c].is_finite() {
            dx[c] = 1.0;
        }
        if dx[c] <= dm[c] {
            dx[c] = dm[c] + 1.0;
        }
    }
    LutRange {
        min: dm,
        max: dx,
        steps: params.settings.lut_resolution as usize,
    }
}

/// Build a 17³ log_xyz LUT (matching Python's `cmy_to_log_xyz`),
/// PCHIP-interpolate per pixel, then apply `10^log_xyz → CAT →
/// xyz_to_rgb` to get RGB. Glare is added after this returns in RGB
/// space — algebraically equivalent to Python's add_glare-in-XYZ
/// because the matrices are linear (see comment in `scan()` below).
///
/// This LUTs the *same intermediate quantity* Python LUTs
/// (`cmy_to_log_xyz`), not the post-`10^x`/post-matrix RGB output —
/// keeps the PCHIP interpolating the smoother log10-domain surface
/// as Python's LUT path does.
fn scan_spectral_via_lut(
    density_cmy: &ImageBuf,
    scan: &SpectralScan<'_>,
    range: &LutRange,
    color_ref: &ColorReference,
) -> ImageBuf {
    // log_xyz LUT — same function Python LUTs.
    let lut_log_xyz = spektrafilm_gpu::cpu_backend::scan_log_xyz_cpu(
        &build_lut_grid(range),
        scan.medium.channels,
        scan.medium.base,
        scan.illuminant,
        scan.normalization,
    );
    let prepared = prepare_pchip_3d(lut_log_xyz, range.steps);
    apply_pchip_lut(density_cmy, &prepared, range, |log_xyz| {
        // Post-LUT: 10^log_xyz → CAT → xyz_to_rgb, mirroring Python's
        // `_density_to_rgb` AFTER the LUT call. bw_correction and
        // glare run after this returns (RGB space).
        let mut xyz = [exp10(log_xyz[0]), exp10(log_xyz[1]), exp10(log_xyz[2])];
        // B&W/slide luminance remap on the pre-CAT scan XYZ (Python's
        // black_white_xyz_correction). Scalar scale from the Y channel;
        // no-op when color_ref has no remap.
        let scale = color_ref.xyz_scale(xyz[1]);
        if scale != 1.0 {
            xyz[0] *= scale;
            xyz[1] *= scale;
            xyz[2] *= scale;
        }
        matrix_vector_product(scan.xyz_to_rgb, matrix_vector_product(scan.cat, xyz))
    })
}

/// What the scanner needs, in addition to the image and the backend.
#[derive(Clone, Copy)]
pub struct ScanInputs<'a> {
    /// The scanned film or print.
    pub profile: &'a Profile,
    pub params: &'a RuntimeParams,
    pub color_ref: &'a ColorReference,
    pub gamut: &'a OutputGamutCompress,
    /// Viewing light source of `profile`. It must have full f64 precision:
    /// f32 values cause a drift of ~5e-6 after the sum over 81 wavelengths.
    pub illuminant: &'a [f64],
    pub output_color_space: ColorSpace,
}

/// Scan a developed film or print.
pub fn scan(
    density_cmy: &ImageBuf,
    inputs: &ScanInputs<'_>,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    let ScanInputs {
        profile,
        params,
        illuminant,
        output_color_space,
        ..
    } = *inputs;
    let channel_density = profile.channel_density_f64();
    let n_wl = illuminant
        .len()
        .min(channel_density.len())
        .min(spectral::N_WAVELENGTHS);

    // Compute normalization in f64 — Python parity (81-element sum).
    // Use f64 CMF_Y for the same precision reason.
    let normalization: f64 = (0..n_wl)
        .map(|i| illuminant[i] * spectral::CMF_Y_F64[i])
        .sum();
    let spectral_scan = SpectralScan {
        medium: SpectralDensity {
            channels: &channel_density,
            base: &profile.data.base_density,
        },
        illuminant,
        normalization,
        cat: &colorspace::chromatic_adaptation_matrix_f64(
            viewing_white(illuminant, n_wl, normalization),
            output_color_space.white_xyz(),
        ),
        xyz_to_rgb: &output_color_space.xyz_to_rgb(),
    };

    let mut rgb = density_to_rgb(density_cmy, &spectral_scan, inputs, backend);
    // A direct film scan gets no glare, as in Python.
    let glare = &params.print_render.glare;
    if !params.io.scan_film && glare.active && glare.percent > 0.0 {
        add_viewing_glare(&mut rgb, &spectral_scan, n_wl, glare);
    }
    compress_gamut(&mut rgb, inputs.gamut);

    if params.scanner.lens_blur > 0.0 {
        rgb = backend.gaussian_blur(&rgb, params.scanner.lens_blur);
    }
    let [usm_sigma, usm_amount] = params.scanner.unsharp_mask;
    if usm_sigma > 0.0 && usm_amount > 0.0 {
        rgb =
            spektrafilm_model::diffusion::apply_unsharp_mask(&rgb, usm_sigma, usm_amount, backend);
    }

    encode_and_clip(&mut rgb, output_color_space, params.io.output_cctf_encoding);
    rgb
}

/// White point of the viewing light source, from the first `n_wl` wavelengths.
///
/// Compute it at runtime (matches Python's
/// `XYZ_to_xy(integrate(illu, CMFs)/norm) → xy_to_xyZ`). The
/// pre-computed `illuminant_xyz_f64` constant is 3 ULPs off the
/// runtime value because Python's `contract(...)/norm` rounds Y
/// slightly off 1.0, which xy_to_xyY then corrects — replaying that
/// chain is bit-exact.
fn viewing_white(illuminant: &[f64], n_wl: usize, normalization: f64) -> [f64; 3] {
    let mut xyz = [0.0f64; 3];
    for i in 0..n_wl {
        xyz[0] += illuminant[i] * spectral::CMF_X_F64[i];
        xyz[1] += illuminant[i] * spectral::CMF_Y_F64[i];
        xyz[2] += illuminant[i] * spectral::CMF_Z_F64[i];
    }
    let [x, y, z] = xyz.map(|v| v / normalization);
    // XYZ_to_xy then xy_to_xyz roundtrip (renormalizes Y to exactly 1).
    let sum = x + y + z;
    let (vx, vy) = (x / sum, y / sum);
    [vx / vy, 1.0, (1.0 - vx - vy) / vy]
}

/// Spectral integration of the density, directly or with a table.
///
/// The faithful B&W/slide luminance remap (color_ref.has_remap) applies
/// per-pixel on the scan XYZ inside scan_spectral_via_lut — so route
/// through the LUT path when it's active (the LUT result matches the
/// direct spectral path to sub-LSB, and only this path exposes the
/// pre-CAT XYZ hook). Otherwise honour use_scanner_lut.
///
/// The remap is the full white/black correction. For the combos where no
/// remap is built we apply nothing: scan_film+negative because upstream
/// Python explicitly skips it (`black_white_xyz_correction`: "do not
/// correct negative film scans"), and a positive print paper because
/// upstream crashes there (its printing exposure correction returns None)
/// — unsupported, and unrepresentable with the shipped profiles anyway.
fn density_to_rgb(
    density_cmy: &ImageBuf,
    spectral_scan: &SpectralScan<'_>,
    inputs: &ScanInputs<'_>,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    let ScanInputs {
        profile,
        params,
        color_ref,
        ..
    } = *inputs;
    if color_ref.has_remap() || params.settings.use_scanner_lut {
        let range = scanner_lut_range(profile, params);
        scan_spectral_via_lut(density_cmy, spectral_scan, &range, color_ref)
    } else {
        backend.scan_spectral(density_cmy, spectral_scan)
    }
}

/// Add the viewing glare (Python: `add_glare(xyz, illuminant_xyz, glare)` between
/// scan_spectral and chromatic adapt + matrix). Since CAT+matrix is linear, we
/// equivalently add glare in RGB space by pre-multiplying the illuminant XYZ
/// through the same matrix.
///   Python: rgb = M @ (xyz + g*illu) = M@xyz + g*(M@illu)
///   Rust:   rgb = M @ xyz; then rgb += g * (M@illu)
fn add_viewing_glare(
    rgb: &mut ImageBuf,
    spectral_scan: &SpectralScan<'_>,
    n_wl: usize,
    glare: &GlareParams,
) {
    let illuminant_xyz =
        glare_illuminant_xyz(spectral_scan.illuminant, n_wl, spectral_scan.normalization);
    // Two-step: M_base @ M_cat @ illu_xyz — same order as the
    // per-pixel scan path so the glare offset stays consistent.
    let adapted = matrix_vector_product(spectral_scan.cat, illuminant_xyz);
    let glare_rgb_offset = matrix_vector_product(spectral_scan.xyz_to_rgb, adapted).map(from_f64);
    let glare_amount = spektrafilm_model::glare::compute_random_glare_amount(
        rgb.width,
        rgb.height,
        glare.percent,
        glare.roughness,
        glare.blur,
        42, // fixed seed for reproducible parity tests; Python uses np.random which differs
    );
    spektrafilm_model::glare::add_glare_with_amount(rgb, &glare_amount, glare_rgb_offset);
}

/// Output gamut compression — mirrors Python's `compress_rgb` after
/// XYZ→RGB and glare, before blur/unsharp. No-op when inactive.
fn compress_gamut(rgb: &mut ImageBuf, gamut: &OutputGamutCompress) {
    if !gamut.is_active() {
        return;
    }
    rgb.data.par_chunks_exact_mut(3).for_each(|px| {
        let out = gamut.compress([px[0] as f64, px[1] as f64, px[2] as f64]);
        px.copy_from_slice(&out.map(from_f64));
    });
}

/// CCTF encoding (if `encode` is true) + clip.
///
/// Python's `_apply_cctf_encoding_and_clip` calls
/// `colour.RGB_to_RGB(rgb, output_cs, output_cs, apply_cctf_encoding=True)`,
/// which — even when src == dst — runs `vecmul(M, rgb)` with
/// `M = matrix_RGB_to_RGB(src, dst, 'CAT02')`. With same src/dst
/// M should be identity but in f64 it has off-diagonals around 1e-5
/// (because colour-science's sRGB matrix is 4-decimal-rounded so the
/// inverse round-trip isn't exact). This nudges every RGB pixel by
/// ~1e-5 before encoding. We replicate it so the scan-stage output
/// stays near Python.
fn encode_and_clip(rgb: &mut ImageBuf, output_color_space: ColorSpace, encode: bool) {
    let zero = from_f64(0.0);
    let one = from_f64(1.0);
    if encode {
        let matrix = rgb_to_rgb_identity_matrix(output_color_space);
        rgb.data.par_chunks_exact_mut(3).for_each(|px| {
            let out = matrix_vector_product(&matrix, [px[0] as f64, px[1] as f64, px[2] as f64]);
            px.copy_from_slice(&out.map(|v| srgb_encode(from_f64(v).clamp(zero, one))));
        });
    } else {
        rgb.data
            .par_iter_mut()
            .for_each(|v| *v = (*v).clamp(zero, one));
    }
}

/// XYZ of the viewing light source for the glare, from the first `n_wl`
/// wavelengths (Python: `contract('k,kl->l', illu, CMFs) / norm`).
pub(crate) fn glare_illuminant_xyz(
    illuminant: &[f64],
    n_wl: usize,
    normalization: f64,
) -> [f64; 3] {
    let mut xyz = [0.0f64; 3];
    for i in 0..n_wl {
        xyz[0] += illuminant[i] * spectral::CMF_X[i] as f64;
        xyz[1] += illuminant[i] * spectral::CMF_Y[i] as f64;
        xyz[2] += illuminant[i] * spectral::CMF_Z[i] as f64;
    }
    xyz.map(|v| v / normalization)
}

/// Replicate Python `colour.matrix_RGB_to_RGB(cs, cs, 'CAT02')` —
/// returns the redundant near-identity matrix that colour-science
/// computes when src == dst. The result is `M_xyz_to_rgb @ M_rgb_to_xyz`
/// (CAT02 collapses to identity when src/dst whites match), but the
/// product of 4-decimal-rounded sRGB matrices isn't exactly the
/// identity in f64.
fn rgb_to_rgb_identity_matrix(color_space: ColorSpace) -> [[f64; 3]; 3] {
    matrix_product(&color_space.xyz_to_rgb(), &color_space.rgb_to_xyz())
}
