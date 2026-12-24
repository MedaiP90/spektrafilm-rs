// Halation, optical diffusion, and blur effects.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use spektrafilm_gpu::ComputeBackend;
use spektrafilm_math::gaussian::{
    EXPONENTIAL_GAUSSIAN_FIT, exponential_filter_channel, gaussian_blur_channel,
};
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::interp::interp_clamped;
use spektrafilm_math::precision::{Scalar, ZERO, from_f32, from_f64};
use spektrafilm_math::spectral::MID_GRAY;

/// Apply unsharp mask to an image. `backend` provides the Gaussian blur
/// implementation (CPU rayon or wgpu compute shader).
pub fn apply_unsharp_mask(
    image: &ImageBuf,
    sigma: f32,
    amount: f32,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    if sigma <= 0.0 || amount <= 0.0 {
        return image.clone();
    }
    let blurred = backend.gaussian_blur(image, sigma);
    let amount_s = from_f32(amount);
    let sharpened = image
        .data
        .par_iter()
        .zip(blurred.data.par_iter())
        .map(|(o, b)| o + amount_s * (o - b))
        .collect();
    ImageBuf::from_data(image.width, image.height, sharpened)
}

/// Apply Gaussian blur in physical units (micrometers).
pub fn apply_gaussian_blur_um(
    image: &ImageBuf,
    sigma_um: f32,
    pixel_size_um: f32,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    let sigma_px = sigma_um / pixel_size_um;
    if sigma_px > 0.0 {
        backend.gaussian_blur(image, sigma_px)
    } else {
        image.clone()
    }
}

/// Scatter and halation settings (mirrors core's `HalationParams`, as
/// `DiffusionFilter` does). An array has one value for each channel.
#[derive(Debug, Clone, Copy)]
pub struct Halation {
    pub scatter_amount: f64,
    pub scatter_spatial_scale: f64,
    pub scatter_core_um: [f64; 3],
    pub scatter_tail_um: [f64; 3],
    pub scatter_tail_weight: [f64; 3],
    pub halation_amount: f64,
    pub halation_spatial_scale: f64,
    pub halation_strength: [f64; 3],
    pub halation_first_sigma_um: [f64; 3],
    pub halation_n_bounces: u32,
    pub halation_bounce_decay: f64,
    pub halation_renormalize: bool,
}

/// Smallest blur width in pixels, so that a width of 0 has a valid kernel.
const MIN_SIGMA_PX: f64 = 1e-6;

/// Apply in-emulsion scatter and back-reflection halation.
///
/// Port of Python `apply_halation_um`.
///
/// Ordering: scatter → halation.
/// Scatter: energy-preserving mixture of Gaussian core + exponential tail.
/// Halation: additive multi-bounce sum of Gaussians with sqrt(k)-spaced widths.
///
/// Each width, weight, and strength is per-channel, as the length-3 arrays in
/// Python. The widths stay in f64 until the blur, which takes f32.
pub fn apply_halation_um(raw: &ImageBuf, pixel_size_um: f32, halation: &Halation) -> ImageBuf {
    let (width, height) = (raw.width, raw.height);
    let pixel_size_um = pixel_size_um as f64;
    let mut channels: [Vec<Scalar>; 3] = std::array::from_fn(|c| raw.extract_channel(c));

    if halation.scatter_amount > 0.0 {
        for (c, channel) in channels.iter_mut().enumerate() {
            let to_px = |width_um: f64| width_um * halation.scatter_spatial_scale / pixel_size_um;
            let core_px = to_px(halation.scatter_core_um[c]);
            let tail_px = to_px(halation.scatter_tail_um[c]);
            if core_px <= 0.0 && tail_px <= 0.0 {
                continue;
            }
            let core = gaussian_blur_channel(channel, width, height, sigma_f32(core_px));
            let tail = exponential_filter_channel(channel, width, height, sigma_f32(tail_px));
            mix_scatter(
                channel,
                &core,
                &tail,
                halation.scatter_tail_weight[c],
                halation.scatter_amount,
            );
        }
    }

    let strength = halation
        .halation_strength
        .map(|strength| strength * halation.halation_amount);
    if halation.halation_n_bounces >= 1 && strength.iter().any(|&s| s > 0.0) {
        let bounce_weights =
            bounce_weights(halation.halation_n_bounces, halation.halation_bounce_decay);
        for (c, channel) in channels.iter_mut().enumerate() {
            let first_sigma_px = halation.halation_first_sigma_um[c]
                * halation.halation_spatial_scale
                / pixel_size_um;
            if strength[c] == 0.0 || first_sigma_px <= 0.0 {
                continue;
            }
            let bounces = sum_bounces(channel, width, height, first_sigma_px, &bounce_weights);
            let strength = from_f64(strength[c]);
            for (value, bounce) in channel.iter_mut().zip(&bounces) {
                *value += strength * bounce;
            }
        }
        if halation.halation_renormalize {
            for (channel, strength) in channels.iter_mut().zip(strength) {
                let total = from_f64(1.0) + from_f64(strength);
                for value in channel {
                    *value /= total;
                }
            }
        }
    }

    let mut out = ImageBuf::new(width, height);
    for (c, channel) in channels.iter().enumerate() {
        out.write_channel(c, channel);
    }
    out
}

fn sigma_f32(sigma_px: f64) -> f32 {
    sigma_px.max(MIN_SIGMA_PX) as f32
}

/// Mix `amount` of the scattered light into `channel`.
fn mix_scatter(
    channel: &mut [Scalar],
    core: &[Scalar],
    tail: &[Scalar],
    tail_weight: f64,
    amount: f64,
) {
    let one = from_f64(1.0);
    let tail_weight = from_f64(tail_weight);
    let amount = from_f64(amount);
    for (value, (core, tail)) in channel.iter_mut().zip(core.iter().zip(tail)) {
        let scattered = (one - tail_weight) * core + tail_weight * tail;
        *value = (one - amount) * *value + amount * scattered;
    }
}

/// Weight of each bounce. The sum is 1.
///
/// Computed in f64, as `rho ** (k - 1)` and the normalization in Python.
fn bounce_weights(n_bounces: u32, decay: f64) -> Vec<f64> {
    let mut weights: Vec<f64> = (0..n_bounces).map(|k| decay.powi(k as i32)).collect();
    let total: f64 = weights.iter().sum();
    for weight in &mut weights {
        *weight /= total;
    }
    weights
}

/// Weighted sum of one Gaussian for each bounce. The widths grow with sqrt(k).
fn sum_bounces(
    channel: &[Scalar],
    width: u32,
    height: u32,
    first_sigma_px: f64,
    bounce_weights: &[f64],
) -> Vec<Scalar> {
    let mut sum = vec![ZERO; channel.len()];
    for (k, &weight) in bounce_weights.iter().enumerate() {
        let sigma_px = first_sigma_px * ((k as f64) + 1.0).sqrt();
        let blurred = gaussian_blur_channel(channel, width, height, sigma_f32(sigma_px));
        let weight = from_f64(weight);
        for (total, value) in sum.iter_mut().zip(&blurred) {
            *total += weight * value;
        }
    }
    sum
}

// ===========================================================================
// Lens diffusion filter (Black Pro Mist family).
//
// Faithful port of `spektrafilm/model/diffusion.py::apply_diffusion_filter_um`
// (v0.3.2). The PSF is a per-channel sum of 2D isotropic exponentials in
// three groups {core, halo, bloom}; the halo is colour-tinted by an
// energy-conserving "warmth" redistribution across its sub-components. The
// effect is the energy-conserving convex combination
//     E_out = (1 - p_s) * E_in + p_s * (K_s * E_in)
// with p_s the deflected-photon fraction from strength+family. Applied via
// FFT convolution (`fft_conv::convolve2d_reflect`) to reproduce Python's
// reflect-pad + fftconvolve('same') exactly.
// ===========================================================================

use spektrafilm_math::fft_conv::convolve2d_reflect;

#[derive(Clone, Copy)]
struct GroupCfg {
    lambda_um: f64,
    spread: f64,
    n_components: usize,
    /// Power-law tail exponent; only meaningful for the bloom group.
    alpha: f64,
}

#[derive(Clone, Copy)]
struct FamilyShape {
    core: GroupCfg,
    halo: GroupCfg,
    bloom: GroupCfg,
    w_c: f64,
    w_h: f64,
    w_b: f64,
    halo_warmth_base: f64,
    /// Per-family scaling on the shared strength→scatter saturation table.
    total_gain: f64,
}

/// The commercial lens filter that the diffusion filter simulates.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffusionFilterFamily {
    #[default]
    BlackProMist,
    Glimmerglass,
    ProMist,
    Cinebloom,
}

impl DiffusionFilterFamily {
    /// All families, in the order for a menu.
    pub const ALL: [Self; 4] = [
        Self::BlackProMist,
        Self::Glimmerglass,
        Self::ProMist,
        Self::Cinebloom,
    ];
}

crate::display_serde_name!(DiffusionFilterFamily);

/// Diffusion-filter parameters (mirrors core's `DiffusionFilterParams`
/// without the dependency-inverting type coupling). All values f64.
pub struct DiffusionFilter {
    pub family: DiffusionFilterFamily,
    pub strength: f64,
    pub spatial_scale: f64,
    pub halo_warmth: f64,
    pub core_intensity: f64,
    pub core_size: f64,
    pub halo_intensity: f64,
    pub halo_size: f64,
    pub bloom_intensity: f64,
    pub bloom_size: f64,
}

/// Per-channel warmth axis: warmth>0 pushes warm light (R, slight G) to the
/// outer halo and cool (B) to the inner. Matches `_HALO_CHANNEL_WARMTH_AXIS`.
const HALO_CHANNEL_WARMTH_AXIS: [f64; 3] = [1.30, 0.15, -1.45];

/// Strength→deflected-fraction table (commercial filter stops), log2-interpolated.
const STRENGTH_BREAKPOINTS: [f64; 5] = [0.125, 0.25, 0.5, 1.0, 2.0];
const STRENGTH_TOTAL_FRACTION: [f64; 5] = [0.10, 0.20, 0.35, 0.55, 0.75];

fn family_shape(family: DiffusionFilterFamily) -> FamilyShape {
    match family {
        DiffusionFilterFamily::Glimmerglass => FamilyShape {
            core: GroupCfg {
                lambda_um: 10.0,
                spread: 1.5,
                n_components: 2,
                alpha: 0.0,
            },
            halo: GroupCfg {
                lambda_um: 50.0,
                spread: 2.0,
                n_components: 3,
                alpha: 0.0,
            },
            bloom: GroupCfg {
                lambda_um: 260.0,
                spread: 2.5,
                n_components: 4,
                alpha: 3.2,
            },
            w_c: 0.60,
            w_h: 0.30,
            w_b: 0.10,
            halo_warmth_base: 0.0,
            total_gain: 0.65,
        },
        DiffusionFilterFamily::BlackProMist => FamilyShape {
            core: GroupCfg {
                lambda_um: 16.0,
                spread: 1.5,
                n_components: 2,
                alpha: 0.0,
            },
            halo: GroupCfg {
                lambda_um: 95.0,
                spread: 2.0,
                n_components: 3,
                alpha: 0.0,
            },
            bloom: GroupCfg {
                lambda_um: 380.0,
                spread: 2.5,
                n_components: 4,
                alpha: 3.5,
            },
            w_c: 0.40,
            w_h: 0.47,
            w_b: 0.13,
            halo_warmth_base: 0.65,
            total_gain: 0.75,
        },
        DiffusionFilterFamily::ProMist => FamilyShape {
            core: GroupCfg {
                lambda_um: 14.0,
                spread: 1.5,
                n_components: 2,
                alpha: 0.0,
            },
            halo: GroupCfg {
                lambda_um: 150.0,
                spread: 2.0,
                n_components: 3,
                alpha: 0.0,
            },
            bloom: GroupCfg {
                lambda_um: 650.0,
                spread: 2.5,
                n_components: 4,
                alpha: 2.9,
            },
            w_c: 0.28,
            w_h: 0.42,
            w_b: 0.30,
            halo_warmth_base: 0.40,
            total_gain: 1.05,
        },
        DiffusionFilterFamily::Cinebloom => FamilyShape {
            core: GroupCfg {
                lambda_um: 20.0,
                spread: 1.5,
                n_components: 2,
                alpha: 0.0,
            },
            halo: GroupCfg {
                lambda_um: 200.0,
                spread: 2.0,
                n_components: 3,
                alpha: 0.0,
            },
            bloom: GroupCfg {
                lambda_um: 1000.0,
                spread: 2.5,
                n_components: 4,
                alpha: 2.5,
            },
            w_c: 0.22,
            w_h: 0.30,
            w_b: 0.48,
            halo_warmth_base: 0.85,
            total_gain: 1.00,
        },
    }
}

/// Apply per-group intensity (weight) and size (lambda) multipliers, then
/// renormalise the group weights to sum to 1. Mirrors `_resolve_family_cfg`.
fn resolve_family_cfg(mut s: FamilyShape, df: &DiffusionFilter) -> FamilyShape {
    let (ci, hi, bi) = (df.core_intensity, df.halo_intensity, df.bloom_intensity);
    let (cs, hs, bs) = (df.core_size, df.halo_size, df.bloom_size);
    if ci == 1.0 && hi == 1.0 && bi == 1.0 && cs == 1.0 && hs == 1.0 && bs == 1.0 {
        return s;
    }
    let w_c = s.w_c * ci.max(0.0);
    let w_h = s.w_h * hi.max(0.0);
    let w_b = s.w_b * bi.max(0.0);
    let total = w_c + w_h + w_b;
    if total <= 0.0 {
        return s;
    }
    s.core.lambda_um *= cs.max(1e-6);
    s.halo.lambda_um *= hs.max(1e-6);
    s.bloom.lambda_um *= bs.max(1e-6);
    s.w_c = w_c / total;
    s.w_h = w_h / total;
    s.w_b = w_b / total;
    s
}

/// Largest lambda in the (resolved) bloom progression, image-plane μm.
fn bloom_max_lambda_um(cfg: &FamilyShape) -> f64 {
    cfg.bloom.lambda_um * cfg.bloom.spread
}

/// Deflected-photon fraction p_s for a strength + family. Mirrors `_strength_to_scatter`.
fn strength_to_scatter(strength: f64, gain: f64) -> f64 {
    if strength <= 0.0 {
        return 0.0;
    }
    let log_strength = strength.max(1e-6).log2();
    let log_breaks: Vec<f64> = STRENGTH_BREAKPOINTS.iter().map(|b| b.log2()).collect();
    let base_total = interp_clamped(&log_breaks, &STRENGTH_TOTAL_FRACTION, log_strength);
    (base_total * gain).clamp(0.0, 0.99)
}

/// `n` evenly spaced points in `[a, b]` inclusive (numpy.linspace).
fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![a];
    }
    (0..n)
        .map(|i| a + (b - a) * (i as f64) / ((n - 1) as f64))
        .collect()
}

/// Expand a {core|halo|bloom} group into (sub-component lambdas_um, weights
/// summing to 1). Mirrors `_expand_group`.
fn expand_group(g: &GroupCfg, is_bloom: bool) -> (Vec<f64>, Vec<f64>) {
    let n = g.n_components.max(1);
    if n == 1 || g.spread <= 1.0 {
        return (vec![g.lambda_um], vec![1.0]);
    }
    let log_lo = (g.lambda_um / g.spread).ln();
    let log_hi = (g.lambda_um * g.spread).ln();
    let lambdas: Vec<f64> = linspace(log_lo, log_hi, n)
        .iter()
        .map(|x| x.exp())
        .collect();
    let mut weights: Vec<f64> = if is_bloom {
        lambdas.iter().map(|&l| l.powf(2.0 - g.alpha)).collect()
    } else {
        vec![1.0; n]
    };
    let s: f64 = weights.iter().sum();
    for w in &mut weights {
        *w /= s;
    }
    (lambdas, weights)
}

/// Energy-conserving per-channel halo weight redistribution. Returns one
/// weight vector per channel (R, G, B). Mirrors `_halo_channel_weights`.
fn halo_channel_weights(weights: &[f64], warmth: f64) -> [Vec<f64>; 3] {
    let n = weights.len();
    if n < 2 {
        return [weights.to_vec(), weights.to_vec(), weights.to_vec()];
    }
    let warmth = warmth.clamp(-1.5, 1.5);
    let mut g = linspace(-1.0, 1.0, n);
    let wsum: f64 = weights.iter().sum();
    let g_mean: f64 = g.iter().zip(weights).map(|(gi, wi)| gi * wi).sum::<f64>() / wsum;
    for gi in &mut g {
        *gi -= g_mean;
    }
    let target_total = wsum;
    let mut out = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    for c in 0..3 {
        let raw: Vec<f64> = (0..n)
            .map(|k| (weights[k] * (1.0 + warmth * HALO_CHANNEL_WARMTH_AXIS[c] * g[k])).max(0.0))
            .collect();
        let s: f64 = raw.iter().sum();
        if s > 0.0 {
            for k in 0..n {
                out[c][k] = raw[k] * (target_total / s);
            }
        } else {
            out[c].copy_from_slice(weights);
        }
    }
    out
}

/// Σ_k weight_k · exp(-r/λ_k) / (2π λ_k²) over a radius grid.
fn exp_sum(r: &[f64], lambdas_px: &[f64], weights: &[f64]) -> Vec<f64> {
    let mut total = vec![0.0f64; r.len()];
    for (&wk, &lk0) in weights.iter().zip(lambdas_px) {
        let lk = lk0.max(1e-6);
        let denom = 2.0 * std::f64::consts::PI * lk * lk;
        for (t, &ri) in total.iter_mut().zip(r) {
            *t += wk * (-ri / lk).exp() / denom;
        }
    }
    total
}

/// The exponentials of the three parts of the scatter: decay lengths in pixels, and
/// weights inside each part.
struct ScatterGroups {
    core_px: Vec<f64>,
    core_weights: Vec<f64>,
    halo_px: Vec<f64>,
    halo_weights: [Vec<f64>; 3],
    bloom_px: Vec<f64>,
    bloom_weights: Vec<f64>,
}

impl ScatterGroups {
    /// `halo_warmth` includes the warmth of the filter family.
    fn new(cfg: &FamilyShape, spatial_scale: f64, pixel_size_um: f64, halo_warmth: f64) -> Self {
        let spatial_scale = spatial_scale.max(1e-6);
        let to_px = |lengths_um: Vec<f64>| -> Vec<f64> {
            let to_px = |length: f64| length * spatial_scale / pixel_size_um;
            lengths_um.into_iter().map(to_px).collect()
        };
        let (core_um, core_weights) = expand_group(&cfg.core, false);
        let (halo_um, halo_weights) = expand_group(&cfg.halo, false);
        let (bloom_um, bloom_weights) = expand_group(&cfg.bloom, true);
        Self {
            core_px: to_px(core_um),
            core_weights,
            halo_px: to_px(halo_um),
            halo_weights: halo_channel_weights(&halo_weights, halo_warmth),
            bloom_px: to_px(bloom_um),
            bloom_weights,
        }
    }
}

/// Core / per-channel halo / bloom radial contributions (family weights
/// folded in). Mirrors `_radial_components`. `halo_warmth` is the effective
/// warmth (family base already added by the caller).
fn radial_components(
    r: &[f64],
    cfg: &FamilyShape,
    spatial_scale: f64,
    pixel_size_um: f64,
    halo_warmth: f64,
) -> (Vec<f64>, [Vec<f64>; 3], Vec<f64>) {
    let groups = ScatterGroups::new(cfg, spatial_scale, pixel_size_um, halo_warmth);
    let mut core = exp_sum(r, &groups.core_px, &groups.core_weights);
    for v in &mut core {
        *v *= cfg.w_c;
    }
    let mut bloom = exp_sum(r, &groups.bloom_px, &groups.bloom_weights);
    for v in &mut bloom {
        *v *= cfg.w_b;
    }
    let halo = std::array::from_fn(|c| {
        let mut h = exp_sum(r, &groups.halo_px, &groups.halo_weights[c]);
        for v in &mut h {
            *v *= cfg.w_h;
        }
        h
    });
    (core, halo, bloom)
}

/// Per-channel 2D PSF (k×k each), sum-normalised per channel. Mirrors
/// `diffusion_filter_psf`; `halo_warmth` is the user knob (family base added here).
fn diffusion_filter_psf(
    k: usize,
    cfg: &FamilyShape,
    spatial_scale: f64,
    pixel_size_um: f64,
    halo_warmth: f64,
) -> [Vec<f64>; 3] {
    let center = (k / 2) as f64;
    let mut r = vec![0.0f64; k * k];
    for y in 0..k {
        for x in 0..k {
            let dx = x as f64 - center;
            let dy = y as f64 - center;
            r[y * k + x] = (dx * dx + dy * dy).sqrt();
        }
    }
    let effective_warmth = cfg.halo_warmth_base + halo_warmth;
    let (core, halo, bloom) =
        radial_components(&r, cfg, spatial_scale, pixel_size_um, effective_warmth);

    std::array::from_fn(|c| {
        let mut psf: Vec<f64> = (0..k * k)
            .map(|p| core[p] + halo[c][p] + bloom[p])
            .collect();
        let s: f64 = psf.iter().sum();
        if s > 0.0 {
            for v in &mut psf {
                *v /= s;
            }
        }
        psf
    })
}

/// Apply a lens diffusion filter with the method that is best for `backend`.
/// A GPU uses a downsampled sum of Gaussians (fast preview). The CPU uses the
/// exact FFT convolution (export parity).
pub fn apply_diffusion_filter(
    image: &ImageBuf,
    df: &DiffusionFilter,
    pixel_size_um: f64,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    if backend.is_gpu() {
        apply_diffusion_filter_blur(image, df, pixel_size_um, backend)
    } else {
        apply_diffusion_filter_um(image, df, pixel_size_um)
    }
}

/// The scattered fraction of the light and the shape of the scatter. `None` if the
/// filter has no effect.
fn scatter_shape(df: &DiffusionFilter) -> Option<(f64, FamilyShape)> {
    if df.strength <= 0.0 || df.spatial_scale <= 0.0 {
        return None;
    }
    let base = family_shape(df.family);
    let p_s = strength_to_scatter(df.strength, base.total_gain);
    (p_s > 0.0).then(|| (p_s, resolve_family_cfg(base, df)))
}

/// Apply a lens diffusion-filter PSF to an RGB image. Port of Python's
/// `apply_diffusion_filter_um`. Returns the input unchanged when the filter
/// is effectively a no-op (strength/spatial_scale ≤ 0 or p_s ≤ 0).
/// `pixel_size_um` is the image-plane sampling pitch.
pub fn apply_diffusion_filter_um(
    image: &ImageBuf,
    df: &DiffusionFilter,
    pixel_size_um: f64,
) -> ImageBuf {
    let Some((p_s, cfg)) = scatter_shape(df) else {
        return image.clone();
    };

    let w = image.width as usize;
    let h = image.height as usize;

    // Kernel radius: 8·λ_max captures 99.95% of a 2D exponential's energy.
    let bloom_max_px = bloom_max_lambda_um(&cfg) * df.spatial_scale / pixel_size_um;
    let mut radius = (8.0 * bloom_max_px).max(5.0).ceil() as usize;
    let cap = (h.min(w) / 2).saturating_sub(1).max(1);
    radius = radius.min(cap);
    let k = 2 * radius + 1;

    let psf = diffusion_filter_psf(k, &cfg, df.spatial_scale, pixel_size_um, df.halo_warmth);

    let mut out = ImageBuf::new(image.width, image.height);
    for (c, kernel) in psf.iter().enumerate() {
        let chan_s = image.extract_channel(c);
        let chan: Vec<f64> = chan_s.iter().map(|&v| v as f64).collect();
        let blurred = convolve2d_reflect(&chan, h, w, kernel, k);
        let mixed: Vec<Scalar> = (0..h * w)
            .map(|i| from_f64((1.0 - p_s) * chan[i] + p_s * blurred[i]))
            .collect();
        out.write_channel(c, &mixed);
    }
    out
}

/// Highlight-boost tone curve. Port of Python `boost_highlights`
/// (numba_boost_hightlights.py): reconstructs pre-clip highlight irradiance
/// before scatter/halation. Identity below `midgray·2^protect_ev`; above it
/// adds `boost_scale·(exp(a·dx) − a·dx − 1)`, normalised so the brightest
/// pixel gains exactly `2^boost_ev`. `midgray` is fixed at 0.184 (the value
/// the filming stage uses). A no-op when `boost_ev == 0`.
pub fn boost_highlights(
    image: &ImageBuf,
    boost_ev: f64,
    boost_range: f64,
    protect_ev: f64,
) -> ImageBuf {
    if boost_ev == 0.0 {
        return image.clone();
    }
    let max_raw = image
        .data
        .iter()
        .map(|&v| v as f64)
        .fold(f64::NEG_INFINITY, f64::max);
    if max_raw == 0.0 {
        return ImageBuf::new(image.width, image.height);
    }
    let raw_x0 = (MID_GRAY * 2f64.powf(protect_ev)).clamp(0.0, max_raw);
    if raw_x0 == max_raw {
        return image.clone();
    }
    let a = 28f64.powf(1.0 - boost_range);
    let x0 = raw_x0 / max_raw;
    let denom = (a * (1.0 - x0)).exp() - a * (1.0 - x0) - 1.0;
    if denom <= 0.0 {
        return image.clone();
    }
    let k = (2f64.powf(boost_ev) - 1.0) / denom;
    let inv_max_raw = 1.0 / max_raw;
    let boost_scale = k * max_raw;

    let mut out = image.clone();
    out.data.par_iter_mut().for_each(|v| {
        let xv = *v as f64;
        let nv = if xv <= raw_x0 {
            xv
        } else {
            let dx = (xv - raw_x0) * inv_max_raw;
            xv + boost_scale * ((a * dx).exp() - a * dx - 1.0)
        };
        *v = from_f64(nv);
    });
    out
}

/// Downsample an image by an integer factor via box (area) averaging.
fn downsample_area(img: &ImageBuf, d: usize) -> ImageBuf {
    let w = img.width as usize;
    let h = img.height as usize;
    let sw = w.div_ceil(d);
    let sh = h.div_ceil(d);
    let mut out = vec![ZERO; sw * sh * 3];
    out.par_chunks_mut(sw * 3)
        .enumerate()
        .for_each(|(sy, row)| {
            for sx in 0..sw {
                let mut acc = [0.0f64; 3];
                let mut cnt = 0.0f64;
                for yy in (sy * d)..((sy + 1) * d).min(h) {
                    for xx in (sx * d)..((sx + 1) * d).min(w) {
                        let i = (yy * w + xx) * 3;
                        acc[0] += img.data[i] as f64;
                        acc[1] += img.data[i + 1] as f64;
                        acc[2] += img.data[i + 2] as f64;
                        cnt += 1.0;
                    }
                }
                for c in 0..3 {
                    row[sx * 3 + c] = from_f64(acc[c] / cnt);
                }
            }
        });
    ImageBuf::from_data(sw as u32, sh as u32, out)
}

/// Bilinear upsample a small interleaved-RGB f64 buffer to `out_w × out_h`,
/// inverting the `downsample_area` block mapping (sample centre at
/// `(x + 0.5)/d − 0.5` in small-pixel coords).
fn upsample_bilinear(
    small: &[f64],
    sw: usize,
    sh: usize,
    out_w: usize,
    out_h: usize,
    d: usize,
) -> Vec<f64> {
    let sample = |sx: usize, sy: usize, c: usize| small[(sy * sw + sx) * 3 + c];
    let mut out = vec![0.0f64; out_w * out_h * 3];
    out.par_chunks_mut(out_w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let fy = ((y as f64 + 0.5) / d as f64 - 0.5).clamp(0.0, (sh - 1) as f64);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = fy - y0 as f64;
            for x in 0..out_w {
                let fx = ((x as f64 + 0.5) / d as f64 - 0.5).clamp(0.0, (sw - 1) as f64);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let wx = fx - x0 as f64;
                for c in 0..3 {
                    let top = sample(x0, y0, c) * (1.0 - wx) + sample(x1, y0, c) * wx;
                    let bot = sample(x0, y1, c) * (1.0 - wx) + sample(x1, y1, c) * wx;
                    row[x * 3 + c] = top * (1.0 - wy) + bot * wy;
                }
            }
        });
    out
}

/// Max working-resolution σ for the sum-of-Gaussians path; the downsample
/// factor is `ceil(σ_max / SIGMA_CAP)` so every blur stays at or below it.
const DIFFUSION_SIGMA_CAP: f64 = 32.0;

/// Decompose the (resolved) diffusion PSF into Gaussian blur components.
/// Returns parallel vectors of (full-resolution σ in px, per-channel
/// coefficient); each PSF sub-component exponential contributes 3 Gaussians.
/// Shared by the CPU-blur and GPU-resident-plan paths.
fn diffusion_components(
    cfg: &FamilyShape,
    df: &DiffusionFilter,
    pixel_size_um: f64,
) -> (Vec<f64>, Vec<[f64; 3]>) {
    let effective_warmth = cfg.halo_warmth_base + df.halo_warmth;
    let groups = ScatterGroups::new(cfg, df.spatial_scale, pixel_size_um, effective_warmth);

    let mut sigmas: Vec<f64> = Vec::new();
    let mut coeffs: Vec<[f64; 3]> = Vec::new();
    let mut push = |lpx: f64, cc: [f64; 3]| {
        for (amp, ratio) in EXPONENTIAL_GAUSSIAN_FIT {
            sigmas.push(ratio * lpx);
            coeffs.push([cc[0] * amp, cc[1] * amp, cc[2] * amp]);
        }
    };
    for (k, &lpx) in groups.core_px.iter().enumerate() {
        let c = cfg.w_c * groups.core_weights[k];
        push(lpx, [c, c, c]);
    }
    for (k, &lpx) in groups.bloom_px.iter().enumerate() {
        let c = cfg.w_b * groups.bloom_weights[k];
        push(lpx, [c, c, c]);
    }
    for (k, &lpx) in groups.halo_px.iter().enumerate() {
        push(
            lpx,
            [
                cfg.w_h * groups.halo_weights[0][k],
                cfg.w_h * groups.halo_weights[1][k],
                cfg.w_h * groups.halo_weights[2][k],
            ],
        );
    }
    (sigmas, coeffs)
}

/// The components for an image that is `d` times smaller: `d`, the sigmas in pixels
/// of the small image, and the coefficients. `d` keeps the largest sigma below the cap.
fn working_components(
    cfg: &FamilyShape,
    df: &DiffusionFilter,
    pixel_size_um: f64,
) -> (usize, Vec<f32>, Vec<[f64; 3]>) {
    let (sigmas, coeffs) = diffusion_components(cfg, df, pixel_size_um);
    let sigma_max = sigmas.iter().cloned().fold(0.0f64, f64::max);
    let d = ((sigma_max / DIFFUSION_SIGMA_CAP).ceil() as usize).max(1);
    let working_sigmas = sigmas.iter().map(|&s| (s / d as f64) as f32).collect();
    (d, working_sigmas, coeffs)
}

/// Build the GPU-resident diffusion plan (downsample factor, working dims,
/// p_s, and the working-resolution σ + per-channel coefficient lists) for a
/// `width × height` image. Returns `None` when the filter is a no-op
/// (inactive / p_s ≤ 0). The GPU resident chain consumes
/// this; the math mirrors `apply_diffusion_filter_blur` exactly.
pub fn diffusion_gpu_plan(
    df: &DiffusionFilter,
    pixel_size_um: f64,
    width: u32,
    height: u32,
) -> Option<spektrafilm_gpu::DiffusionGpuPlan> {
    let (p_s, cfg) = scatter_shape(df)?;
    let (d, sigmas, coeffs) = working_components(&cfg, df, pixel_size_um);

    Some(spektrafilm_gpu::DiffusionGpuPlan {
        d: d as u32,
        small_w: (width as usize).div_ceil(d) as u32,
        small_h: (height as usize).div_ceil(d) as u32,
        p_s: p_s as f32,
        sigmas,
        coeffs: coeffs
            .iter()
            .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
            .collect(),
    })
}

/// GPU-friendly diffusion filter via sum-of-Gaussians, computed at a
/// downsampled working resolution so the blur kernels stay small.
///
/// Each PSF sub-component exponential is approximated by the same
/// 3-Gaussian fit `exponential_filter_channel` uses, making the per-channel
/// kernel a weighted sum of Gaussian blurs. Because the halo/bloom are
/// low-frequency, the whole scattered field `K_s * img` is computed on an
/// image downsampled by `d = ceil(σ_max / 32)` (so every blur σ ≤ ~32 px →
/// bounded FIR kernels and tiny buffers), then bilinearly upsampled and
/// mixed `(1−p_s)·img + p_s·upsample(K_s*img_small)`. Visually matches the
/// exact-FFT CPU path for the dominant glow; the only loss is a slight
/// softening of the (small-weight) sharp core inside the scattered
/// fraction when `d > 1`. Used for the live GPU preview; CPU export keeps
/// the exact FFT path.
pub fn apply_diffusion_filter_blur(
    image: &ImageBuf,
    df: &DiffusionFilter,
    pixel_size_um: f64,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    let Some((p_s, cfg)) = scatter_shape(df) else {
        return image.clone();
    };
    let (d, sigmas_work, coeffs) = working_components(&cfg, df, pixel_size_um);

    let work = if d > 1 {
        downsample_area(image, d)
    } else {
        image.clone()
    };
    let blurs = backend.gaussian_blur_multi(&work, &sigmas_work);

    // Accumulate the scattered field at working resolution.
    let nwork = work.data.len();
    let mut acc = vec![0.0f64; nwork];
    for (blur, cf) in blurs.iter().zip(coeffs.iter()) {
        acc.par_chunks_mut(3)
            .zip(blur.data.par_chunks(3))
            .for_each(|(a, b)| {
                a[0] += cf[0] * (b[0] as f64);
                a[1] += cf[1] * (b[1] as f64);
                a[2] += cf[2] * (b[2] as f64);
            });
    }

    let w = image.width as usize;
    let h = image.height as usize;
    let scattered = if d > 1 {
        upsample_bilinear(&acc, work.width as usize, work.height as usize, w, h, d)
    } else {
        acc
    };

    let mut out = image.clone();
    out.data
        .par_iter_mut()
        .zip(image.data.par_iter())
        .zip(scattered.par_iter())
        .for_each(|((o, &orig), &s)| {
            *o = from_f64((1.0 - p_s) * (orig as f64) + p_s * s);
        });
    out
}
