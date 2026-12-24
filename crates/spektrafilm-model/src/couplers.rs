// DIR (Development Inhibitor Release) coupler model.
// Handles same-layer and inter-layer inhibition with spatial diffusion.

use rayon::prelude::*;
use spektrafilm_gpu::ComputeBackend;
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::precision::from_f64;

use crate::density_curves::{max_density, normalize_density_curves};

/// DIR couplers matrix [3][3]. Row = donor layer, Column = receiver layer.
pub fn compute_dir_couplers_matrix(
    gamma_samelayer: [f64; 3],
    gamma_r_to_gb: [f64; 2],
    gamma_g_to_rb: [f64; 2],
    gamma_b_to_rg: [f64; 2],
    inhibition_samelayer: f64,
    inhibition_interlayer: f64,
) -> [[f64; 3]; 3] {
    let mut m = [[0.0f64; 3]; 3];
    m[0][0] = gamma_samelayer[0] * inhibition_samelayer;
    m[1][1] = gamma_samelayer[1] * inhibition_samelayer;
    m[2][2] = gamma_samelayer[2] * inhibition_samelayer;
    m[0][1] = gamma_r_to_gb[0] * inhibition_interlayer;
    m[0][2] = gamma_r_to_gb[1] * inhibition_interlayer;
    m[1][0] = gamma_g_to_rb[0] * inhibition_interlayer;
    m[1][2] = gamma_g_to_rb[1] * inhibition_interlayer;
    m[2][0] = gamma_b_to_rg[0] * inhibition_interlayer;
    m[2][1] = gamma_b_to_rg[1] * inhibition_interlayer;
    m
}

/// Multiply the DIR couplers matrix by the coupler `amount`.
pub fn scale_dir_couplers_matrix(matrix: &[[f64; 3]; 3], amount: f64) -> [[f64; 3]; 3] {
    matrix.map(|row| row.map(|v| v * amount))
}

/// The DIR coupler data that depends only on the film and the coupler settings.
#[derive(Debug, Clone)]
pub struct PreparedDirCouplers {
    /// Couplers matrix multiplied by the coupler amount.
    pub matrix_scaled: [[f64; 3]; 3],
    /// Normalized density curves without the effect of the couplers.
    pub density_curves_0: Vec<[f64; 3]>,
    /// Maximum of each normalized density curve.
    pub density_max: [f32; 3],
}

/// Prepare the DIR couplers for the CPU path and for the GPU path.
///
/// The curve steps use f32, as the profile curves do. A different type changes the renders.
pub fn prepare_dir_couplers(
    density_curves: &[[f32; 3]],
    log_exposure: &[f32],
    couplers_matrix: &[[f64; 3]; 3],
    amount: f64,
    positive: bool,
) -> PreparedDirCouplers {
    let matrix_scaled = scale_dir_couplers_matrix(couplers_matrix, amount);
    let matrix_scaled_f32 = matrix_scaled.map(|row| row.map(|v| v as f32));
    let norm_curves = normalize_density_curves(density_curves);
    let density_curves_0 =
        compute_curves_before_dir(&norm_curves, log_exposure, &matrix_scaled_f32, positive);
    PreparedDirCouplers {
        matrix_scaled,
        density_curves_0: density_curves_0
            .iter()
            .map(|row| row.map(f64::from))
            .collect(),
        density_max: max_density(&norm_curves),
    }
}

/// Apply exposure correction from DIR couplers.
///
/// density_cmy contributes inhibitor to other layers through the couplers matrix.
/// The inhibitor diffuses spatially (Gaussian + exponential tail).
#[allow(clippy::too_many_arguments)]
pub fn compute_exposure_correction(
    log_raw: &ImageBuf,
    density_cmy: &ImageBuf,
    density_max: [f64; 3],
    couplers_matrix: &[[f64; 3]; 3],
    diffusion_size_pixel: f32,
    diffusion_tail_pixel: f32,
    diffusion_tail_weight: f64,
    positive: bool,
) -> ImageBuf {
    let mut density_silver = density_cmy.clone();

    if positive {
        let dmax = [
            from_f64(density_max[0]),
            from_f64(density_max[1]),
            from_f64(density_max[2]),
        ];
        density_silver.par_pixels_mut().for_each(|px| {
            for c in 0..3 {
                px[c] = dmax[c] - px[c];
            }
        });
    }

    // log_raw_correction = einsum('ijk, km->ijm', density_silver, couplers_matrix)
    let cm: [[spektrafilm_math::precision::Scalar; 3]; 3] = [
        [
            from_f64(couplers_matrix[0][0]),
            from_f64(couplers_matrix[0][1]),
            from_f64(couplers_matrix[0][2]),
        ],
        [
            from_f64(couplers_matrix[1][0]),
            from_f64(couplers_matrix[1][1]),
            from_f64(couplers_matrix[1][2]),
        ],
        [
            from_f64(couplers_matrix[2][0]),
            from_f64(couplers_matrix[2][1]),
            from_f64(couplers_matrix[2][2]),
        ],
    ];
    let mut correction = ImageBuf::new(log_raw.width, log_raw.height);
    correction
        .data
        .par_chunks_exact_mut(3)
        .zip(density_silver.data.par_chunks_exact(3))
        .for_each(|(out, px)| {
            for m in 0..3 {
                out[m] = px[0] * cm[0][m] + px[1] * cm[1][m] + px[2] * cm[2][m];
            }
        });

    if diffusion_size_pixel > 0.0 {
        // Python: `(1 - w) * fast_gaussian_filter(corr, σ_size)
        //         + w * fast_exponential_filter(corr, σ_tail)`.
        // The tail kernel is EXPONENTIAL (3-Gaussian mixture), not
        // another Gaussian — using two Gaussians here was a structural
        // diff vs Python.
        use spektrafilm_math::gaussian::{exponential_filter_channel, gaussian_blur_channel};
        let w_img = correction.width;
        let h_img = correction.height;
        let w = from_f64(diffusion_tail_weight);
        let one = from_f64(1.0);
        for c in 0..3 {
            let ch = correction.extract_channel(c);
            let g = gaussian_blur_channel(&ch, w_img, h_img, diffusion_size_pixel);
            let t = exponential_filter_channel(&ch, w_img, h_img, diffusion_tail_pixel);
            let blended: Vec<_> = g
                .par_iter()
                .zip(t.par_iter())
                .map(|(g, t)| (one - w) * g + w * t)
                .collect();
            correction.write_channel(c, &blended);
        }
    }

    let mut result = log_raw.clone();
    result
        .data
        .par_iter_mut()
        .zip(correction.data.par_iter())
        .for_each(|(r, c)| {
            *r -= c;
        });
    result
}

/// Full DIR coupler density correction pipeline.
///
/// Port of Python `apply_density_correction_dir_couplers`.
#[allow(clippy::too_many_arguments)]
pub fn apply_density_correction(
    density_cmy: &ImageBuf,
    log_raw: &ImageBuf,
    pixel_size_um: f32,
    log_exposure: &[f32],
    density_curves: &[[f32; 3]],
    couplers_matrix: &[[f64; 3]; 3],
    amount: f64,
    diffusion_size_um: f64,
    diffusion_tail_um: f64,
    diffusion_tail_weight: f64,
    positive: bool,
    gamma_factor: f32,
    backend: &dyn ComputeBackend,
) -> ImageBuf {
    let prepared = prepare_dir_couplers(
        density_curves,
        log_exposure,
        couplers_matrix,
        amount,
        positive,
    );

    let diffusion_size_px = (diffusion_size_um / pixel_size_um as f64) as f32;
    let diffusion_tail_px = (diffusion_tail_um / pixel_size_um as f64) as f32;

    let log_raw_corrected = compute_exposure_correction(
        log_raw,
        density_cmy,
        prepared.density_max.map(f64::from),
        &prepared.matrix_scaled,
        diffusion_size_px,
        diffusion_tail_px,
        diffusion_tail_weight,
        positive,
    );

    let log_exposure_f64: Vec<f64> = log_exposure.iter().map(|&v| v as f64).collect();
    backend.density_curve_interp(
        &log_raw_corrected,
        &log_exposure_f64,
        &prepared.density_curves_0,
        gamma_factor as f64,
    )
}

/// Compute density curves before DIR coupler effects.
fn compute_curves_before_dir(
    density_curves: &[[f32; 3]],
    log_exposure: &[f32],
    couplers_matrix: &[[f32; 3]; 3],
    positive: bool,
) -> Vec<[f32; 3]> {
    let k = density_curves.len();
    let mut dc_silver = density_curves.to_vec();

    if positive {
        let max_d = max_density(density_curves);
        for row in &mut dc_silver {
            for c in 0..3 {
                row[c] = max_d[c] - row[c];
            }
        }
    }

    // couplers_amount = dc_silver @ couplers_matrix
    let mut couplers_amount = vec![[0.0f32; 3]; k];
    for j in 0..k {
        for m in 0..3 {
            couplers_amount[j][m] = dc_silver[j][0] * couplers_matrix[0][m]
                + dc_silver[j][1] * couplers_matrix[1][m]
                + dc_silver[j][2] * couplers_matrix[2][m];
        }
    }

    // log_exposure_0 = log_exposure - couplers_amount
    // Then re-interpolate density curves on the shifted axis
    let mut corrected = vec![[0.0f32; 3]; k];
    for c in 0..3 {
        let le_shifted: Vec<f32> = (0..k)
            .map(|j| log_exposure[j] - couplers_amount[j][c])
            .collect();
        let dc_col: Vec<f32> = density_curves.iter().map(|row| row[c]).collect();
        for j in 0..k {
            corrected[j][c] =
                spektrafilm_math::interp::interp_1d(&le_shifted, &dc_col, log_exposure[j]);
        }
    }

    corrected
}
