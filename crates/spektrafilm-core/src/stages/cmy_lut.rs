//! The 3D table that the printing and scanning stages can use in place of the
//! spectral integration of each pixel.

use rayon::prelude::*;
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::pchip3d::{PreparedPchip3d, pchip_interp};
use spektrafilm_math::precision::from_f64;

/// The CMY values that the table covers, for each channel.
#[derive(Clone, Copy)]
pub(super) struct LutRange {
    pub(super) min: [f64; 3],
    pub(super) max: [f64; 3],
    /// Number of nodes on each axis.
    pub(super) steps: usize,
}

/// Build a `steps × steps² × 3` ImageBuf holding the LUT-input cmy
/// grid. Layout mirrors Python's `_create_lut_3d`:
///
/// ```text
///   reshape(meshgrid(x_r, x_g, x_b, indexing='ij'), (steps², steps, 3))
/// ```
///
/// → pixel at (col=k, row=i*steps+j) carries cmy = (x_r[i], x_g[j], x_b[k]).
/// Running the spectral function on this 2-D image then reshapes back to
/// a `steps × steps × steps × 3` LUT indexed by `((i, j, k), c)`.
pub(super) fn build_lut_grid(range: &LutRange) -> ImageBuf {
    let LutRange { min, max, steps } = *range;
    let mut grid = ImageBuf::new(steps as u32, (steps * steps) as u32);
    let step_inv = (steps - 1) as f64;
    for i in 0..steps {
        let x_r = min[0] + (max[0] - min[0]) * (i as f64) / step_inv;
        for j in 0..steps {
            let x_g = min[1] + (max[1] - min[1]) * (j as f64) / step_inv;
            for k in 0..steps {
                let x_b = min[2] + (max[2] - min[2]) * (k as f64) / step_inv;
                let row = i * steps + j;
                let base = (row * steps + k) * 3;
                grid.data[base] = from_f64(x_r);
                grid.data[base + 1] = from_f64(x_g);
                grid.data[base + 2] = from_f64(x_b);
            }
        }
    }
    grid
}

/// Apply a prepared PCHIP LUT to every pixel, then `convert` the result.
///
/// Mirrors Python's `compute_with_lut` normalisation
/// (`(x - xmin) / (xmax - xmin)`) followed by `_apply_lut_pchip_3d_prepared`
/// (which multiplies by `size - 1` and interpolates).
pub(super) fn apply_pchip_lut(
    image: &ImageBuf,
    prepared: &PreparedPchip3d,
    range: &LutRange,
    convert: impl Fn([f64; 3]) -> [f64; 3] + Sync,
) -> ImageBuf {
    let LutRange { min, max, .. } = *range;
    let scale = (prepared.size - 1) as f64;
    let inv = [
        scale / (max[0] - min[0]),
        scale / (max[1] - min[1]),
        scale / (max[2] - min[2]),
    ];
    let mut out = ImageBuf::new(image.width, image.height);
    out.data
        .par_chunks_exact_mut(3)
        .zip(image.data.par_chunks_exact(3))
        .for_each(|(dst, src)| {
            let r = (src[0] as f64 - min[0]) * inv[0];
            let g = (src[1] as f64 - min[1]) * inv[1];
            let b = (src[2] as f64 - min[2]) * inv[2];
            dst.copy_from_slice(&convert(pchip_interp(prepared, r, g, b)).map(from_f64));
        });
    out
}
