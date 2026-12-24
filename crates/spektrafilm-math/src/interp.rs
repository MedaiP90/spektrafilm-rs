use crate::image::ImageBuf;
use crate::precision::{Scalar, from_f64};
/// Fast 1D linear interpolation with binary search.
///
/// Port of Python `fast_interp.py`. Supports both common x-axis (same for all channels)
/// and per-channel x-axes.
use rayon::prelude::*;

/// Interpolate a single value from sorted arrays.
///
/// The result is NaN if `xq` is NaN, or if a table value that it uses is NaN.
#[inline]
pub fn interp_1d(x: &[f32], y: &[f32], xq: f32) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    debug_assert!(!x.is_empty());

    let n = x.len();
    if n == 1 {
        return y[0];
    }
    if xq <= x[0] {
        return y[0];
    }
    if xq >= x[n - 1] {
        return y[n - 1];
    }

    let i = match x.binary_search_by(|v| v.total_cmp(&xq)) {
        Ok(i) => return y[i],
        // Only a NaN can give the position 0 or n.
        Err(i) => i.clamp(1, n - 1) - 1,
    };

    let t = (xq - x[i]) / (x[i + 1] - x[i]);
    y[i] + t * (y[i + 1] - y[i])
}

/// `numpy.interp` for one value: clamped piecewise-linear interpolation. `x`
/// must be sorted and must not be empty.
///
/// This is not the f64 version of `interp_1d`. At a point of the table, it uses
/// the segment before the point, so the last bit of a result can be different.
pub fn interp_clamped(x: &[f64], y: &[f64], xq: f64) -> f64 {
    let last = x.len() - 1;
    if xq <= x[0] {
        return y[0];
    }
    if xq >= x[last] {
        return y[last];
    }
    for i in 1..x.len() {
        if xq <= x[i] {
            let t = (xq - x[i - 1]) / (x[i] - x[i - 1]);
            return y[i - 1] + t * (y[i] - y[i - 1]);
        }
    }
    y[last]
}

/// Fast image interpolation: for each pixel, look up each channel in a table
/// with one x-axis for the three channels.
///
/// Port of the Python `fast_interp` Numba kernel. The axis and the curves are
/// f64, so the values of the profile keep their full precision.
/// `x_axis`: sorted 1D array of length K.
/// `y_vals`: [K][3] array of y-values per channel.
pub fn fast_interp_image_f64(img: &ImageBuf, x_axis: &[f64], y_vals: &[[f64; 3]]) -> ImageBuf {
    let k = x_axis.len();
    assert_eq!(y_vals.len(), k);

    // Promote to Scalar once (no-op in f64 mode, narrowing in f32 mode).
    let xa: Vec<Scalar> = x_axis.iter().map(|&v| from_f64(v)).collect();
    let ya: Vec<[Scalar; 3]> = y_vals
        .iter()
        .map(|r| [from_f64(r[0]), from_f64(r[1]), from_f64(r[2])])
        .collect();
    let inv_dx: Vec<Scalar> = (0..k - 1)
        .map(|i| {
            let dx = xa[i + 1] - xa[i];
            if dx != 0.0 { 1.0 / dx } else { 0.0 }
        })
        .collect();

    let mut out = img.clone();
    out.par_pixels_mut().for_each(|px| {
        for c in 0..3 {
            let x = px[c];
            if x <= xa[0] {
                px[c] = ya[0][c];
            } else if x >= xa[k - 1] {
                px[c] = ya[k - 1][c];
            } else {
                // Match numpy's searchsorted(side='right') - 1: include equal values on the left side.
                let idx = xa.partition_point(|&v| v <= x);
                let low = if idx > 0 { idx - 1 } else { 0 };
                let t = (x - xa[low]) * inv_dx[low];
                px[c] = ya[low][c] + t * (ya[low + 1][c] - ya[low][c]);
            }
        }
    });
    out
}

/// Same as `fast_interp_image_f64`, with one x-axis for each channel
/// (for example, log_exposure / gamma_factor).
pub fn fast_interp_image_perchannel_f64(
    img: &ImageBuf,
    x_axes: &[[f64; 3]],
    y_vals: &[[f64; 3]],
) -> ImageBuf {
    let k = x_axes.len();
    assert_eq!(y_vals.len(), k);

    let xax: Vec<[Scalar; 3]> = x_axes
        .iter()
        .map(|r| [from_f64(r[0]), from_f64(r[1]), from_f64(r[2])])
        .collect();
    let ya: Vec<[Scalar; 3]> = y_vals
        .iter()
        .map(|r| [from_f64(r[0]), from_f64(r[1]), from_f64(r[2])])
        .collect();
    let per_chan_axes: [Vec<Scalar>; 3] = [
        xax.iter().map(|r| r[0]).collect(),
        xax.iter().map(|r| r[1]).collect(),
        xax.iter().map(|r| r[2]).collect(),
    ];
    let inv_dx: Vec<[Scalar; 3]> = (0..k - 1)
        .map(|i| {
            let mut id = [Scalar::default(); 3];
            for c in 0..3 {
                let dx = xax[i + 1][c] - xax[i][c];
                id[c] = if dx != 0.0 { 1.0 / dx } else { 0.0 };
            }
            id
        })
        .collect();

    let mut out = img.clone();
    out.par_pixels_mut().for_each(|px| {
        for c in 0..3 {
            let x = px[c];
            let x0 = xax[0][c];
            let xn = xax[k - 1][c];
            if x <= x0 {
                px[c] = ya[0][c];
            } else if x >= xn {
                px[c] = ya[k - 1][c];
            } else {
                let xa = &per_chan_axes[c];
                let idx = xa.partition_point(|&v| v <= x);
                let low = if idx > 0 { idx - 1 } else { 0 };
                let t = (x - xax[low][c]) * inv_dx[low][c];
                px[c] = ya[low][c] + t * (ya[low + 1][c] - ya[low][c]);
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_interp_1d_exact() {
        let x = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![0.0, 10.0, 20.0, 30.0];
        assert_eq!(interp_1d(&x, &y, 1.0), 10.0);
        assert_eq!(interp_1d(&x, &y, 2.0), 20.0);
    }

    #[test]
    fn test_interp_1d_midpoint() {
        let x = vec![0.0, 1.0, 2.0];
        let y = vec![0.0, 10.0, 20.0];
        let v = interp_1d(&x, &y, 0.5);
        assert!((v - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_interp_1d_clamp() {
        let x = vec![0.0, 1.0];
        let y = vec![5.0, 15.0];
        assert_eq!(interp_1d(&x, &y, -1.0), 5.0);
        assert_eq!(interp_1d(&x, &y, 2.0), 15.0);
    }

    #[test]
    fn interp_1d_gives_nan_for_a_nan_input() {
        let y = [5.0, 15.0, 25.0];
        for nan in [f32::NAN, -f32::NAN] {
            assert!(interp_1d(&[0.0, 1.0, 2.0], &y, nan).is_nan());
            assert!(interp_1d(&[nan, 1.0, 2.0], &y, 0.5).is_nan());
            assert!(interp_1d(&[0.0, 1.0, nan], &y, 1.5).is_nan());
        }
    }

    #[test]
    fn interp_clamped_interpolates_and_clamps() {
        let x = [0.0, 1.0, 3.0];
        let y = [5.0, 15.0, 35.0];
        let results = [-1.0, 0.5, 1.0, 2.0, 4.0].map(|xq| interp_clamped(&x, &y, xq));
        assert_eq!(results, [5.0, 10.0, 15.0, 25.0, 35.0]);
    }

    #[test]
    fn test_fast_interp_image_f64() {
        use crate::precision::from_f64;
        let x_axis = vec![0.0_f64, 0.5, 1.0];
        let y_vals = vec![[0.0_f64, 0.0, 0.0], [5.0, 10.0, 15.0], [10.0, 20.0, 30.0]];
        let img = ImageBuf::from_data(
            2,
            1,
            vec![
                from_f64(0.25),
                from_f64(0.25),
                from_f64(0.25),
                from_f64(0.75),
                from_f64(0.75),
                from_f64(0.75),
            ],
        );
        let out = fast_interp_image_f64(&img, &x_axis, &y_vals);
        let p0 = out.get(0, 0);
        assert!((p0[0] - from_f64(2.5)).abs() < from_f64(1e-4));
        assert!((p0[1] - from_f64(5.0)).abs() < from_f64(1e-4));
        assert!((p0[2] - from_f64(7.5)).abs() < from_f64(1e-4));
    }
}
