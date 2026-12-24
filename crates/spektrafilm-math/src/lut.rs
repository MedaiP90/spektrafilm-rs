/// Mitchell-Netravali bicubic 2D interpolation on f64 data.
///
/// Bit-identical port of Python `_cubic_interp_lut_at_2d`. Argument
/// naming follows Python: `x` indexes the first LUT axis, `y` the
/// second. The data buffer must be laid out so offset
/// `(x_idx * second_dim + y_idx) * 3 + c` retrieves
/// `lut[x_idx, y_idx, c]` — that is what `compute_tc_lut` produces.
pub fn bicubic_2d_f64(
    data: &[f64],
    first_dim: usize,
    second_dim: usize,
    x: f64,
    y: f64,
) -> [f64; 3] {
    let max_x = (first_dim - 1) as f64;
    let max_y = (second_dim - 1) as f64;
    let xf = x.clamp(0.0, max_x);
    let yf = y.clamp(0.0, max_y);
    let xi = if xf >= max_x {
        first_dim - 2
    } else {
        xf as usize
    };
    let yi = if yf >= max_y {
        second_dim - 2
    } else {
        yf as usize
    };
    let fx = xf - xi as f64;
    let fy = yf - yi as f64;
    let wx = [
        mitchell_weight(fx + 1.0),
        mitchell_weight(fx),
        mitchell_weight(fx - 1.0),
        mitchell_weight(fx - 2.0),
    ];
    let wy = [
        mitchell_weight(fy + 1.0),
        mitchell_weight(fy),
        mitchell_weight(fy - 1.0),
        mitchell_weight(fy - 2.0),
    ];
    let mut result = [0.0f64; 3];
    let mut weight_sum = 0.0f64;
    for (i, weight_x) in wx.iter().enumerate() {
        let xi_idx = reflect_index(xi as isize + i as isize - 1, first_dim);
        for (j, weight_y) in wy.iter().enumerate() {
            let yj_idx = reflect_index(yi as isize + j as isize - 1, second_dim);
            let weight = weight_x * weight_y;
            weight_sum += weight;
            let base = (xi_idx * second_dim + yj_idx) * 3;
            for c in 0..3 {
                result[c] += weight * data[base + c];
            }
        }
    }
    if weight_sum != 0.0 {
        for value in &mut result {
            *value /= weight_sum;
        }
    }
    result
}

/// Mitchell-Netravali kernel weight (B=1/3, C=1/3).
/// Matches Python's `mitchell_weight` in `fast_interp_lut.py`.
#[inline]
fn mitchell_weight(t: f64) -> f64 {
    const B: f64 = 1.0 / 3.0;
    const C: f64 = 1.0 / 3.0;
    let x = t.abs();
    if x < 1.0 {
        (1.0 / 6.0)
            * ((12.0 - 9.0 * B - 6.0 * C) * x * x * x
                + (-18.0 + 12.0 * B + 6.0 * C) * x * x
                + (6.0 - 2.0 * B))
    } else if x < 2.0 {
        (1.0 / 6.0)
            * ((-B - 6.0 * C) * x * x * x
                + (6.0 * B + 30.0 * C) * x * x
                + (-12.0 * B - 48.0 * C) * x
                + (8.0 * B + 24.0 * C))
    } else {
        0.0
    }
}

/// Reflect index into valid range [0, L-1] using symmetric reflection.
/// Matches Python's `safe_index`.
#[inline]
fn reflect_index(idx: isize, len: usize) -> usize {
    if idx < 0 {
        (-idx) as usize
    } else if idx >= len as isize {
        (2 * (len as isize - 1) - idx) as usize
    } else {
        idx as usize
    }
}
