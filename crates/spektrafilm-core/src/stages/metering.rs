//! Auto-exposure: measures the luminance of the image with a metering pattern.
//!
//! Port of Python `spektrafilm/utils/autoexposure.py`.

use rayon::prelude::*;
use spektrafilm_math::colorspace::ColorSpace;
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::precision::to_f32;
use spektrafilm_math::spectral::MID_GRAY;

/// Longest edge of the image that the meter reads, in pixels.
const MAX_PREVIEW_SIZE: usize = 256;

/// The RGB → XYZ matrix of `color_space`, in the precision of the exposure meter.
pub fn metering_matrix(color_space: ColorSpace) -> [[f32; 3]; 3] {
    color_space
        .rgb_to_xyz()
        .map(|row| row.map(|value| value as f32))
}

/// Auto-exposure compensation, Python-compatible
/// (`spektrafilm/utils/autoexposure.py`).
///
/// Python downsamples the image to ≤ 256 px on the long edge using
/// `skimage.transform.rescale(order=0)` (nearest neighbour) before
/// measuring (`small_preview`), then meters luminance Y with one of
/// several patterns. We mirror that — the downsample is what makes the
/// metered mean Python-parity-compatible; measuring on the full-res
/// image gives a different pixel set and shifts the resulting EV by
/// tenths of a stop.
///
/// `method` selects the metering pattern: `average`, `median`,
/// `center_weighted`, `partial`, `matrix`, `multi_zone`,
/// `highlight_weighted`. Anything else meters a flat 1.0 (0 EV), matching
/// the Python `else` branch.
pub fn measure_autoexposure_ev(image: &ImageBuf, rgb_to_xyz: &[[f32; 3]; 3], method: &str) -> f32 {
    let grid = downsample_luminance(image, rgb_to_xyz);
    let metered = meter_luminance(&grid, method);
    let exposure = (metered / MID_GRAY) as f32;
    if exposure <= 0.0 || exposure.is_infinite() {
        return 0.0;
    }
    let ev = -exposure.log2();
    tracing::info!(
        sw = grid.width,
        sh = grid.height,
        method = method,
        metered = metered,
        exposure_div_184 = exposure,
        ev = ev,
        "autoexposure"
    );
    ev
}

/// Meter the grid with the named pattern, returning the mean luminance the
/// autoexposure should map to mid-grey (0.184).
fn meter_luminance(grid: &LuminanceGrid, method: &str) -> f64 {
    match method {
        "average" => grid.average(),
        "median" => grid.median(),
        "center_weighted" => grid.center_weighted(),
        "partial" => grid.partial(),
        "matrix" => grid.matrix(),
        "multi_zone" => grid.multi_zone(),
        "highlight_weighted" => grid.highlight_weighted(),
        // Python's `else` branch sets `exposure = 1.0` (already post-`/0.184`),
        // i.e. 0 EV. Returning the mid-grey target makes that division cancel.
        _ => MID_GRAY,
    }
}

/// Convert `image` to luminance, with at most `MAX_PREVIEW_SIZE` pixels on the long edge.
fn downsample_luminance(image: &ImageBuf, rgb_to_xyz: &[[f32; 3]; 3]) -> LuminanceGrid {
    let source_width = image.width as usize;
    let source_height = image.height as usize;
    let max_dim = source_width.max(source_height);
    let (width, height) = if max_dim > MAX_PREVIEW_SIZE {
        let scale = (MAX_PREVIEW_SIZE as f64) / (max_dim as f64);
        let scaled = |dim: usize| ((dim as f64) * scale).round() as usize;
        (scaled(source_width), scaled(source_height))
    } else {
        (source_width, source_height)
    };
    let columns = &nearest_source_indices(width, source_width);
    let rows = nearest_source_indices(height, source_height);

    let values = rows
        .into_par_iter()
        .flat_map_iter(|row| {
            let row_offset = row * source_width * 3;
            columns.iter().map(move |column| {
                let i = row_offset + column * 3;
                (rgb_to_xyz[1][0] * to_f32(image.data[i])
                    + rgb_to_xyz[1][1] * to_f32(image.data[i + 1])
                    + rgb_to_xyz[1][2] * to_f32(image.data[i + 2])) as f64
            })
        })
        .collect();
    LuminanceGrid {
        values,
        width,
        height,
    }
}

/// Source index of each output pixel along one axis.
///
/// skimage rounds each axis independently, so the effective per-axis scale is
/// src/out. It differs from the global scale on the short edge (e.g. 200/171 vs
/// 300/256). Sample at the pixel centre (skimage `warp` convention):
/// src = round((o + 0.5)·src/out − 0.5). Equal sizes give the same index.
fn nearest_source_indices(out_dim: usize, src_dim: usize) -> Vec<usize> {
    let axis_scale = src_dim as f64 / out_dim as f64;
    (0..out_dim)
        .map(|o| {
            let index = ((o as f64 + 0.5) * axis_scale - 0.5).round() as isize;
            index.clamp(0, src_dim as isize - 1) as usize
        })
        .collect()
}

/// The luminance that the meter reads, row-major.
struct LuminanceGrid {
    values: Vec<f64>,
    width: usize,
    height: usize,
}

impl LuminanceGrid {
    /// Normalized pixel coordinate along an axis: `(i/dim - 0.5) * (dim/maxdim)`,
    /// so the long edge spans [-0.5, 0.5] (Python `_normalized_coords`).
    fn norm_coord(&self, i: usize, dim: usize) -> f64 {
        let max_dim = self.width.max(self.height);
        (i as f64 / dim as f64 - 0.5) * (dim as f64 / max_dim as f64)
    }

    /// Each value with the square of its distance to the center.
    fn values_with_squared_radius(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        (0..self.height).flat_map(move |y| {
            let ny = self.norm_coord(y, self.height);
            (0..self.width).map(move |x| {
                let nx = self.norm_coord(x, self.width);
                (self.values[y * self.width + x], nx * nx + ny * ny)
            })
        })
    }

    /// Mean of the pixels with a radius in `r_min..r_max`. `None` if there are none.
    fn ring_mean(&self, r_min: f64, r_max: f64) -> Option<f64> {
        let mut sum = 0.0;
        let mut count = 0usize;
        for (value, squared_radius) in self.values_with_squared_radius() {
            if (r_min..r_max).contains(&squared_radius.sqrt()) {
                sum += value;
                count += 1;
            }
        }
        (count > 0).then(|| sum / count as f64)
    }

    fn average(&self) -> f64 {
        self.values.iter().sum::<f64>() / self.values.len() as f64
    }

    fn median(&self) -> f64 {
        let mut sorted = self.values.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        if n % 2 == 1 {
            sorted[n / 2]
        } else {
            0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
        }
    }

    /// Gaussian weight around the center.
    fn center_weighted(&self) -> f64 {
        const SIGMA: f64 = 0.2;
        let inv_2sigma2 = 1.0 / (2.0 * SIGMA * SIGMA);
        let mut weighted = 0.0;
        let mut total = 0.0;
        for (value, squared_radius) in self.values_with_squared_radius() {
            let weight = (-squared_radius * inv_2sigma2).exp();
            weighted += value * weight;
            total += weight;
        }
        weighted / total
    }

    /// Hard circular region, ~15% radius (Canon Partial).
    fn partial(&self) -> f64 {
        const RADIUS: f64 = 0.15;
        self.ring_mean(0.0, RADIUS)
            .unwrap_or_else(|| self.average())
    }

    /// 5×5 grid; each cell weighted by a raised-cosine of its distance
    /// from centre so corner zones contribute less.
    fn matrix(&self) -> f64 {
        const CELLS: usize = 5;
        const CENTER: f64 = (CELLS - 1) as f64 / 2.0;
        let cell_height = self.height / CELLS;
        let cell_width = self.width / CELLS;
        if cell_height == 0 || cell_width == 0 {
            return 0.0;
        }
        let mut means = Vec::with_capacity(CELLS * CELLS);
        let mut weights = Vec::with_capacity(CELLS * CELLS);
        for row in 0..CELLS {
            for column in 0..CELLS {
                let mut sum = 0.0;
                for y in row * cell_height..(row + 1) * cell_height {
                    for x in column * cell_width..(column + 1) * cell_width {
                        sum += self.values[y * self.width + x];
                    }
                }
                means.push(sum / (cell_height * cell_width) as f64);
                let dy = (row as f64 - CENTER) / CENTER;
                let dx = (column as f64 - CENTER) / CENTER;
                let distance = (dx * dx + dy * dy).sqrt() / 2.0f64.sqrt();
                weights.push(0.5 * (1.0 + (std::f64::consts::PI * distance).cos()));
            }
        }
        let total: f64 = weights.iter().sum();
        means.iter().zip(&weights).map(|(m, w)| m * w / total).sum()
    }

    /// Three concentric rings weighted 50/30/20.
    fn multi_zone(&self) -> f64 {
        const RINGS: [(f64, f64, f64); 3] =
            [(0.00, 0.05, 0.50), (0.05, 0.25, 0.30), (0.25, 0.50, 0.20)];
        let mut weighted_sum = 0.0;
        let mut weight_total = 0.0;
        for (r_min, r_max, weight) in RINGS {
            if let Some(mean) = self.ring_mean(r_min, r_max) {
                weighted_sum += weight * mean;
                weight_total += weight;
            }
        }
        if weight_total > 0.0 {
            weighted_sum / weight_total
        } else {
            self.average()
        }
    }

    /// Bias toward bright pixels (weight = Y²) to protect highlights.
    fn highlight_weighted(&self) -> f64 {
        let mut weighted = 0.0;
        let mut total = 0.0;
        for &value in &self.values {
            let weight = value * value;
            weighted += value * weight;
            total += weight;
        }
        if total < 1e-12 {
            self.average()
        } else {
            weighted / total
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spektrafilm_math::precision::from_f64;

    /// Deterministic synthetic image, mirrored bit-for-bit in the Python
    /// reference: a 300×200 gradient where each channel is
    /// `((x*7 + y*13 + c*29) % 100) / 100`.
    fn synthetic_image() -> ImageBuf {
        let (w, h) = (300usize, 200usize);
        let mut data = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    let v = ((x * 7 + y * 13 + c * 29) % 100) as f64 / 100.0;
                    data.push(from_f64(v));
                }
            }
        }
        ImageBuf {
            width: w as u32,
            height: h as u32,
            data,
        }
    }

    /// Every metering pattern matches the upstream `measure_autoexposure_ev`
    /// (`spektrafilm/utils/autoexposure.py`) on the synthetic image, with the
    /// sRGB RGB→XYZ matrix and `apply_cctf_decoding=False`. The reference is
    /// metered on the ≤256 px `small_preview` downsample — the faithful
    /// pipeline order (downsample, then meter), which makes our nearest-edge
    /// mapping bit-exact with `skimage.transform.rescale(order=0)`.
    #[test]
    fn autoexposure_methods_match_python_reference() {
        let img = synthetic_image();
        let rgb_to_xyz = metering_matrix(ColorSpace::Srgb);
        let cases = [
            ("average", -1.427705567203),
            ("median", -1.308011314552),
            ("center_weighted", -1.427664142652),
            ("partial", -1.425832251352),
            ("matrix", -1.427803049578),
            ("multi_zone", -1.439398829551),
            ("highlight_weighted", -1.783882472180),
        ];
        for (method, expected) in cases {
            let ev = measure_autoexposure_ev(&img, &rgb_to_xyz, method);
            assert!(
                (ev as f64 - expected).abs() < 1e-5,
                "method {method}: got {ev}, expected {expected}",
            );
        }
    }

    /// An unknown method name meters a flat 1.0 → 0 EV, matching the Python
    /// `else` branch (`exposure = 1.0`).
    #[test]
    fn autoexposure_unknown_method_is_zero_ev() {
        let img = synthetic_image();
        let rgb_to_xyz = metering_matrix(ColorSpace::Srgb);
        let ev = measure_autoexposure_ev(&img, &rgb_to_xyz, "bogus");
        assert_eq!(ev, 0.0);
    }
}
