// In-place print-stage conversion: data = 10^log_raw * scale.

struct Params {
    n_pixels: u32,
    scale: f32,
    _pad: vec2<u32>,
}

fn convert(pixel: vec3<f32>) -> vec3<f32> {
    return pow(vec3<f32>(10.0), pixel) * params.scale;
}
