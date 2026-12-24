// Final resident-chain post-scan pass:
// clamp linear RGB to [0, 1], optionally apply sRGB OETF in place.

struct Params {
    n_pixels: u32,
    output_cctf_encoding: u32,
    _pad: vec2<u32>,
}

fn srgb_encode(x_in: f32) -> f32 {
    let x = clamp(x_in, 0.0, 1.0);
    if x <= 0.0031308 {
        return 12.92 * x;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn convert(pixel: vec3<f32>) -> vec3<f32> {
    if params.output_cctf_encoding != 0u {
        return vec3<f32>(srgb_encode(pixel.x), srgb_encode(pixel.y), srgb_encode(pixel.z));
    }
    return clamp(pixel, vec3<f32>(0.0), vec3<f32>(1.0));
}
