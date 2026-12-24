// The light that goes through a film or a print. The shader that uses this file
// binds its own data from binding 5.

@group(0) @binding(1) var<storage, read> density_cmy: array<f32>;        // [H*W*3]
@group(0) @binding(2) var<storage, read> channel_density: array<f32>;    // [N_WL*3]
@group(0) @binding(3) var<storage, read> base_density: array<f32>;       // [N_WL]
@group(0) @binding(4) var<storage, read> illuminant: array<f32>;         // [N_WL]

// Light at one wavelength after the medium with the density `cmy`.
//
// The CPU replaces each NaN before the upload. A check here is not possible: Metal
// compiles in fast-math mode and removes `x != x`.
fn transmitted_light(cmy: vec3<f32>, wavelength: u32) -> f32 {
    let base = wavelength * 3u;
    let density = cmy.x * channel_density[base]
        + cmy.y * channel_density[base + 1u]
        + cmy.z * channel_density[base + 2u]
        + base_density[wavelength];
    return pow(10.0, -density) * illuminant[wavelength];
}
