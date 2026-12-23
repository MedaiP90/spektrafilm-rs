// Per-channel variant of add_scaled: `dst[i,c] += scale[c] * src[i,c]`.
//
// Used by the diffusion filter, where the weight of each Gaussian is
// different for each channel.

struct Params {
    n_pixels: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    scale: vec4<f32>, // .xyz used (per channel), .w padding
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

// The backend lowers this value when the device allows fewer invocations.
override WORKGROUP_SIZE: u32 = 1024u;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= params.n_pixels { return; }
    let base = idx * 3u;
    let s = params.scale.xyz;
    dst[base]      = dst[base]      + s.x * src[base];
    dst[base + 1u] = dst[base + 1u] + s.y * src[base + 1u];
    dst[base + 2u] = dst[base + 2u] + s.z * src[base + 2u];
}
