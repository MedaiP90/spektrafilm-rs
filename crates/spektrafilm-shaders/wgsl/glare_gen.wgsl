// Per-pixel lognormal noise generation for the viewing glare model.
//
// CPU equivalent: `compute_random_glare_amount` — samples LogNormal(μ, σ)
// from a single RNG, then optionally blurs the field. The GPU version
// uses per-pixel PCG-hashed Box-Muller so the noise is independent of
// thread/workgroup ordering.
//
// Writes the same value into all 3 channels (broadcast) so the existing
// 3-channel separable Gaussian blur can post-process the field directly.

struct Params {
    n_pixels: u32,
    base_seed: u32,
    mu: f32,
    sigma: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> glare_buf: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= params.n_pixels { return; }
    var rng = splitmix32(params.base_seed) ^ splitmix32(idx);
    let value = exp(params.mu + params.sigma * standard_normal(&rng));
    let base = idx * 3u;
    glare_buf[base] = value;
    glare_buf[base + 1u] = value;
    glare_buf[base + 2u] = value;
}
