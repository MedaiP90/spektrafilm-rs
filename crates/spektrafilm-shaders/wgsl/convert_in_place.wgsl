// Entry point of the shaders that change each pixel without other inputs. Such a
// shader defines `Params`, with the field `n_pixels`, and `convert`.

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= params.n_pixels {
        return;
    }
    let base = idx * 3u;
    let converted = convert(vec3<f32>(data[base], data[base + 1u], data[base + 2u]));
    data[base] = converted.x;
    data[base + 1u] = converted.y;
    data[base + 2u] = converted.z;
}
