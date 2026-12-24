// One axis of a separable blur that has a kernel for each channel.
//
// The horizontal pass writes to a scratch image, and the vertical pass writes the
// result. A mixture of Gaussians is a sequence of these blurs: the vertical pass
// then adds to the sum, and its kernel includes the weight of the Gaussian.
// Samples outside the image repeat the edge pixel.

struct Params {
    width: u32,
    height: u32,
    radius: u32,
    vertical: u32,   // 0 = along rows, 1 = along columns
    accumulate: u32, // 1 = add to the output, 0 = overwrite it
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<f32>;            // [H*W*3]
@group(0) @binding(2) var<storage, read> kernel_buf: array<vec4<f32>>; // [2*radius+1], .xyz used
@group(0) @binding(3) var<storage, read_write> output: array<f32>;     // [H*W*3]

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.width || gid.y >= params.height {
        return;
    }
    let row_stride = params.width * 3u;
    let vertical = params.vertical != 0u;
    let position = i32(select(gid.x, gid.y, vertical));
    let last = i32(select(params.width, params.height, vertical)) - 1i;
    let stride = select(3u, row_stride, vertical);
    let line_start = select(gid.y * row_stride, gid.x * 3u, vertical);
    let radius = i32(params.radius);

    var sum = vec3<f32>(0.0, 0.0, 0.0);
    for (var offset = -radius; offset <= radius; offset++) {
        let idx = line_start + u32(clamp(position + offset, 0i, last)) * stride;
        let weight = kernel_buf[u32(offset + radius)].xyz;
        sum += weight * vec3<f32>(input[idx], input[idx + 1u], input[idx + 2u]);
    }

    let out_idx = gid.y * row_stride + gid.x * 3u;
    if params.accumulate != 0u {
        sum += vec3<f32>(output[out_idx], output[out_idx + 1u], output[out_idx + 2u]);
    }
    output[out_idx] = sum.x;
    output[out_idx + 1u] = sum.y;
    output[out_idx + 2u] = sum.z;
}
