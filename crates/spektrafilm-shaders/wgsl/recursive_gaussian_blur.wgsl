// One axis of the recursive Gaussian blur (Young-van Vliet) that the CPU uses
// for large sigmas. Each invocation filters one full line, forward and then
// backward. The cost does not depend on the sigma.
//
// CPU equivalent: `iir_filter_row` in spektrafilm-math, with the same start
// values at the two ends of the line.
//
// Horizontal pass: source -> scratch.
// Vertical pass: scratch -> blurred, multiplied by the weight of the Gaussian.

struct Params {
    width: u32,
    height: u32,
    vertical: u32,   // 0 = along rows, 1 = along columns
    accumulate: u32, // 1 = add to `blurred`, 0 = overwrite it
    // One value for each channel in .xyz, .w padding.
    a: vec4<f32>,
    b1: vec4<f32>,
    b2: vec4<f32>,
    b3: vec4<f32>,
    weight: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> source: array<f32>;        // [H*W*3]
@group(0) @binding(2) var<storage, read_write> scratch: array<f32>; // [H*W*3]
@group(0) @binding(3) var<storage, read_write> blurred: array<f32>; // [H*W*3]

fn load_source(i: u32) -> vec3<f32> {
    return vec3<f32>(source[i], source[i + 1u], source[i + 2u]);
}

fn load_scratch(i: u32) -> vec3<f32> {
    return vec3<f32>(scratch[i], scratch[i + 1u], scratch[i + 2u]);
}

fn store_scratch(i: u32, value: vec3<f32>) {
    scratch[i] = value.x;
    scratch[i + 1u] = value.y;
    scratch[i + 2u] = value.z;
}

fn store_blurred(i: u32, value: vec3<f32>) {
    var sum = params.weight.xyz * value;
    if params.accumulate != 0u {
        sum += vec3<f32>(blurred[i], blurred[i + 1u], blurred[i + 2u]);
    }
    blurred[i] = sum.x;
    blurred[i + 1u] = sum.y;
    blurred[i + 2u] = sum.z;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let vertical = params.vertical != 0u;
    let line_count = select(params.height, params.width, vertical);
    if gid.x >= line_count { return; }
    let row_stride = params.width * 3u;
    let length = select(params.width, params.height, vertical);
    let stride = select(3u, row_stride, vertical);
    let line_start = gid.x * select(row_stride, 3u, vertical);
    let a = params.a.xyz;
    let b1 = params.b1.xyz;
    let b2 = params.b2.xyz;
    let b3 = params.b3.xyz;

    var w1: vec3<f32>;
    if vertical { w1 = load_scratch(line_start); } else { w1 = load_source(line_start); }
    var w2 = w1;
    var w3 = w1;
    for (var j = 0u; j < length; j++) {
        let i = line_start + j * stride;
        var sample: vec3<f32>;
        if vertical { sample = load_scratch(i); } else { sample = load_source(i); }
        let w = a * sample + b1 * w1 + b2 * w2 + b3 * w3;
        store_scratch(i, w);
        w3 = w2;
        w2 = w1;
        w1 = w;
    }

    w2 = w1;
    w3 = w1;
    for (var j = length; j > 0u; j--) {
        let i = line_start + (j - 1u) * stride;
        let w = a * load_scratch(i) + b1 * w1 + b2 * w2 + b3 * w3;
        if vertical { store_blurred(i, w); } else { store_scratch(i, w); }
        w3 = w2;
        w2 = w1;
        w1 = w;
    }
}
