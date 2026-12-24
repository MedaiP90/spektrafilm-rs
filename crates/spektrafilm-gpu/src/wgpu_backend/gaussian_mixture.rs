//! Blur with a sum of Gaussians, with its own widths and weights for each channel.
//!
//! Halation and the DIR couplers use this blur. The filters come from
//! `spektrafilm_math::gaussian`, so the result agrees with the CPU path.

use spektrafilm_math::gaussian::{EXPONENTIAL_GAUSSIAN_FIT, GaussianFilter, RecursiveCoefficients};
use spektrafilm_math::precision::to_f32;

use super::WgpuBackend;
use super::chain_images::ChainImages;
use super::compute_pass::{ComputePass, vec4};

/// Workgroup size of `recursive_gaussian_blur.wgsl`, in image lines.
const LINES_PER_WORKGROUP: u32 = 64;

/// One Gaussian of a mixture. The arrays have one value for each channel.
pub(super) struct GaussianComponent {
    pub(super) sigma_px: [f32; 3],
    pub(super) weight: [f32; 3],
}

/// A Gaussian core plus an exponential tail, as in `exponential_filter_channel`.
pub(super) fn core_and_tail(
    core_px: [f32; 3],
    tail_px: [f32; 3],
    tail_weight: [f32; 3],
) -> Vec<GaussianComponent> {
    let core = GaussianComponent {
        sigma_px: core_px,
        weight: tail_weight.map(|weight| 1.0 - weight),
    };
    let tail = EXPONENTIAL_GAUSSIAN_FIT
        .iter()
        .map(|(amplitude, sigma_ratio)| GaussianComponent {
            sigma_px: tail_px.map(|decay| decay * *sigma_ratio as f32),
            weight: tail_weight.map(|weight| weight * *amplitude as f32),
        });
    std::iter::once(core).chain(tail).collect()
}

/// Buffers of one mixture blur. All have the size of the full image.
#[derive(Clone, Copy)]
pub(super) struct MixtureBuffers<'a> {
    pub(super) source: &'a wgpu::Buffer,
    /// Receives the intermediate results. Its content is lost.
    pub(super) scratch: &'a wgpu::Buffer,
    /// Receives the sum of the blurred images.
    pub(super) blurred: &'a wgpu::Buffer,
}

/// Factors of `target = keep * target + gain * blurred`, for each channel.
pub(super) struct Blend {
    pub(super) keep: [f32; 3],
    pub(super) gain: [f32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct KernelBlurParams {
    width: u32,
    height: u32,
    radius: u32,
    vertical: u32,
    accumulate: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct BlendParams {
    n_pixels: u32,
    _pad: [u32; 3],
    keep: [f32; 4],
    gain: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct RecursiveBlurParams {
    width: u32,
    height: u32,
    vertical: u32,
    accumulate: u32,
    a: [f32; 4],
    b1: [f32; 4],
    b2: [f32; 4],
    b3: [f32; 4],
    weight: [f32; 4],
}

/// The channels of one Gaussian, divided by the filter that they use. A channel
/// that is absent has the weight 0 in the passes of that filter.
struct ChannelFilters {
    kernels: [Option<Vec<f32>>; 3],
    recursive: [Option<RecursiveCoefficients>; 3],
}

impl ChannelFilters {
    fn new(component: &GaussianComponent) -> Self {
        let mut filters = Self {
            kernels: [const { None }; 3],
            recursive: [None; 3],
        };
        for channel in 0..3 {
            if component.weight[channel] == 0.0 {
                continue;
            }
            match GaussianFilter::for_sigma(component.sigma_px[channel]) {
                GaussianFilter::Kernel(kernel) => {
                    filters.kernels[channel] = Some(kernel.into_iter().map(to_f32).collect());
                }
                GaussianFilter::Recursive(coefficients) => {
                    filters.recursive[channel] = Some(coefficients);
                }
            }
        }
        filters
    }
}

/// Put the kernels in the `vec4` layout of the shader, multiplied by `weight`.
/// Zeros pad the shorter kernels on both sides.
fn weighted_kernel(kernels: &[Option<Vec<f32>>; 3], weight: [f32; 3]) -> Vec<[f32; 4]> {
    let length = kernels.iter().flatten().map(Vec::len).max().unwrap_or(1);
    let mut texels = vec![[0.0; 4]; length];
    for (channel, kernel) in kernels.iter().enumerate() {
        let Some(kernel) = kernel else { continue };
        let padding = (length - kernel.len()) / 2;
        for (texel, value) in texels[padding..].iter_mut().zip(kernel) {
            texel[channel] = value * weight[channel];
        }
    }
    texels
}

impl WgpuBackend {
    /// Blur `buffers.source` with each component and write the sum to `buffers.blurred`.
    pub(super) fn encode_gaussian_mixture(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        images: &ChainImages,
        buffers: MixtureBuffers<'_>,
        components: &[GaussianComponent],
    ) {
        // The first blur overwrites the old content of `blurred`.
        let mut accumulate = false;
        for component in components {
            let filters = ChannelFilters::new(component);
            if filters.kernels.iter().any(Option::is_some) {
                let (kernels, weight) = (&filters.kernels, component.weight);
                self.encode_kernel_blur(encoder, images, buffers, kernels, weight, accumulate);
                accumulate = true;
            }
            if filters.recursive.iter().any(Option::is_some) {
                let (recursive, weight) = (&filters.recursive, component.weight);
                self.encode_recursive_blur(encoder, images, buffers, recursive, weight, accumulate);
                accumulate = true;
            }
        }
    }

    fn encode_kernel_blur(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        images: &ChainImages,
        buffers: MixtureBuffers<'_>,
        kernels: &[Option<Vec<f32>>; 3],
        weight: [f32; 3],
        accumulate: bool,
    ) {
        let mut encode_axis = |vertical, accumulate, kernel: &[[f32; 4]], input, output| {
            let params = KernelBlurParams {
                width: images.width,
                height: images.height,
                radius: (kernel.len() / 2) as u32,
                vertical,
                accumulate,
                _pad: [0; 3],
            };
            ComputePass {
                label: "mixture_kernel_blur",
                shader: include_str!(
                    "../../../spektrafilm-shaders/wgsl/gaussian_mixture_blur.wgsl"
                ),
                params: &self.uniform_buffer("mixture_kernel_params", &params),
                inputs: &[
                    input,
                    &self.storage_buffer("mixture_kernel", kernel.as_flattened()),
                ],
                outputs: &[output],
                workgroups: images.tile_workgroups(),
            }
            .encode(self, encoder);
        };
        let horizontal = weighted_kernel(kernels, [1.0; 3]);
        let vertical = weighted_kernel(kernels, weight);
        encode_axis(0, 0, &horizontal, buffers.source, buffers.scratch);
        encode_axis(
            1,
            u32::from(accumulate),
            &vertical,
            buffers.scratch,
            buffers.blurred,
        );
    }

    fn encode_recursive_blur(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        images: &ChainImages,
        buffers: MixtureBuffers<'_>,
        coefficients: &[Option<RecursiveCoefficients>; 3],
        weight: [f32; 3],
        accumulate: bool,
    ) {
        let mut params = RecursiveBlurParams {
            width: images.width,
            height: images.height,
            vertical: 0,
            accumulate: u32::from(accumulate),
            a: [0.0; 4],
            b1: [0.0; 4],
            b2: [0.0; 4],
            b3: [0.0; 4],
            weight: [0.0; 4],
        };
        for (channel, coefficients) in coefficients.iter().enumerate() {
            let Some(coefficients) = coefficients else {
                continue;
            };
            let [b1, b2, b3] = [coefficients.b1, coefficients.b2, coefficients.b3].map(to_f32);
            // Calculated again in f32, so that a constant image keeps its value.
            params.a[channel] = 1.0 - b1 - b2 - b3;
            params.b1[channel] = b1;
            params.b2[channel] = b2;
            params.b3[channel] = b3;
            params.weight[channel] = weight[channel];
        }
        for (vertical, line_count) in [(0, images.height), (1, images.width)] {
            params.vertical = vertical;
            ComputePass {
                label: "mixture_recursive_blur",
                shader: include_str!(
                    "../../../spektrafilm-shaders/wgsl/recursive_gaussian_blur.wgsl"
                ),
                params: &self.uniform_buffer("mixture_recursive_params", &params),
                inputs: &[buffers.source],
                outputs: &[buffers.scratch, buffers.blurred],
                workgroups: (line_count.div_ceil(LINES_PER_WORKGROUP), 1),
            }
            .encode(self, encoder);
        }
    }

    /// Encode `target = keep * target + gain * source` for each channel.
    pub(super) fn encode_blend(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        n_pixels: u32,
        source: &wgpu::Buffer,
        target: &wgpu::Buffer,
        blend: &Blend,
    ) {
        let params = BlendParams {
            n_pixels,
            _pad: [0; 3],
            keep: vec4(blend.keep),
            gain: vec4(blend.gain),
        };
        ComputePass {
            label: "blend",
            shader: include_str!("../../../spektrafilm-shaders/wgsl/blend_per_channel.wgsl"),
            params: &self.uniform_buffer("blend_params", &params),
            inputs: &[source],
            outputs: &[target],
            workgroups: self.item_workgroups(n_pixels),
        }
        .encode(self, encoder);
    }
}
