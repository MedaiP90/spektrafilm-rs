//! Separable Gaussian blur, for the stages of the film chain and as a single operation.

use spektrafilm_math::image::ImageBuf;

use super::compute_pass::{ComputePass, tile_workgroups};
use super::{GpuError, WgpuBackend, f32_to_scalars, image_bytes, scalars_to_f32};

/// FIR Gaussian-blur half-width `ceil(3σ)`, hard-capped so a pathological σ
/// can never build a multi-thousand-tap kernel that hangs the GPU (a
/// monster kernel froze the display once). Callers that need a blur wider
/// than this must downsample first (the diffusion filter does). 256 → at
/// most a 513-tap separable kernel. Halation and the DIR couplers do not have
/// this limit, because they use the recursive filter for a large σ.
const MAX_BLUR_RADIUS: u32 = 256;

/// The standard deviation of a blur that changes nothing in 32-bit precision. A
/// smaller value would divide by zero in the kernel.
const MIN_BLUR_SIGMA: f32 = 0.01;

/// Kernel of `gaussian_blur_h.wgsl` and `gaussian_blur_v.wgsl`, with a sum of 1.
/// It has `2 * radius + 1` values.
fn gaussian_kernel(sigma: f32, radius: u32) -> Vec<f32> {
    let two_sigma_sq = 2.0 * f64::from(sigma) * f64::from(sigma);
    let radius = radius as i32;
    let kernel: Vec<f64> = (-radius..=radius)
        .map(|offset| {
            let x = f64::from(offset);
            (-x * x / two_sigma_sq).exp()
        })
        .collect();
    let sum: f64 = kernel.iter().sum();
    kernel.into_iter().map(|v| (v / sum) as f32).collect()
}

/// A blur with a horizontal pass and a vertical pass. `output` can be the same
/// buffer as `source`, because each pass uses only two of the three buffers.
pub(super) struct SeparableBlur<'a> {
    /// Name of the passes in GPU debug tools.
    pub(super) label: &'a str,
    pub(super) sigma: f32,
    pub(super) size: (u32, u32),
    pub(super) source: &'a wgpu::Buffer,
    /// Receives the horizontal pass. Its content is lost.
    pub(super) scratch: &'a wgpu::Buffer,
    pub(super) output: &'a wgpu::Buffer,
}

impl SeparableBlur<'_> {
    pub(super) fn encode(&self, backend: &WgpuBackend, encoder: &mut wgpu::CommandEncoder) {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct BlurParams {
            width: u32,
            height: u32,
            radius: u32,
            _pad: u32,
        }
        let sigma = self.sigma.max(MIN_BLUR_SIGMA);
        let radius = ((3.0 * sigma).ceil() as u32).min(MAX_BLUR_RADIUS);
        let (width, height) = self.size;
        let params = BlurParams {
            width,
            height,
            radius,
            _pad: 0,
        };
        let params = backend.uniform_buffer("blur_params", &params);
        let kernel = backend.storage_buffer("blur_kernel", &gaussian_kernel(sigma, radius));

        let horizontal = include_str!("../../../spektrafilm-shaders/wgsl/gaussian_blur_h.wgsl");
        let vertical = include_str!("../../../spektrafilm-shaders/wgsl/gaussian_blur_v.wgsl");
        for (shader, input, output) in [
            (horizontal, self.source, self.scratch),
            (vertical, self.scratch, self.output),
        ] {
            ComputePass {
                label: self.label,
                shader,
                params: &params,
                inputs: &[input, &kernel],
                outputs: &[output],
                workgroups: tile_workgroups(self.size),
            }
            .encode(backend, encoder);
        }
    }
}

impl WgpuBackend {
    /// Blur `img` with one sigma. See [`WgpuBackend::gaussian_blur_multi_gpu`].
    pub fn gaussian_blur_gpu(&self, img: &ImageBuf, sigma: f32) -> Result<ImageBuf, GpuError> {
        Ok(self.gaussian_blur_multi_gpu(img, &[sigma])?.remove(0))
    }

    /// Blur `img` with every sigma in `sigmas`, all within a single command
    /// buffer. One upload, N pairs of H/V dispatches, one submit, one
    /// readback that fans out into N output `ImageBuf`s.
    ///
    /// Used by halation (multi-bounce blurs of the same source) and any
    /// caller that needs the same input at several radii.
    pub fn gaussian_blur_multi_gpu(
        &self,
        img: &ImageBuf,
        sigmas: &[f32],
    ) -> Result<Vec<ImageBuf>, GpuError> {
        assert!(!sigmas.is_empty(), "gaussian_blur_multi_gpu: empty sigmas");
        let img_bytes = image_bytes(img);
        self.check_buffer_size(img_bytes)?;
        let errors_before = self.begin_operation()?;

        let source = self.scratch_buffer("blur_source", img_bytes);
        let input = scalars_to_f32(&img.data);
        self.queue
            .write_buffer(&source, 0, bytemuck::cast_slice(&input));
        // All blurs share these two buffers, because wgpu inserts a barrier
        // between compute passes.
        let scratch = self.scratch_buffer("blur_scratch", img_bytes);
        let output = self.scratch_buffer("blur_output", img_bytes);

        let mut encoder = self.device.create_command_encoder(&Default::default());
        // One readback buffer per sigma — wgpu caps a single buffer at
        // ~256 MB on Metal, so a 4×6 MP combined readback would overflow.
        // Per-sigma buffers stay well under the cap (72 MB at 6 MP).
        let readbacks: Vec<_> = sigmas
            .iter()
            .map(|&sigma| {
                SeparableBlur {
                    label: "blur",
                    sigma,
                    size: (img.width, img.height),
                    source: &source,
                    scratch: &scratch,
                    output: &output,
                }
                .encode(self, &mut encoder);
                let readback = self.readback_buffer(img_bytes);
                encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, img_bytes);
                readback
            })
            .collect();
        self.queue.submit(Some(encoder.finish()));

        let blurred = self.read_back(&readbacks.iter().collect::<Vec<_>>(), errors_before)?;
        Ok(blurred
            .into_iter()
            .map(|data| ImageBuf::from_data(img.width, img.height, f32_to_scalars(data)))
            .collect())
    }
}
