//! Separable Gaussian blur, for the stages of the film chain and as a single operation.

use spektrafilm_math::image::ImageBuf;

use super::compute_pass::{ComputePass, tile_workgroups};
use super::{GpuError, WgpuBackend, image_bytes};
use crate::gpu_data::{blur_kernel, f32_to_scalars, scalars_to_f32};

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
        let (radius, weights) = blur_kernel(self.sigma);
        let (width, height) = self.size;
        let params = BlurParams {
            width,
            height,
            radius,
            _pad: 0,
        };
        let params = backend.uniform_buffer("blur_params", &params);
        let kernel = backend.storage_buffer("blur_kernel", &weights);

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
