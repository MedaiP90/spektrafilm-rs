//! The image buffers of a render, with the upload and the readback.

use spektrafilm_math::image::ImageBuf;

use super::compute_pass::tile_workgroups;
use super::{GpuError, WgpuBackend, image_bytes, pixel_count};
use crate::gpu_data::{f32_to_scalars, scalars_to_f32};

/// The two image buffers that the passes read and write in turn (H*W*3 f32
/// values each). `readback` is `None` when `buf_b` can be mapped directly.
pub(super) struct ChainImages {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) buf_a: wgpu::Buffer,
    pub(super) buf_b: wgpu::Buffer,
    readback: Option<wgpu::Buffer>,
}

impl ChainImages {
    pub(super) fn n_pixels(&self) -> u32 {
        self.width * self.height
    }

    pub(super) fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub(super) fn size_bytes(&self) -> u64 {
        self.buf_b.size()
    }

    pub(super) fn tile_workgroups(&self) -> (u32, u32) {
        tile_workgroups(self.size())
    }
}

impl WgpuBackend {
    /// Upload `image` to `buf_a`, run the passes of `encode_passes`, and read
    /// the result from `buf_b`. There is one submission and one wait.
    pub(super) fn render(
        &self,
        image: &ImageBuf,
        encode_passes: impl FnOnce(&mut wgpu::CommandEncoder, &ChainImages),
    ) -> Result<ImageBuf, GpuError> {
        self.check_buffer_size(image_bytes(image))?;
        self.check_dispatch_size(pixel_count(image))?;
        let errors_before = self.begin_operation()?;
        let start = std::time::Instant::now();
        let images = self.upload_chain_images(image, errors_before)?;

        let mut encoder = self.device.create_command_encoder(&Default::default());
        encode_passes(&mut encoder, &images);
        if let Some(readback) = &images.readback {
            encoder.copy_buffer_to_buffer(&images.buf_b, 0, readback, 0, images.size_bytes());
        }
        // Everything since function entry: CPU-side param prep, buffer
        // creation/uploads, and command encoding.
        let cpu_setup_ms = start.elapsed().as_secs_f32() * 1000.0;
        self.queue.submit(Some(encoder.finish()));

        let map_target = images.readback.as_ref().unwrap_or(&images.buf_b);
        let output = self.read_back(&[map_target], errors_before)?.remove(0);
        let gpu_wait_and_readback_ms = start.elapsed().as_secs_f32() * 1000.0 - cpu_setup_ms;
        tracing::debug!(
            cpu_setup_ms = format!("{cpu_setup_ms:.1}"),
            gpu_wait_and_readback_ms = format!("{gpu_wait_and_readback_ms:.1}"),
            "GPU render timings"
        );
        Ok(ImageBuf::from_data(
            image.width,
            image.height,
            f32_to_scalars(output),
        ))
    }

    fn upload_chain_images(
        &self,
        image: &ImageBuf,
        errors_before: usize,
    ) -> Result<ChainImages, GpuError> {
        // The dominant per-frame cost was the input upload:
        // `queue.write_buffer` stages CPU→GPU through a slow (~0.5 GB/s) blit
        // on unified-memory GPUs. With MAPPABLE_PRIMARY_BUFFERS we create
        // buf_a already mapped (MAP_WRITE) and memcpy the input straight into
        // its (shared) memory — no staging. buf_b gets MAP_READ, so it can be
        // mapped directly for a zero-copy readback.
        let mappable = self
            .device
            .features()
            .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        let (map_write, map_read) = if mappable {
            (wgpu::BufferUsages::MAP_WRITE, wgpu::BufferUsages::MAP_READ)
        } else {
            (wgpu::BufferUsages::empty(), wgpu::BufferUsages::empty())
        };
        let input = scalars_to_f32(&image.data);
        let input: &[u8] = bytemuck::cast_slice(&input);
        let size = input.len() as u64;

        let buf_a = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("img_a"),
            size,
            usage: Self::IMAGE_USAGE | map_write,
            mapped_at_creation: mappable,
        });
        if mappable {
            // The map below panics if wgpu could not create the buffer.
            self.check_errors(errors_before)?;
            buf_a
                .slice(..)
                .get_mapped_range_mut()
                .copy_from_slice(input);
            buf_a.unmap();
        } else {
            self.queue.write_buffer(&buf_a, 0, input);
        }
        Ok(ChainImages {
            width: image.width,
            height: image.height,
            buf_a,
            buf_b: self.create_buffer("img_b", size, Self::IMAGE_USAGE | map_read),
            readback: (!mappable).then(|| self.readback_buffer(size)),
        })
    }
}
