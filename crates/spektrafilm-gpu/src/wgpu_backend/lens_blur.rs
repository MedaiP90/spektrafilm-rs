//! Lens blur stage of the film chain.

use super::WgpuBackend;
use super::gaussian_blur::{BlurBuffers, SeparableBlur};

pub(super) struct SimpleBlurState {
    dst: wgpu::Buffer,
    blur: SeparableBlur,
    n_bytes: u64,
}

pub(super) fn build_simple_blur_state(
    device: &wgpu::Device,
    sigma: f32,
    width: u32,
    height: u32,
    src: &wgpu::Buffer,
    mid: &wgpu::Buffer,
    label: &str,
    backend: &WgpuBackend,
) -> SimpleBlurState {
    let n_bytes = (width as u64) * (height as u64) * 3 * 4;
    let dst = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("{label}_blur_dst")),
        size: n_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let buffers = BlurBuffers {
        source: src,
        scratch: mid,
        output: &dst,
    };
    let blur = backend.separable_blur(label, sigma, (width, height), &buffers);

    SimpleBlurState { dst, blur, n_bytes }
}

impl SimpleBlurState {
    pub(super) fn encode_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dst_main: &wgpu::Buffer,
    ) {
        self.blur.encode(encoder);
        encoder.copy_buffer_to_buffer(&self.dst, 0, dst_main, 0, self.n_bytes);
    }
}
