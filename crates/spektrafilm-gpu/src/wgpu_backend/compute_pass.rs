//! One compute pass: a shader, its buffers, and its dispatch size.

use super::WgpuBackend;

/// Workgroup size on each axis of the shaders that process an image in tiles.
pub(super) const TILE_SIZE: u32 = 16;

/// Uniform buffer of the shaders that need only the number of items. WGSL
/// aligns the padding of these shaders to 32 bytes.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct CountParams {
    count: u32,
    _pad: [u32; 7],
}

impl CountParams {
    pub(super) fn new(count: u32) -> Self {
        Self {
            count,
            _pad: [0; 7],
        }
    }
}

/// Pad the values of the three channels to the `vec4` layout of a uniform buffer.
pub(super) fn vec4([r, g, b]: [f32; 3]) -> [f32; 4] {
    [r, g, b, 0.0]
}

/// Dispatch size of the shaders that process an image in tiles.
pub(super) fn tile_workgroups((width, height): (u32, u32)) -> (u32, u32) {
    (width.div_ceil(TILE_SIZE), height.div_ceil(TILE_SIZE))
}

/// A shader binds, in this order, `params`, the read-only `inputs`, and the
/// read-write `outputs`.
pub(super) struct ComputePass<'a> {
    /// Name of the pass in GPU debug tools.
    pub(super) label: &'a str,
    pub(super) shader: &'static str,
    pub(super) params: &'a wgpu::Buffer,
    pub(super) inputs: &'a [&'a wgpu::Buffer],
    pub(super) outputs: &'a [&'a wgpu::Buffer],
    pub(super) workgroups: (u32, u32),
}

impl ComputePass<'_> {
    /// The encoder keeps the buffers alive until the GPU completes the work.
    pub(super) fn encode(&self, backend: &WgpuBackend, encoder: &mut wgpu::CommandEncoder) {
        let mut binding_types = vec![wgpu::BufferBindingType::Uniform];
        for (buffers, read_only) in [(self.inputs, true), (self.outputs, false)] {
            let binding_type = wgpu::BufferBindingType::Storage { read_only };
            binding_types.resize(binding_types.len() + buffers.len(), binding_type);
        }
        let pipeline = backend.cached_pipeline(self.shader, &binding_types);

        let buffers = [&[self.params], self.inputs, self.outputs].concat();
        let entries: Vec<_> = (0..)
            .zip(buffers)
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind_group = backend
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(self.label),
                layout: &pipeline.layout,
                entries: &entries,
            });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(self.label),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        let (x, y) = self.workgroups;
        pass.dispatch_workgroups(x, y, 1);
    }
}

impl WgpuBackend {
    /// Dispatch size of the shaders that process `items` one after the other.
    pub(super) fn item_workgroups(&self, items: u32) -> (u32, u32) {
        (items.div_ceil(self.workgroup_size), 1)
    }
}
