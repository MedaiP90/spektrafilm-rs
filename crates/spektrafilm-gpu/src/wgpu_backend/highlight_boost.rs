//! Highlight boost stage of the film chain.

use super::WgpuBackend;
use super::chain_images::ChainImages;
use super::compute_pass::{ComputePass, CountParams};

/// Values that one workgroup of `max_reduce.wgsl` reduces to one maximum.
const VALUES_PER_MAXIMUM: u32 = 2048;

impl WgpuBackend {
    /// Highlight reconstruction in place on buf_b. The boost curve depends on
    /// the maximum of the image.
    pub(super) fn encode_highlight_boost(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        boost: &crate::HighlightBoostGpuParams,
        images: &ChainImages,
    ) {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct BoostParams {
            n_values: u32,
            boost_ev: f32,
            boost_range: f32,
            protect_ev: f32,
        }
        let n_values = images.n_pixels() * 3;
        let params = BoostParams {
            n_values,
            boost_ev: boost.boost_ev,
            boost_range: boost.boost_range,
            protect_ev: boost.protect_ev,
        };
        let maximum = self.encode_maximum(encoder, &images.buf_b, n_values);
        ComputePass {
            label: "highlight_boost",
            shader: include_str!("../../../spektrafilm-shaders/wgsl/highlight_boost.wgsl"),
            params: &self.uniform_buffer("highlight_boost_params", &params),
            inputs: &[&maximum],
            outputs: &[&images.buf_b],
            workgroups: self.item_workgroups(n_values),
        }
        .encode(self, encoder);
    }

    /// Reduce `values` in steps, until one maximum remains in the returned buffer.
    fn encode_maximum(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        values: &wgpu::Buffer,
        mut n_values: u32,
    ) -> wgpu::Buffer {
        let mut values = values.clone();
        loop {
            let n_maxima = n_values.div_ceil(VALUES_PER_MAXIMUM).max(1);
            let maxima = self.scratch_buffer(
                "highlight_maxima",
                u64::from(n_maxima) * size_of::<f32>() as u64,
            );
            ComputePass {
                label: "highlight_reduce",
                shader: include_str!("../../../spektrafilm-shaders/wgsl/max_reduce.wgsl"),
                params: &self
                    .uniform_buffer("highlight_reduce_params", &CountParams::new(n_values)),
                inputs: &[&values],
                outputs: &[&maxima],
                workgroups: (n_maxima, 1),
            }
            .encode(self, encoder);
            if n_maxima == 1 {
                return maxima;
            }
            values = maxima;
            n_values = n_maxima;
        }
    }
}
