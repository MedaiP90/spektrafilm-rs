//! Scatter and halation stage of the film chain.

use super::WgpuBackend;
use super::chain_images::ChainImages;
use super::gaussian_mixture::{Blend, GaussianComponent, MixtureBuffers, core_and_tail};

impl WgpuBackend {
    /// Scatter and halation in place on buf_b, with buf_a as blur scratch.
    ///
    /// CPU equivalent: `spektrafilm_model::diffusion::apply_halation_um`.
    pub(super) fn encode_halation(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        halation: &crate::HalationGpuParams,
        images: &ChainImages,
    ) {
        let blurred = self.scratch_buffer("halation_blurred", images.size_bytes());
        let buffers = MixtureBuffers {
            source: &images.buf_b,
            scratch: &images.buf_a,
            blurred: &blurred,
        };
        let mut blur_and_blend = |components: &[GaussianComponent], blend: &Blend| {
            self.encode_gaussian_mixture(encoder, images, buffers, components);
            self.encode_blend(encoder, images.n_pixels(), &blurred, &images.buf_b, blend);
        };

        if halation.scatter_amount > 0.0 {
            blur_and_blend(
                &core_and_tail(
                    halation.scatter_core_px,
                    halation.scatter_tail_px,
                    halation.scatter_tail_weight,
                ),
                &Blend {
                    keep: [1.0 - halation.scatter_amount; 3],
                    gain: [halation.scatter_amount; 3],
                },
            );
        }
        let has_halation = halation
            .halation_a_tot
            .iter()
            .any(|strength| *strength > 0.0);
        if halation.halation_n_bounces > 0 && has_halation {
            blur_and_blend(&halation_bounces(halation), &halation_blend(halation));
        }
    }
}

/// One Gaussian for each bounce. The weights decay and have a sum of 1.
fn halation_bounces(halation: &crate::HalationGpuParams) -> Vec<GaussianComponent> {
    let decay: Vec<f32> = (0..halation.halation_n_bounces)
        .map(|bounce| halation.halation_bounce_decay.powi(bounce as i32))
        .collect();
    let decay_sum: f32 = decay.iter().sum();
    (1..)
        .zip(decay)
        .map(|(bounce, weight)| GaussianComponent {
            sigma_px: halation
                .halation_first_sigma_px
                .map(|sigma| sigma * (bounce as f32).sqrt()),
            weight: [weight / decay_sum; 3],
        })
        .collect()
}

/// `image = (image + strength * blurred) / (1 + strength)`, or without the
/// division when the renormalization is off.
fn halation_blend(halation: &crate::HalationGpuParams) -> Blend {
    let strength = halation.halation_a_tot;
    let keep = strength.map(|strength| {
        if halation.halation_renormalize {
            1.0 / (1.0 + strength)
        } else {
            1.0
        }
    });
    // As on the CPU, a channel without a blur width gets no halation.
    let gain = std::array::from_fn(|c| {
        if halation.halation_first_sigma_px[c] > 0.0 {
            strength[c] * keep[c]
        } else {
            0.0
        }
    });
    Blend { keep, gain }
}
