//! The full film chain on the GPU, with one upload and one readback.

use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use spektrafilm_math::image::ImageBuf;

use super::{
    CudaBackend, CudaResult, check_length, checked_pixel_count, launch_kernel, matrix_f32,
};
use crate::gpu_data::{narrow_to_f32, scalars_to_f32};
use crate::{FilmChainParams, FrontPass};

/// The two image buffers of the chain. Each pass reads one and writes the other.
struct ChainBuffers {
    buf_a: CudaSlice<f32>,
    buf_b: CudaSlice<f32>,
    width: u32,
    height: u32,
    n_pixels: u32,
}

impl CudaBackend {
    /// GPU-resident pipeline, in the order of the CPU stages: exposure,
    /// development, printing (not for a film scan), and scanning.
    pub(super) fn run_film_chain_resident(&self, p: &FilmChainParams<'_>) -> CudaResult<ImageBuf> {
        let image = p.image;
        let n_pixels = checked_pixel_count(image)?;
        let input_f32 = scalars_to_f32(&image.data);
        let mut buffers = ChainBuffers {
            buf_a: self.stream.clone_htod(input_f32.as_ref())?,
            buf_b: self.alloc_image(n_pixels)?,
            width: image.width,
            height: image.height,
            n_pixels,
        };

        self.run_exposure(&mut buffers, p)?;
        self.run_development(&mut buffers, p)?;
        if !p.scan_film {
            self.run_printing(&mut buffers, p)?;
        }
        self.run_scanning(&mut buffers, p)?;
        self.run_post_scan_device(&mut buffers.buf_b, n_pixels, p.output_cctf_encoding)?;

        self.read_image(image, &buffers.buf_b)
    }

    /// Camera stage: buf_a (rgb in) → buf_b (log film exposure). The optional
    /// passes follow the CPU filming order.
    fn run_exposure(&self, buffers: &mut ChainBuffers, p: &FilmChainParams<'_>) -> CudaResult {
        self.run_front_pass(buffers, &p.front)?;

        let (width, height, n_pixels) = (buffers.width, buffers.height, buffers.n_pixels);
        if let Some(hp) = p.highlight_boost.as_ref() {
            self.run_highlight_boost_device(&mut buffers.buf_b, n_pixels, hp)?;
        }
        if let Some(dp) = p.diffusion.as_ref() {
            self.run_diffusion_device(&mut buffers.buf_b, width, height, dp)?;
        }
        self.run_lens_blur_device(buffers, p.camera_lens_blur_px)?;
        if let Some(hp) = p.halation.as_ref() {
            self.run_halation_device(&mut buffers.buf_b, &mut buffers.buf_a, width, height, hp)?;
        }

        let mut launch = self.stream.launch_builder(&self.log10_kernel);
        launch.arg(&mut buffers.buf_b).arg(&n_pixels);
        launch_kernel(&mut launch, LaunchConfig::for_num_elems(n_pixels))?;
        Ok(())
    }

    /// RGB → film raw exposure with the active upsampler: buf_a → buf_b.
    fn run_front_pass(&self, buffers: &mut ChainBuffers, front: &FrontPass<'_>) -> CudaResult {
        let n_pixels = buffers.n_pixels;
        match front {
            FrontPass::Hanatos2025 {
                tc_lut,
                rgb_to_adapted_xyz,
            } => {
                check_length("tc_lut", tc_lut.data.len(), tc_lut.size * tc_lut.size * 3)?;
                let matrix_dev = self.stream.clone_htod(&matrix_f32(rgb_to_adapted_xyz))?;
                let tc_lut_dev = self.stream.clone_htod(&narrow_to_f32(&tc_lut.data))?;
                let lut_size = tc_lut.size as u32;
                let mut launch = self.stream.launch_builder(&self.hanatos_kernel);
                launch
                    .arg(&buffers.buf_a)
                    .arg(&n_pixels)
                    .arg(&lut_size)
                    .arg(&matrix_dev)
                    .arg(&tc_lut_dev)
                    .arg(&mut buffers.buf_b);
                launch_kernel(&mut launch, LaunchConfig::for_num_elems(n_pixels))?;
            }
            FrontPass::Mallett2019 { matrix } => {
                let matrix = matrix_f32(matrix);
                let matrix_dev = self.stream.clone_htod(&matrix)?;
                let mut launch = self.stream.launch_builder(&self.mallett_kernel);
                launch
                    .arg(&buffers.buf_a)
                    .arg(&n_pixels)
                    .arg(&matrix_dev)
                    .arg(&mut buffers.buf_b);
                launch_kernel(&mut launch, LaunchConfig::for_num_elems(n_pixels))?;
            }
        }
        Ok(())
    }

    /// Film development: buf_b (log exposure) → buf_a (density_cmy).
    fn run_development(&self, buffers: &mut ChainBuffers, p: &FilmChainParams<'_>) -> CudaResult {
        self.run_density_curves_device(
            &buffers.buf_b,
            &mut buffers.buf_a,
            buffers.n_pixels,
            &p.film_curves(),
        )?;
        let (width, height) = (buffers.width, buffers.height);
        if let Some(dp) = p.dir_couplers.as_ref() {
            self.run_dir_device(&mut buffers.buf_a, &mut buffers.buf_b, width, height, dp)?;
        }
        if let Some(gp) = p.grain.as_ref() {
            self.run_grain_device(&mut buffers.buf_a, &mut buffers.buf_b, width, height, gp)?;
        }
        Ok(())
    }

    /// Print exposure and development: buf_a (film density) → buf_a (print
    /// density), through buf_b (log print exposure).
    fn run_printing(&self, buffers: &mut ChainBuffers, p: &FilmChainParams<'_>) -> CudaResult {
        self.run_print_exposure_device(
            &buffers.buf_a,
            buffers.n_pixels,
            &p.print_exposure(),
            &mut buffers.buf_b,
        )?;

        let (width, height, n_pixels) = (buffers.width, buffers.height, buffers.n_pixels);
        if let Some(dp) = p.enlarger_diffusion.as_ref() {
            let print_exposure_scale = p.print_exposure_scale as f32;
            self.log_to_linear_scaled_device(&mut buffers.buf_b, n_pixels, print_exposure_scale)?;
            self.run_diffusion_device(&mut buffers.buf_b, width, height, dp)?;
            self.linear_to_log10_outer_device(&mut buffers.buf_b, n_pixels)?;
        }

        self.run_density_curves_device(
            &buffers.buf_b,
            &mut buffers.buf_a,
            buffers.n_pixels,
            &p.print_curves(),
        )
    }

    /// Scanner stage: buf_a (density) → buf_b (linear rgb). The optional passes
    /// follow the CPU scanning order.
    fn run_scanning(&self, buffers: &mut ChainBuffers, p: &FilmChainParams<'_>) -> CudaResult {
        self.run_scan_device(
            &buffers.buf_a,
            buffers.n_pixels,
            &p.scan(),
            &mut buffers.buf_b,
        )?;

        let (width, height, n_pixels) = (buffers.width, buffers.height, buffers.n_pixels);
        if let Some(gp) = p.glare.as_ref() {
            self.run_glare_device(&mut buffers.buf_b, &mut buffers.buf_a, width, height, gp)?;
        }
        if let Some(gp) = p.gamut.as_ref() {
            self.run_gamut_device(&mut buffers.buf_b, n_pixels, gp)?;
        }
        self.run_lens_blur_device(buffers, p.scanner_lens_blur_px)?;
        if let Some(up) = p.unsharp.as_ref() {
            self.run_unsharp_device(&mut buffers.buf_b, &mut buffers.buf_a, width, height, up)?;
        }
        Ok(())
    }

    /// Lens blur in place on buf_b, with buf_a as blur scratch. No-op without a
    /// positive sigma.
    fn run_lens_blur_device(
        &self,
        buffers: &mut ChainBuffers,
        sigma_px: Option<f32>,
    ) -> CudaResult {
        let Some(sigma_px) = sigma_px.filter(|&sigma| sigma > 0.0) else {
            return Ok(());
        };
        let mut blurred = self.alloc_image(buffers.n_pixels)?;
        self.blur_device(
            &buffers.buf_b,
            &mut buffers.buf_a,
            &mut blurred,
            buffers.width,
            buffers.height,
            sigma_px,
        )?;
        buffers.buf_b = blurred;
        Ok(())
    }
}
