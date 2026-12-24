//! The full film chain on the GPU, with one upload and one readback.

use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::spectral::N_WAVELENGTHS;

use super::{
    CudaBackend, check_length, checked_pixel_count, f32_to_scalars, flatten_curves_f32,
    is_uniform_grid, launch_kernel, matrix_f32, sanitize_spectral_inputs, scalars_to_f32,
};
use crate::{FilmChainParams, FrontPass, SpectralDensity};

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
    pub(super) fn run_film_chain_resident(
        &self,
        p: &FilmChainParams<'_>,
    ) -> Result<Option<ImageBuf>, Box<dyn std::error::Error + Send + Sync>> {
        let image = p.image;
        let n_pixels = checked_pixel_count(image)?;
        let input_f32 = scalars_to_f32(&image.data);
        let mut buffers = ChainBuffers {
            buf_a: self.stream.clone_htod(input_f32.as_ref())?,
            buf_b: self.alloc_f32(n_pixels as usize * 3)?,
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

        let out = self.stream.clone_dtoh(&buffers.buf_b)?;
        Ok(Some(ImageBuf::from_data(
            image.width,
            image.height,
            f32_to_scalars(out),
        )))
    }

    /// Camera stage: buf_a (rgb in) → buf_b (log film exposure). The optional
    /// passes follow the CPU filming order.
    fn run_exposure(
        &self,
        buffers: &mut ChainBuffers,
        p: &FilmChainParams<'_>,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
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
    fn run_front_pass(
        &self,
        buffers: &mut ChainBuffers,
        front: &FrontPass<'_>,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let n_pixels = buffers.n_pixels;
        match front {
            FrontPass::Hanatos2025 {
                tc_lut,
                rgb_to_adapted_xyz,
            } => {
                check_length("tc_lut", tc_lut.data.len(), tc_lut.size * tc_lut.size * 3)?;
                let matrix = matrix_f32(rgb_to_adapted_xyz);
                let tc_lut_f32: Vec<f32> = tc_lut.data.iter().map(|&v| v as f32).collect();
                let matrix_dev = self.stream.clone_htod(&matrix)?;
                let tc_lut_dev = self.stream.clone_htod(&tc_lut_f32)?;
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
    fn run_development(
        &self,
        buffers: &mut ChainBuffers,
        p: &FilmChainParams<'_>,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        self.run_density_curves_device(
            buffers,
            p.film_log_exposure,
            p.film_density_curves_normalized,
            p.film_gamma,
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
    fn run_printing(
        &self,
        buffers: &mut ChainBuffers,
        p: &FilmChainParams<'_>,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        self.run_print_exposure_device(buffers, p)?;

        let (width, height, n_pixels) = (buffers.width, buffers.height, buffers.n_pixels);
        if let Some(dp) = p.enlarger_diffusion.as_ref() {
            let print_exposure_scale = p.print_exposure_scale as f32;
            self.log_to_linear_scaled_device(&mut buffers.buf_b, n_pixels, print_exposure_scale)?;
            self.run_diffusion_device(&mut buffers.buf_b, width, height, dp)?;
            self.linear_to_log10_outer_device(&mut buffers.buf_b, n_pixels)?;
        }

        self.run_density_curves_device(
            buffers,
            p.print_log_exposure,
            p.print_density_curves,
            p.print_gamma,
        )
    }

    /// Spectral integration of the film light: buf_a (film density) → buf_b
    /// (log print exposure).
    fn run_print_exposure_device(
        &self,
        buffers: &mut ChainBuffers,
        p: &FilmChainParams<'_>,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let n_pixels = buffers.n_pixels;
        let n_wl = p.film_channel_density.len();
        check_length("print_illuminant", p.print_illuminant.len(), n_wl)?;
        check_length("print_sensitivity", p.print_sensitivity.len(), n_wl)?;
        let (mut film_cd, mut film_bd) =
            sanitize_spectral_inputs(p.film_channel_density, p.film_base_density, n_wl);
        film_bd.resize(n_wl, 0.0);
        film_cd.resize(n_wl * 3, 0.0);
        let print_illu_f32: Vec<f32> = p.print_illuminant.iter().map(|&v| v as f32).collect();
        let print_sens_f32 = flatten_curves_f32(p.print_sensitivity);
        let film_cd_dev = self.stream.clone_htod(&film_cd)?;
        let film_bd_dev = self.stream.clone_htod(&film_bd)?;
        let print_illu_dev = self.stream.clone_htod(&print_illu_f32)?;
        let print_sens_dev = self.stream.clone_htod(&print_sens_f32)?;
        let print_n_wl = n_wl as u32;
        // The diffusion filter applies the scale later, on the linear exposure.
        let scale_after_diffusion =
            p.enlarger_diffusion.is_some() && p.print_exposure_scale as f32 != 0.0;
        let print_norm = if scale_after_diffusion {
            (p.print_normalization_factor / p.print_exposure_scale) as f32
        } else {
            p.print_normalization_factor as f32
        };
        let preflash_r = p.preflash[0] as f32;
        let preflash_g = p.preflash[1] as f32;
        let preflash_b = p.preflash[2] as f32;
        let mut launch = self.stream.launch_builder(&self.print_kernel);
        launch
            .arg(&buffers.buf_a)
            .arg(&n_pixels)
            .arg(&print_n_wl)
            .arg(&print_norm)
            .arg(&preflash_r)
            .arg(&preflash_g)
            .arg(&preflash_b)
            .arg(&film_cd_dev)
            .arg(&film_bd_dev)
            .arg(&print_illu_dev)
            .arg(&print_sens_dev)
            .arg(&mut buffers.buf_b);
        launch_kernel(&mut launch, LaunchConfig::for_num_elems(n_pixels))?;
        Ok(())
    }

    /// Scanner stage: buf_a (density) → buf_b (linear rgb). The optional passes
    /// follow the CPU scanning order.
    fn run_scanning(
        &self,
        buffers: &mut ChainBuffers,
        p: &FilmChainParams<'_>,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        self.run_scan_device(buffers, p)?;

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

    /// Spectral integration of the viewing light: buf_a (density) → buf_b (rgb).
    fn run_scan_device(
        &self,
        buffers: &mut ChainBuffers,
        p: &FilmChainParams<'_>,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let n_pixels = buffers.n_pixels;
        let medium = if p.scan_film {
            SpectralDensity {
                channels: p.film_channel_density,
                base: p.film_base_density,
            }
        } else {
            SpectralDensity {
                channels: p.print_channel_density,
                base: p.print_base_density,
            }
        };
        let n_wl = medium.channels.len();
        check_length("viewing_illuminant", p.viewing_illuminant.len(), n_wl)?;
        check_length("color matching functions", N_WAVELENGTHS, n_wl)?;
        let (mut scan_cd, mut scan_bd) =
            sanitize_spectral_inputs(medium.channels, medium.base, n_wl);
        scan_bd.resize(n_wl, 0.0);
        scan_cd.resize(n_wl * 3, 0.0);
        let view_illu_f32: Vec<f32> = p.viewing_illuminant.iter().map(|&v| v as f32).collect();
        let scan_matrix = matrix_f32(p.scan_xyz_to_rgb);
        let scan_cd_dev = self.stream.clone_htod(&scan_cd)?;
        let scan_bd_dev = self.stream.clone_htod(&scan_bd)?;
        let view_illu_dev = self.stream.clone_htod(&view_illu_f32)?;
        let scan_matrix_dev = self.stream.clone_htod(&scan_matrix)?;
        let cmf_x_dev = self.stream.clone_htod(&spektrafilm_math::spectral::CMF_X)?;
        let cmf_y_dev = self.stream.clone_htod(&spektrafilm_math::spectral::CMF_Y)?;
        let cmf_z_dev = self.stream.clone_htod(&spektrafilm_math::spectral::CMF_Z)?;
        let scan_n_wl = n_wl as u32;
        let scan_norm = p.scan_normalization as f32;
        let (bw_m, bw_q, bw_enable) = match p.bw_xyz_remap {
            Some((m, q)) => (m as f32, q as f32, 1u32),
            None => (1.0f32, 0.0f32, 0u32),
        };
        // The gamut compression needs the values outside [0, 1].
        let skip_clamp = u32::from(p.gamut.is_some());
        let mut launch = self.stream.launch_builder(&self.scan_kernel);
        launch
            .arg(&buffers.buf_a)
            .arg(&n_pixels)
            .arg(&scan_n_wl)
            .arg(&scan_norm)
            .arg(&scan_matrix_dev)
            .arg(&bw_m)
            .arg(&bw_q)
            .arg(&bw_enable)
            .arg(&skip_clamp)
            .arg(&scan_cd_dev)
            .arg(&scan_bd_dev)
            .arg(&view_illu_dev)
            .arg(&cmf_x_dev)
            .arg(&cmf_y_dev)
            .arg(&cmf_z_dev)
            .arg(&mut buffers.buf_b);
        launch_kernel(&mut launch, LaunchConfig::for_num_elems(n_pixels))?;
        Ok(())
    }

    /// Interpolate the characteristic curves: buf_b (log exposure) → buf_a (density).
    fn run_density_curves_device(
        &self,
        buffers: &mut ChainBuffers,
        log_exposure: &[f64],
        density_curves: &[[f64; 3]],
        gamma: f64,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let n_pixels = buffers.n_pixels;
        check_length("density_curves", density_curves.len(), log_exposure.len())?;
        let log_exp_f32: Vec<f32> = log_exposure.iter().map(|&v| v as f32).collect();
        let curves_f32 = flatten_curves_f32(density_curves);
        let log_exp_dev = self.stream.clone_htod(&log_exp_f32)?;
        let curves_dev = self.stream.clone_htod(&curves_f32)?;
        let k = log_exposure.len() as u32;
        let uniform = u32::from(is_uniform_grid(log_exposure));
        let gamma_inv = (1.0 / gamma) as f32;
        let mut launch = self.stream.launch_builder(&self.density_kernel);
        launch
            .arg(&buffers.buf_b)
            .arg(&n_pixels)
            .arg(&k)
            .arg(&uniform)
            .arg(&gamma_inv)
            .arg(&log_exp_dev)
            .arg(&curves_dev)
            .arg(&mut buffers.buf_a);
        launch_kernel(&mut launch, LaunchConfig::for_num_elems(n_pixels))?;
        Ok(())
    }

    /// Lens blur in place on buf_b, with buf_a as blur scratch. No-op without a
    /// positive sigma.
    fn run_lens_blur_device(
        &self,
        buffers: &mut ChainBuffers,
        sigma_px: Option<f32>,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let Some(sigma_px) = sigma_px.filter(|&sigma| sigma > 0.0) else {
            return Ok(());
        };
        let mut blurred = self.alloc_f32(buffers.n_pixels as usize * 3)?;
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
