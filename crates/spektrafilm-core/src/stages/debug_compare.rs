/// Debug comparison: trace intermediate values against Python reference.
#[cfg(test)]
mod tests {
    use crate::profile;
    use spektrafilm_math::colorspace::ColorSpace;
    use spektrafilm_math::spectral;
    use std::path::Path;

    fn data_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data")
    }

    /// Stage-by-stage parity against upstream 0.3.4 on a 1x1 linear 0.184
    /// pixel at default settings (CAT16, input gamut `xy` baked into the
    /// LUT, model-evaluated print curves), stochastic/spatial effects off.
    /// Reference values are the upstream pipeline taps (`log_e_film`,
    /// `cmy_film`, `log_e_print`, `cmy_print`) dumped from `origin/main`.
    /// When full-chain parity breaks, this pinpoints the diverging stage.
    /// Note the final scan here bypasses output gamut compression (identity),
    /// so there is no `rgb_out` assertion — the full-chain test covers it.
    #[test]
    fn full_pipeline_parity_1x1_linear_184() {
        use crate::params::RuntimeParams;
        use crate::pipeline::Pipeline;
        use spektrafilm_math::image::ImageBuf;
        use spektrafilm_math::precision::from_f64;

        let dir = data_dir();
        let film = profile::load_profile_by_name(&dir, "kodak_portra_400").unwrap();
        let print = profile::load_profile_by_name(&dir, "kodak_portra_endura").unwrap();

        let mut params = RuntimeParams::default();
        params.camera.auto_exposure = false;
        params.film_render.grain.active = false;
        params.film_render.halation.active = false;
        params.film_render.dir_couplers.active = false;
        params.io.input_color_space = "sRGB".to_string();
        params.io.input_cctf_decoding = false;
        params.io.output_cctf_encoding = false; // keep linear for parity

        // Stage outputs accumulate f32 Scalar rounding; the f64 build
        // tracks the Python taps tightly.
        #[cfg(feature = "precision-f64")]
        const TOL: f64 = 1e-6;
        #[cfg(not(feature = "precision-f64"))]
        const TOL: f64 = 3e-3;

        let check = |stage: &str, got: [spektrafilm_math::precision::Scalar; 3], want: [f64; 3]| {
            for c in 0..3 {
                let g = got[c] as f64;
                assert!(
                    (g - want[c]).abs() < TOL,
                    "{stage} ch {c}: {g} vs {} (diff {:.3e})",
                    want[c],
                    (g - want[c]).abs()
                );
            }
        };

        let backend = spektrafilm_gpu::cpu_backend::CpuBackend;
        let pipeline = Pipeline::new_with_spectral(film, print, params, &dir).unwrap();

        let img = ImageBuf::from_data(
            1,
            1,
            vec![from_f64(spektrafilm_math::spectral::MID_GRAY); 3],
        );
        let log_raw = crate::stages::filming::expose(
            &img,
            &crate::stages::filming::ExposeInputs {
                params: pipeline.params(),
                tc_lut: pipeline.tc_lut(),
                mallett_core: None,
                front_illuminant: &spectral::ILLUMINANT_D55,
                input_color_space: ColorSpace::Srgb,
                exposure_correction: 1.0,
            },
            &backend,
        );
        check(
            "log_e_film",
            log_raw.get(0, 0),
            [
                0.0055470069132583094,
                -0.0046291033978263334,
                -0.037191809233513652,
            ],
        );

        let density_cmy =
            crate::stages::filming::develop(&log_raw, pipeline.film(), pipeline.params(), &backend);
        check(
            "cmy_film",
            density_cmy.get(0, 0),
            [
                0.68987884029422741,
                0.70272493086202847,
                0.84508598425873571,
            ],
        );

        let enlarger = &pipeline.params().enlarger;
        let print_illuminant = crate::enlarger::enlarger_filtered_illuminant_f64(
            &enlarger.illuminant,
            enlarger.c_filter_neutral as f64,
            enlarger.m_filter_neutral as f64,
            enlarger.y_filter_neutral as f64,
        )
        .unwrap();
        let log_raw_print = crate::stages::printing::expose_calibrated(
            &density_cmy,
            &crate::stages::printing::PrintInputs {
                film: pipeline.film(),
                print: pipeline.print(),
                params: pipeline.params(),
                print_illuminant: &print_illuminant,
                exposure_factor: pipeline.print_exposure_factor(),
                preflash: pipeline.preflash_raw(),
                exposure_correction: 1.0,
            },
            &backend,
        );
        check(
            "log_e_print",
            log_raw_print.get(0, 0),
            [
                -0.0058943653645049067,
                0.0016183559749744021,
                0.0019890502790478998,
            ],
        );

        let density_print = crate::stages::printing::develop(
            &log_raw_print,
            pipeline.print(),
            pipeline.params(),
            &backend,
        );
        check(
            "cmy_print",
            density_print.get(0, 0),
            [
                0.64189250593682268,
                0.54211141885697389,
                0.52002829327970834,
            ],
        );
    }
}
