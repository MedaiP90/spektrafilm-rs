//! The preview render: runs the pipeline on a worker thread and keeps the last
//! built pipeline, because the build is slow.

use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{Context, Result};
use eframe::egui;
use rayon::prelude::*;
use spektrafilm_core::params::RuntimeParams;
use spektrafilm_core::pipeline::Pipeline;
use spektrafilm_core::profile;
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::precision::{Scalar, from_f32, to_f32};

use crate::App;
use crate::preview::{PreviewTextureData, make_preview_texture_data, make_texture};

/// One in-flight preview render. The worker owns a Pipeline + the
/// ImageBuf clone and, when it finishes, sends back the output buffer
/// plus the two timings the status bar shows.
pub(super) struct RenderJob {
    rx: mpsc::Receiver<Result<RenderResult>>,
    handle: Option<JoinHandle<()>>,
}

struct RenderResult {
    output: ImageBuf,
    preview: PreviewTextureData,
    input_clone_ms: f32,
    scale_ms: f32,
    pipeline_build_ms: f32,
    render_ms: f32,
    preview_ms: f32,
    worker_total_ms: f32,
}

impl App {
    fn preview_pipeline(
        &mut self,
        film_name: &str,
        print_name: &str,
        params: &RuntimeParams,
    ) -> Result<(Pipeline, f32)> {
        let t = Instant::now();
        let key = preview_pipeline_cache_key(film_name, print_name, params);
        if self.pipeline_cache_key.as_deref() == Some(key.as_str())
            && let Some(pipeline) = self.pipeline_cache.as_ref()
        {
            return Ok((
                pipeline.clone().with_params(params.clone())?,
                t.elapsed().as_secs_f32() * 1000.0,
            ));
        }

        let film = profile::load_profile_by_name(&self.data_dir, film_name)
            .with_context(|| format!("film profile '{film_name}'"))?;
        let effective_print_name = if params.io.scan_film {
            film_name
        } else {
            print_name
        };
        let print = profile::load_profile_by_name(&self.data_dir, effective_print_name)
            .with_context(|| format!("print profile '{effective_print_name}'"))?;
        let pipeline = Pipeline::new_with_spectral(film, print, params.clone(), &self.data_dir)
            .context("pipeline build")?;
        self.pipeline_cache_key = Some(key);
        self.pipeline_cache = Some(pipeline.clone());
        Ok((pipeline, t.elapsed().as_secs_f32() * 1000.0))
    }

    /// Spawn a render on a worker thread. The UI stays interactive
    /// during the 250–500 ms pipeline run (previously this blocked
    /// the main thread, dropping mid-drag slider events). If a job
    /// is already in flight, mark `pending_dirty` so the latest
    /// params get re-rendered as soon as the in-flight one returns.
    pub(super) fn dispatch_render(&mut self, ctx: &egui::Context) {
        if self.render_job.is_some() {
            self.pending_dirty = true;
            return;
        }
        let t_clone = Instant::now();
        let Some(image) = self.image.as_ref().cloned() else {
            return;
        };
        let input_clone_ms = t_clone.elapsed().as_secs_f32() * 1000.0;
        let film_name = self.film_name.clone();
        let print_name = self.print_name.clone();
        let mut params = self.params.clone();
        let (pipeline_template, pipeline_build_ms) =
            match self.preview_pipeline(&film_name, &print_name, &params) {
                Ok(p) => p,
                Err(error) => {
                    eprintln!("[spektrafilm] render error: {error:#}");
                    self.status = format!("Render error: {error:#}");
                    return;
                }
            };
        let backend = self.backend.clone();
        let (tx, rx) = mpsc::channel();
        let ctx_for_worker = ctx.clone();
        let handle = std::thread::Builder::new()
            .name("spektrafilm-render".into())
            .spawn(move || {
                // A panic inside the pipeline must still produce a channel
                // message — otherwise the receiver only sees a disconnect
                // and the user gets a uselessly vague status line.
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let t_total = Instant::now();
                    let working_factor = params.io.upscale_factor;
                    let t_scale = Instant::now();
                    let scaled_image =
                        if working_factor <= 0.0 || (working_factor - 1.0).abs() < 1e-6 {
                            None
                        } else {
                            Some(rescale_preview_input_fast(image.clone(), working_factor))
                        };
                    let scale_ms = t_scale.elapsed().as_secs_f32() * 1000.0;
                    params.io.upscale_factor = 1.0;
                    let pipeline = pipeline_template.with_params(params)?;
                    let t = Instant::now();
                    let output = match scaled_image {
                        Some(image) => pipeline.process(image, backend.as_ref()),
                        None if pipeline.params().io.scan_film && pipeline.film().is_positive() => {
                            pipeline.process((*image).clone(), backend.as_ref())
                        }
                        None => pipeline
                            .process_resident_borrowed(image.as_ref(), backend.as_ref())
                            .unwrap_or_else(|| {
                                pipeline.process((*image).clone(), backend.as_ref())
                            }),
                    };
                    let render_ms = t.elapsed().as_secs_f32() * 1000.0;
                    let t_preview = Instant::now();
                    let preview = make_preview_texture_data(&output);
                    let preview_ms = t_preview.elapsed().as_secs_f32() * 1000.0;
                    let worker_total_ms = t_total.elapsed().as_secs_f32() * 1000.0;
                    Ok(RenderResult {
                        output,
                        preview,
                        input_clone_ms,
                        scale_ms,
                        pipeline_build_ms,
                        render_ms,
                        preview_ms,
                        worker_total_ms,
                    })
                }))
                .unwrap_or_else(|panic| Err(anyhow::Error::msg(panic_message(&panic))));
                let _ = tx.send(result);
                ctx_for_worker.request_repaint();
            })
            .expect("OS thread spawn");
        self.render_job = Some(RenderJob {
            rx,
            handle: Some(handle),
        });
    }

    /// Called once per `update()`. If the in-flight render finished,
    /// upload the texture and unblock the next pass. If more changes
    /// arrived during the render, re-arm `dirty`.
    pub(super) fn poll_render_job(&mut self, ctx: &egui::Context) {
        let Some(job) = self.render_job.as_mut() else {
            return;
        };
        let result = match job.rx.try_recv() {
            Ok(r) => r,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.render_job = None;
                self.status = "Render error: worker thread vanished".into();
                return;
            }
        };
        if let Some(h) = job.handle.take() {
            let _ = h.join();
        }
        self.render_job = None;
        match result {
            Ok(r) => {
                self.last_input_clone_ms = r.input_clone_ms;
                self.last_scale_ms = r.scale_ms;
                self.last_pipeline_build_ms = r.pipeline_build_ms;
                self.last_render_ms = r.render_ms;
                self.last_preview_ms = r.preview_ms;
                self.last_worker_total_ms = r.worker_total_ms;
                self.output_tex = Some(make_texture(ctx, r.preview));
                self.status = format!(
                    "Rendered {} × {} ({:.1} MP)",
                    r.output.width,
                    r.output.height,
                    r.output.pixel_count() as f64 / 1e6
                );
                self.output_image = Some(r.output);
            }
            Err(error) => {
                eprintln!("[spektrafilm] render error: {error:#}");
                self.status = format!("Render error: {error:#}");
            }
        }
        if self.pending_dirty {
            self.pending_dirty = false;
            self.dirty = true;
        }
    }
}

fn preview_pipeline_cache_key(film_name: &str, print_name: &str, params: &RuntimeParams) -> String {
    serde_json::json!({
        "film": film_name,
        "print": print_name,
        "film_dev": params.film_render.development_time,
        "print_dev": params.print_render.development_time,
        "scan_film": params.io.scan_film,
        "input_color_space": params.io.input_color_space,
        "input_cctf_decoding": params.io.input_cctf_decoding,
        "input_gamut": params.io.input_gamut_compress,
        "output_color_space": params.io.output_color_space,
        "output_gamut": params.io.output_gamut_compress,
        "settings": {
            "rgb_to_raw_method": params.settings.rgb_to_raw_method,
            "apply_hanatos2025_adaptation_window": params.settings.apply_hanatos2025_adaptation_window,
            "lut_resolution": params.settings.lut_resolution,
            "neutral_print_filters_from_database": params.settings.neutral_print_filters_from_database,
            "use_cat16": params.settings.use_cat16,
        },
        "enlarger": {
            "illuminant": params.enlarger.illuminant,
            "c_filter_neutral": params.enlarger.c_filter_neutral,
            "m_filter_neutral": params.enlarger.m_filter_neutral,
            "y_filter_neutral": params.enlarger.y_filter_neutral,
            "m_filter_shift": params.enlarger.m_filter_shift,
            "y_filter_shift": params.enlarger.y_filter_shift,
            "preflash_exposure": params.enlarger.preflash_exposure,
            "preflash_m_filter_shift": params.enlarger.preflash_m_filter_shift,
            "preflash_y_filter_shift": params.enlarger.preflash_y_filter_shift,
            "normalize_print_exposure": params.enlarger.normalize_print_exposure,
            "print_exposure_compensation": params.enlarger.print_exposure_compensation,
        },
        "exposure_compensation_ev": if params.enlarger.print_exposure_compensation {
            params.camera.exposure_compensation_ev
        } else {
            0.0
        },
    })
    .to_string()
}

fn rescale_preview_input_fast(image: Arc<ImageBuf>, factor: f32) -> ImageBuf {
    if factor <= 0.0 || (factor - 1.0).abs() < 1e-6 {
        return (*image).clone();
    }
    let new_w = (((image.width as f32) * factor).round() as u32).max(1);
    let new_h = (((image.height as f32) * factor).round() as u32).max(1);
    if new_w == image.width && new_h == image.height {
        return (*image).clone();
    }

    let f32buf: Vec<f32> = image.data.par_iter().map(|&v| to_f32(v)).collect();
    let src = image::ImageBuffer::<image::Rgb<f32>, _>::from_raw(image.width, image.height, f32buf)
        .expect("ImageBuf dims match its data length");
    let dst = image::imageops::resize(&src, new_w, new_h, image::imageops::FilterType::CatmullRom);
    let data: Vec<Scalar> = dst.into_raw().into_par_iter().map(from_f32).collect();
    ImageBuf::from_data(new_w, new_h, data)
}

/// Extract the human-readable payload from a caught panic. Panics carry
/// either a `&str` (literal messages) or a `String` (formatted ones);
/// anything else gets a generic label.
fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = panic.downcast_ref::<&str>() {
        format!("panic: {s}")
    } else if let Some(s) = panic.downcast_ref::<String>() {
        format!("panic: {s}")
    } else {
        "panic (no message)".to_string()
    }
}
