//! The controls panel: one method for each section, in the order on the screen.

use eframe::egui;
use spektrafilm_core::profile;

use crate::App;
use crate::profiles::{ProfileEntry, profile_dev_times};

impl App {
    pub(super) fn controls_panel(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("spektrafilm");
        ui.add_space(6.0);

        self.file_section(ui, ctx);
        self.profiles_section(ui);
        self.exposure_section(ui);
        self.halation_section(ui);
        self.dir_couplers_section(ui);
        self.diffusion_filter_section(ui);
        self.grain_section(ui);
        self.glare_section(ui);
        self.print_curves_section(ui);
        self.scanner_section(ui);
        self.color_management_section(ui);
        self.enlarger_section(ui);
        self.output_section(ui);
        self.metrics_section(ui);
    }

    fn file_section(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal(|ui| {
            if ui.button("Open…").clicked() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Image", &spektrafilm_image_io::input_extensions())
                    .pick_file()
                {
                    self.load_image_from_path(&path);
                }
            }
            let save_enabled = self.output_image.is_some();
            if ui
                .add_enabled(save_enabled, egui::Button::new("Save…"))
                .on_disabled_hover_text("Render an image first")
                .clicked()
            {
                self.save_dialog();
            }
            let export_busy = self.export_job.is_some();
            if export_busy {
                if ui
                    .button("Cancel")
                    .on_hover_text("Stop the in-flight f64 CPU export and kill the child process.")
                    .clicked()
                {
                    self.cancel_export();
                }
            } else {
                let export_enabled = self.image_path.is_some();
                if ui
                    .add_enabled(export_enabled, egui::Button::new("Export…"))
                    .on_hover_text(
                        "Re-run the pipeline at f64 precision (CPU, via the spektrafilm-f64 \
                         CLI subprocess) and write a PNG/TIFF/JPEG. The live preview stays \
                         at f32 GPU for speed; export trades time for precision.",
                    )
                    .on_disabled_hover_text("Load an image first")
                    .clicked()
                {
                    self.export_dialog(ctx);
                }
            }
        });
        if let Some(p) = &self.image_path {
            ui.label(
                egui::RichText::new(p.file_name().and_then(|s| s.to_str()).unwrap_or("")).small(),
            );
        }
        ui.add_space(4.0);
    }

    fn profiles_section(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Profiles")
            .default_open(true)
            .show(ui, |ui| {
                let film_changed =
                    profile_combo(ui, "film", "Film stock", &self.films, &mut self.film_name);
                if film_changed {
                    self.film_dev_times = Vec::new();
                    self.params.film_render.development_time = None;
                    if let Ok(film) = profile::load_profile_by_name(&self.data_dir, &self.film_name)
                    {
                        // Slide/positive stocks have no print paper — they
                        // are scanned directly. Negatives print onto their
                        // paired `target_print`. Auto-follow the film type
                        // so switching stocks doesn't leave a wrong (or, for
                        // a paperless slide, a failed) render.
                        self.params.io.scan_film = film.is_positive();
                        self.film_dev_times = film.data.development_time.clone();
                        if let Some(target) = film.info.target_print.as_deref()
                            && self.papers.iter().any(|p| p.stock == target)
                            && self.print_name != target
                        {
                            self.print_name = target.to_string();
                            self.print_dev_times =
                                profile_dev_times(&self.data_dir, &self.print_name);
                            self.params.print_render.development_time = None;
                        }
                    }
                    self.dirty = true;
                }
                // B&W stocks are profiled at several development times —
                // pick one (longer = more contrast). Hidden for the
                // single-time / colour case.
                if self.film_dev_times.len() > 1
                    && dev_time_combo(
                        ui,
                        "film_dev_time",
                        "Development time",
                        &self.film_dev_times.clone(),
                        &mut self.params.film_render.development_time,
                    )
                {
                    self.dirty = true;
                }
                // Slide films are scanned directly, so the print paper is
                // unused — disable the picker and say why rather than
                // letting it silently affect nothing.
                if self.params.io.scan_film {
                    ui.label(
                        egui::RichText::new("Slide film — scanned directly (no print paper).")
                            .italics()
                            .small(),
                    );
                }
                let paper_changed = ui
                    .add_enabled_ui(!self.params.io.scan_film, |ui| {
                        profile_combo(
                            ui,
                            "paper",
                            "Print paper",
                            &self.papers,
                            &mut self.print_name,
                        )
                    })
                    .inner;
                if paper_changed {
                    self.print_dev_times = profile_dev_times(&self.data_dir, &self.print_name);
                    self.params.print_render.development_time = None;
                    self.dirty = true;
                }
                if !self.params.io.scan_film
                    && self.print_dev_times.len() > 1
                    && dev_time_combo(
                        ui,
                        "print_dev_time",
                        "Print development time",
                        &self.print_dev_times.clone(),
                        &mut self.params.print_render.development_time,
                    )
                {
                    self.dirty = true;
                }
            });
    }

    fn exposure_section(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Exposure")
            .default_open(true)
            .show(ui, |ui| {
                let mut changed = false;
                changed |= ui
                    .checkbox(&mut self.params.camera.auto_exposure, "Auto exposure")
                    .changed();
                if self.params.camera.auto_exposure {
                    let method = &mut self.params.camera.auto_exposure_method;
                    egui::ComboBox::from_label("Metering")
                        .selected_text(method.clone())
                        .show_ui(ui, |ui| {
                            for opt in [
                                "average",
                                "median",
                                "center_weighted",
                                "partial",
                                "matrix",
                                "multi_zone",
                                "highlight_weighted",
                            ] {
                                changed |=
                                    ui.selectable_value(method, opt.to_string(), opt).changed();
                            }
                        });
                }
                changed |= ui
                    .add(
                        egui::Slider::new(
                            &mut self.params.camera.exposure_compensation_ev,
                            -5.0..=5.0,
                        )
                        .text("EV compensation")
                        .step_by(0.1),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.params.camera.film_format_mm, 4.0..=120.0)
                            .text("Film format (mm)")
                            .logarithmic(true),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.params.camera.lens_blur_um, 0.0..=100.0)
                            .text("Lens blur (µm)"),
                    )
                    .changed();
                if changed {
                    self.dirty = true;
                }
            });
    }

    fn halation_section(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Halation")
            .default_open(true)
            .show(ui, |ui| {
                let h = &mut self.params.film_render.halation;
                let mut changed = false;
                changed |= ui.checkbox(&mut h.active, "Active").changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut h.halation_amount, 0.0..=3.0)
                            .text("Halation amount"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut h.halation_spatial_scale, 0.1..=5.0)
                            .text("Halation scale"),
                    )
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut h.scatter_amount, 0.0..=3.0).text("Scatter amount"))
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut h.scatter_spatial_scale, 0.1..=5.0)
                            .text("Scatter scale"),
                    )
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut h.halation_n_bounces, 1..=5).text("Bounces"))
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut h.halation_bounce_decay, 0.0..=1.0)
                            .text("Bounce decay"),
                    )
                    .changed();
                changed |= ui
                    .checkbox(&mut h.halation_renormalize, "Renormalize")
                    .changed();
                if changed {
                    self.dirty = true;
                }
            });
    }

    fn dir_couplers_section(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("DIR couplers")
            .default_open(true)
            .show(ui, |ui| {
                let d = &mut self.params.film_render.dir_couplers;
                let mut changed = false;
                changed |= ui.checkbox(&mut d.active, "Active").changed();
                changed |= ui
                    .add(egui::Slider::new(&mut d.amount, 0.0..=2.0).text("Amount"))
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut d.diffusion_size_um, 0.0..=100.0)
                            .text("Diffusion size (µm)"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut d.diffusion_tail_um, 0.0..=400.0)
                            .text("Diffusion tail (µm)"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut d.diffusion_tail_weight, 0.0..=1.0)
                            .text("Tail weight"),
                    )
                    .changed();
                if changed {
                    self.dirty = true;
                }
            });
    }

    fn diffusion_filter_section(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Diffusion filter (lens)")
            .default_open(true)
            .show(ui, |ui| {
                let df = &mut self.params.camera.diffusion_filter;
                let mut changed = false;
                changed |= ui.checkbox(&mut df.active, "Active").changed();
                egui::ComboBox::from_label("Family")
                    .selected_text(df.filter_family.clone())
                    .show_ui(ui, |ui| {
                        for fam in ["black_pro_mist", "glimmerglass", "pro_mist", "cinebloom"] {
                            changed |= ui
                                .selectable_value(&mut df.filter_family, fam.to_string(), fam)
                                .changed();
                        }
                    });
                changed |= ui
                    .add(egui::Slider::new(&mut df.strength, 0.0..=2.0).text("Strength"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut df.spatial_scale, 0.1..=3.0).text("Spatial scale"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut df.halo_warmth, -1.5..=1.5).text("Halo warmth"))
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut df.core_intensity, 0.0..=2.0).text("Core intensity"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut df.halo_intensity, 0.0..=2.0).text("Halo intensity"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut df.bloom_intensity, 0.0..=2.0)
                            .text("Bloom intensity"),
                    )
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut df.halo_size, 0.1..=3.0).text("Halo size"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut df.bloom_size, 0.1..=3.0).text("Bloom size"))
                    .changed();
                if changed {
                    self.dirty = true;
                }
            });
    }

    fn grain_section(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Grain")
            .default_open(true)
            .show(ui, |ui| {
                let g = &mut self.params.film_render.grain;
                let mut changed = false;
                changed |= ui.checkbox(&mut g.active, "Active").changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut g.agx_particle_area_um2, 0.05..=1.0)
                            .text("Particle area (µm²)"),
                    )
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut g.blur, 0.0..=3.0).text("Post-blur σ"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut g.n_sub_layers, 1..=4).text("Sub-layers"))
                    .changed();
                if changed {
                    self.dirty = true;
                }
            });
    }

    fn glare_section(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Glare")
            .default_open(false)
            .show(ui, |ui| {
                let g = &mut self.params.print_render.glare;
                let mut changed = false;
                changed |= ui.checkbox(&mut g.active, "Active").changed();
                changed |= ui
                    .add(egui::Slider::new(&mut g.percent, 0.0..=0.2).text("Percent"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut g.roughness, 0.0..=2.0).text("Roughness"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut g.blur, 0.0..=5.0).text("Blur σ (px)"))
                    .changed();
                if changed {
                    self.dirty = true;
                }
            });
    }

    fn print_curves_section(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Print curves")
            .default_open(false)
            .show(ui, |ui| {
                let m = &mut self.params.print_render.density_curves_morph;
                let mut changed = false;
                changed |= ui
                    .checkbox(&mut m.active, "Morph density curves")
                    .on_hover_text(
                        "Rebuild the print density curves from the profile's parametric \
                         model with coupled-gamma morphing. Off = use the stored curves.",
                    )
                    .changed();
                if m.active {
                    changed |= ui
                        .add(egui::Slider::new(&mut m.gamma_factor, 0.5..=2.0).text("Gamma"))
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut m.gamma_factor_fast, 0.5..=2.0)
                                .text("Gamma fast"),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut m.gamma_factor_slow, 0.5..=2.0)
                                .text("Gamma slow"),
                        )
                        .changed();
                    changed |= ui
                        .add(egui::Slider::new(&mut m.gamma_factor_red, 0.5..=2.0).text("Gamma R"))
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut m.gamma_factor_green, 0.5..=2.0).text("Gamma G"),
                        )
                        .changed();
                    changed |= ui
                        .add(egui::Slider::new(&mut m.gamma_factor_blue, 0.5..=2.0).text("Gamma B"))
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut m.developer_exhaustion, 0.0..=1.0)
                                .text("Developer exhaustion"),
                        )
                        .changed();
                }
                if changed {
                    self.dirty = true;
                }
            });
    }

    fn scanner_section(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Scanner")
            .default_open(false)
            .show(ui, |ui| {
                let s = &mut self.params.scanner;
                let mut changed = false;
                changed |= ui
                    .add(egui::Slider::new(&mut s.lens_blur, 0.0..=5.0).text("Lens blur σ (px)"))
                    .changed();
                let [mut sigma, mut amount] = s.unsharp_mask;
                changed |= ui
                    .add(egui::Slider::new(&mut sigma, 0.0..=3.0).text("Unsharp σ (px)"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut amount, 0.0..=2.0).text("Unsharp amount"))
                    .changed();
                if changed {
                    s.unsharp_mask = [sigma, amount];
                }
                changed |= ui
                    .checkbox(&mut s.white_correction, "White correction")
                    .changed();
                if s.white_correction {
                    changed |= ui
                        .add(egui::Slider::new(&mut s.white_level, 0.5..=1.0).text("White level"))
                        .changed();
                }
                changed |= ui
                    .checkbox(&mut s.black_correction, "Black correction")
                    .changed();
                if s.black_correction {
                    changed |= ui
                        .add(egui::Slider::new(&mut s.black_level, 0.0..=0.5).text("Black level"))
                        .changed();
                }
                if changed {
                    self.dirty = true;
                }
            });
    }

    fn color_management_section(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Color management")
            .default_open(false)
            .show(ui, |ui| {
                let algo = &mut self.params.io.output_gamut_compress.algorithm;
                let mut changed = false;
                // Only the ported modes are offered; cam16ucs is upstream's
                // default, oklch the lighter perceptual option. Enabling either
                // drops the preview off the GPU-resident fast path.
                egui::ComboBox::from_label("Gamut compression")
                    .selected_text(algo.clone())
                    .show_ui(ui, |ui| {
                        for opt in ["off", "oklch", "oklrab", "cam16ucs", "aces_rgc"] {
                            changed |= ui.selectable_value(algo, opt.to_string(), opt).changed();
                        }
                    });
                // Input gamut compression — baked into the tc_lut at build time,
                // so changing it rebuilds the LUT on the next pass. "xy" is the
                // ACES-RGC-style radial compression toward the spectral locus.
                let in_algo = &mut self.params.io.input_gamut_compress.algorithm;
                egui::ComboBox::from_label("Input gamut compression")
                    .selected_text(in_algo.clone())
                    .show_ui(ui, |ui| {
                        for opt in ["off", "xy"] {
                            changed |= ui.selectable_value(in_algo, opt.to_string(), opt).changed();
                        }
                    });
                // CAT16 (vs CAT02) for the input chromatic adaptation feeding
                // Hanatos — better blue/violet behavior; matches upstream >=0.3.3.
                changed |= ui
                    .checkbox(
                        &mut self.params.settings.use_cat16,
                        "CAT16 input adaptation",
                    )
                    .changed();
                // RGB → film raw spectral upsampler. hanatos2025 is the default
                // spectral LUT; arctic2026alpha02 is the new memory-color
                // reflectance LUT; mallett2019 is a faster matrix basis.
                let method = &mut self.params.settings.rgb_to_raw_method;
                egui::ComboBox::from_label("RGB→raw upsampling")
                    .selected_text(method.clone())
                    .show_ui(ui, |ui| {
                        for opt in ["hanatos2025", "arctic2026alpha02", "mallett2019"] {
                            changed |= ui.selectable_value(method, opt.to_string(), opt).changed();
                        }
                    });
                if changed {
                    self.dirty = true;
                }
            });
    }

    fn enlarger_section(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Enlarger")
            .default_open(false)
            .show(ui, |ui| {
                let e = &mut self.params.enlarger;
                let mut changed = false;
                changed |= ui
                    .add(
                        egui::Slider::new(&mut e.print_exposure, 0.1..=5.0)
                            .text("Print exposure")
                            .logarithmic(true),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut e.m_filter_shift, -50.0..=50.0)
                            .text("Magenta filter shift"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut e.y_filter_shift, -50.0..=50.0)
                            .text("Yellow filter shift"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut e.preflash_exposure, 0.0..=0.5)
                            .text("Preflash exposure"),
                    )
                    .on_hover_text(
                        "Uniform low pre-exposure of the print through the film base. \
                         Lifts shadow density and lowers print contrast. 0 = off.",
                    )
                    .changed();
                if e.preflash_exposure > 0.0 {
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut e.preflash_m_filter_shift, -50.0..=50.0)
                                .text("Preflash magenta shift"),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut e.preflash_y_filter_shift, -50.0..=50.0)
                                .text("Preflash yellow shift"),
                        )
                        .changed();
                }
                if changed {
                    self.dirty = true;
                }
            });
    }

    fn output_section(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Output")
            .default_open(false)
            .show(ui, |ui| {
                let io = &mut self.params.io;
                let mut changed = false;
                let mut scan_film = io.scan_film;
                changed |= ui
                    .checkbox(&mut scan_film, "Scan film (skip printing)")
                    .on_hover_text(
                        "Scan the developed film directly instead of printing onto paper. \
                         Auto-enabled for positive/slide stocks (no print paper); toggle \
                         manually to scan a negative as-is.",
                    )
                    .changed();
                if changed {
                    io.scan_film = scan_film;
                }
                changed |= ui
                    .add(
                        egui::Slider::new(&mut io.upscale_factor, 0.1..=1.0)
                            .text("Working resolution"),
                    )
                    .on_hover_text(
                        "Resize the working image before processing (Python upscale_factor). \
                         Lower = faster preview + export at reduced resolution; 1.0 = full \
                         resolution. The diffusion-filter cost scales with this.",
                    )
                    .changed();
                changed |= ui
                    .checkbox(&mut io.output_cctf_encoding, "Output sRGB encoded")
                    .changed();
                if changed {
                    self.dirty = true;
                }
            });
    }

    fn metrics_section(&self, ui: &mut egui::Ui) {
        ui.add_space(10.0);
        ui.separator();
        ui.add_space(6.0);
        ui.monospace(format!(
            "render:        {:>6.1} ms   {}",
            self.last_render_ms,
            fps_label(self.last_render_ms)
        ));
        ui.monospace(format!(
            "pipeline build:{:>6.1} ms",
            self.last_pipeline_build_ms
        ));
        ui.monospace(format!(
            "clone/scale:   {:>6.1} / {:>5.1} ms",
            self.last_input_clone_ms, self.last_scale_ms
        ));
        ui.monospace(format!("preview pack:  {:>6.1} ms", self.last_preview_ms));
        ui.monospace(format!(
            "worker total:  {:>6.1} ms",
            self.last_worker_total_ms
        ));
        ui.monospace(format!("backend: {}", self.backend.name()));
        ui.label(egui::RichText::new(&self.status).small());
    }
}

/// Development-time picker for a B&W development-time family. `selection`
/// of `None` means the profile's default (the floor-middle entry, matching
/// upstream's `select_development_time`). Returns true when changed.
fn dev_time_combo(
    ui: &mut egui::Ui,
    salt: &str,
    label: &str,
    times: &[f64],
    selection: &mut Option<f64>,
) -> bool {
    // Same resolution as the render path, so the combo always highlights
    // exactly the entry the pipeline will use.
    let current_idx = profile::development_time_index(times, *selection);
    let mut changed = false;
    ui.label(label);
    egui::ComboBox::from_id_salt(salt)
        .selected_text(format!("{} min", times[current_idx]))
        .width(ui.available_width().min(280.0))
        .show_ui(ui, |ui| {
            for (i, t) in times.iter().enumerate() {
                if ui
                    .selectable_label(i == current_idx, format!("{t} min"))
                    .clicked()
                    && i != current_idx
                {
                    *selection = Some(*t);
                    changed = true;
                }
            }
        });
    changed
}

/// Combo box that picks one of `entries` by its `stock` id (the
/// underlying file stem) while showing `display` (the human-readable
/// name) as the label. Falls back to showing the raw stock id if no
/// entry with the current `selected_stock` exists.
fn profile_combo(
    ui: &mut egui::Ui,
    salt: &str,
    label: &str,
    entries: &[ProfileEntry],
    selected_stock: &mut String,
) -> bool {
    ui.label(label);
    let display = entries
        .iter()
        .find(|e| &e.stock == selected_stock)
        .map(|e| e.display.clone())
        .unwrap_or_else(|| selected_stock.clone());
    let prev = selected_stock.clone();
    egui::ComboBox::from_id_salt(salt)
        .selected_text(&display)
        .width(ui.available_width().min(280.0))
        .show_ui(ui, |ui| {
            for entry in entries {
                ui.selectable_value(selected_stock, entry.stock.clone(), &entry.display);
            }
        });
    prev != *selected_stock
}

fn fps_label(ms: f32) -> &'static str {
    if ms < 16.0 {
        "60 fps"
    } else if ms < 33.0 {
        "30 fps"
    } else if ms < 67.0 {
        "15 fps"
    } else if ms < 200.0 {
        "5 fps"
    } else if ms < 400.0 {
        "2 fps"
    } else {
        ""
    }
}
