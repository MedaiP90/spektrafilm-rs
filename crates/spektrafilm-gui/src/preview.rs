//! The preview: converts the render to a texture and draws it with zoom and pan.

use eframe::egui;
use rayon::prelude::*;
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::precision::to_f32;

use crate::App;

const PREVIEW_TEXTURE_MAX_DIM: usize = 8192;

pub(super) struct PreviewTextureData {
    size: [usize; 2],
    rgba: Vec<u8>,
}

impl App {
    /// Central-panel preview with mouse-wheel zoom (centred on the
    /// cursor) and click-drag pan. Double-click resets to fit.
    /// `self.zoom = 1.0` means fit-to-panel; values >1 zoom in.
    pub(super) fn draw_preview_with_zoom(&mut self, ui: &mut egui::Ui, tex: &egui::TextureHandle) {
        let avail = ui.available_size();
        let img_size = tex.size_vec2();
        let fit_scale = (avail.x / img_size.x).min(avail.y / img_size.y).min(1.0);
        let scale = fit_scale * self.zoom;
        let drawn_size = img_size * scale;

        let response = ui.allocate_response(avail, egui::Sense::click_and_drag());
        let rect = response.rect;

        // Two zoom sources, never combined:
        //   1. trackpad pinch (`zoom_delta` — already a multiplier
        //      around 1.0, smoothed by egui per frame)
        //   2. mouse wheel scroll (`smooth_scroll_delta.y` — egui's
        //      per-frame integrated scroll). Don't add `raw_scroll_delta`
        //      on top; `smooth` already accumulates the raw events.
        // Both are anchored on the cursor so the pixel under the
        // pointer stays put.
        let (pinch, scroll) = ui.input(|i| {
            if response.hovered() {
                (i.zoom_delta(), i.smooth_scroll_delta.y)
            } else {
                (1.0, 0.0)
            }
        });
        // Scroll → small log-zoom step per notch. 0.0015 keeps a single
        // trackpad swipe feeling like a smooth zoom rather than a leap.
        let scroll_factor = if scroll.abs() > 0.01 {
            (scroll * 0.0015).exp()
        } else {
            1.0
        };
        let factor = pinch * scroll_factor;
        if (factor - 1.0).abs() > 1e-4 {
            let cursor = ui.input(|i| i.pointer.hover_pos());
            let old_zoom = self.zoom;
            self.zoom = (self.zoom * factor).clamp(0.1, 32.0);
            if let Some(cur) = cursor {
                // Keep the image point under the cursor anchored.
                let centre = rect.center() + self.pan;
                let offset_from_centre = cur - centre;
                let scale_ratio = self.zoom / old_zoom;
                self.pan += offset_from_centre * (1.0 - scale_ratio);
            }
        }

        if response.dragged() {
            self.pan += response.drag_delta();
        }
        if response.double_clicked() {
            self.zoom = 1.0;
            self.pan = egui::Vec2::ZERO;
        }

        let centre = rect.center() + self.pan;
        let draw_rect = egui::Rect::from_center_size(centre, drawn_size);
        let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        // Clip to the central panel so panned-off pixels don't leak.
        let painter = ui.painter_at(rect);
        painter.image(tex.id(), draw_rect, uv, egui::Color32::WHITE);

        // Zoom indicator + reset chip in the corner.
        let pct = (self.zoom * fit_scale * 100.0).round() as i32;
        let text = if (self.zoom - 1.0).abs() < 0.001 && self.pan.length_sq() < 1.0 {
            "fit".to_string()
        } else {
            format!("{pct} %  (double-click to reset)")
        };
        let pos = rect.left_top() + egui::vec2(8.0, 8.0);
        painter.text(
            pos,
            egui::Align2::LEFT_TOP,
            text,
            egui::FontId::monospace(12.0),
            egui::Color32::from_rgba_premultiplied(220, 220, 220, 200),
        );
    }
}

/// Convert the pipeline's post-sRGB-encoded RGB ImageBuf into an RGBA preview.
/// The full output remains available for saving, but the interactive texture is
/// capped so a large RAW does not force a full-size upload into egui every pass.
pub(super) fn make_preview_texture_data(out: &ImageBuf) -> PreviewTextureData {
    let src_w = out.width as usize;
    let src_h = out.height as usize;
    let max_src_dim = src_w.max(src_h).max(1);
    let scale_num = PREVIEW_TEXTURE_MAX_DIM.min(max_src_dim);
    let w = ((src_w * scale_num + max_src_dim / 2) / max_src_dim).max(1);
    let h = ((src_h * scale_num + max_src_dim / 2) / max_src_dim).max(1);
    let mut rgba = vec![0u8; w * h * 4];
    rgba.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let gy = if h == src_h {
                y as f32
            } else {
                (y as f32 + 0.5) * (src_h as f32 / h as f32) - 0.5
            };
            let y0 = gy.floor().clamp(0.0, (src_h - 1) as f32) as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let ty = (gy - y0 as f32).clamp(0.0, 1.0);

            for x in 0..w {
                let gx = if w == src_w {
                    x as f32
                } else {
                    (x as f32 + 0.5) * (src_w as f32 / w as f32) - 0.5
                };
                let x0 = gx.floor().clamp(0.0, (src_w - 1) as f32) as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let tx = (gx - x0 as f32).clamp(0.0, 1.0);
                let p00 = (y0 * src_w + x0) * 3;
                let p10 = (y0 * src_w + x1) * 3;
                let p01 = (y1 * src_w + x0) * 3;
                let p11 = (y1 * src_w + x1) * 3;
                let dst = x * 4;

                for c in 0..3 {
                    let v00 = to_f32(out.data[p00 + c]);
                    let v10 = to_f32(out.data[p10 + c]);
                    let v01 = to_f32(out.data[p01 + c]);
                    let v11 = to_f32(out.data[p11 + c]);
                    let top = v00 + (v10 - v00) * tx;
                    let bot = v01 + (v11 - v01) * tx;
                    row[dst + c] = ((top + (bot - top) * ty).clamp(0.0, 1.0) * 255.0).round() as u8;
                }
                row[dst + 3] = 255;
            }
        });
    PreviewTextureData { size: [w, h], rgba }
}

/// Upload a prepared preview texture. The pipeline emits values already
/// clamped to [0, 1] and sRGB-encoded when `output_cctf_encoding` is on.
pub(super) fn make_texture(
    ctx: &egui::Context,
    preview: PreviewTextureData,
) -> egui::TextureHandle {
    let color_image = egui::ColorImage::from_rgba_unmultiplied(preview.size, &preview.rgba);
    ctx.load_texture(
        "spektrafilm-output",
        color_image,
        egui::TextureOptions::LINEAR,
    )
}
