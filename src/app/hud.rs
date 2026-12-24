//! Bottom bar, overlays, and help panel drawing.

use std::sync::Arc;
use std::time::Instant;

use eframe::egui::{self, Color32, FontId, Galley, Rect, Stroke, StrokeKind, Ui, pos2, vec2};

use crate::builder::JobStatus;
use crate::cache::ImageCache;
use crate::decode::SourceKind;
use crate::pyramid::Pyramid;

use super::camera::Camera;
use super::format::{
    fmt_bytes, fmt_lod_scale, fmt_percent, fmt_pixels, fmt_u32, fmt_u64, truncate,
};

pub(super) const BG: Color32 = Color32::from_rgb(11, 12, 15);
const BAR_BG: Color32 = Color32::from_rgb(14, 16, 21);
const PANEL_BG: Color32 = Color32::from_rgb(17, 19, 24);
const CARD_BG: Color32 = Color32::from_rgb(15, 17, 22);
pub(super) const TEXT: Color32 = Color32::from_rgb(238, 241, 246);
pub(super) const SUB: Color32 = Color32::from_rgb(152, 160, 174);
pub(super) const ACCENT: Color32 = Color32::from_rgb(94, 200, 255);
pub(super) const ERROR_TEXT: Color32 = Color32::from_rgb(255, 190, 196);

const BORDER_SUBTLE: Color32 = Color32::from_rgba_premultiplied(255, 255, 255, 26);

pub(super) const BOTTOM_BAR_HEIGHT: f32 = 56.0;

/// Height reserved for the bottom bar at a given window size.
pub(super) fn bottom_bar_height(full_rect: Rect) -> f32 {
    BOTTOM_BAR_HEIGHT.min(full_rect.height() * 0.3)
}

pub(super) struct BottomBarInput<'a> {
    pub full_rect: Rect,
    pub bar_h: f32,
    pub file_name: &'a str,
    pub pyramid: &'a Pyramid,
    pub kind: SourceKind,
    pub cache: &'a ImageCache,
    pub builder_status: &'a JobStatus,
    pub current_generation: u64,
    pub camera: &'a Camera,
    pub notice: &'a Option<(String, Instant)>,
    pub tile_error: &'a Option<(String, Instant)>,
    pub prefetch_inflight: usize,
    pub texture_count: usize,
    pub now: Instant,
}

/// Draws the windowed-mode bottom bar. Returns the earliest notice expiry that
/// needs a repaint to clear it.
pub(super) fn draw_bottom_bar(
    ui: &mut Ui,
    ctx: &egui::Context,
    input: &BottomBarInput<'_>,
) -> Option<Instant> {
    let bar = Rect::from_min_max(
        pos2(
            input.full_rect.left(),
            input.full_rect.bottom() - input.bar_h,
        ),
        input.full_rect.max,
    );
    let painter = ui.painter_at(bar);
    painter.rect_filled(bar, 0.0, BAR_BG);
    painter.line_segment(
        [bar.left_top(), bar.right_top()],
        Stroke::new(1.0, BORDER_SUBTLE),
    );

    let pad = 16.0f32;
    let top_pad = 8.0f32;
    let bottom_pad = 8.0f32;

    // Left: file name and image facts.
    let name = painter.layout_no_wrap(
        truncate(input.file_name, 44),
        FontId::proportional(13.5),
        TEXT,
    );
    let info = painter.layout_no_wrap(
        format!(
            "{} x {}  |  {}  |  {}",
            fmt_u32(input.pyramid.width),
            fmt_u32(input.pyramid.height),
            fmt_pixels(input.pyramid.width as u64 * input.pyramid.height as u64),
            input.kind.format_name()
        ),
        FontId::proportional(11.0),
        SUB,
    );
    let left_w = name.size().x.max(info.size().x);
    painter.galley(pos2(bar.left() + pad, bar.top() + top_pad), name, TEXT);
    painter.galley(
        pos2(bar.left() + pad, bar.bottom() - bottom_pad - info.size().y),
        info,
        SUB,
    );

    // Right: zoom status and shortcut hints.
    let pct = input.camera.zoom * ctx.pixels_per_point() as f64 * 100.0;
    let zoom_text = if input.camera.fit_mode {
        format!("Fit  |  {}", fmt_percent(pct))
    } else {
        fmt_percent(pct)
    };
    let zoom = painter.layout_no_wrap(zoom_text, FontId::proportional(13.5), TEXT);
    let hint = painter.layout_no_wrap(
        "F11 fullscreen  |  H help".to_string(),
        FontId::proportional(11.0),
        SUB,
    );
    let right_w = zoom.size().x.max(hint.size().x);
    let right_x = bar.right() - pad - right_w;
    painter.galley(
        pos2(
            right_x + (right_w - zoom.size().x),
            bar.top() + top_pad - 1.0,
        ),
        zoom,
        TEXT,
    );
    painter.galley(
        pos2(
            right_x + (right_w - hint.size().x),
            bar.bottom() - bottom_pad - hint.size().y,
        ),
        hint,
        SUB,
    );

    // Middle: progress, errors, notices or cache summary.
    let gap = 22.0f32;
    let mid_left = bar.left() + pad + left_w + gap;
    let mid_right = right_x - gap;
    let mid_w = mid_right - mid_left;
    if mid_w < 24.0 {
        return None;
    }
    let clip = Rect::from_min_max(
        pos2(mid_left, bar.top() + 1.0),
        pos2(mid_right, bar.bottom() - 1.0),
    );
    let painter = painter.with_clip_rect(clip);
    let top = bar.top() + 6.5;
    let status = input.builder_status;

    if status.active {
        let frac = status.fraction();
        let bytes_added = input.cache.data_bytes().saturating_sub(status.bytes_start);
        let title = if status.guard {
            format!("Preloading nearby area  {:.0}%", frac * 100.0)
        } else {
            format!("Rendering visible area  {:.0}%", frac * 100.0)
        };
        let detail = if mid_w >= 330.0 {
            format!(
                "{} / {} tiles  |  {} added  |  {:.1}s  |  LOD {}",
                fmt_u32(status.done),
                fmt_u32(status.wanted),
                fmt_bytes(bytes_added),
                status.elapsed_ms as f64 / 1000.0,
                status.display_level
            )
        } else {
            format!(
                "{} / {} tiles  |  {:.0}%",
                status.done,
                status.wanted,
                frac * 100.0
            )
        };
        let title = painter.layout_no_wrap(title, FontId::proportional(13.0), TEXT);
        let detail = painter.layout_no_wrap(detail, FontId::proportional(11.0), SUB);
        let bar_y = top + title.size().y + 3.0;
        let bar_h = 4.0f32;
        let track = Rect::from_min_size(pos2(mid_left, bar_y), vec2(mid_w, bar_h));
        painter.galley(pos2(mid_left, top), title, TEXT);
        painter.rect_filled(track, 2.0, Color32::from_rgb(40, 44, 53));
        let fill_w = (mid_w * frac.clamp(0.0, 1.0)).max(if frac > 0.0 { 2.0 } else { 0.0 });
        if fill_w > 0.0 {
            painter.rect_filled(
                Rect::from_min_size(pos2(mid_left, bar_y), vec2(fill_w, bar_h)),
                2.0,
                ACCENT,
            );
        }
        painter.galley(pos2(mid_left, bar_y + bar_h + 2.5), detail, SUB);
        return None;
    }

    if let Some(error) = status
        .error
        .as_deref()
        .filter(|_| status.generation == input.current_generation)
    {
        let title = painter.layout_no_wrap(
            "Render failed".to_string(),
            FontId::proportional(13.0),
            ERROR_TEXT,
        );
        let detail = painter.layout_no_wrap(truncate(error, 160), FontId::proportional(11.0), SUB);
        let title_h = title.size().y;
        painter.galley(pos2(mid_left, top), title, ERROR_TEXT);
        painter.galley(pos2(mid_left, top + title_h + 2.0), detail, SUB);
        return None;
    }

    let active_notice = input
        .notice
        .as_ref()
        .filter(|(_, until)| input.now < *until);
    let active_tile_error = input
        .tile_error
        .as_ref()
        .filter(|(_, until)| input.now < *until);

    let (line, color, deadline) = if let Some((message, until)) = active_notice {
        (
            format!("Notice: {}", truncate(message, 140)),
            ERROR_TEXT,
            Some(*until),
        )
    } else if input.prefetch_inflight > 0 {
        (
            format!(
                "Loading nearby tiles  |  {} in flight",
                input.prefetch_inflight
            ),
            SUB,
            None,
        )
    } else if let Some((message, until)) = active_tile_error {
        (
            format!("Tile load problem: {}", truncate(message, 120)),
            ERROR_TEXT,
            Some(*until),
        )
    } else {
        (
            format!(
                "Cache: {}  |  {} tile textures loaded",
                fmt_bytes(input.cache.data_bytes()),
                input.texture_count
            ),
            SUB,
            None,
        )
    };
    let galley = painter.layout_no_wrap(line, FontId::proportional(11.5), color);
    let y = bar.center().y - galley.size().y * 0.5;
    painter.galley(pos2(mid_left, y), galley, color);
    deadline
}

pub(super) struct HelpInfo<'a> {
    pub file_name: &'a str,
    pub source_path: &'a std::path::Path,
    pub file_size: u64,
    pub kind: SourceKind,
    pub pyramid: &'a Pyramid,
    pub cache: &'a ImageCache,
    pub camera: &'a Camera,
    pub ppp: f32,
    pub gpu_info: &'a str,
    pub texture_count: usize,
    pub texture_bytes: usize,
    pub cache_mb: u64,
}

pub(super) fn draw_help_overlay(ui: &mut Ui, full_rect: Rect, info: &HelpInfo<'_>) {
    let painter = ui.painter_at(full_rect);
    painter.rect_filled(
        full_rect,
        0.0,
        Color32::from_rgba_unmultiplied(0, 0, 0, 155),
    );

    let panel_w = 720.0f32.min(full_rect.width() - 36.0).max(300.0);
    let pad = 26.0f32;
    let wrap = panel_w - pad * 2.0;
    let mut galleys: Vec<(Arc<Galley>, f32)> = Vec::new();
    let mut push = |text: String, size: f32, color: Color32, gap_after: f32| {
        let galley = painter.layout(text, FontId::proportional(size), color, wrap);
        galleys.push((galley, gap_after));
    };

    push("GigaViewer".into(), 24.0, TEXT, 2.0);
    push(
        format!(
            "{}  |  {} x {}  |  {}",
            info.file_name,
            fmt_u32(info.pyramid.width),
            fmt_u32(info.pyramid.height),
            info.kind.format_name()
        ),
        13.0,
        SUB,
        14.0,
    );
    push("CONTROLS".into(), 11.0, ACCENT, 4.0);
    push(
        "Drag - pan          Wheel / pinch - zoom at pointer          Double-click - toggle fit / 1:1".into(),
        13.0,
        TEXT,
        3.0,
    );
    push(
        "F or Home - fit to window          1 or 0 - 100% (1:1)          + / - - zoom steps          Arrows - pan".into(),
        13.0,
        TEXT,
        3.0,
    );
    push(
        "F11 - clean fullscreen (hides the bottom bar, progress and idle cursor)".into(),
        13.0,
        TEXT,
        3.0,
    );
    push(
        "H, ? - toggle this panel          Esc - close help / exit fullscreen".into(),
        13.0,
        TEXT,
        14.0,
    );
    push("PROGRESSIVE DEMAND RENDERING".into(), 11.0, ACCENT, 4.0);
    push(
        "When the view settles, the visible tiles at the display LOD are requested first. A lower-priority job then prefetches a 2D guard band around the view (leading side first, following your recent pan direction). Changing the view cancels the running job and starts over for the new area; full-resolution tiles outside requested areas are never encoded or stored.".into(),
        13.0,
        TEXT,
        14.0,
    );
    push("IMAGE & CACHE".into(), 11.0, ACCENT, 4.0);
    push(
        format!(
            "Source: {}  ({})",
            info.source_path.display(),
            fmt_bytes(info.file_size)
        ),
        12.5,
        SUB,
        2.0,
    );
    push(
        format!(
            "Cache: {}  |  {} on disk  |  demand-built tiles ({} max at all levels)",
            info.cache.dir.display(),
            fmt_bytes(info.cache.data_bytes()),
            fmt_u32(info.pyramid.total_tiles)
        ),
        12.5,
        SUB,
        2.0,
    );
    push(
        format!(
            "Levels: {}  |  base tiles: {}  |  fine: JPEG q{} 4:4:4, coarse: raw RGB",
            info.pyramid.levels.len(),
            fmt_u64(info.pyramid.level(0).tiles_x as u64 * info.pyramid.level(0).tiles_y as u64),
            info.pyramid.cache_quality
        ),
        12.5,
        SUB,
        2.0,
    );
    push(
        format!(
            "GPU: {}  |  Texture cache: {} tiles, {}  |  Cache budget: {}",
            info.gpu_info,
            info.texture_count,
            fmt_bytes(info.texture_bytes as u64),
            if info.cache_mb == 0 {
                "unlimited".to_string()
            } else {
                format!("{} MB", info.cache_mb)
            }
        ),
        12.5,
        SUB,
        2.0,
    );
    let display_level = info
        .pyramid
        .display_level(info.camera.zoom as f32, info.ppp);
    push(
        format!(
            "Current LOD: one tile pixel ~ {} screen pixels  (level {})",
            fmt_lod_scale(info.camera.zoom, info.ppp, display_level),
            display_level
        ),
        12.5,
        SUB,
        2.0,
    );

    let total_h: f32 = galleys.iter().map(|(g, gap)| g.size().y + gap).sum::<f32>() + 12.0;
    let panel_h = (total_h + pad * 2.0).min(full_rect.height() - 32.0);
    let panel = Rect::from_min_size(
        pos2(
            full_rect.center().x - panel_w * 0.5,
            full_rect.center().y - panel_h * 0.5,
        ),
        vec2(panel_w, panel_h),
    );
    painter.rect_filled(
        panel,
        14.0,
        Color32::from_rgba_unmultiplied(17, 19, 24, 248),
    );
    painter.rect_stroke(
        panel,
        14.0,
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 28)),
        StrokeKind::Inside,
    );
    let mut y = panel.top() + pad;
    for (galley, gap) in galleys {
        let height = galley.size().y;
        if y + height > panel.bottom() - 8.0 {
            break;
        }
        painter.galley(pos2(panel.left() + pad, y), galley, Color32::WHITE);
        y += height + gap;
    }
}

pub(super) fn draw_empty_screen(ui: &mut Ui, rect: Rect, hovering: bool) {
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, BG);

    let panel_w = 660.0f32.min(rect.width() - 48.0).max(280.0);
    let panel_h = 300.0f32.min(rect.height() - 60.0).max(190.0);
    let panel = Rect::from_center_size(rect.center(), vec2(panel_w, panel_h));
    painter.rect_filled(panel, 16.0, CARD_BG);
    let border = if hovering {
        Stroke::new(2.0, ACCENT)
    } else {
        Stroke::new(1.0, BORDER_SUBTLE)
    };
    painter.rect_stroke(panel, 16.0, border, StrokeKind::Inside);

    let cx = panel.center().x;
    let title = painter.layout_no_wrap("GigaViewer".into(), FontId::proportional(30.0), TEXT);
    let subtitle = painter.layout_no_wrap(
        if hovering {
            "Release to open".to_string()
        } else {
            "Drop a JPEG or JPEG XL image here".to_string()
        },
        FontId::proportional(17.0),
        if hovering { ACCENT } else { TEXT },
    );
    let formats = painter.layout_no_wrap(
        "JPEG (.jpg, .jpeg)   |   JPEG XL (.jxl, .jpegxl)".to_string(),
        FontId::proportional(12.5),
        SUB,
    );
    let hint = painter.layout_no_wrap(
        "or start from a terminal:  gigaviewer <image>".to_string(),
        FontId::proportional(11.5),
        SUB,
    );
    let title_h = title.size().y;
    let subtitle_h = subtitle.size().y;
    let formats_h = formats.size().y;
    let total_h = title_h + 22.0 + subtitle_h + 14.0 + formats_h + 26.0 + hint.size().y;
    let mut y = panel.center().y - total_h * 0.5;
    let centered = |galley: Arc<Galley>, y: f32, color: Color32| {
        let width = galley.size().x;
        painter.galley(pos2(cx - width * 0.5, y), galley, color);
    };
    centered(title, y, TEXT);
    y += title_h + 22.0;
    centered(subtitle, y, if hovering { ACCENT } else { TEXT });
    y += subtitle_h + 14.0;
    centered(formats, y, SUB);
    y += formats_h + 26.0;
    centered(hint, y, SUB);
}

pub(super) fn draw_drop_overlay(ui: &mut Ui, rect: Rect) {
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, Color32::from_rgba_unmultiplied(0, 0, 0, 120));
    let panel = Rect::from_center_size(rect.center(), vec2(430.0, 124.0));
    painter.rect_filled(panel, 14.0, PANEL_BG);
    painter.rect_stroke(panel, 14.0, Stroke::new(2.0, ACCENT), StrokeKind::Inside);
    let title = painter.layout_no_wrap("Drop to open".into(), FontId::proportional(24.0), TEXT);
    let sub = painter.layout_no_wrap(
        "JPEG or JPEG XL  -  replaces the current image".to_string(),
        FontId::proportional(12.5),
        SUB,
    );
    let cx = panel.center().x;
    let title_w = title.size().x;
    let sub_w = sub.size().x;
    painter.galley(pos2(cx - title_w * 0.5, panel.top() + 30.0), title, TEXT);
    painter.galley(pos2(cx - sub_w * 0.5, panel.top() + 72.0), sub, SUB);
}

pub(super) fn draw_error_screen(ui: &mut Ui, rect: Rect, error: &str) {
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, BG);
    let panel_w = 720.0f32.min(rect.width() - 40.0).max(300.0);
    let wrap = panel_w - 56.0;
    let title = painter.layout(
        "Couldn't open this image".into(),
        FontId::proportional(24.0),
        TEXT,
        wrap,
    );
    let body = painter.layout(
        error.to_string(),
        FontId::proportional(14.0),
        ERROR_TEXT,
        wrap,
    );
    let hint = painter.layout(
        "GigaViewer opens JPEG (.jpg/.jpeg) and JPEG XL (.jxl/.jpegxl) images. TIFF is not supported. Drop another image here to try again.".into(),
        FontId::proportional(12.5),
        SUB,
        wrap,
    );
    let title_h = title.size().y;
    let body_h = body.size().y;
    let hint_h = hint.size().y;
    let h = 24.0 + title_h + 12.0 + body_h + 14.0 + hint_h + 24.0;
    let panel = Rect::from_min_size(
        pos2(rect.center().x - panel_w * 0.5, rect.center().y - h * 0.5),
        vec2(panel_w, h),
    );
    painter.rect_filled(panel, 14.0, Color32::from_rgb(20, 22, 28));
    painter.rect_stroke(
        panel,
        14.0,
        Stroke::new(1.0, BORDER_SUBTLE),
        StrokeKind::Inside,
    );
    let x = panel.left() + 28.0;
    let mut y = panel.top() + 24.0;
    painter.galley(pos2(x, y), title, TEXT);
    y += title_h + 12.0;
    painter.galley(pos2(x, y), body, ERROR_TEXT);
    y += body_h + 14.0;
    painter.galley(pos2(x, y), hint, SUB);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bottom_bar_height_tracks_small_windows() {
        let full = Rect::from_min_size(eframe::egui::Pos2::ZERO, vec2(1200.0, 800.0));
        assert_eq!(bottom_bar_height(full), BOTTOM_BAR_HEIGHT);
        let tiny = Rect::from_min_size(eframe::egui::Pos2::ZERO, vec2(300.0, 100.0));
        assert!((bottom_bar_height(tiny) - 30.0).abs() < 1e-4);
    }
}
