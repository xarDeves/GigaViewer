//! Bottom bar, overlays, settings panel and help panel drawing.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use eframe::egui::{self, Color32, FontId, Galley, Rect, Stroke, StrokeKind, Ui, pos2, vec2};

use crate::pipeline::PipelineStatus;
use crate::pyramid::Pyramid;

use crate::cache::ImageCache;
use crate::decode::SourceKind;
use crate::settings::{CacheConfig, LoadPath, Settings};

use super::camera::Camera;
use super::format::{
    fmt_bytes, fmt_lod_scale, fmt_percent, fmt_pixels, fmt_u32, fmt_u64, truncate,
};

pub(super) const BG: Color32 = Color32::from_rgb(11, 12, 15);
const BAR_BG: Color32 = Color32::from_rgb(12, 13, 17);
const BAR_TEXT: Color32 = Color32::from_rgb(194, 201, 212);
const BAR_SUB: Color32 = Color32::from_rgb(116, 125, 139);
const BAR_STATUS: Color32 = Color32::from_rgb(168, 179, 194);
const BAR_ACCENT: Color32 = Color32::from_rgb(72, 144, 184);
const BAR_TRACK: Color32 = Color32::from_rgb(24, 28, 35);
const BAR_BORDER: Color32 = Color32::from_rgba_premultiplied(255, 255, 255, 14);
const BAR_ERROR: Color32 = Color32::from_rgb(222, 160, 168);
const BAR_HOVER: Color32 = Color32::from_rgb(130, 184, 216);
const PANEL_BG: Color32 = Color32::from_rgb(17, 19, 24);
const CARD_BG: Color32 = Color32::from_rgb(15, 17, 22);
pub(super) const TEXT: Color32 = Color32::from_rgb(238, 241, 246);
pub(super) const SUB: Color32 = Color32::from_rgb(152, 160, 174);
pub(super) const ACCENT: Color32 = Color32::from_rgb(94, 200, 255);
pub(super) const ERROR_TEXT: Color32 = Color32::from_rgb(255, 190, 196);

const BORDER_SUBTLE: Color32 = Color32::from_rgba_premultiplied(255, 255, 255, 26);

pub(super) const BOTTOM_BAR_HEIGHT: f32 = 30.0;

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
    pub pipeline_status: &'a PipelineStatus,
    pub camera: &'a Camera,
    pub notice: &'a Option<(String, Instant)>,
    pub tile_error: &'a Option<(String, Instant)>,
    /// Tiles currently being loaded (visible tiles, fallbacks and prefetches).
    pub tiles_in_flight: usize,
    pub texture_count: usize,
    pub settings_open: bool,
    pub now: Instant,
}

pub(super) struct BottomBarResponse {
    pub settings_clicked: bool,
}

fn layout_fit(
    painter: &egui::Painter,
    text: &str,
    font: FontId,
    color: Color32,
    max_w: f32,
) -> Option<Arc<Galley>> {
    if max_w <= 1.0 || text.is_empty() {
        return None;
    }
    let mut limit = text.chars().count();
    loop {
        let galley = painter.layout_no_wrap(truncate(text, limit), font.clone(), color);
        if galley.size().x <= max_w {
            return Some(galley);
        }
        if limit <= 3 {
            return None;
        }
        let step = ((galley.size().x - max_w) / (font.size * 0.55)).ceil() as usize;
        limit = limit.saturating_sub(step.max(1)).max(3);
    }
}

/// Draws the windowed-mode bottom bar as a single discreet row:
/// file facts on the left, status/progress in the middle and zoom/shortcuts on
/// the right. The shortcut text is also a clickable settings button.
pub(super) fn draw_bottom_bar(
    ui: &mut Ui,
    ctx: &egui::Context,
    input: &BottomBarInput<'_>,
) -> BottomBarResponse {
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
        Stroke::new(1.0, BAR_BORDER),
    );
    if bar.width() <= 0.0 || bar.height() <= 0.0 {
        return BottomBarResponse {
            settings_clicked: false,
        };
    }

    let bar_w = bar.width();
    let compact = bar_w < 620.0;
    let pad = if compact { 8.0 } else { 12.0 };
    let gap = if compact { 10.0 } else { 18.0 };
    let status = input.pipeline_status;
    let has_progress = status.active && status.error.is_none();
    let row_center = bar.top() + (bar.height() - if has_progress { 2.0 } else { 0.0 }) * 0.5;

    // Right: zoom status and a compact, clickable settings hint.
    let pct = input.camera.zoom * ctx.pixels_per_point() as f64 * 100.0;
    let zoom_text = if input.camera.fit_mode {
        format!("Fit  ·  {}", fmt_percent(pct))
    } else {
        fmt_percent(pct)
    };
    let zoom = painter.layout_no_wrap(zoom_text, FontId::proportional(11.0), BAR_TEXT);
    let zoom_w = zoom.size().x;
    let hint_font = FontId::proportional(10.0);
    let hint_variants = [
        "S settings  ·  F11 fullscreen  ·  H help",
        "S settings  ·  F11 full  ·  H help",
        "S settings  ·  H help",
        "S settings",
        "S",
    ];
    let max_right = (bar_w * 0.42).max(96.0);
    let mut hint_text = hint_variants[hint_variants.len() - 1];
    let mut hint_w = 0.0f32;
    for text in hint_variants {
        let w = painter
            .layout_no_wrap(text.to_string(), hint_font.clone(), BAR_SUB)
            .size()
            .x;
        hint_text = text;
        hint_w = w;
        if zoom_w + 14.0 + w <= max_right {
            break;
        }
    }
    let hint_x = bar.right() - pad - hint_w;
    let hint_size = painter
        .layout_no_wrap(hint_text.to_string(), hint_font.clone(), BAR_SUB)
        .size();
    let hint_rect = Rect::from_min_size(pos2(hint_x, row_center - hint_size.y * 0.5), hint_size);
    let response = ui.interact(
        hint_rect.expand2(vec2(4.0, 3.0)),
        ui.scope_id().with("gv-settings-hint"),
        egui::Sense::click(),
    );
    let hint_color = if response.hovered() || input.settings_open {
        BAR_HOVER
    } else {
        BAR_SUB
    };
    let hint = painter.layout_no_wrap(hint_text.to_string(), hint_font, hint_color);
    painter.galley(
        pos2(hint_x, row_center - hint.size().y * 0.5),
        hint,
        hint_color,
    );
    if response.hovered() {
        ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let settings_clicked = response.clicked();

    let zoom_x = hint_x - 14.0 - zoom_w;
    painter.galley(
        pos2(zoom_x, row_center - zoom.size().y * 0.5),
        zoom,
        BAR_TEXT,
    );
    let right_start = zoom_x;

    // Left + middle share the space before the right-hand zoom/hint group.
    let left_x = bar.left() + pad;
    let left_area_end = (right_start - gap).max(left_x);
    let total_left_mid = (left_area_end - left_x).max(0.0);
    if total_left_mid >= 40.0 {
        let left_budget = (total_left_mid * 0.50).clamp(50.0, 430.0);
        let name_budget = (left_budget * 0.52).clamp(50.0, 220.0);
        let name_src = truncate(input.file_name, 44);
        let name = layout_fit(
            &painter,
            &name_src,
            FontId::proportional(11.5),
            BAR_TEXT,
            name_budget,
        );
        let mut left_total = 0.0f32;
        if let Some(galley) = name {
            painter.galley(
                pos2(left_x, row_center - galley.size().y * 0.5),
                galley.clone(),
                BAR_TEXT,
            );
            left_total = galley.size().x;
        }

        let dims = format!(
            "{} × {}",
            fmt_u32(input.pyramid.width),
            fmt_u32(input.pyramid.height)
        );
        let pixels = fmt_pixels(input.pyramid.width as u64 * input.pyramid.height as u64);
        let kind = input.kind.format_name();
        let info_variants = [
            format!("{dims}  ·  {pixels}  ·  {kind}"),
            format!("{dims}  ·  {kind}"),
            format!("{dims}  ·  {pixels}"),
            dims,
            pixels.clone(),
        ];
        if left_total > 0.0 {
            let item_gap = 8.0f32;
            let info_budget = left_budget - left_total - item_gap;
            if info_budget > 24.0 {
                let info_x = left_x + left_total + item_gap;
                for text in &info_variants {
                    let galley =
                        painter.layout_no_wrap(text.clone(), FontId::proportional(10.0), BAR_SUB);
                    if galley.size().x <= info_budget {
                        painter.galley(
                            pos2(info_x, row_center - galley.size().y * 0.5),
                            galley.clone(),
                            BAR_SUB,
                        );
                        left_total += item_gap + galley.size().x;
                        break;
                    }
                }
            }
        }

        // Middle: one-line progress/status/cache summary, centered in the
        // space between the file facts and the zoom group.
        let mid_left = left_x + left_total + gap;
        let mid_right = right_start - gap;
        let mid_w = mid_right - mid_left;
        if mid_w >= 36.0 {
            let active_notice = input
                .notice
                .as_ref()
                .filter(|(_, until)| input.now < *until);
            let active_tile_error = input
                .tile_error
                .as_ref()
                .filter(|(_, until)| input.now < *until);
            let mut variants: Vec<(String, Color32)> = Vec::new();
            if let Some((message, _)) = active_notice {
                // Notices report direct user-action outcomes (failed drops,
                // cache clears, settings errors), so they take precedence over
                // background progress for their short lifetime.
                variants.push((format!("Notice  -  {}", truncate(message, 140)), BAR_ERROR));
                variants.push((format!("Notice  -  {}", truncate(message, 60)), BAR_ERROR));
                variants.push(("Notice".into(), BAR_ERROR));
            } else if status.active {
                let frac = status.fraction();
                let pct = frac * 100.0;
                let bytes = status.bytes_written.max(1) as f64 / (1024.0 * 1024.0);
                let secs = status.elapsed_ms as f64 / 1000.0;
                if status.extreme && status.roi {
                    variants.push((
                        format!(
                            "Loading {pct:.0}%  ·  {} / {} tiles  ·  region decode  ·  {bytes:.1} MB  ·  {secs:.1}s",
                            fmt_u32(status.saved_tiles),
                            fmt_u32(status.total_tiles),
                        ),
                        BAR_STATUS,
                    ));
                    variants.push((
                        format!(
                            "Loading {pct:.0}%  ·  {} / {} tiles  ·  region  ·  {secs:.1}s",
                            fmt_u32(status.saved_tiles),
                            fmt_u32(status.total_tiles),
                        ),
                        BAR_STATUS,
                    ));
                    variants.push((
                        format!(
                            "{pct:.0}%  ·  {} / {} tiles  ·  {secs:.1}s",
                            fmt_u32(status.saved_tiles),
                            fmt_u32(status.total_tiles),
                        ),
                        BAR_STATUS,
                    ));
                    variants.push((
                        format!(
                            "{pct:.0}%  ·  {} / {}",
                            fmt_u32(status.saved_tiles),
                            fmt_u32(status.total_tiles),
                        ),
                        BAR_STATUS,
                    ));
                } else if status.extreme {
                    variants.push((
                        format!(
                            "Loading {pct:.0}%  ·  {} / {} tiles  ·  row scan {:.0}%  ·  {bytes:.1} MB  ·  {secs:.1}s",
                            fmt_u32(status.saved_tiles),
                            fmt_u32(status.total_tiles),
                            status.scan_percent,
                        ),
                        BAR_STATUS,
                    ));
                    variants.push((
                        format!(
                            "{pct:.0}%  ·  {} / {} tiles  ·  row scan {:.0}%",
                            fmt_u32(status.saved_tiles),
                            fmt_u32(status.total_tiles),
                            status.scan_percent,
                        ),
                        BAR_STATUS,
                    ));
                    variants.push((
                        format!("{pct:.0}%  ·  row scan {:.0}%", status.scan_percent),
                        BAR_STATUS,
                    ));
                } else {
                    variants.push((
                        format!(
                            "Building {pct:.0}%  ·  {} / {} tiles  ·  {bytes:.1} MB  ·  base {} / {}  ·  {secs:.1}s",
                            fmt_u32(status.saved_tiles),
                            fmt_u32(status.total_tiles),
                            fmt_u32(status.base_done),
                            fmt_u32(status.base_total),
                        ),
                        BAR_STATUS,
                    ));
                    variants.push((
                        format!(
                            "Building {pct:.0}%  ·  {} / {} tiles  ·  {bytes:.1} MB  ·  {secs:.1}s",
                            fmt_u32(status.saved_tiles),
                            fmt_u32(status.total_tiles),
                        ),
                        BAR_STATUS,
                    ));
                    variants.push((
                        format!(
                            "{pct:.0}%  ·  {} / {} tiles  ·  {secs:.1}s",
                            fmt_u32(status.saved_tiles),
                            fmt_u32(status.total_tiles),
                        ),
                        BAR_STATUS,
                    ));
                    variants.push((
                        format!(
                            "{pct:.0}%  ·  {} / {}",
                            fmt_u32(status.saved_tiles),
                            fmt_u32(status.total_tiles),
                        ),
                        BAR_STATUS,
                    ));
                }
            } else if let Some(error) = status.error.as_deref() {
                variants.push((format!("Failed  ·  {}", truncate(error, 140)), BAR_ERROR));
                variants.push((format!("Failed  ·  {}", truncate(error, 60)), BAR_ERROR));
                variants.push(("Image processing failed".into(), BAR_ERROR));
            } else if input.tiles_in_flight > 0 {
                variants.push((
                    format!("Loading tiles  ·  {} in flight", input.tiles_in_flight),
                    BAR_SUB,
                ));
                variants.push((format!("{} tiles loading", input.tiles_in_flight), BAR_SUB));
            } else if let Some((message, _)) = active_tile_error {
                variants.push((
                    format!("Tile load problem  ·  {}", truncate(message, 120)),
                    BAR_ERROR,
                ));
                variants.push(("Tile load problem".into(), BAR_ERROR));
            } else {
                let (mode, short_mode) = if input.cache.is_sparse() {
                    ("Sparse RAM cache", "Sparse RAM")
                } else if input.cache.is_memory() {
                    ("RAM cache", "RAM")
                } else {
                    ("Disk cache", "Disk")
                };
                let bytes = fmt_bytes(input.cache.data_bytes());
                variants.push((
                    format!(
                        "{mode}  ·  {bytes}  ·  {} tile textures loaded",
                        fmt_u32(input.texture_count as u32),
                    ),
                    BAR_SUB,
                ));
                variants.push((
                    format!(
                        "{short_mode}  ·  {bytes}  ·  {} tiles",
                        fmt_u32(input.texture_count as u32),
                    ),
                    BAR_SUB,
                ));
                variants.push((
                    format!("{bytes}  ·  {} tiles", fmt_u32(input.texture_count as u32)),
                    BAR_SUB,
                ));
                variants.push((bytes, BAR_SUB));
            }

            let clip = Rect::from_min_max(
                pos2(mid_left, bar.top()),
                pos2(
                    mid_right,
                    bar.bottom() - if has_progress { 2.0 } else { 0.0 },
                ),
            );
            let mid_painter = painter.with_clip_rect(clip);
            let font = FontId::proportional(10.5);
            for (index, (text, color)) in variants.iter().enumerate() {
                let galley = mid_painter.layout_no_wrap(text.clone(), font.clone(), *color);
                if galley.size().x <= mid_w || index + 1 == variants.len() {
                    let x = mid_left + ((mid_w - galley.size().x) * 0.5).max(0.0);
                    mid_painter.galley(pos2(x, row_center - galley.size().y * 0.5), galley, *color);
                    break;
                }
            }
        }
    }

    if has_progress {
        let frac = status.fraction().clamp(0.0, 1.0);
        let track_h = 2.0f32;
        let track =
            Rect::from_min_max(pos2(bar.left(), bar.bottom() - track_h), bar.right_bottom());
        painter.rect_filled(track, 0.0, BAR_TRACK);
        let fill_w = bar.width() * frac;
        if fill_w > 0.0 {
            painter.rect_filled(
                Rect::from_min_size(track.min, vec2(fill_w, track_h)),
                0.0,
                BAR_ACCENT,
            );
        }
    }

    BottomBarResponse { settings_clicked }
}

/// Draws the modal-ish settings window. Returns the requested action and
/// whether any setting changed (so the caller can persist it).
pub(super) fn draw_settings_panel(
    ctx: &egui::Context,
    open: &mut bool,
    input: SettingsPanelInput<'_>,
) -> (SettingsAction, bool) {
    let settings = input.settings;
    let before = settings.clone();
    let mut action = SettingsAction::None;
    let mut window_open = *open;
    let mut close_clicked = false;
    let hint = |text: &str| egui::RichText::new(text).size(11.0).color(SUB);
    egui::Window::new("Settings")
        .open(&mut window_open)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .default_width(560.0)
        .show(ctx, |ui| {
            ui.set_max_width(560.0);
            let max_height = (ctx.content_rect().height() * 0.72).max(220.0);
            egui::ScrollArea::vertical()
                .max_height(max_height)
                .show(ui, |ui| {
            ui.set_max_width(540.0);
            ui.heading("Cache & performance");
            ui.add_space(4.0);

            ui.label("Loading path");
            let path_hint = match settings.load_path {
                LoadPath::Full => {
                    "Default: decode the source once in one pass on open and cache the complete tile pyramid up front for the lowest-cost navigation. Best when the image fits comfortably in the cache."
                }
                LoadPath::Extreme => {
                    "For images too large for a full cache: after a view settles, load the visible display-level tiles and overview into a bounded LRU sparse RAM cache, folding completed visible tiles into coarse fallback ancestors. Same-row guard neighbors are accumulated from the same source scan but are published and folded only after all visible tiles are complete, best-effort and outside the protected cache budget. JPEG XL views decode only the frame groups intersecting the requested viewport region when predicted faster than streaming (up to 512 MP, in 48 MP tile-aligned regions; no full-width row scan, no guard-band pixels outside the screen), downsample directly to display resolution, and publish/upload in one batch; superseded renders stop at cancellation checkpoints. Coarse/whole JPEG XL views first show a provisional LF/DC-only preview (1/8 scale) while the full pass refines those tiles. JPEGs with restart markers decode only the aligned restart row band above the viewport; streaming scans for JPEG and fallback JPEG XL extend to lower rows on downward pans without restarting. Unassociated JPEG XL alpha is treated as opaque on this path, while other extra-channel layouts fall back to streaming. Disk cache options are ignored. Use Whole image whenever the image fits in RAM: it gives instant zoom/pan after one pass and correct alpha."
                }
            };
            ui.radio_value(
                &mut settings.load_path,
                LoadPath::Full,
                "Whole image on open (one-pass, full cache)",
            );
            ui.radio_value(
                &mut settings.load_path,
                LoadPath::Extreme,
                "On-demand sparse (JXL viewport region / bounded RAM)",
            );
            ui.label(hint(path_hint));
            ui.horizontal(|ui| {
                ui.label("Sparse cache budget (on-demand path):");
                ui.add_enabled(
                    settings.load_path == LoadPath::Extreme,
                    egui::DragValue::new(&mut settings.extreme_cache_mb)
                        .range(
                            crate::cache::MIN_SPARSE_CACHE_MB..=crate::cache::MAX_SPARSE_CACHE_MB,
                        )
                        .suffix(" MB")
                        .speed(16),
                );
                ui.label(hint("(bounded LRU RAM cache)"));
            });

            ui.add_space(6.0);
            ui.separator();
            ui.add_space(2.0);

            ui.checkbox(&mut settings.disk_cache, "Use disk cache");
            ui.label(hint(
                "Off (default): the full tile cache lives in RAM for this image session and is freed when the image closes; no cache files are written. On: cache tiles on disk under the cache root (whole-image path).",
            ));
            ui.add_enabled_ui(settings.disk_cache, |ui| {
                ui.checkbox(
                    &mut settings.retain_disk_cache,
                    "Retain disk cache after closing the image",
                );
                ui.label(hint(
                    "On (default when disk caching is enabled): reuse completed caches on the next open. Off: this image's disk cache is session-only and deleted when the image closes.",
                ));
                ui.horizontal(|ui| {
                    ui.label("Disk cache pruning budget:");
                    let enabled = input.cache_mb_override.is_none();
                    ui.add_enabled(
                        enabled,
                        egui::DragValue::new(&mut settings.cache_budget_mb)
                            .range(0..=crate::settings::MAX_CACHE_BUDGET_MB)
                            .suffix(" MB")
                            .speed(64),
                    );
                    if let Some(value) = input.cache_mb_override {
                        ui.label(hint(&format!("(--cache-mb {value} overrides)")));
                    } else {
                        ui.label(hint(
                            "(0 = unlimited; prunes older caches at open; active cache is kept until close)",
                        ));
                    }
                });
            });

            ui.add_space(6.0);
            ui.separator();
            ui.add_space(2.0);

            ui.horizontal(|ui| {
                ui.label("Cache JPEG quality (4:4:4):");
                let mut quality = settings.jpeg_quality as u32;
                if ui
                    .add(
                        egui::DragValue::new(&mut quality)
                            .range(60..=100)
                            .speed(1),
                    )
                    .changed()
                {
                    settings.jpeg_quality = quality as u8;
                }
                ui.label(hint("(a changed quality uses a separate cache)"));
            });

            ui.checkbox(
                &mut settings.prefetch_guard,
                "Prefetch a guard band of nearby cached tiles",
            );
            ui.label(hint(
                "Low-priority cached neighbor prefetch around the viewport, ordered in the recent pan direction.",
            ));

            ui.horizontal(|ui| {
                ui.label("JPEG XL worker threads:");
                let mut threads = settings.jxl_threads as u32;
                if ui
                    .add(
                        egui::DragValue::new(&mut threads)
                            .range(0..=crate::settings::MAX_JXL_THREADS as u32)
                            .speed(1),
                    )
                    .changed()
                {
                    settings.jxl_threads = threads as usize;
                }
                if settings.jxl_threads == 0 {
                    ui.label(hint(
                        "(0 = auto: 75% logical for streaming, physical cores for region decode)",
                    ));
                } else {
                    ui.label(hint("(GIGAVIEWER_THREADS env still overrides)"));
                }
            });

            ui.add_space(6.0);
            ui.separator();
            ui.add_space(2.0);

            if let Some(session) = input.session {
                ui.label(format!("Current image: {}", session.name));
                let mode = if session.sparse {
                    "sparse RAM only (no disk files, no dense index)".to_string()
                } else if session.memory {
                    "RAM only (no disk files)".to_string()
                } else {
                    format!("disk: {}", session.dir)
                };
                let state = if session.pipeline_error {
                    "failed"
                } else if session.pipeline_active {
                    "building"
                } else {
                    "idle"
                };
                let budget = if session.sparse {
                    let mb = input
                        .applied_config
                        .map(|cfg| cfg.extreme_cache_mb)
                        .unwrap_or(settings.extreme_cache_mb);
                    format!("{mb} MB sparse budget")
                } else if input.applied_config.is_some_and(|cfg| cfg.disk_cache) {
                    let mb = input
                        .applied_config
                        .map(|cfg| cfg.cache_budget_mb)
                        .unwrap_or(input.effective_cache_mb);
                    if mb == 0 {
                        "unlimited disk budget".to_string()
                    } else {
                        format!("{mb} MB disk budget")
                    }
                } else {
                    "RAM only (no disk budget)".to_string()
                };
                ui.label(hint(&format!(
                    "Session cache: {}  |  {} used  |  {}  |  pipeline {}",
                    mode,
                    fmt_bytes(session.data_bytes),
                    budget,
                    state
                )));
                if let Some(applied) = input.applied_config
                    && applied != settings.cache_config()
                {
                    ui.add_space(4.0);
                    ui.colored_label(
                        ACCENT,
                        "Cache/loading settings changed: applies when the image is reopened.",
                    );
                    if ui.button("Reopen image now").clicked() {
                        action = SettingsAction::ReopenImage;
                    }
                }
            } else {
                ui.label(hint("No image is open. Settings apply to the next image you open."));
            }

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if ui.button("Clear unused disk caches").clicked() {
                    action = SettingsAction::ClearDiskCache;
                }
                if ui.button("Reset defaults").clicked() {
                    *settings = Settings::default();
                }
                if ui.button("Close").clicked() {
                    close_clicked = true;
                }
            });
            ui.add_space(2.0);
            ui.label(hint(&format!(
                "Cache root: {}",
                input.cache_root.display()
            )));
            ui.label(hint(&format!(
                "Settings file: {}",
                input.settings_path.display()
            )));
                });
        });
    *open = window_open && !close_clicked;
    settings.sanitize();
    let changed = *settings != before;
    (action, changed)
}

pub(super) enum SettingsAction {
    None,
    ClearDiskCache,
    ReopenImage,
}

pub(super) struct SettingsPanelInput<'a> {
    pub settings: &'a mut Settings,
    pub cache_root: &'a Path,
    pub settings_path: &'a Path,
    pub cache_mb_override: Option<u64>,
    pub effective_cache_mb: u64,
    pub applied_config: Option<CacheConfig>,
    pub session: Option<&'a SettingsSessionInfo>,
}

pub(super) struct SettingsSessionInfo {
    pub name: String,
    pub memory: bool,
    pub sparse: bool,
    pub data_bytes: u64,
    pub dir: String,
    pub pipeline_active: bool,
    pub pipeline_error: bool,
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
    pub settings: &'a Settings,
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
        "H, ? - toggle this panel          S - settings (also the bottom-right hint)          Esc - close panel / exit fullscreen".into(),
        13.0,
        TEXT,
        14.0,
    );
    push("PROGRESSIVE STREAMING & CACHE".into(), 11.0, ACCENT, 4.0);
    push(
        "By default the source is decoded once in a single pass and the whole tile pyramid is cached up front for the lowest-cost browsing: a live low-resolution overview appears immediately, completed tiles are cached as they fold, the current viewport's tiles, ancestors and folded intermediates jump ahead of background encoding, and once the build completes every zoom level loads straight from the cache. Navigation keeps in-flight tile loads, pins coarse levels in GPU memory and keeps already-loaded finer tiles underneath while zooming out until coarser tiles arrive. A low-priority guard band prefetches neighbors. Settings also offer an on-demand sparse path for truly huge images: once a view settles, JPEG XL deep zooms decode only the groups intersecting the requested viewport region (fast region decode with prompt cancellation), coarse/whole JPEG XL views show an LF/DC-only preview refined by the full pass, JPEGs with restart markers skip to the aligned restart band above the viewport, and remaining streaming scans extend to lower rows on downward pans. Completed tiles fold into coarse fallbacks and only a bounded sparse RAM tile cache plus transient viewport accumulators and per-frame JXL globals are kept.".into(),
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
    let cache_line = if info.cache.is_sparse() {
        format!(
            "Cache: bounded sparse RAM only (on-demand path, {} MB LRU budget; no dense index, no disk files)  |  {} in use",
            info.settings.extreme_cache_mb,
            fmt_bytes(info.cache.data_bytes())
        )
    } else if info.cache.is_memory() {
        format!(
            "Cache: in-memory RAM only (freed when the image closes)  |  {} in use",
            fmt_bytes(info.cache.data_bytes())
        )
    } else {
        format!(
            "Cache: {}  |  {} in use  |  disk cache {}",
            info.cache.dir.display(),
            fmt_bytes(info.cache.data_bytes()),
            if info.settings.retain_disk_cache {
                "retained after closing"
            } else {
                "deleted when closing"
            }
        )
    };
    push(cache_line, 12.5, SUB, 2.0);
    let path_label = match info.settings.load_path {
        LoadPath::Full => "whole image pre-cached on open (one-pass)",
        LoadPath::Extreme => {
            "on-demand sparse: JXL region decode or chunked stream into LOD tiles + guard + overview"
        }
    };
    push(
        format!(
            "Mode: {}  |  JPEG q{} 4:4:4 fine, raw coarse  |  guard prefetch {}  |  JXL threads {}",
            path_label,
            info.pyramid.cache_quality,
            if info.settings.prefetch_guard {
                "on"
            } else {
                "off"
            },
            if info.settings.jxl_threads == 0 {
                "auto".to_string()
            } else {
                info.settings.jxl_threads.to_string()
            }
        ),
        12.5,
        SUB,
        2.0,
    );
    push(
        format!(
            "Levels: {}  |  base tiles: {}",
            info.pyramid.levels.len(),
            fmt_u64(info.pyramid.level(0).tiles_x as u64 * info.pyramid.level(0).tiles_y as u64),
        ),
        12.5,
        SUB,
        2.0,
    );
    let budget_text = if info.settings.load_path == LoadPath::Extreme {
        format!("{} MB sparse", info.settings.extreme_cache_mb)
    } else if info.settings.disk_cache {
        if info.cache_mb == 0 {
            "unlimited disk pruning".to_string()
        } else {
            format!("{} MB disk pruning budget", info.cache_mb)
        }
    } else {
        "RAM only".to_string()
    };
    push(
        format!(
            "GPU: {}  |  Texture cache: {} tiles, {}  |  Budget: {}",
            info.gpu_info,
            info.texture_count,
            fmt_bytes(info.texture_bytes as u64),
            budget_text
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
        "S - settings   |   or start from a terminal:  gigaviewer <image>".to_string(),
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

/// Small transient toast used on empty/error/fullscreen states where the
/// bottom bar is absent or does not otherwise show notices.
pub(super) fn draw_notice_toast(
    ui: &Ui,
    rect: Rect,
    notice: Option<&(String, Instant)>,
    now: Instant,
) {
    let Some((message, until)) = notice else {
        return;
    };
    if now >= *until {
        return;
    }
    let painter = ui.painter_at(rect);
    let max_w = (rect.width() - 80.0).clamp(180.0, 620.0);
    let text = painter.layout(
        message.clone(),
        FontId::proportional(13.0),
        ERROR_TEXT,
        max_w,
    );
    let size = vec2(
        (text.size().x + 28.0).min(max_w + 28.0),
        text.size().y + 18.0,
    );
    let center = pos2(rect.center().x, rect.bottom() - 62.0 - size.y * 0.5);
    let panel = Rect::from_center_size(center, size);
    painter.rect_filled(panel, 9.0, Color32::from_rgba_unmultiplied(20, 22, 28, 245));
    painter.rect_stroke(
        panel,
        9.0,
        Stroke::new(1.0, BORDER_SUBTLE),
        StrokeKind::Inside,
    );
    painter.galley(
        pos2(panel.left() + 14.0, panel.top() + 9.0),
        text,
        ERROR_TEXT,
    );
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
        let tiny = Rect::from_min_size(eframe::egui::Pos2::ZERO, vec2(300.0, 80.0));
        assert!((bottom_bar_height(tiny) - 24.0).abs() < 1e-4);
    }
}
