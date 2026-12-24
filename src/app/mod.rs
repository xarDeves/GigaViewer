//! GigaViewer GUI: GPU-composited tiled viewport with progressive fallback,
//! settled-view demand rendering, and directional guard-band prefetching.

mod camera;
mod format;
mod guard;
mod hud;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Color32, ColorImage, CursorIcon, Key, PointerButton, Pos2, Rect, Sense, TextureHandle,
    TextureOptions, pos2, vec2,
};

use crate::builder::DemandBuilder;
use crate::cache::{CacheSpec, ImageCache, prune_cache_root};
use crate::decode::{self, SourceKind};
use crate::pyramid::{CACHE_JPEG_QUALITY, Pyramid, TileKey};
use crate::tiles::{LoadResult, TileLoader};

use self::camera::Camera;
use self::guard::{TileRange, compute_guard_tiles};
use self::hud::{
    BG, BottomBarInput, HelpInfo, bottom_bar_height, draw_bottom_bar, draw_drop_overlay,
    draw_empty_screen, draw_error_screen, draw_help_overlay,
};

const VISIBLE_SETTLE_DELAY: Duration = Duration::from_millis(100);
const GUARD_PREFETCH_DELAY: Duration = Duration::from_millis(220);
const NOT_READY_COOLDOWN: Duration = Duration::from_millis(110);
const MAX_PREFETCH_TILES: usize = 640;
const MAX_TEXTURES: usize = 1280;
const OVERVIEW_UPLOAD_INTERVAL: Duration = Duration::from_millis(65);
const CURSOR_IDLE: Duration = Duration::from_millis(1500);
const FULLSCREEN_COMMAND_TIMEOUT: Duration = Duration::from_millis(1500);
const NOTICE_TTL: Duration = Duration::from_secs(6);
const TILE_ERROR_TTL: Duration = Duration::from_secs(6);
const KEY_PAN_STEP: f32 = 90.0;

#[derive(Clone)]
pub struct AppOptions {
    pub cache_root: PathBuf,
    pub cache_mb: u64,
    pub rebuild: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BuilderPhase {
    Visible,
    Guard,
}

#[derive(Clone, Debug, PartialEq)]
struct ViewSig {
    cx: f64,
    cy: f64,
    zoom: f64,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    ppp: f32,
}

struct ImageMeta {
    path: PathBuf,
    name: String,
    kind: SourceKind,
    file_size: u64,
}

struct GpuTile {
    texture: TextureHandle,
    last_used: u64,
    bytes: usize,
}

struct MissingTile {
    key: TileKey,
    center_dist: f32,
}

struct TileRequest<'a> {
    now: Instant,
    camera: &'a Camera,
    rect: Rect,
    display_level: u32,
    visible: TileRange,
    visible_missing: &'a [MissingTile],
    fallback_requests: &'a [TileKey],
}

/// Everything that belongs to one opened image. Replacing the session cleanly
/// cancels its background work and drops its GPU textures.
struct Session {
    meta: ImageMeta,
    pyramid: Arc<Pyramid>,
    cache: Arc<ImageCache>,
    builder: DemandBuilder,
    loader: TileLoader,

    view_generation: u64,
    view_sig: Option<ViewSig>,
    settle_deadline: Option<Instant>,
    guard_deadline: Option<Instant>,
    visible_requested_generation: u64,
    prefetch_done: bool,
    failed_generation: Option<u64>,
    builder_job_phase: Option<BuilderPhase>,
    builder_was_active: bool,

    textures: HashMap<TileKey, GpuTile>,
    texture_bytes: usize,
    overview_tex: Option<TextureHandle>,
    overview_version: u64,
    last_overview_upload: Option<Instant>,
    in_flight: HashSet<TileKey>,
    prefetch_inflight: HashSet<TileKey>,
    not_ready: HashMap<TileKey, Instant>,
    tile_error: Option<(String, Instant)>,
}

impl Drop for Session {
    fn drop(&mut self) {
        self.builder.cancel();
    }
}

impl Session {
    fn open(
        ctx: &egui::Context,
        path: &Path,
        cache_root: &Path,
        cache_mb: u64,
        force_rebuild: bool,
    ) -> anyhow::Result<Self> {
        let info = decode::inspect(path)?;
        let pyramid = Arc::new(Pyramid::new(info.width, info.height, CACHE_JPEG_QUALITY)?);
        let spec = CacheSpec::for_source(path, pyramid.as_ref())?;
        let cache = ImageCache::open_or_create(cache_root, spec, force_rebuild)?;

        // Cache pruning walks every cache directory; keep it off the UI thread.
        if cache_mb > 0 {
            let root = cache_root.to_path_buf();
            let keep = cache.dir.clone();
            let budget = cache_mb.saturating_mul(1024 * 1024);
            let _ = thread::Builder::new()
                .name("gv-prune".into())
                .spawn(move || prune_cache_root(&root, &keep, budget));
        }

        let builder_ctx = ctx.clone();
        let builder = DemandBuilder::new(
            path.to_path_buf(),
            info.kind,
            (*pyramid).clone(),
            cache.clone(),
            Box::new(move || builder_ctx.request_repaint()),
        )?;

        let loader_ctx = ctx.clone();
        let loader_workers = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .div_ceil(2)
            .clamp(2, 6);
        let loader = TileLoader::new(
            cache.clone(),
            Box::new(move || loader_ctx.request_repaint()),
            loader_workers,
        )?;

        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "image".into());
        let file_size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        ctx.send_viewport_cmd(egui::ViewportCommand::Title(format!("GigaViewer — {name}")));

        Ok(Self {
            meta: ImageMeta {
                path: path.to_path_buf(),
                name,
                kind: info.kind,
                file_size,
            },
            pyramid,
            cache,
            builder,
            loader,
            view_generation: 0,
            view_sig: None,
            settle_deadline: None,
            guard_deadline: None,
            visible_requested_generation: 0,
            prefetch_done: false,
            failed_generation: None,
            builder_job_phase: None,
            builder_was_active: false,
            textures: HashMap::new(),
            texture_bytes: 0,
            overview_tex: None,
            overview_version: 0,
            last_overview_upload: None,
            in_flight: HashSet::new(),
            prefetch_inflight: HashSet::new(),
            not_ready: HashMap::new(),
            tile_error: None,
        })
    }

    fn image_size(&self) -> (f64, f64) {
        (self.pyramid.width as f64, self.pyramid.height as f64)
    }

    fn sync_view(
        &mut self,
        ctx: &egui::Context,
        camera: &Camera,
        rect: Rect,
        ppp: f32,
        now: Instant,
    ) {
        let sig = ViewSig {
            cx: camera.center[0],
            cy: camera.center[1],
            zoom: camera.zoom,
            x: rect.left(),
            y: rect.top(),
            w: rect.width(),
            h: rect.height(),
            ppp,
        };
        if self.view_sig.as_ref() == Some(&sig) {
            return;
        }
        self.view_sig = Some(sig);
        self.view_generation = self.view_generation.wrapping_add(1).max(1);
        self.loader.set_generation(self.view_generation);
        self.builder.cancel();
        self.visible_requested_generation = 0;
        self.builder_job_phase = None;
        self.failed_generation = None;
        self.prefetch_done = false;
        self.prefetch_inflight.clear();
        self.not_ready.clear();
        let settle = now + VISIBLE_SETTLE_DELAY;
        self.settle_deadline = Some(settle);
        self.guard_deadline = Some(settle + GUARD_PREFETCH_DELAY);
        ctx.request_repaint_after(VISIBLE_SETTLE_DELAY + Duration::from_millis(10));
    }

    fn upload_tile(&mut self, ctx: &egui::Context, key: TileKey, rgb: Vec<u8>, frame_no: u64) {
        let (tw, th) = self.pyramid.tile_dims(key);
        let expected = tw as usize * th as usize * 3;
        if rgb.len() != expected || tw == 0 || th == 0 {
            self.tile_error = Some((
                format!(
                    "tile {key:?}: decoded {} bytes, expected {expected}",
                    rgb.len()
                ),
                Instant::now() + TILE_ERROR_TTL,
            ));
            return;
        }
        let image = ColorImage::from_rgb([tw as usize, th as usize], &rgb);
        let texture = ctx.load_texture(
            format!("tile-{}-{}-{}", key.level, key.tx, key.ty),
            image,
            TextureOptions::LINEAR,
        );
        let bytes = tw as usize * th as usize * 4;
        let tile = GpuTile {
            texture,
            last_used: frame_no,
            bytes,
        };
        if let Some(old) = self.textures.insert(key, tile) {
            self.texture_bytes = self.texture_bytes.saturating_sub(old.bytes);
        }
        self.texture_bytes += bytes;
    }

    fn drain_loader(&mut self, ctx: &egui::Context, now: Instant, frame_no: u64) {
        let mut batch = Vec::new();
        while let Some(result) = self.loader.try_recv() {
            batch.push(result);
            if batch.len() >= 256 {
                ctx.request_repaint();
                break;
            }
        }
        let mut canceled_seen = false;
        for result in batch {
            match result {
                LoadResult::Ready { key, rgb } => {
                    self.in_flight.remove(&key);
                    self.prefetch_inflight.remove(&key);
                    self.not_ready.remove(&key);
                    self.upload_tile(ctx, key, rgb, frame_no);
                }
                LoadResult::NotReady { key } => {
                    self.in_flight.remove(&key);
                    self.prefetch_inflight.remove(&key);
                    self.not_ready.insert(key, now + NOT_READY_COOLDOWN);
                }
                LoadResult::Canceled { key } => {
                    self.in_flight.remove(&key);
                    self.prefetch_inflight.remove(&key);
                    canceled_seen = true;
                }
                LoadResult::Failed { key, error } => {
                    self.in_flight.remove(&key);
                    self.prefetch_inflight.remove(&key);
                    self.tile_error =
                        Some((format!("tile {key:?}: {error}"), now + TILE_ERROR_TTL));
                }
            }
        }
        if self.not_ready.len() > 4096 {
            self.not_ready.clear();
        }
        // A stale-generation load may have occupied an `in_flight` slot for a
        // tile that the completed guard pass wanted to load. Re-open guard
        // scheduling once no builder job owns the state so that tile is retried.
        if canceled_seen
            && self.prefetch_done
            && self.builder_job_phase.is_none()
            && self.failed_generation != Some(self.view_generation)
        {
            self.prefetch_done = false;
            self.guard_deadline = Some(now);
            ctx.request_repaint();
        }
    }

    fn evict_textures(&mut self, protected: &HashSet<TileKey>) {
        if self.textures.len() <= MAX_TEXTURES {
            return;
        }
        let mut items: Vec<(u64, TileKey)> = self
            .textures
            .iter()
            .filter(|(key, _)| !protected.contains(key) && !self.in_flight.contains(key))
            .map(|(key, tile)| (tile.last_used, *key))
            .collect();
        items.sort_by_key(|(last_used, _)| *last_used);
        let mut excess = self.textures.len().saturating_sub(MAX_TEXTURES);
        for (_, key) in items {
            if excess == 0 {
                break;
            }
            if let Some(tile) = self.textures.remove(&key) {
                self.texture_bytes = self.texture_bytes.saturating_sub(tile.bytes);
                excess -= 1;
            }
        }
    }

    fn update_overview_texture(&mut self, ctx: &egui::Context, now: Instant, force: bool) {
        let due = force
            || self
                .last_overview_upload
                .is_none_or(|t| now.duration_since(t) >= OVERVIEW_UPLOAD_INTERVAL);
        if !due {
            return;
        }
        let snapshot = {
            let overview = self.builder.overview().lock().unwrap();
            let version = overview.version();
            if version > 1 && version != self.overview_version {
                Some((
                    version,
                    overview.width,
                    overview.height,
                    overview.copy_pixels(),
                ))
            } else {
                None
            }
        };
        let Some((version, width, height, pixels)) = snapshot else {
            return;
        };
        let image = ColorImage::from_rgba_premultiplied([width as usize, height as usize], &pixels);
        if let Some(texture) = &mut self.overview_tex {
            texture.set(image, TextureOptions::LINEAR);
        } else {
            self.overview_tex =
                Some(ctx.load_texture("overview-live", image, TextureOptions::LINEAR));
        }
        self.overview_version = version;
        self.last_overview_upload = Some(now);
    }

    fn request_tiles(&mut self, ctx: &egui::Context, request: &TileRequest<'_>) {
        let TileRequest {
            now,
            camera,
            rect,
            display_level,
            visible,
            visible_missing,
            fallback_requests,
        } = *request;
        let generation = self.view_generation;
        let build_failed = self.failed_generation == Some(generation);
        let loader = &self.loader;

        // 1. Visible exact-level tiles first, nearest the view center first.
        let mut missing: Vec<&MissingTile> = visible_missing.iter().collect();
        missing.sort_by(|a, b| a.center_dist.total_cmp(&b.center_dist));
        for tile in missing {
            let key = tile.key;
            if self.not_ready.get(&key).is_some_and(|t| *t > now) {
                continue;
            }
            if self.textures.contains_key(&key) {
                continue;
            }
            // After a builder failure, only tiles that already exist in the
            // cache can still be loaded; don't poll for tiles nobody will build.
            if build_failed && !self.cache.has(key) {
                continue;
            }
            if self.in_flight.insert(key) {
                loader.enqueue_high(key, generation);
            }
        }

        // 2. Coarse fallback tiles for missing areas with no ancestor texture.
        for key in fallback_requests {
            if self.textures.contains_key(key) {
                continue;
            }
            if self.not_ready.get(key).is_some_and(|t| *t > now) {
                continue;
            }
            if build_failed && !self.cache.has(*key) {
                continue;
            }
            if self.in_flight.insert(*key) {
                loader.enqueue_high(*key, generation);
            }
        }

        // 3a. Visible builder phase: once the view has been stable briefly,
        //     request only the missing visible tiles at the display LOD.
        let visible_settled = self.settle_deadline.is_some_and(|d| now >= d);
        if visible_settled && self.visible_requested_generation != generation && !build_failed {
            self.visible_requested_generation = generation;
            let wanted_visible: Vec<TileKey> = visible_missing
                .iter()
                .map(|m| m.key)
                .filter(|key| !self.cache.has(*key) && !self.textures.contains_key(key))
                .collect();
            if !wanted_visible.is_empty()
                && self
                    .builder
                    .request(wanted_visible, generation, display_level, false)
                    .is_some()
            {
                self.builder_job_phase = Some(BuilderPhase::Visible);
                self.builder_was_active = true;
            }
            ctx.request_repaint();
        }
        let visible_job_active =
            self.builder_job_phase == Some(BuilderPhase::Visible) && self.builder.is_active();

        // 3b. Guard phase: only after the longer settle delay and once the
        //     visible job is no longer running.
        let guard_due = self.guard_deadline.is_some_and(|d| now >= d);
        if guard_due
            && self.visible_requested_generation == generation
            && !self.prefetch_done
            && self.failed_generation != Some(generation)
            && !visible_job_active
        {
            self.prefetch_done = true;
            let guard =
                compute_guard_tiles(&self.pyramid, camera, rect, display_level, visible, |key| {
                    self.textures.contains_key(&key)
                });
            let mut guard_used = Vec::new();
            for key in guard.into_iter().take(MAX_PREFETCH_TILES) {
                guard_used.push(key);
                if self.textures.contains_key(&key) {
                    continue;
                }
                if self.in_flight.insert(key) {
                    self.prefetch_inflight.insert(key);
                    loader.enqueue_low(key, generation);
                }
            }
            let wanted_guard: Vec<TileKey> = guard_used
                .into_iter()
                .filter(|key| !self.cache.has(*key) && !self.textures.contains_key(key))
                .collect();
            if !wanted_guard.is_empty()
                && self
                    .builder
                    .request(wanted_guard, generation, display_level, true)
                    .is_some()
            {
                self.builder_job_phase = Some(BuilderPhase::Guard);
                self.builder_was_active = true;
            }
            ctx.request_repaint();
        }
    }

    fn on_builder_finished(&mut self, ctx: &egui::Context, now: Instant) {
        let active = self.builder.is_active();
        let mut changed = false;
        if self.builder_was_active
            && !active
            && let Some(phase) = self.builder_job_phase.take()
        {
            let status = self.builder.status();
            if status.error.is_some() {
                // Never automatically retry a failing job for this view.
                self.failed_generation = Some(status.generation);
                if phase == BuilderPhase::Guard {
                    self.prefetch_done = true;
                }
            } else {
                // Newly written tiles may satisfy earlier NotReady results.
                self.not_ready.clear();
                if phase == BuilderPhase::Guard {
                    // Re-run guard scheduling once so cached guard tiles are
                    // picked up by the texture loader without a new build.
                    self.prefetch_done = false;
                    self.guard_deadline = Some(now);
                }
            }
            changed = true;
        }
        self.builder_was_active = active;
        if changed {
            ctx.request_repaint();
        }
    }

    fn draw_view(
        &mut self,
        ui: &mut egui::Ui,
        rect: Rect,
        camera: &Camera,
        ppp: f32,
        now: Instant,
        frame_no: u64,
    ) {
        let ctx = ui.ctx().clone();
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, BG);
        let pyramid = self.pyramid.clone();
        let uv_full = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));

        let img_rect = Rect::from_min_max(
            camera.image_to_view(rect, 0.0, 0.0),
            camera.image_to_view(rect, pyramid.width as f64, pyramid.height as f64),
        );
        painter.rect_filled(img_rect.expand(1.0), 0.0, Color32::from_rgb(17, 19, 24));
        let img_clip = img_rect.intersect(rect);
        if img_clip.is_positive()
            && let Some(texture) = &self.overview_tex
        {
            painter
                .with_clip_rect(img_clip)
                .image(texture.id(), img_rect, uv_full, Color32::WHITE);
        }

        let display_level = pyramid.display_level(camera.zoom as f32, ppp);
        let lv = pyramid.level(display_level);
        let tile_scale = (1u64 << display_level.min(63)) as f64;
        let tile_px = crate::pyramid::TILE as f64 * tile_scale;

        let half_w = rect.width() as f64 * 0.5 / camera.zoom;
        let half_h = rect.height() as f64 * 0.5 / camera.zoom;
        let x_min = (camera.center[0] - half_w).max(0.0);
        let x_max = (camera.center[0] + half_w).min(pyramid.width as f64);
        let y_min = (camera.center[1] - half_h).max(0.0);
        let y_max = (camera.center[1] + half_h).min(pyramid.height as f64);
        let tx0 = (x_min / tile_px)
            .floor()
            .clamp(0.0, lv.tiles_x.saturating_sub(1) as f64) as u32;
        let tx1 = (((x_max - 1e-6) / tile_px).floor())
            .clamp(0.0, lv.tiles_x.saturating_sub(1) as f64) as u32;
        let ty0 = (y_min / tile_px)
            .floor()
            .clamp(0.0, lv.tiles_y.saturating_sub(1) as f64) as u32;
        let ty1 = (((y_max - 1e-6) / tile_px).floor())
            .clamp(0.0, lv.tiles_y.saturating_sub(1) as f64) as u32;
        let visible = TileRange::new(tx0, ty0, tx1, ty1);

        let mut protected: HashSet<TileKey> = HashSet::new();
        let mut visible_missing: Vec<MissingTile> = Vec::new();
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                let key = TileKey::new(display_level, tx, ty);
                let (x0, y0, x1, y1) = pyramid.canvas_rect(key);
                let srect = Rect::from_min_max(
                    camera.image_to_view(rect, x0 as f64, y0 as f64),
                    camera.image_to_view(rect, x1 as f64, y1 as f64),
                );
                let clip = srect.intersect(rect);
                if !clip.is_positive() {
                    continue;
                }
                if let Some(tile) = self.textures.get_mut(&key) {
                    tile.last_used = frame_no;
                    protected.insert(key);
                    painter.with_clip_rect(clip).image(
                        tile.texture.id(),
                        srect,
                        uv_full,
                        Color32::WHITE,
                    );
                } else {
                    let center = clip.center();
                    let view_center = rect.center();
                    let center_dist =
                        (center.x - view_center.x).powi(2) + (center.y - view_center.y).powi(2);
                    visible_missing.push(MissingTile { key, center_dist });
                }
            }
        }

        // Coarse ancestor fallback for missing exact tiles.
        let max_depth = pyramid.max_level().saturating_sub(display_level);
        let mut fallback_requests: Vec<TileKey> = Vec::new();
        let mut fallback_dedup: HashSet<TileKey> = HashSet::new();
        for missing in &visible_missing {
            let (mx0, my0, mx1, my1) = pyramid.canvas_rect(missing.key);
            let missing_rect = Rect::from_min_max(
                camera.image_to_view(rect, mx0 as f64, my0 as f64),
                camera.image_to_view(rect, mx1 as f64, my1 as f64),
            );
            let mut found = false;
            for steps in 1..=max_depth {
                let ancestor = pyramid.ancestor(missing.key, steps);
                let (ax0, ay0, ax1, ay1) = pyramid.canvas_rect(ancestor);
                let ancestor_rect = Rect::from_min_max(
                    camera.image_to_view(rect, ax0 as f64, ay0 as f64),
                    camera.image_to_view(rect, ax1 as f64, ay1 as f64),
                );
                let clip = missing_rect.intersect(ancestor_rect).intersect(rect);
                if !clip.is_positive() {
                    continue;
                }
                if let Some(tile) = self.textures.get_mut(&ancestor) {
                    tile.last_used = frame_no;
                    let id = tile.texture.id();
                    protected.insert(ancestor);
                    painter
                        .with_clip_rect(clip)
                        .image(id, ancestor_rect, uv_full, Color32::WHITE);
                    found = true;
                    break;
                }
            }
            if !found && display_level < pyramid.max_level() {
                for steps in 1..=max_depth {
                    let candidate = pyramid.ancestor(missing.key, steps);
                    if self.textures.contains_key(&candidate) {
                        break;
                    }
                    let in_cache = self.cache.has(candidate);
                    if in_cache || candidate.level >= pyramid.raw_from_level {
                        if fallback_dedup.insert(candidate) {
                            fallback_requests.push(candidate);
                        }
                        break;
                    }
                }
            }
        }

        self.request_tiles(
            &ctx,
            &TileRequest {
                now,
                camera,
                rect,
                display_level,
                visible,
                visible_missing: &visible_missing,
                fallback_requests: &fallback_requests,
            },
        );
        self.evict_textures(&protected);
    }

    fn schedule_repaint(&self, ctx: &egui::Context, now: Instant, builder_active: bool) {
        let mut next: Option<Duration> = None;
        let mut consider = |deadline: Instant| {
            let remaining = deadline.saturating_duration_since(now);
            if next.is_none_or(|current| remaining < current) {
                next = Some(remaining);
            }
        };
        if builder_active {
            consider(now + Duration::from_millis(35));
        } else {
            if let Some(deadline) = self.settle_deadline
                && deadline > now
            {
                consider(deadline);
            }
            if let Some(deadline) = self.guard_deadline
                && deadline > now
                && self.visible_requested_generation == self.view_generation
                && !self.prefetch_done
                && self.failed_generation != Some(self.view_generation)
            {
                consider(deadline);
            }
        }
        if let Some((_, until)) = &self.tile_error
            && *until > now
        {
            consider(*until);
        }
        if let Some(earliest) = self.not_ready.values().filter(|t| **t > now).min() {
            consider(*earliest);
        }
        if !self.in_flight.is_empty() || !self.prefetch_inflight.is_empty() {
            consider(now + Duration::from_millis(100));
        }
        if let Some(wait) = next {
            if wait.is_zero() {
                ctx.request_repaint();
            } else {
                ctx.request_repaint_after(wait);
            }
        }
    }
}

struct GlobalInput {
    f11: bool,
    help: bool,
    escape: bool,
    dropped: Vec<PathBuf>,
    files_hovering: bool,
}

pub struct GigaViewerApp {
    session: Option<Session>,
    init_error: Option<String>,
    notice: Option<(String, Instant)>,
    gpu_info: String,
    cache_root: PathBuf,
    cache_mb: u64,
    camera: Camera,
    help_open: bool,
    fullscreen: bool,
    fullscreen_pending: Option<(bool, Instant)>,
    last_pointer_pos: Option<Pos2>,
    last_pointer_activity: Instant,
    frame_no: u64,
}

impl GigaViewerApp {
    pub fn new(cc: &eframe::CreationContext<'_>, path: Option<PathBuf>, opts: AppOptions) -> Self {
        let ctx = cc.egui_ctx.clone();
        let gpu_info = cc
            .wgpu_render_state
            .as_ref()
            .map(|state| {
                let info = state.adapter.get_info();
                format!(
                    "{} ({:?}, driver {})",
                    info.name, info.backend, info.driver_info
                )
            })
            .unwrap_or_else(|| "unknown".to_string());
        let mut app = Self {
            session: None,
            init_error: None,
            notice: None,
            gpu_info,
            cache_root: opts.cache_root.clone(),
            cache_mb: opts.cache_mb,
            camera: Camera::default(),
            help_open: false,
            fullscreen: false,
            fullscreen_pending: None,
            last_pointer_pos: None,
            last_pointer_activity: Instant::now(),
            frame_no: 0,
        };
        if let Some(path) = path {
            match Session::open(&ctx, &path, &app.cache_root, app.cache_mb, opts.rebuild) {
                Ok(session) => app.session = Some(session),
                Err(e) => app.init_error = Some(format!("{e:#}")),
            }
        }
        app
    }

    fn report_open_error(&mut self, ctx: &egui::Context, message: String) {
        if self.session.is_some() {
            // Clean fullscreen hides the bottom bar, which is where transient
            // notices appear; leave fullscreen so the error is visible.
            if self.fullscreen {
                self.set_fullscreen(ctx, false, Instant::now());
            }
            self.notice = Some((message, Instant::now() + NOTICE_TTL));
        } else {
            self.init_error = Some(message);
        }
        ctx.request_repaint();
    }

    /// Opens (or replaces the current image with) `path`. The existing session
    /// is kept if validation or session setup fails.
    fn load_image(&mut self, ctx: &egui::Context, path: &Path) -> bool {
        if !path.is_file() {
            self.report_open_error(ctx, format!("Not a file: {}", path.display()));
            return false;
        }
        // Dropping the image that is already open is a no-op: keeping the
        // existing session avoids fighting over its cache lock and retains
        // its current view and progress.
        if let Some(session) = &self.session
            && let (Ok(new_path), Ok(current_path)) = (
                std::fs::canonicalize(path),
                std::fs::canonicalize(&session.meta.path),
            )
            && new_path == current_path
        {
            self.notice = None;
            ctx.request_repaint();
            return true;
        }
        match Session::open(ctx, path, &self.cache_root, self.cache_mb, false) {
            Ok(session) => {
                self.session = Some(session);
                self.init_error = None;
                self.notice = None;
                self.help_open = false;
                self.camera = Camera::default();
                ctx.request_repaint();
                true
            }
            Err(e) => {
                self.report_open_error(ctx, format!("Cannot open {}: {e:#}", path.display()));
                false
            }
        }
    }

    fn global_input(ctx: &egui::Context) -> GlobalInput {
        ctx.input(|i| {
            let mut dropped = Vec::new();
            for file in &i.raw.dropped_files {
                dropped.push(file.path().to_path_buf());
            }
            GlobalInput {
                f11: i.key_pressed(Key::F11),
                help: i.key_pressed(Key::H) || i.key_pressed(Key::Questionmark),
                escape: i.key_pressed(Key::Escape),
                dropped,
                files_hovering: !i.raw.hovered_files.is_empty(),
            }
        })
    }

    fn set_fullscreen(&mut self, ctx: &egui::Context, on: bool, now: Instant) {
        if self.fullscreen == on {
            return;
        }
        self.fullscreen = on;
        self.fullscreen_pending = Some((on, now));
        if on {
            self.help_open = false;
            self.last_pointer_activity = now;
        }
        ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(on));
    }

    fn adopt_fullscreen(&mut self, actual: bool, now: Instant) {
        self.fullscreen = actual;
        self.help_open = false;
        if actual {
            self.last_pointer_activity = now;
        }
    }

    fn sync_fullscreen(&mut self, ctx: &egui::Context, now: Instant) {
        let actual = ctx.input(|i| i.viewport().fullscreen);
        if let Some((wanted, sent_at)) = self.fullscreen_pending {
            if actual == Some(wanted) {
                self.fullscreen_pending = None;
            } else if now.saturating_duration_since(sent_at) >= FULLSCREEN_COMMAND_TIMEOUT {
                self.fullscreen_pending = None;
                if let Some(actual) = actual {
                    self.adopt_fullscreen(actual, now);
                }
            }
        } else if let Some(actual) = actual
            && actual != self.fullscreen
        {
            self.adopt_fullscreen(actual, now);
        }
    }

    fn handle_global_keys(&mut self, ctx: &egui::Context, input: &GlobalInput, now: Instant) {
        if input.f11 {
            self.set_fullscreen(ctx, !self.fullscreen, now);
        }
        if input.help && self.session.is_some() {
            if self.fullscreen {
                self.set_fullscreen(ctx, false, now);
                self.help_open = true;
            } else {
                self.help_open = !self.help_open;
            }
        }
        if input.escape {
            if self.help_open {
                self.help_open = false;
            } else if self.fullscreen {
                self.set_fullscreen(ctx, false, now);
            } else if self.session.is_none() && self.init_error.is_some() {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
    }

    fn handle_view_input(
        &mut self,
        ui: &mut egui::Ui,
        rect: Rect,
        ppp: f32,
        now: Instant,
        image_w: f64,
        image_h: f64,
    ) {
        let ctx = ui.ctx().clone();
        let response = ui.interact(
            rect,
            ui.scope_id().with("gigaviewer_viewport"),
            Sense::click_and_drag(),
        );
        struct Input {
            fit: bool,
            native: bool,
            zoom_in: bool,
            zoom_out: bool,
            left: bool,
            right: bool,
            up: bool,
            down: bool,
            pointer: Option<Pos2>,
            wheel_points: f64,
            zoom_delta: f32,
            primary_down: bool,
            any_pointer_down: bool,
            button_activity: bool,
        }
        let input = ctx.input(|i| {
            let mut wheel_points = 0.0f64;
            for event in &i.events {
                if let egui::Event::MouseWheel {
                    unit,
                    delta,
                    modifiers,
                    ..
                } = event
                {
                    if modifiers.ctrl || modifiers.command {
                        continue;
                    }
                    let scale = match unit {
                        egui::MouseWheelUnit::Point => 1.0,
                        egui::MouseWheelUnit::Line => 40.0,
                        egui::MouseWheelUnit::Page => 400.0,
                    };
                    wheel_points += delta.y as f64 * scale;
                }
            }
            Input {
                fit: i.key_pressed(Key::F) || i.key_pressed(Key::Home),
                native: i.key_pressed(Key::Num1) || i.key_pressed(Key::Num0),
                zoom_in: i.key_pressed(Key::Plus) || i.key_pressed(Key::Equals),
                zoom_out: i.key_pressed(Key::Minus),
                left: i.key_pressed(Key::ArrowLeft),
                right: i.key_pressed(Key::ArrowRight),
                up: i.key_pressed(Key::ArrowUp),
                down: i.key_pressed(Key::ArrowDown),
                pointer: i.pointer.latest_pos(),
                wheel_points,
                zoom_delta: i.zoom_delta(),
                primary_down: i.pointer.primary_down(),
                any_pointer_down: i.pointer.any_down(),
                button_activity: i.pointer.any_pressed() || i.pointer.any_released(),
            }
        });

        let pointer_changed = input.pointer != self.last_pointer_pos;
        self.last_pointer_pos = input.pointer;
        if pointer_changed
            || input.any_pointer_down
            || input.button_activity
            || input.wheel_points.abs() > 0.001
            || (input.zoom_delta - 1.0).abs() > 1e-4
        {
            self.last_pointer_activity = now;
        }

        let interacting = !self.help_open;
        if interacting {
            if input.fit {
                self.camera.apply_fit(image_w, image_h, rect);
            } else if input.native {
                let native = Camera::native_zoom(ppp);
                self.camera.zoom_about(
                    image_w,
                    image_h,
                    rect,
                    rect.center(),
                    native / self.camera.zoom,
                    ppp,
                );
            } else {
                if input.zoom_in {
                    self.camera
                        .zoom_about(image_w, image_h, rect, rect.center(), 1.25, ppp);
                }
                if input.zoom_out {
                    self.camera
                        .zoom_about(image_w, image_h, rect, rect.center(), 1.0 / 1.25, ppp);
                }
            }
            let mut pan_x = 0.0f32;
            let mut pan_y = 0.0f32;
            if input.left {
                pan_x -= KEY_PAN_STEP;
            }
            if input.right {
                pan_x += KEY_PAN_STEP;
            }
            if input.up {
                pan_y -= KEY_PAN_STEP;
            }
            if input.down {
                pan_y += KEY_PAN_STEP;
            }
            if pan_x != 0.0 || pan_y != 0.0 {
                self.camera
                    .pan_camera_screen(image_w, image_h, rect, ppp, pan_x, pan_y);
            }

            if response.dragged_by(PointerButton::Primary) {
                let delta = response.drag_delta();
                if delta.x != 0.0 || delta.y != 0.0 {
                    self.camera
                        .pan_content_screen(image_w, image_h, rect, ppp, delta.x, delta.y);
                }
            }

            let mut factor = 1.0f64;
            if input.wheel_points.abs() > 0.001 {
                factor *= ((input.wheel_points / 40.0) * 0.18).exp();
            }
            if (input.zoom_delta - 1.0).abs() > 1e-4 {
                factor *= input.zoom_delta as f64;
            }
            if (factor - 1.0).abs() > 1e-9
                && let Some(anchor) = input.pointer.filter(|p| rect.contains(*p))
            {
                self.camera
                    .zoom_about(image_w, image_h, rect, anchor, factor, ppp);
            }

            if response.double_clicked_by(PointerButton::Primary) {
                let anchor = response
                    .interact_pointer_pos()
                    .unwrap_or(rect.center())
                    .clamp(rect.min + vec2(1.0, 1.0), rect.max - vec2(1.0, 1.0));
                let native = Camera::native_zoom(ppp);
                if self.camera.fit_mode || self.camera.is_native(ppp) {
                    if self.camera.fit_mode {
                        self.camera.zoom_about(
                            image_w,
                            image_h,
                            rect,
                            anchor,
                            native / self.camera.zoom,
                            ppp,
                        );
                    } else {
                        self.camera.apply_fit(image_w, image_h, rect);
                    }
                } else {
                    self.camera.zoom_about(
                        image_w,
                        image_h,
                        rect,
                        anchor,
                        native / self.camera.zoom,
                        ppp,
                    );
                }
            }
        }

        let primary_down = input.primary_down;
        let dragging = interacting
            && (response.dragged_by(PointerButton::Primary)
                || (response.hovered() && primary_down));
        if self.fullscreen {
            let idle = now.saturating_duration_since(self.last_pointer_activity);
            if idle >= CURSOR_IDLE && !primary_down {
                ctx.set_cursor_icon(CursorIcon::None);
            } else {
                ctx.set_cursor_icon(if dragging {
                    CursorIcon::Grabbing
                } else {
                    CursorIcon::Default
                });
                if !primary_down {
                    ctx.request_repaint_after(CURSOR_IDLE.saturating_sub(idle));
                }
            }
        } else if interacting && dragging {
            ctx.set_cursor_icon(CursorIcon::Grabbing);
        } else if interacting && response.hovered() {
            ctx.set_cursor_icon(CursorIcon::Grab);
        } else {
            ctx.set_cursor_icon(CursorIcon::Default);
        }
    }
}

impl eframe::App for GigaViewerApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let full_rect = ui.max_rect();
        let now = Instant::now();
        self.frame_no = self.frame_no.wrapping_add(1);
        let ppp = ctx.pixels_per_point();

        self.sync_fullscreen(&ctx, now);
        let global = Self::global_input(&ctx);

        // Drag & drop works in every state: empty window, error screen, or
        // replacing an already open image.
        if !global.dropped.is_empty() {
            for path in &global.dropped {
                if self.load_image(&ctx, path) {
                    break;
                }
            }
            ctx.request_repaint();
        }
        self.handle_global_keys(&ctx, &global, now);

        if self.session.is_none() {
            if self.init_error.is_some() {
                draw_error_screen(
                    ui,
                    full_rect,
                    self.init_error.as_deref().unwrap_or("Unknown error"),
                );
                if global.files_hovering {
                    draw_drop_overlay(ui, full_rect);
                }
            } else {
                draw_empty_screen(ui, full_rect, global.files_hovering);
            }
            return;
        }

        let view_rect = if self.fullscreen {
            full_rect
        } else {
            let bar_h = bottom_bar_height(full_rect);
            Rect::from_min_max(
                full_rect.min,
                pos2(full_rect.max.x, full_rect.max.y - bar_h),
            )
        };

        {
            let session = self.session.as_mut().unwrap();
            session.drain_loader(&ctx, now, self.frame_no);
        }
        let (image_w, image_h) = self.session.as_ref().unwrap().image_size();
        self.camera.prepare(image_w, image_h, view_rect, ppp);
        self.handle_view_input(ui, view_rect, ppp, now, image_w, image_h);

        let session = self.session.as_mut().unwrap();
        session.sync_view(&ctx, &self.camera, view_rect, ppp, now);
        // Resolve jobs that finished since the previous frame before deciding
        // whether to request visible/guard work in this one.
        session.on_builder_finished(&ctx, now);
        let builder_active_before = session.builder.is_active();
        session.update_overview_texture(&ctx, now, !builder_active_before);
        session.draw_view(ui, view_rect, &self.camera, ppp, now, self.frame_no);

        if !self.fullscreen {
            let bar_h = bottom_bar_height(full_rect);
            let status = session.builder.status();
            let bar_input = BottomBarInput {
                full_rect,
                bar_h,
                file_name: &session.meta.name,
                pyramid: &session.pyramid,
                kind: session.meta.kind,
                cache: &session.cache,
                builder_status: &status,
                current_generation: session.view_generation,
                camera: &self.camera,
                notice: &self.notice,
                tile_error: &session.tile_error,
                prefetch_inflight: session.prefetch_inflight.len(),
                texture_count: session.textures.len(),
                now,
            };
            let _ = draw_bottom_bar(ui, &ctx, &bar_input);
            if self.help_open {
                let help = HelpInfo {
                    file_name: &session.meta.name,
                    source_path: &session.meta.path,
                    file_size: session.meta.file_size,
                    kind: session.meta.kind,
                    pyramid: &session.pyramid,
                    cache: &session.cache,
                    camera: &self.camera,
                    ppp,
                    gpu_info: &self.gpu_info,
                    texture_count: session.textures.len(),
                    texture_bytes: session.texture_bytes,
                    cache_mb: self.cache_mb,
                };
                draw_help_overlay(ui, full_rect, &help);
            }
        }
        if global.files_hovering {
            draw_drop_overlay(ui, full_rect);
        }

        session.on_builder_finished(&ctx, now);
        let builder_active = session.builder.is_active();
        session.schedule_repaint(&ctx, now, builder_active);

        // Notice expiry repaint.
        if let Some((_, until)) = &self.notice
            && *until > now
        {
            ctx.request_repaint_after(*until - now);
        }
        // Fullscreen command timeout repaint when the OS has not echoed yet.
        if let Some((_, sent_at)) = self.fullscreen_pending
            && let Some(wait) =
                FULLSCREEN_COMMAND_TIMEOUT.checked_sub(now.saturating_duration_since(sent_at))
        {
            ctx.request_repaint_after(wait);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::builder::JobStatus;

    #[test]
    fn error_status_is_only_shown_for_the_current_view_generation() {
        let status = JobStatus {
            error: Some("old failure".into()),
            generation: 6,
            ..Default::default()
        };
        let visible_for = |generation: u64| {
            status
                .error
                .as_deref()
                .filter(|_| status.generation == generation)
                .is_some()
        };
        assert!(!visible_for(7));
        assert!(visible_for(6));
    }
}
