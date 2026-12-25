//! GigaViewer GUI: GPU-composited tiled viewport with a live overview,
//! cache-backed progressive tiles, and directional guard-band prefetching.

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

use crate::cache::{
    CacheSpec, ImageCache, cleanup_stale_sessions, clear_unlocked_cache_root, prune_cache_root,
};
use crate::decode::{self, SourceKind};
use crate::pipeline::Pipeline;
use crate::pyramid::{Pyramid, TILE, TileKey};
use crate::settings::{CacheConfig, LoadPath, Settings};
use crate::tiles::{LoadResult, TileLoader};

use self::camera::Camera;
use self::guard::{TileRange, compute_guard_tiles};
use self::hud::{
    BG, BottomBarInput, HelpInfo, SettingsAction, SettingsPanelInput, SettingsSessionInfo,
    bottom_bar_height, draw_bottom_bar, draw_drop_overlay, draw_empty_screen, draw_error_screen,
    draw_help_overlay, draw_notice_toast, draw_settings_panel,
};

const GUARD_PREFETCH_DELAY: Duration = Duration::from_millis(140);
const GUARD_RECHECK_INTERVAL: Duration = Duration::from_millis(220);
const NOT_READY_COOLDOWN: Duration = Duration::from_millis(90);
const MAX_PREFETCH_TILES: usize = 640;
/// Wait for the view to settle before starting a new sparse source pass;
/// continuous wheel/drag gestures otherwise spawn a stream of full JXL decodes.
/// Discrete view jumps (no recent change) use the shorter delay so a single
/// wheel click or key pan starts decoding promptly.
const SPARSE_SETTLE_DELAY: Duration = Duration::from_millis(110);
const SPARSE_QUICK_SETTLE_DELAY: Duration = Duration::from_millis(45);
/// Two view changes closer together than this are treated as one continuous
/// gesture.
const VIEW_GESTURE_GAP: Duration = Duration::from_millis(140);
/// Extra nearby tiles included in a sparse source pass so small pans stay
/// inside the already-requested region instead of restarting the decoder.
const MAX_SPARSE_GUARD_REQUEST: usize = 48;
const MAX_TEXTURES: usize = 1280;
/// Coarse pyramid levels holding at most this many tiles are pinned in the GPU
/// texture cache so zooming back out always has a ready fallback (and the
/// pinned set stays small: roughly 4/3 of this count across all pinned levels).
const COARSE_PIN_TILES: u64 = 128;
/// How many finer levels may be drawn as fallback underneath missing
/// display-level tiles (e.g. while zooming out after exploring a region).
const FINER_FALLBACK_LEVELS: u32 = 3;
/// Upper bound on finer fallback textures drawn in one frame, keeping the
/// fallback pass cheap even when the viewport is missing many exact tiles.
const MAX_FINER_DRAWS: usize = 512;
const MAX_LOADER_RESULTS_PER_FRAME: usize = 24;
/// Sparse raw cache hits are uploaded directly on the UI thread (nearest the
/// view center first) instead of taking a loader-worker round trip. The cap
/// bounds texture upload work in any single frame.
const MAX_DIRECT_UPLOADS_PER_FRAME: usize = 64;
const OVERVIEW_UPLOAD_INTERVAL: Duration = Duration::from_millis(33);
const CURSOR_IDLE: Duration = Duration::from_millis(1500);
const FULLSCREEN_COMMAND_TIMEOUT: Duration = Duration::from_millis(1500);
const NOTICE_TTL: Duration = Duration::from_secs(10);
const TILE_ERROR_TTL: Duration = Duration::from_secs(6);
const SETTINGS_SAVE_DEBOUNCE: Duration = Duration::from_millis(350);
const KEY_PAN_STEP: f32 = 90.0;

#[derive(Clone)]
pub struct AppOptions {
    pub cache_root: PathBuf,
    /// CLI `--cache-mb` override; when set it wins over the saved setting.
    pub cache_mb_override: Option<u64>,
    pub rebuild: bool,
    pub settings: Settings,
    pub settings_path: PathBuf,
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
    /// Cache content revision of the uploaded pixels.
    revision: u64,
    /// True when these pixels came from a rough LF preview tile.
    provisional: bool,
}

struct MissingTile {
    key: TileKey,
    center_dist: f32,
}

/// A tile cache load currently owned by the tile loader pool. High-priority
/// loads stay tracked across view changes and their results are always kept;
/// only stale queued prefetches are canceled.
struct InFlightTile {
    generation: u64,
}

struct TileRequest<'a> {
    ctx: &'a egui::Context,
    frame_no: u64,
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
    pipeline: Pipeline,
    loader: TileLoader,
    config: CacheConfig,
    prefetch_guard: bool,

    view_generation: u64,
    view_sig: Option<ViewSig>,
    guard_deadline: Option<Instant>,
    prioritize_deadline: Option<Instant>,
    last_view_change: Option<Instant>,

    textures: HashMap<TileKey, GpuTile>,
    texture_bytes: usize,
    overview_tex: Option<TextureHandle>,
    overview_version: u64,
    last_overview_upload: Option<Instant>,
    /// Textures at or above this level are never evicted from the GPU cache.
    coarse_pin_level: u32,
    in_flight: HashMap<TileKey, InFlightTile>,
    not_ready: HashMap<TileKey, Instant>,
    failed_tiles: HashMap<TileKey, Instant>,
    tile_error: Option<(String, Instant)>,
}

impl Session {
    fn open(
        ctx: &egui::Context,
        path: &Path,
        cache_root: &Path,
        cache_mb: u64,
        force_rebuild: bool,
        settings: &Settings,
    ) -> anyhow::Result<Self> {
        let info = decode::inspect(path)?;
        let pyramid = Arc::new(Pyramid::new(
            info.width,
            info.height,
            settings.jpeg_quality,
        )?);
        let cache = match settings.load_path {
            LoadPath::Extreme => {
                // Bounded sparse RAM cache: no disk files, no dense tile index.
                ImageCache::new_sparse(pyramid.as_ref(), settings.extreme_cache_mb)
            }
            LoadPath::Full => {
                pyramid.validate_full_cache_size()?;
                if settings.disk_cache {
                    let spec = CacheSpec::for_source(path, pyramid.as_ref())?;
                    if settings.retain_disk_cache {
                        ImageCache::open_or_create(cache_root, spec, force_rebuild)?
                    } else {
                        // Session-only disk cache: fresh directory, deleted on close.
                        ImageCache::open_session(cache_root, spec)?
                    }
                } else {
                    // RAM-only default: never creates cache directories or files.
                    ImageCache::new_memory(pyramid.as_ref())
                }
            }
        };

        // Cache maintenance walks cache directories; keep it off the UI thread.
        if cache.is_disk() {
            let root = cache_root.to_path_buf();
            let keep = cache.dir.clone();
            let budget = cache_mb.saturating_mul(1024 * 1024);
            let prune = settings.retain_disk_cache && budget > 0;
            let _ = thread::Builder::new()
                .name("gv-prune".into())
                .spawn(move || {
                    cleanup_stale_sessions(&root);
                    if prune {
                        prune_cache_root(&root, &keep, budget);
                    }
                });
        }

        let notify_ctx = ctx.clone();
        let notify = Box::new(move || notify_ctx.request_repaint());
        let source_path = path.to_path_buf();
        let pyramid_copy = (*pyramid).clone();
        let pipeline = match settings.load_path {
            LoadPath::Full => {
                Pipeline::start(source_path, info.kind, pyramid_copy, cache.clone(), notify)?
            }
            LoadPath::Extreme => Pipeline::start_extreme(
                source_path,
                info.kind,
                pyramid_copy,
                cache.clone(),
                notify,
            )?,
        };

        let loader_ctx = ctx.clone();
        let loader_workers = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .div_ceil(2)
            .clamp(4, 8);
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
        let coarse_pin_level = coarse_pin_level(&pyramid);

        Ok(Self {
            meta: ImageMeta {
                path: path.to_path_buf(),
                name,
                kind: info.kind,
                file_size,
            },
            pyramid,
            cache,
            pipeline,
            loader,
            config: settings.cache_config(),
            prefetch_guard: settings.prefetch_guard,
            view_generation: 0,
            view_sig: None,
            guard_deadline: None,
            prioritize_deadline: None,
            last_view_change: None,
            textures: HashMap::new(),
            texture_bytes: 0,
            overview_tex: None,
            overview_version: 0,
            last_overview_upload: None,
            coarse_pin_level,
            in_flight: HashMap::new(),
            not_ready: HashMap::new(),
            failed_tiles: HashMap::new(),
            tile_error: None,
        })
    }

    fn set_prefetch_guard(&mut self, enabled: bool, now: Instant) {
        if enabled && !self.prefetch_guard && self.guard_deadline.is_none() {
            self.guard_deadline = Some(now + Duration::from_millis(10));
        }
        if !enabled {
            self.guard_deadline = None;
        }
        self.prefetch_guard = enabled;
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
        let rapid = self
            .last_view_change
            .is_some_and(|t| now.saturating_duration_since(t) < VIEW_GESTURE_GAP);
        self.last_view_change = Some(now);
        self.view_generation = self.view_generation.wrapping_add(1).max(1);
        // Cancel queued low-priority guard prefetches immediately so stale
        // loads do not compete with the new viewport and their keys can be
        // requested at high priority in this same frame.
        for key in self.loader.set_generation(self.view_generation) {
            self.in_flight.remove(&key);
        }
        // Loads already handed to the tile loader stay tracked: their results
        // are valid pixels and are applied even if the view moved on.
        self.not_ready.clear();
        self.failed_tiles.clear();
        self.guard_deadline = Some(now + GUARD_PREFETCH_DELAY);
        let sparse = self.pipeline.is_sparse();
        // If the active sparse pass no longer covers the visible tiles and
        // the new view overlaps it little (or changed display level), stop it
        // right now instead of letting it decode off-screen work through the
        // settle delay. A high-overlap pan keeps the pass running: it may
        // finish within the brief settle window and populate the cache for
        // most of the new viewport, leaving only the edge tiles to decode.
        if sparse && self.pipeline.is_active() {
            let (display_level, visible) = visible_tile_range(&self.pyramid, camera, rect, ppp);
            let active = self.pipeline.sparse_active_required();
            let mut visible_count = 0u32;
            let mut in_active = 0u32;
            let mut uncovered = false;
            for ty in visible.y0..=visible.y1 {
                for tx in visible.x0..=visible.x1 {
                    visible_count += 1;
                    let key = TileKey::new(display_level, tx, ty);
                    if active.as_ref().is_some_and(|(level, required)| {
                        *level == display_level && required.contains(&key)
                    }) {
                        in_active += 1;
                    } else {
                        let final_on_gpu = self
                            .textures
                            .get(&key)
                            .is_some_and(|tile| !tile.provisional);
                        if !final_on_gpu && !self.cache.has_final(key) {
                            uncovered = true;
                        }
                    }
                }
            }
            let high_overlap = active.as_ref().is_some_and(|(level, _)| {
                *level == display_level && in_active.saturating_mul(5) >= visible_count * 3
            });
            if uncovered && !high_overlap {
                self.pipeline.cancel_sparse();
            }
        }
        // The full build reorders queued encoder work on this very frame. The
        // sparse path starts its first pass immediately. Subsequent discrete
        // view jumps use a short settle delay; continuous gestures use the
        // longer delay so wheel/drag streams do not restart decodes per tick.
        let prioritize_delay = if sparse && self.view_generation > 1 {
            if rapid {
                SPARSE_SETTLE_DELAY
            } else {
                SPARSE_QUICK_SETTLE_DELAY
            }
        } else {
            Duration::ZERO
        };
        self.prioritize_deadline = Some(now + prioritize_delay);
        ctx.request_repaint();
    }

    fn upload_tile(
        &mut self,
        ctx: &egui::Context,
        key: TileKey,
        rgb: &[u8],
        revision: u64,
        provisional: bool,
        frame_no: u64,
    ) {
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
            self.failed_tiles
                .insert(key, Instant::now() + Duration::from_secs(5));
            return;
        }
        let image = ColorImage::from_rgb([tw as usize, th as usize], rgb);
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
            revision,
            provisional,
        };
        if let Some(old) = self.textures.insert(key, tile) {
            self.texture_bytes = self.texture_bytes.saturating_sub(old.bytes);
        }
        self.texture_bytes += bytes;
    }

    fn drain_loader(&mut self, ctx: &egui::Context, now: Instant, frame_no: u64) {
        for _ in 0..MAX_LOADER_RESULTS_PER_FRAME {
            let Some(result) = self.loader.try_recv() else {
                break;
            };
            match result {
                LoadResult::Ready {
                    key,
                    rgb,
                    generation,
                    revision,
                    provisional,
                } => {
                    if self
                        .in_flight
                        .get(&key)
                        .is_some_and(|f| f.generation == generation)
                    {
                        self.in_flight.remove(&key);
                    }
                    self.not_ready.remove(&key);
                    self.failed_tiles.remove(&key);
                    // Drop a payload that was refined, removed, or replaced
                    // while this load was in flight. The next frame re-requests
                    // the current cache revision.
                    if self.cache.tile_revision(key) != Some(revision) {
                        ctx.request_repaint();
                        continue;
                    }
                    // A ready tile is always worth keeping: even if the view
                    // moved on, its texture makes panning back instant.
                    let needs_upload = match self.textures.get_mut(&key) {
                        Some(tile) if tile.revision == revision => {
                            tile.last_used = frame_no;
                            false
                        }
                        _ => true,
                    };
                    if needs_upload {
                        self.upload_tile(ctx, key, &rgb, revision, provisional, frame_no);
                    }
                }
                LoadResult::NotReady { key, generation } => {
                    if self
                        .in_flight
                        .get(&key)
                        .is_some_and(|f| f.generation == generation)
                    {
                        self.in_flight.remove(&key);
                        self.not_ready.insert(key, now + NOT_READY_COOLDOWN);
                    }
                }
                LoadResult::Canceled { key, generation } => {
                    if self
                        .in_flight
                        .get(&key)
                        .is_some_and(|f| f.generation == generation)
                    {
                        self.in_flight.remove(&key);
                    }
                }
                LoadResult::Failed {
                    key,
                    error,
                    generation,
                } => {
                    if self
                        .in_flight
                        .get(&key)
                        .is_some_and(|f| f.generation == generation)
                    {
                        self.in_flight.remove(&key);
                        self.failed_tiles.insert(key, now + Duration::from_secs(5));
                        self.tile_error =
                            Some((format!("tile {key:?}: {error}"), now + TILE_ERROR_TTL));
                    }
                }
            }
        }
        if self.not_ready.len() > 4096 {
            self.not_ready.clear();
        }
        if self.failed_tiles.len() > 4096 {
            self.failed_tiles.clear();
        }
        if self.loader.has_pending_results() {
            ctx.request_repaint_after(Duration::from_millis(4));
        }
    }

    fn evict_textures(&mut self, protected: &HashSet<TileKey>) {
        if self.textures.len() <= MAX_TEXTURES {
            return;
        }
        let pin_from = self.coarse_pin_level;
        let mut items: Vec<(u64, TileKey)> = self
            .textures
            .iter()
            .filter(|(key, _)| {
                !protected.contains(key)
                    && !self.in_flight.contains_key(key)
                    && key.level < pin_from
            })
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
        let version = {
            let overview = self.pipeline.overview().lock().unwrap();
            overview.version()
        };
        if version <= 1 || version == self.overview_version {
            return;
        }
        let interval = OVERVIEW_UPLOAD_INTERVAL;
        let due = force
            || self.last_overview_upload.is_none_or(|t| {
                let elapsed = now.duration_since(t);
                if elapsed >= interval {
                    true
                } else {
                    ctx.request_repaint_after(interval - elapsed);
                    false
                }
            });
        if !due {
            return;
        }
        let snapshot = {
            let overview = self.pipeline.overview().lock().unwrap();
            if overview.version() > 1 && overview.version() != self.overview_version {
                Some((
                    overview.version(),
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

    /// Re-uploads GPU textures whose provisional preview tile was replaced by
    /// a final decode. Refreshing in place avoids a one-frame fallback flicker.
    fn refresh_refined_tiles(&mut self, ctx: &egui::Context, frame_no: u64) {
        for key in self.pipeline.take_refined_tiles() {
            self.not_ready.remove(&key);
            self.failed_tiles.remove(&key);
            match self.cache.load_tile_arc_versioned(key) {
                Ok(Some(tile)) => {
                    self.upload_tile(
                        ctx,
                        key,
                        &tile.rgb,
                        tile.revision,
                        tile.provisional,
                        frame_no,
                    );
                }
                Ok(None) | Err(_) => {
                    if let Some(tile) = self.textures.remove(&key) {
                        self.texture_bytes = self.texture_bytes.saturating_sub(tile.bytes);
                    }
                }
            }
        }
    }

    fn request_tiles(&mut self, request: &TileRequest<'_>) {
        let TileRequest {
            ctx,
            frame_no,
            now,
            camera,
            rect,
            display_level,
            visible,
            visible_missing,
            fallback_requests,
        } = *request;
        let generation = self.view_generation;
        let sparse = self.pipeline.is_sparse();

        // 1. Visible exact-level tiles first, nearest the view center first.
        //    Cached tiles are requested immediately; no settle delay. Sparse
        //    raw hits are uploaded directly in this frame (up to a bounded
        //    budget) so a finished ROI batch appears without worker-queue and
        //    result-drain hops.
        let mut missing: Vec<&MissingTile> = visible_missing.iter().collect();
        missing.sort_by(|a, b| a.center_dist.total_cmp(&b.center_dist));
        let mut direct_uploads = 0usize;
        for tile in &missing {
            let key = tile.key;
            if self.not_ready.get(&key).is_some_and(|t| *t > now) {
                continue;
            }
            if self.failed_tiles.get(&key).is_some_and(|t| *t > now) {
                continue;
            }
            if self.textures.contains_key(&key) || self.in_flight.contains_key(&key) {
                continue;
            }
            if sparse && direct_uploads < MAX_DIRECT_UPLOADS_PER_FRAME {
                // One cache lock both tests presence and loads the shared raw
                // payload; a miss simply means the sparse job has not finished
                // this tile yet.
                match self.cache.load_tile_arc_versioned(key) {
                    Ok(Some(tile)) => {
                        self.upload_tile(
                            ctx,
                            key,
                            &tile.rgb,
                            tile.revision,
                            tile.provisional,
                            frame_no,
                        );
                        direct_uploads += 1;
                        continue;
                    }
                    Ok(None) => continue,
                    Err(e) => {
                        self.failed_tiles.insert(key, now + Duration::from_secs(5));
                        self.tile_error =
                            Some((format!("tile {key:?}: {e:#}"), now + TILE_ERROR_TTL));
                        continue;
                    }
                }
            }
            if self.cache.has(key) {
                self.in_flight.insert(key, InFlightTile { generation });
                self.loader.enqueue_high(key, generation);
            }
        }
        if direct_uploads > 0 {
            ctx.request_repaint();
        }

        // 2. Coarse ancestor fallback tiles that are already cached.
        for &key in fallback_requests {
            if self.textures.contains_key(&key) || self.in_flight.contains_key(&key) {
                continue;
            }
            if self.not_ready.get(&key).is_some_and(|t| *t > now) {
                continue;
            }
            if self.failed_tiles.get(&key).is_some_and(|t| *t > now) {
                continue;
            }
            if self.cache.has(key) {
                self.in_flight.insert(key, InFlightTile { generation });
                self.loader.enqueue_high(key, generation);
            }
        }

        // 3. Prioritize the current viewport. The full build immediately
        //    reorders queued encoder work toward missing visible/fallback tiles
        //    and their folded ancestors. The sparse path immediately starts (or
        //    keeps) a source pass for the visible tiles; same-row guard
        //    neighbors ride along in the scan but are published only after all
        //    visible tiles are complete, so the area on screen gets the cache
        //    budget and decode priority first while small pans still benefit
        //    from the neighbor fill afterward.
        if self.prioritize_deadline.is_some_and(|d| now >= d) {
            self.prioritize_deadline = None;
            if sparse {
                let mut visible_keys: Vec<TileKey> = Vec::new();
                let mut seen: HashSet<TileKey> = HashSet::new();
                for ty in visible.y0..=visible.y1 {
                    for tx in visible.x0..=visible.x1 {
                        let key = TileKey::new(display_level, tx, ty);
                        let final_on_gpu = self
                            .textures
                            .get(&key)
                            .is_some_and(|tile| !tile.provisional);
                        if final_on_gpu || self.cache.has_final(key) {
                            continue;
                        }
                        if seen.insert(key) {
                            visible_keys.push(key);
                        }
                    }
                }
                let budget_tiles =
                    sparse_request_budget_tiles(self.config.extreme_cache_mb, display_level);
                let mut guard_keys: Vec<TileKey> = Vec::new();
                if !visible_keys.is_empty() && visible_keys.len() < budget_tiles {
                    let guard = {
                        let textures = &self.textures;
                        let in_flight = &self.in_flight;
                        let cache = &self.cache;
                        compute_guard_tiles(
                            &self.pyramid,
                            camera,
                            rect,
                            display_level,
                            visible,
                            |key| {
                                textures.contains_key(&key)
                                    || in_flight.contains_key(&key)
                                    || cache.has_final(key)
                            },
                        )
                    };
                    for key in guard.into_iter().take(MAX_SPARSE_GUARD_REQUEST) {
                        if visible_keys.len() + guard_keys.len() >= budget_tiles {
                            break;
                        }
                        // The decoder emits source rows top-to-bottom. Guard
                        // tiles above the viewport would finish (and count as
                        // work) before any visible tile, and rows below would
                        // keep decoding after the viewport is complete. Keep
                        // only guard tiles beside the visible rows.
                        if key.ty < visible.y0 || key.ty > visible.y1 {
                            continue;
                        }
                        if seen.insert(key) {
                            guard_keys.push(key);
                        }
                    }
                }
                if visible_keys.is_empty() {
                    if self.pipeline.is_active() {
                        self.pipeline.cancel_sparse();
                    }
                } else {
                    self.pipeline.request_sparse(
                        visible_keys,
                        guard_keys,
                        generation,
                        display_level,
                    );
                }
            } else if !self.pipeline.is_complete() {
                let mut keys: Vec<TileKey> = Vec::new();
                let mut seen: HashSet<TileKey> = HashSet::new();
                for tile in &missing {
                    push_priority_with_ancestors(
                        &self.pyramid,
                        &self.cache,
                        tile.key,
                        &mut keys,
                        &mut seen,
                    );
                }
                for &key in fallback_requests {
                    push_priority_with_ancestors(
                        &self.pyramid,
                        &self.cache,
                        key,
                        &mut keys,
                        &mut seen,
                    );
                }
                self.pipeline.set_urgent(keys);
            }
        }

        // If a sparse job ended (or the sparse cache evicted a tile) while
        // visible tiles are still missing, schedule another attempt instead of
        // leaving blank patches until the view changes.
        if sparse
            && self.prioritize_deadline.is_none()
            && !self.pipeline.is_active()
            && self.pipeline.error().is_none()
        {
            let mut needs_retry = false;
            'retry: for ty in visible.y0..=visible.y1 {
                for tx in visible.x0..=visible.x1 {
                    let key = TileKey::new(display_level, tx, ty);
                    if self
                        .textures
                        .get(&key)
                        .is_some_and(|tile| !tile.provisional)
                        || self.cache.has_final(key)
                        || self.in_flight.contains_key(&key)
                        || self.not_ready.get(&key).is_some_and(|t| *t > now)
                        || self.failed_tiles.get(&key).is_some_and(|t| *t > now)
                    {
                        continue;
                    }
                    needs_retry = true;
                    break 'retry;
                }
            }
            if needs_retry {
                self.prioritize_deadline = Some(now + Duration::from_millis(16));
            }
        }

        // 4. Prefetch a 2D guard band from the cache at low priority, ordered
        //    by the pan direction. Tiles still being built are retried later;
        //    in sparse mode only already-cached neighbors are prefetched.
        if !self.prefetch_guard {
            self.guard_deadline = None;
        } else if self.guard_deadline.is_some_and(|d| now >= d) {
            if self.pipeline.error().is_some() {
                self.guard_deadline = None;
            } else {
                let guard = compute_guard_tiles(
                    &self.pyramid,
                    camera,
                    rect,
                    display_level,
                    visible,
                    |key| self.textures.contains_key(&key),
                );
                let mut pending = false;
                for key in guard.into_iter().take(MAX_PREFETCH_TILES) {
                    if self.textures.contains_key(&key) {
                        continue;
                    }
                    if self.in_flight.contains_key(&key) {
                        pending = true;
                        continue;
                    }
                    if self.not_ready.get(&key).is_some_and(|t| *t > now) {
                        pending = true;
                        continue;
                    }
                    if self.failed_tiles.get(&key).is_some_and(|t| *t > now) {
                        continue;
                    }
                    if !self.cache.has(key) {
                        if !sparse {
                            pending = true;
                        }
                        continue;
                    }
                    self.in_flight.insert(key, InFlightTile { generation });
                    self.loader.enqueue_low(key, generation);
                    pending = true;
                }
                if pending
                    || (!sparse && !self.pipeline.is_complete())
                    || (sparse && self.pipeline.is_active())
                {
                    self.guard_deadline = Some(now + GUARD_RECHECK_INTERVAL);
                } else {
                    self.guard_deadline = None;
                }
            }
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

        let (display_level, visible) = visible_tile_range(&pyramid, camera, rect, ppp);
        let (tx0, ty0, tx1, ty1) = (visible.x0, visible.y0, visible.x1, visible.y1);

        let tile_view_rect = |key: TileKey| -> Rect {
            let (x0, y0, x1, y1) = pyramid.canvas_rect(key);
            Rect::from_min_max(
                camera.image_to_view(rect, x0 as f64, y0 as f64),
                camera.image_to_view(rect, x1 as f64, y1 as f64),
            )
        };
        let view_center = rect.center();

        let mut protected: HashSet<TileKey> = HashSet::new();
        let mut visible_missing: Vec<MissingTile> = Vec::new();
        let mut missing_rects: Vec<(TileKey, Rect)> = Vec::new();
        let mut available: Vec<(egui::TextureId, Rect, Rect)> = Vec::new();
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                let key = TileKey::new(display_level, tx, ty);
                let srect = tile_view_rect(key);
                let clip = srect.intersect(rect);
                if !clip.is_positive() {
                    continue;
                }
                if let Some(tile) = self.textures.get_mut(&key) {
                    tile.last_used = frame_no;
                    protected.insert(key);
                    available.push((tile.texture.id(), srect, clip));
                } else {
                    let center = clip.center();
                    let center_dist =
                        (center.x - view_center.x).powi(2) + (center.y - view_center.y).powi(2);
                    visible_missing.push(MissingTile { key, center_dist });
                    missing_rects.push((key, clip));
                }
            }
        }

        // Coarse ancestor fallback for missing exact tiles: draw the nearest
        // available ancestor texture and request the nearest cached ancestor.
        let max_depth = pyramid.max_level().saturating_sub(display_level);
        let mut fallback_requests: Vec<TileKey> = Vec::new();
        let mut fallback_dedup: HashSet<TileKey> = HashSet::new();
        for &(missing_key, missing_clip) in &missing_rects {
            let mut found = false;
            for steps in 1..=max_depth {
                let ancestor = pyramid.ancestor(missing_key, steps);
                if let Some(tile) = self.textures.get_mut(&ancestor) {
                    tile.last_used = frame_no;
                    let id = tile.texture.id();
                    protected.insert(ancestor);
                    painter.with_clip_rect(missing_clip).image(
                        id,
                        tile_view_rect(ancestor),
                        uv_full,
                        Color32::WHITE,
                    );
                    found = true;
                    break;
                }
            }
            if !found {
                // Keep walking to coarser levels when the nearest ancestors
                // are not cached yet; any cached ancestor beats the overview.
                for steps in 1..=max_depth {
                    let candidate = pyramid.ancestor(missing_key, steps);
                    if self.cache.has(candidate) && fallback_dedup.insert(candidate) {
                        fallback_requests.push(candidate);
                        break;
                    }
                }
            }
        }

        // Finer-level fallback for missing exact tiles: tiles from up to
        // FINER_FALLBACK_LEVELS finer levels are usually already in the GPU
        // cache just after zooming out. Drawing them underneath the exact
        // display-level tiles keeps the detail on screen until the coarser
        // exact tiles finish loading, instead of dropping to the overview.
        if !missing_rects.is_empty() && display_level > 0 {
            let mut missing_bbox: Option<Rect> = None;
            for &(_, clip) in &missing_rects {
                missing_bbox = Some(match missing_bbox {
                    Some(bbox) => bbox.union(clip),
                    None => clip,
                });
            }
            if let Some(bbox) = missing_bbox {
                let bbox = bbox.intersect(rect);
                if bbox.is_positive() {
                    let p0 = camera.view_to_image(rect, bbox.left_top());
                    let p1 = camera.view_to_image(rect, bbox.right_bottom());
                    let first_fine = display_level.saturating_sub(FINER_FALLBACK_LEVELS);
                    let fine_painter = painter.with_clip_rect(bbox);
                    let mut fine_drawn = 0usize;
                    'fine: for fine_level in first_fine..display_level {
                        let fine_lv = pyramid.level(fine_level);
                        let fine_tile_px = TILE as f64 * (1u64 << fine_level.min(63)) as f64;
                        let max_tx = fine_lv.tiles_x.saturating_sub(1) as f64;
                        let max_ty = fine_lv.tiles_y.saturating_sub(1) as f64;
                        let fx0 = (p0[0].max(0.0) / fine_tile_px).floor().clamp(0.0, max_tx) as u32;
                        let fx1 = (((p1[0] - 1e-6).max(0.0) / fine_tile_px).floor())
                            .clamp(0.0, max_tx) as u32;
                        let fy0 = (p0[1].max(0.0) / fine_tile_px).floor().clamp(0.0, max_ty) as u32;
                        let fy1 = (((p1[1] - 1e-6).max(0.0) / fine_tile_px).floor())
                            .clamp(0.0, max_ty) as u32;
                        for fy in fy0..=fy1 {
                            for fx in fx0..=fx1 {
                                if fine_drawn >= MAX_FINER_DRAWS {
                                    break 'fine;
                                }
                                let key = TileKey::new(fine_level, fx, fy);
                                let Some(tile) = self.textures.get_mut(&key) else {
                                    continue;
                                };
                                tile.last_used = frame_no;
                                let id = tile.texture.id();
                                if protected.insert(key) {
                                    let srect = tile_view_rect(key);
                                    fine_painter.image(id, srect, uv_full, Color32::WHITE);
                                    fine_drawn += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Exact display-level tiles go on top of every fallback layer.
        for &(id, srect, clip) in &available {
            painter
                .with_clip_rect(clip)
                .image(id, srect, uv_full, Color32::WHITE);
        }

        self.request_tiles(&TileRequest {
            ctx: ui.ctx(),
            frame_no,
            now,
            camera,
            rect,
            display_level,
            visible,
            visible_missing: &visible_missing,
            fallback_requests: &fallback_requests,
        });
        self.evict_textures(&protected);
    }

    fn schedule_repaint(&self, ctx: &egui::Context, now: Instant, pipeline_active: bool) {
        let mut next: Option<Duration> = None;
        let mut consider = |deadline: Instant| {
            let remaining = deadline.saturating_duration_since(now);
            if next.is_none_or(|current| remaining < current) {
                next = Some(remaining);
            }
        };
        if pipeline_active {
            consider(now + Duration::from_millis(24));
        }
        if let Some(deadline) = self.prioritize_deadline
            && deadline > now
        {
            consider(deadline);
        }
        if let Some(deadline) = self.guard_deadline
            && deadline > now
        {
            consider(deadline);
        }
        if let Some((_, until)) = &self.tile_error
            && *until > now
        {
            consider(*until);
        }
        if let Some(earliest) = self.not_ready.values().filter(|t| **t > now).min() {
            consider(*earliest);
        }
        if let Some(earliest) = self.failed_tiles.values().filter(|t| **t > now).min() {
            consider(*earliest);
        }
        if !self.in_flight.is_empty() {
            consider(now + Duration::from_millis(24));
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

/// Display level and inclusive tile range intersecting the viewport.
fn visible_tile_range(
    pyramid: &Pyramid,
    camera: &Camera,
    rect: Rect,
    ppp: f32,
) -> (u32, TileRange) {
    let display_level = pyramid.display_level(camera.zoom as f32, ppp);
    let lv = pyramid.level(display_level);
    let tile_scale = (1u64 << display_level.min(63)) as f64;
    let tile_px = TILE as f64 * tile_scale;

    let half_w = rect.width() as f64 * 0.5 / camera.zoom;
    let half_h = rect.height() as f64 * 0.5 / camera.zoom;
    let x_min = (camera.center[0] - half_w).max(0.0);
    let x_max = (camera.center[0] + half_w).min(pyramid.width as f64);
    let y_min = (camera.center[1] - half_h).max(0.0);
    let y_max = (camera.center[1] + half_h).min(pyramid.height as f64);
    let tx0 = (x_min / tile_px)
        .floor()
        .clamp(0.0, lv.tiles_x.saturating_sub(1) as f64) as u32;
    let tx1 =
        (((x_max - 1e-6) / tile_px).floor()).clamp(0.0, lv.tiles_x.saturating_sub(1) as f64) as u32;
    let ty0 = (y_min / tile_px)
        .floor()
        .clamp(0.0, lv.tiles_y.saturating_sub(1) as f64) as u32;
    let ty1 =
        (((y_max - 1e-6) / tile_px).floor()).clamp(0.0, lv.tiles_y.saturating_sub(1) as f64) as u32;
    (display_level, TileRange::new(tx0, ty0, tx1, ty1))
}

/// Approximate peak working bytes for one in-flight sparse tile: its
/// display-level accumulator (RGB at level 0, u16 sums at 1-4, u32 at 5-12,
/// u64 at 13+) plus the final raw RGB tile it is published into.
fn sparse_tile_working_bytes(level: u32) -> u64 {
    let pixels = (TILE as u64) * (TILE as u64);
    let accum_bytes = if level == 0 {
        1
    } else if level <= 4 {
        2
    } else if level <= 12 {
        4
    } else {
        8
    };
    let final_rgb = pixels * 3;
    pixels * 3 * accum_bytes + final_rgb
}

/// Conservative number of accumulator-backed tiles one source pass may add
/// within the sparse cache budget; used to cap how many guard tiles are
/// requested alongside the visible viewport.
fn sparse_request_budget_tiles(budget_mb: u64, level: u32) -> usize {
    let bytes = budget_mb.saturating_mul(1024 * 1024);
    let per_tile = sparse_tile_working_bytes(level).max(1);
    usize::try_from(bytes / per_tile).unwrap_or(usize::MAX)
}

/// First pyramid level whose tile count is small enough to pin in the GPU
/// texture cache permanently (all coarser levels are pinned with it).
fn coarse_pin_level(pyramid: &Pyramid) -> u32 {
    pyramid
        .levels
        .iter()
        .position(|lv| lv.tiles_x as u64 * lv.tiles_y as u64 <= COARSE_PIN_TILES)
        .unwrap_or(pyramid.max_level() as usize) as u32
}

/// Adds a tile to the full-build priority list when it is not cached yet.
fn push_priority_tile(
    pyramid: &Pyramid,
    cache: &ImageCache,
    key: TileKey,
    keys: &mut Vec<TileKey>,
    seen: &mut HashSet<TileKey>,
) {
    if pyramid.contains(key) && !cache.has(key) && seen.insert(key) {
        keys.push(key);
    }
}

/// Adds a tile and all of its coarser ancestors (needed as fallback tiles and
/// as folded intermediates) to the full-build priority list.
fn push_priority_with_ancestors(
    pyramid: &Pyramid,
    cache: &ImageCache,
    key: TileKey,
    keys: &mut Vec<TileKey>,
    seen: &mut HashSet<TileKey>,
) {
    push_priority_tile(pyramid, cache, key, keys, seen);
    let mut ancestor = key;
    while ancestor.level < pyramid.max_level() {
        ancestor = ancestor.parent();
        push_priority_tile(pyramid, cache, ancestor, keys, seen);
    }
}

/// Waits briefly for a just-dropped session's cache lock file to become
/// acquirable again. Returns immediately if the cache directory is gone.
fn wait_for_cache_lock_release(dir: &Path, timeout: Duration) {
    use std::fs::OpenOptions;
    let lock_path = dir.join("lock");
    let deadline = Instant::now() + timeout;
    loop {
        match OpenOptions::new().read(true).write(true).open(&lock_path) {
            Ok(file) => {
                if file.try_lock().is_ok() {
                    return;
                }
            }
            Err(_) => return,
        }
        if Instant::now() >= deadline {
            return;
        }
        thread::sleep(Duration::from_millis(5));
    }
}

struct GlobalInput {
    f11: bool,
    help: bool,
    settings: bool,
    escape: bool,
    keyboard_capture: bool,
    dropped: Vec<PathBuf>,
    files_hovering: bool,
}

pub struct GigaViewerApp {
    session: Option<Session>,
    init_error: Option<String>,
    notice: Option<(String, Instant)>,
    gpu_info: String,
    cache_root: PathBuf,
    cache_mb_override: Option<u64>,
    settings: Settings,
    settings_path: PathBuf,
    camera: Camera,
    help_open: bool,
    settings_open: bool,
    fullscreen: bool,
    fullscreen_pending: Option<(bool, Instant)>,
    last_pointer_pos: Option<Pos2>,
    last_pointer_activity: Instant,
    last_ppp: Option<f32>,
    settings_dirty_since: Option<Instant>,
    frame_no: u64,
}

impl GigaViewerApp {
    pub fn new(cc: &eframe::CreationContext<'_>, path: Option<PathBuf>, opts: AppOptions) -> Self {
        let ctx = cc.egui_ctx.clone();
        // GigaViewer owns Ctrl+Plus/Minus/0 for image zoom; egui's built-in
        // keyboard GUI scaling would otherwise alter the 30-point bottom bar.
        ctx.options_mut(|options| options.zoom_with_keyboard = false);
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
        let mut settings = opts.settings.clone();
        settings.sanitize();
        decode::jxl::set_configured_threads(settings.jxl_threads);
        let mut app = Self {
            session: None,
            init_error: None,
            notice: None,
            gpu_info,
            cache_root: opts.cache_root.clone(),
            cache_mb_override: opts.cache_mb_override,
            settings,
            settings_path: opts.settings_path.clone(),
            camera: Camera::default(),
            help_open: false,
            settings_open: false,
            fullscreen: false,
            fullscreen_pending: None,
            last_pointer_pos: None,
            last_pointer_activity: Instant::now(),
            last_ppp: None,
            settings_dirty_since: None,
            frame_no: 0,
        };
        if let Some(path) = path {
            let cache_mb = app.cache_mb();
            match Session::open(
                &ctx,
                &path,
                &app.cache_root,
                cache_mb,
                opts.rebuild,
                &app.settings,
            ) {
                Ok(session) => app.session = Some(session),
                Err(e) => app.init_error = Some(format!("{e:#}")),
            }
        }
        app
    }

    fn cache_mb(&self) -> u64 {
        self.cache_mb_override
            .unwrap_or(self.settings.cache_budget_mb)
    }

    fn apply_live_settings(&mut self) {
        self.settings.sanitize();
        decode::jxl::set_configured_threads(self.settings.jxl_threads);
        let prefetch_guard = self.settings.prefetch_guard;
        if let Some(session) = &mut self.session {
            session.set_prefetch_guard(prefetch_guard, Instant::now());
        }
    }

    fn save_settings(&mut self, ctx: &egui::Context) {
        self.apply_live_settings();
        self.settings_dirty_since = None;
        if let Err(e) = self.settings.save_to(&self.settings_path) {
            self.notice = Some((
                format!("Could not save settings: {e:#}"),
                Instant::now() + NOTICE_TTL,
            ));
            ctx.request_repaint();
        }
    }

    fn flush_settings_if_due(&mut self, ctx: &egui::Context, now: Instant, force: bool) {
        let Some(changed_at) = self.settings_dirty_since else {
            return;
        };
        let elapsed = now.saturating_duration_since(changed_at);
        if force || !self.settings_open || elapsed >= SETTINGS_SAVE_DEBOUNCE {
            self.save_settings(ctx);
        } else {
            ctx.request_repaint_after(SETTINGS_SAVE_DEBOUNCE - elapsed);
        }
    }

    fn clear_disk_cache(&mut self, ctx: &egui::Context) {
        let removed = clear_unlocked_cache_root(&self.cache_root);
        let _ = cleanup_stale_sessions(&self.cache_root);
        let suffix = if self.session.as_ref().is_some_and(|s| s.cache.is_disk()) {
            " (the open image's active disk cache is kept until it closes)"
        } else {
            ""
        };
        self.notice = Some((
            format!("Cleared {removed} unused disk cache(s){suffix}"),
            Instant::now() + NOTICE_TTL,
        ));
        ctx.request_repaint();
    }

    /// Reopens the current image with the current cache settings, keeping the
    /// camera when the dimensions are unchanged.
    fn reopen_current_image(&mut self, ctx: &egui::Context) -> bool {
        let Some(session) = self.session.as_ref() else {
            return false;
        };
        let path = session.meta.path.clone();
        if !path.is_file() {
            // Keep the current decoded image alive if the source vanished.
            self.report_open_error(
                ctx,
                format!("Cannot reopen {}: file is gone", path.display()),
            );
            return false;
        }
        let old_size = session.image_size();
        let camera = self.camera.clone();
        let old_disk_dir = session.cache.is_disk().then(|| session.cache.dir.clone());
        let new_cfg = self.settings.cache_config();
        let reuses_retained_disk =
            new_cfg.load_path == LoadPath::Full && new_cfg.disk_cache && new_cfg.retain_disk_cache;
        // Only drop the old session up front when the replacement must acquire
        // the same retained disk-cache lock. Otherwise keep the working image
        // alive until the replacement opens successfully, so a failure leaves
        // the current view intact.
        let dropped_old = old_disk_dir.is_some() && reuses_retained_disk;
        if dropped_old {
            self.session = None;
            if let Some(dir) = old_disk_dir {
                wait_for_cache_lock_release(&dir, Duration::from_millis(800));
            }
        }
        let cache_mb = self.cache_mb();
        match Session::open(
            ctx,
            &path,
            &self.cache_root,
            cache_mb,
            false,
            &self.settings,
        ) {
            Ok(new_session) => {
                if new_session.image_size() == old_size {
                    self.camera = camera;
                } else {
                    self.camera = Camera::default();
                }
                self.session = Some(new_session);
                self.init_error = None;
                self.help_open = false;
                self.notice = Some((
                    "Image reopened with the current cache settings".into(),
                    Instant::now() + NOTICE_TTL,
                ));
                ctx.request_repaint();
                true
            }
            Err(e) => {
                self.report_open_error(ctx, format!("Cannot reopen {}: {e:#}", path.display()));
                false
            }
        }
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
        let cache_mb = self.cache_mb();
        match Session::open(ctx, path, &self.cache_root, cache_mb, false, &self.settings) {
            Ok(session) => {
                self.session = Some(session);
                self.init_error = None;
                self.notice = None;
                self.help_open = false;
                self.settings_open = false;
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
        // Only text-entry widgets should swallow global single-key shortcuts;
        // a focused DragValue or button must not block S/H.
        let keyboard_capture = ctx.text_edit_focused();
        let pressed_once = |i: &egui::InputState, key: Key| {
            i.events.iter().any(|event| {
                matches!(
                    event,
                    egui::Event::Key {
                        key: event_key,
                        pressed: true,
                        repeat: false,
                        ..
                    } if *event_key == key
                )
            })
        };
        ctx.input(|i| {
            let mut dropped = Vec::new();
            for file in &i.raw.dropped_files {
                dropped.push(file.path().to_path_buf());
            }
            GlobalInput {
                f11: pressed_once(i, Key::F11),
                help: pressed_once(i, Key::H) || pressed_once(i, Key::Questionmark),
                settings: pressed_once(i, Key::S),
                escape: pressed_once(i, Key::Escape),
                keyboard_capture,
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
            self.settings_open = false;
            self.last_pointer_activity = now;
        }
        ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(on));
    }

    fn adopt_fullscreen(&mut self, actual: bool, now: Instant) {
        self.fullscreen = actual;
        if actual {
            self.help_open = false;
            self.settings_open = false;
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
                match actual {
                    Some(actual) => self.adopt_fullscreen(actual, now),
                    // The platform never acknowledged the requested state;
                    // revert to the actual windowed chrome instead of leaving
                    // the bar hidden with cursor-hiding active.
                    None => self.fullscreen = false,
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
        if input.settings && !input.keyboard_capture {
            if self.fullscreen {
                self.set_fullscreen(ctx, false, now);
            }
            self.settings_open = !self.settings_open;
            if self.settings_open {
                self.help_open = false;
            }
        }
        if input.help && self.session.is_some() && !input.keyboard_capture {
            if self.fullscreen {
                self.set_fullscreen(ctx, false, now);
                self.help_open = true;
                self.settings_open = false;
            } else {
                self.help_open = !self.help_open;
                if self.help_open {
                    self.settings_open = false;
                }
            }
        }
        if input.escape {
            if self.settings_open {
                self.settings_open = false;
            } else if self.help_open {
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
            // View shortcuts are unmodified keys only; modified combos such as
            // Ctrl+Plus/Minus/0 must not simultaneously pan or zoom the image.
            let plain = !(i.modifiers.ctrl
                || i.modifiers.alt
                || i.modifiers.command
                || i.modifiers.mac_cmd);
            Input {
                fit: plain && (i.key_pressed(Key::F) || i.key_pressed(Key::Home)),
                native: plain && (i.key_pressed(Key::Num1) || i.key_pressed(Key::Num0)),
                zoom_in: plain && (i.key_pressed(Key::Plus) || i.key_pressed(Key::Equals)),
                zoom_out: plain && i.key_pressed(Key::Minus),
                left: plain && i.key_pressed(Key::ArrowLeft),
                right: plain && i.key_pressed(Key::ArrowRight),
                up: plain && i.key_pressed(Key::ArrowUp),
                down: plain && i.key_pressed(Key::ArrowDown),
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

        let interacting = !self.help_open && !self.settings_open;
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

    fn draw_settings_panel(&mut self, ctx: &egui::Context) {
        if !self.settings_open || self.fullscreen {
            return;
        }
        let applied = self.session.as_ref().map(|s| s.config);
        let session_info = self.session.as_ref().map(|s| SettingsSessionInfo {
            name: s.meta.name.clone(),
            memory: s.cache.is_memory(),
            sparse: s.cache.is_sparse(),
            data_bytes: s.cache.data_bytes(),
            dir: if s.cache.is_memory() {
                String::new()
            } else {
                s.cache.dir.display().to_string()
            },
            pipeline_active: s.pipeline.is_active(),
            pipeline_error: s.pipeline.error().is_some(),
        });
        let cache_mb = self.cache_mb();
        let mut open = self.settings_open;
        let (action, changed) = {
            let input = SettingsPanelInput {
                settings: &mut self.settings,
                cache_root: &self.cache_root,
                settings_path: &self.settings_path,
                cache_mb_override: self.cache_mb_override,
                effective_cache_mb: cache_mb,
                applied_config: applied,
                session: session_info.as_ref(),
            };
            draw_settings_panel(ctx, &mut open, input)
        };
        let was_open = self.settings_open;
        self.settings_open = open;
        if changed {
            // Apply live controls immediately, but debounce disk writes while
            // a drag emits a new value every frame.
            self.apply_live_settings();
            self.settings_dirty_since = Some(Instant::now());
            ctx.request_repaint();
        }
        if was_open && !open {
            self.flush_settings_if_due(ctx, Instant::now(), true);
        }
        match action {
            SettingsAction::ClearDiskCache => self.clear_disk_cache(ctx),
            SettingsAction::ReopenImage => {
                self.reopen_current_image(ctx);
            }
            SettingsAction::None => {}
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
        if let Some(old_ppp) = self.last_ppp
            && (old_ppp - ppp).abs() > 1e-6
        {
            self.camera.rescale_for_ppp(old_ppp, ppp);
        }
        self.last_ppp = Some(ppp);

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
            } else {
                draw_empty_screen(ui, full_rect, global.files_hovering);
            }
            self.draw_settings_panel(&ctx);
            self.flush_settings_if_due(&ctx, now, false);
            draw_notice_toast(ui, full_rect, self.notice.as_ref(), now);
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

        let mut settings_snapshot = self.settings.clone();
        let applied_now = self.session.as_ref().map(|s| s.config);
        if let Some(cfg) = applied_now {
            settings_snapshot.load_path = cfg.load_path;
            settings_snapshot.disk_cache = cfg.disk_cache;
            settings_snapshot.retain_disk_cache = cfg.retain_disk_cache;
            settings_snapshot.cache_budget_mb = cfg.cache_budget_mb;
            settings_snapshot.extreme_cache_mb = cfg.extreme_cache_mb;
            if cfg.load_path != LoadPath::Extreme {
                settings_snapshot.jpeg_quality = cfg.jpeg_quality;
            }
        }
        let effective_cache_mb = if applied_now.is_some_and(|cfg| cfg.disk_cache) {
            if self.cache_mb_override.is_some() {
                self.cache_mb()
            } else if let Some(cfg) = applied_now {
                cfg.cache_budget_mb
            } else {
                self.cache_mb()
            }
        } else {
            self.cache_mb()
        };
        let mut bar_settings_clicked = false;
        {
            let session = self.session.as_mut().unwrap();
            session.set_prefetch_guard(settings_snapshot.prefetch_guard, now);
            session.sync_view(&ctx, &self.camera, view_rect, ppp, now);
            session.update_overview_texture(&ctx, now, false);
            session.refresh_refined_tiles(&ctx, self.frame_no);
            session.draw_view(ui, view_rect, &self.camera, ppp, now, self.frame_no);
            if !self.fullscreen {
                let bar_h = bottom_bar_height(full_rect);
                let pipeline_status = session.pipeline.status();
                let bar_input = BottomBarInput {
                    full_rect,
                    bar_h,
                    file_name: &session.meta.name,
                    pyramid: &session.pyramid,
                    kind: session.meta.kind,
                    cache: &session.cache,
                    pipeline_status: &pipeline_status,
                    camera: &self.camera,
                    notice: &self.notice,
                    tile_error: &session.tile_error,
                    tiles_in_flight: session.in_flight.len(),
                    texture_count: session.textures.len(),
                    settings_open: self.settings_open,
                    now,
                };
                let bar_response = draw_bottom_bar(ui, &ctx, &bar_input);
                // The help overlay covers the bottom bar; do not let clicks
                // pass through to the hidden settings hint.
                bar_settings_clicked = bar_response.settings_clicked && !self.help_open;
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
                        cache_mb: effective_cache_mb,
                        settings: &settings_snapshot,
                    };
                    draw_help_overlay(ui, full_rect, &help);
                }
            }
            let pipeline_active = session.pipeline.is_active();
            session.schedule_repaint(&ctx, now, pipeline_active);
        }
        if bar_settings_clicked {
            self.settings_open = !self.settings_open;
            if self.settings_open {
                self.help_open = false;
                ctx.request_repaint();
            }
        }
        self.draw_settings_panel(&ctx);
        self.flush_settings_if_due(&ctx, now, false);
        if global.files_hovering {
            draw_drop_overlay(ui, full_rect);
        }
        draw_notice_toast(ui, full_rect, self.notice.as_ref(), now);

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

    fn on_exit(&mut self) {
        if self.settings_dirty_since.is_some() {
            self.apply_live_settings();
            let _ = self.settings.save_to(&self.settings_path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::PipelineStatus;
    use crate::pyramid::TileCodec;

    #[test]
    fn pipeline_status_fraction_is_bounded() {
        let status = PipelineStatus {
            saved_tiles: 5,
            total_tiles: 10,
            ..Default::default()
        };
        assert!((status.fraction() - 0.5).abs() < 1e-6);
        assert_eq!(PipelineStatus::default().fraction(), 0.0);
    }

    #[test]
    fn coarse_pin_level_keeps_pinned_set_small() {
        // 7 GP panorama: levels 0..4 have 432+ tiles; level 5 has 108.
        let big = Pyramid::new(218_985, 32_298, 93).unwrap();
        assert_eq!(coarse_pin_level(&big), 5);
        // 240 MP panorama: level 3 has 65 tiles.
        let mid = Pyramid::new(26_458, 9_082, 93).unwrap();
        assert_eq!(coarse_pin_level(&mid), 3);
        // Small images pin everything (their pyramid is tiny).
        let small = Pyramid::new(100, 100, 93).unwrap();
        assert_eq!(coarse_pin_level(&small), 0);
        // A pathological 1-pixel-wide strip must still leave fine levels evictable.
        let strip = Pyramid::new(1, 24_000_000, 93).unwrap();
        let pin = coarse_pin_level(&strip);
        assert!(pin > 0);
        let pinned: u64 = strip.levels[pin as usize..]
            .iter()
            .map(|lv| lv.tiles_x as u64 * lv.tiles_y as u64)
            .sum();
        assert!(pinned <= COARSE_PIN_TILES * 4, "pinned={pinned}");
    }

    #[test]
    fn sparse_request_budget_counts_accumulators_plus_final_tiles() {
        assert_eq!(sparse_request_budget_tiles(64, 0), 170);
        assert_eq!(sparse_request_budget_tiles(64, 4), 113);
        assert_eq!(sparse_request_budget_tiles(64, 5), 68);
        assert_eq!(sparse_request_budget_tiles(64, 13), 37);
        assert_eq!(sparse_request_budget_tiles(256, 5), 273);
        assert_eq!(sparse_request_budget_tiles(0, 5), 0);
    }

    #[test]
    fn priority_list_includes_uncached_ancestors_and_skips_cached_tiles() {
        let pyramid = Pyramid::new(1024, 1024, 93).unwrap();
        let cache = ImageCache::new_memory(&pyramid);
        let leaf = TileKey::new(0, 0, 0);
        let parent = TileKey::new(1, 0, 0);
        let root = TileKey::new(pyramid.max_level(), 0, 0);
        assert_eq!(root, TileKey::new(10, 0, 0));
        // Publish the root ancestor so the list must skip it.
        let (w, h) = pyramid.tile_dims(root);
        cache
            .append_and_publish(
                root,
                &vec![0u8; w as usize * h as usize * 3],
                TileCodec::Raw,
            )
            .unwrap();
        let mut keys = Vec::new();
        let mut seen = HashSet::new();
        push_priority_with_ancestors(&pyramid, &cache, leaf, &mut keys, &mut seen);
        let mut expected = vec![leaf, parent];
        for level in 2..pyramid.max_level() {
            expected.push(TileKey::new(level, 0, 0));
        }
        assert_eq!(keys, expected);
        // Adding the same leaf again is deduplicated, and out-of-range keys
        // are ignored.
        push_priority_with_ancestors(&pyramid, &cache, leaf, &mut keys, &mut seen);
        push_priority_with_ancestors(
            &pyramid,
            &cache,
            TileKey::new(0, 99, 99),
            &mut keys,
            &mut seen,
        );
        assert_eq!(keys, expected);
    }
}
