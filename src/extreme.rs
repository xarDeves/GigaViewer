//! On-demand sparse path for truly huge images.
//!
//! Instead of a dense pyramid cache or full-resolution tile assembly, the
//! source is streamed in bounded chunks and reduced directly into the
//! display-level LOD tiles the viewport (plus a nearby guard band) needs and
//! the live overview. Visible tiles are protected and published first; guard
//! neighbors are held back and published best-effort only after all visible
//! tiles complete. Completed tiles are also folded into coarser fallback
//! tiles. Only a bounded LRU sparse RAM cache is retained; there is no
//! full-image cache and no dense per-tile index.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, Sender, unbounded};
use rayon::prelude::*;

use crate::assembler::{JobControl, ThreadCursor};
use crate::cache::{ImageCache, OwnedBatchItem, PublishOutcome};
use crate::decode::jxl_roi::RoiImage;
use crate::decode::{self, RunSink, SourceKind, jxl_roi};
use crate::fold::PyramidFolder;
use crate::overview::Overview;
use crate::pyramid::{Pyramid, TILE, TileCodec, TileKey};

/// Bounded input chunk/window size for the sparse path (JPEG reader buffer and
/// libjxl streaming submit window). Small enough that a superseded streaming
/// scan notices cancellation promptly instead of decoding a large window first.
pub const EXTREME_INPUT_CHUNK: usize = 4 << 20;

/// Maximum source-pixel area decoded in one JPEG XL region call; larger
/// viewports are split into horizontal tile-row slabs so transient decoder
/// memory stays bounded while tiles from each slab publish as it finishes.
const JXL_ROI_SLAB_PIXELS: u64 = 48_000_000;
/// Hard cap on source-pixel area considered for the region decoder. Above
/// this even a bottom-of-image viewport is faster with libjxl streaming.
const JXL_ROI_MAX_PIXELS: u64 = 512_000_000;
/// Rough measured source throughput (pixels/second) of the pure-Rust region
/// renderer and libjxl streaming on a 16-core desktop. Only the ratio matters:
/// a region job costs `roi_pixels / ROI_RATE` plus slab/setup overhead, while
/// streaming must process every full-width source row above the viewport's
/// bottom edge (`width * max_y1 / STREAM_RATE`).
const JXL_ROI_RATE: f64 = 70_000_000.0;
const JXL_STREAM_RATE: f64 = 400_000_000.0;
const JXL_ROI_SETUP_SECS: f64 = 0.10;
const JXL_ROI_SLAB_OVERHEAD_SECS: f64 = 0.025;

const BG: [u8; 3] = [11, 12, 15];
/// How long a completed streaming scan stays paused so a nearby pan can
/// extend it with new tile rows instead of restarting from the source top.
const STREAM_LINGER: Duration = Duration::from_millis(2000);

/// Snapshot of the latest sparse decode job.
#[derive(Clone, Debug, Default)]
pub struct ExtremeStatus {
    pub active: bool,
    pub job_id: u64,
    /// Visible viewport tiles required for this job (guard tiles excluded).
    pub wanted: u32,
    pub done: u32,
    /// True when this job decodes only the requested JPEG XL region.
    pub roi: bool,
    /// How far the decoder has scanned the source image (0-100).
    pub scan_percent: f32,
    pub elapsed_ms: u64,
    pub bytes_written: u64,
    pub error: Option<String>,
}

#[derive(Clone)]
struct JobSpec {
    job_id: u64,
    display_level: u32,
    /// Visible tiles the viewport is waiting for (progress counts these).
    required: HashSet<TileKey>,
    /// Visible + guard tiles to accumulate in this pass.
    wanted: HashSet<TileKey>,
}

struct ActiveSpec {
    job_id: u64,
    display_level: u32,
    /// Visible tiles this job is guaranteed to produce. Guard tiles are
    /// best-effort and deliberately excluded: the job stops as soon as every
    /// required tile is complete, so advertising guards as covered would let a
    /// later pan think it can wait for tiles that will never be decoded.
    required: HashSet<TileKey>,
}

struct Inner {
    path: PathBuf,
    kind: SourceKind,
    pyramid: Pyramid,
    cache: Arc<ImageCache>,
    overview: Arc<Mutex<Overview>>,
    latest_job: Arc<AtomicU64>,
    /// Serializes job id allocation and status replacement.
    requests: Mutex<u64>,
    status: Mutex<ExtremeStatus>,
    started: Mutex<Option<Instant>>,
    /// Parsed JPEG XL HfGlobal tables reused across region jobs.
    roi_cache: jxl_roi::RoiCache,
    /// Highest source row reached by the running decode (for HUD feedback).
    scan_row: AtomicU32,
    /// Source-row stride that guarantees every overview row receives at least
    /// one sample row. Derived from image height and overview height.
    overview_row_step: u64,
    /// Running persistent streaming scan, if any. Streaming jobs can be
    /// retargeted to additional lower tile rows without restarting the decoder.
    stream_session: Mutex<Option<Arc<StreamControl>>>,
    /// Newest view generation accepted by `request`; older stale requests are
    /// ignored.
    latest_generation: AtomicU64,
    /// Targets of the running job so repeated requests for a viewport already
    /// covered by that job do not cancel and restart the source pass.
    active_spec: Mutex<Option<ActiveSpec>>,
    /// Tile keys that have ever held a provisional LF-preview payload. A later
    /// final publication must invalidate the UI texture even if the preview
    /// entry was evicted in the meantime.
    preview_keys: Mutex<HashSet<TileKey>>,
    /// Deduplicated final tiles that replaced (or superseded) a provisional
    /// preview and should be re-uploaded by the UI.
    refined_tiles: Mutex<HashSet<TileKey>>,
    notify: Box<dyn Fn() + Send + Sync>,
}

fn overview_row_step(img_h: u32, overview_h: u32) -> u64 {
    (img_h as u64 / overview_h.max(1) as u64).max(1)
}

/// Handle to the on-demand sparse streaming builder.
pub struct ExtremeBuilder {
    inner: Arc<Inner>,
    spec_tx: Sender<JobSpec>,
}

impl Drop for ExtremeBuilder {
    fn drop(&mut self) {
        self.cancel();
    }
}

impl ExtremeBuilder {
    pub fn new(
        path: PathBuf,
        kind: SourceKind,
        pyramid: Pyramid,
        cache: Arc<ImageCache>,
        notify: Box<dyn Fn() + Send + Sync>,
    ) -> Result<Self> {
        if !cache.is_sparse() {
            anyhow::bail!("sparse builder requires a sparse cache");
        }
        let overview = Arc::new(Mutex::new(Overview::new(pyramid.width, pyramid.height)));
        let overview_row_step = {
            let ov = overview.lock().unwrap();
            overview_row_step(pyramid.height, ov.height)
        };
        let inner = Arc::new(Inner {
            path,
            kind,
            pyramid,
            cache,
            overview,
            latest_job: Arc::new(AtomicU64::new(0)),
            requests: Mutex::new(0),
            status: Mutex::new(ExtremeStatus::default()),
            started: Mutex::new(None),
            roi_cache: jxl_roi::RoiCache::new(),
            scan_row: AtomicU32::new(0),
            overview_row_step,
            stream_session: Mutex::new(None),
            latest_generation: AtomicU64::new(0),
            active_spec: Mutex::new(None),
            preview_keys: Mutex::new(HashSet::new()),
            refined_tiles: Mutex::new(HashSet::new()),
            notify,
        });
        let (spec_tx, spec_rx) = unbounded::<JobSpec>();
        let coordinator_inner = inner.clone();
        thread::Builder::new()
            .name("gv-sparse-coord".into())
            .spawn(move || coordinator_loop(coordinator_inner, spec_rx))
            .context("could not start sparse builder coordinator")?;
        Ok(Self { inner, spec_tx })
    }

    pub fn overview(&self) -> &Arc<Mutex<Overview>> {
        &self.inner.overview
    }

    pub fn status(&self) -> ExtremeStatus {
        let mut status = self.inner.status.lock().unwrap().clone();
        status.bytes_written = self.inner.cache.data_bytes();
        let height = self.inner.pyramid.height.max(1);
        status.scan_percent = (self.inner.scan_row.load(Ordering::Relaxed) as f32 / height as f32
            * 100.0)
            .clamp(0.0, 100.0);
        if let Some(started) = *self.inner.started.lock().unwrap() {
            status.elapsed_ms = started.elapsed().as_millis() as u64;
        }
        status
    }

    pub fn error(&self) -> Option<String> {
        self.inner.status.lock().unwrap().error.clone()
    }

    pub fn is_active(&self) -> bool {
        self.inner.status.lock().unwrap().active
    }

    /// Drains tile keys whose final decode replaced a provisional preview
    /// tile, so the UI can drop stale GPU textures and re-upload the refined
    /// payload from the sparse cache.
    pub fn take_refined_tiles(&self) -> Vec<TileKey> {
        std::mem::take(&mut *self.inner.refined_tiles.lock().unwrap())
            .into_iter()
            .collect()
    }

    #[cfg(test)]
    fn source_row(&self) -> u32 {
        self.inner
            .stream_session
            .lock()
            .unwrap()
            .as_ref()
            .map_or(0, |session| session.source_row.load(Ordering::Acquire))
    }

    /// Returns the visible-tile coverage promise of the running job, if any.
    pub fn active_required(&self) -> Option<(u32, HashSet<TileKey>)> {
        let status = self.inner.status.lock().unwrap();
        if !status.active {
            return None;
        }
        let active = self.inner.active_spec.lock().unwrap();
        active
            .as_ref()
            .filter(|spec| spec.job_id == status.job_id)
            .map(|spec| (spec.display_level, spec.required.clone()))
    }

    /// Cancels any running job, clears stale status and supersedes queued
    /// requests.
    pub fn cancel(&self) {
        let mut request = self.inner.requests.lock().unwrap();
        let cancel_id = next_job_id(&self.inner, &mut request);
        let old_job = {
            let mut status = self.inner.status.lock().unwrap();
            let had_state = status.active || status.error.is_some();
            let old_job = status.job_id;
            // Moving job_id invalidates late status updates/panic guards from
            // the canceled job.
            status.job_id = cancel_id;
            status.active = false;
            status.error = None;
            status.done = 0;
            status.wanted = 0;
            status.roi = false;
            status.scan_percent = 0.0;
            self.inner.scan_row.store(0, Ordering::Relaxed);
            *self.inner.started.lock().unwrap() = None;
            (had_state, old_job)
        };
        *self.inner.active_spec.lock().unwrap() = None;
        let session = self.inner.stream_session.lock().unwrap().take();
        if let Some(session) = session {
            session.cancel_wait();
        }
        drop(request);
        self.inner.cache.clear_sparse_protected(old_job.1);
        if old_job.0 {
            (self.inner.notify)();
        }
    }

    /// Requests missing visible viewport tiles plus optional guard tiles at
    /// `display_level`. Returns the active job id when that job already covers
    /// every required visible tile, the new job id when a source pass was
    /// started, or `None` when no visible tile is missing (a pass is never
    /// started just to fill guard tiles).
    pub fn request(
        &self,
        required: impl IntoIterator<Item = TileKey>,
        guard: impl IntoIterator<Item = TileKey>,
        generation: u64,
        display_level: u32,
    ) -> Option<u64> {
        let pyramid = &self.inner.pyramid;
        // Filter and deduplicate candidates without touching cache state.
        let mut required_keys: Vec<TileKey> = Vec::new();
        let mut seen: HashSet<TileKey> = HashSet::new();
        for key in required {
            if key.level == display_level && pyramid.contains(key) && seen.insert(key) {
                required_keys.push(key);
            }
        }
        if required_keys.is_empty() {
            return None;
        }
        let guard_keys: Vec<TileKey> = guard
            .into_iter()
            .filter(|key| key.level == display_level && pyramid.contains(*key) && seen.insert(*key))
            .collect();
        let mut request = self.inner.requests.lock().unwrap();
        if generation != 0 && generation < self.inner.latest_generation.load(Ordering::Acquire) {
            drop(request);
            return None;
        }
        if generation != 0 {
            self.inner
                .latest_generation
                .fetch_max(generation, Ordering::AcqRel);
        }
        // Presence snapshot for coverage. The authoritative missing set is
        // recomputed atomically with protection below.
        let required_missing: Vec<TileKey> = required_keys
            .iter()
            .copied()
            .filter(|key| !self.inner.cache.has_final(*key))
            .collect();
        if required_missing.is_empty() {
            drop(request);
            return None;
        }
        // A running pass that already covers every required visible tile is
        // kept: canceling it would discard partial progress and restart the
        // whole source decode. Guard tiles are never part of this promise.
        let covered_job = {
            let status = self.inner.status.lock().unwrap();
            if status.active {
                let active = self.inner.active_spec.lock().unwrap();
                active
                    .as_ref()
                    .filter(|spec| {
                        spec.job_id == status.job_id
                            && spec.display_level == display_level
                            && required_missing
                                .iter()
                                .all(|key| spec.required.contains(key))
                    })
                    .map(|spec| spec.job_id)
            } else {
                None
            }
        };
        if let Some(job_id) = covered_job {
            drop(request);
            return Some(job_id);
        }

        // A running (or briefly paused) streaming scan can be extended with
        // newly needed lower tile rows without restarting from the source top.
        match try_retarget_stream(&self.inner, &required_keys, &guard_keys, display_level) {
            RetargetOutcome::Job(job_id) => {
                drop(request);
                return Some(job_id);
            }
            RetargetOutcome::Finished => {
                drop(request);
                return None;
            }
            RetargetOutcome::NotApplicable => {}
        }

        let job_id = next_job_id(&self.inner, &mut request);
        *self.inner.started.lock().unwrap() = Some(Instant::now());
        self.inner.scan_row.store(0, Ordering::Relaxed);
        // Atomically classify missing tiles and install protection while the
        // sparse cache lock is held, so a concurrent publisher cannot evict a
        // tile between the presence check and protection.
        let plan = self
            .inner
            .cache
            .prepare_sparse_job(job_id, &required_keys, &guard_keys);
        let required_missing: HashSet<TileKey> = plan.required_missing.iter().copied().collect();
        if required_missing.is_empty() {
            self.inner.cache.clear_sparse_protected(job_id);
            *self.inner.started.lock().unwrap() = None;
            drop(request);
            return None;
        }
        let mut wanted = required_missing.clone();
        wanted.extend(plan.guard_missing.iter().copied());
        let required_count = required_missing.len() as u32;
        *self.inner.active_spec.lock().unwrap() = Some(ActiveSpec {
            job_id,
            display_level,
            required: required_missing.clone(),
        });
        {
            let mut status = self.inner.status.lock().unwrap();
            *status = ExtremeStatus {
                active: true,
                job_id,
                wanted: required_count,
                done: 0,
                roi: false,
                scan_percent: 0.0,
                elapsed_ms: 0,
                bytes_written: self.inner.cache.data_bytes(),
                error: None,
            };
        }
        let spec = JobSpec {
            job_id,
            display_level,
            required: required_missing,
            wanted,
        };
        if self.spec_tx.send(spec).is_err() {
            self.inner.cache.clear_sparse_protected(job_id);
            *self.inner.active_spec.lock().unwrap() = None;
            let mut status = self.inner.status.lock().unwrap();
            if status.job_id == job_id {
                status.active = false;
                status.error = Some("sparse tile builder coordinator stopped".into());
            }
            drop(status);
            drop(request);
            (self.inner.notify)();
            return None;
        }
        drop(request);
        (self.inner.notify)();
        Some(job_id)
    }
}

enum RetargetOutcome {
    /// No compatible persistent scan could be extended.
    NotApplicable,
    /// Every newly requested tile was already present; the old scan was
    /// parked and no job needs to run.
    Finished,
    /// The active scan now serves the new viewport under the same job id.
    Job(u64),
}

/// Tries to extend the current streaming scan to a new viewport at the same
/// display level. Only tiles whose source rows have not been decoded yet (or
/// that were already part of the running target) can be added; anything else
/// falls back to a normal restart.
fn try_retarget_stream(
    inner: &Inner,
    required_keys: &[TileKey],
    guard_keys: &[TileKey],
    display_level: u32,
) -> RetargetOutcome {
    let Some(stream) = inner.stream_session.lock().unwrap().clone() else {
        return RetargetOutcome::NotApplicable;
    };
    if !stream.persistent
        || stream.display_level != display_level
        || stream.job_id != inner.latest_job.load(Ordering::Acquire)
    {
        return RetargetOutcome::NotApplicable;
    }
    let pyramid = &inner.pyramid;
    // Lock order: wait -> target. wait_for_target only holds wait and reads
    // atomics; note_published only holds target. This keeps a concurrent
    // timeout from letting a retarget attach to an exiting decoder.
    let mut wait = stream.wait.lock().unwrap();
    if wait.exiting {
        return RetargetOutcome::NotApplicable;
    }
    let mut target = stream.target.write().unwrap();
    let scanned_to = stream.source_row.load(Ordering::Acquire) as u64;
    let old_wanted = target.wanted.clone();
    let old_wanted_keys: Vec<TileKey> = old_wanted.values().map(|tile| tile.key).collect();
    let old_required_keys: Vec<TileKey> = target.required.iter().copied().collect();
    let feasible = |key: TileKey| -> bool {
        if inner.cache.has_final(key) {
            return true;
        }
        let (_, y0, _, y1) = pyramid.canvas_rect(key);
        if let Some(tile) = old_wanted.get(&(key.tx, key.ty)) {
            // A tile already being accumulated can continue only if some of
            // its source rows are still ahead. Finished-but-evicted tiles and
            // tiles starved when the previous target completed can never be
            // completed by resuming the scan.
            return !tile.is_finished() && y1 as u64 > scanned_to;
        }
        y0 as u64 >= scanned_to
    };
    // Check required tiles that are not final-cached before touching protection.
    if required_keys
        .iter()
        .any(|&key| !inner.cache.has_final(key) && !feasible(key))
    {
        return RetargetOutcome::NotApplicable;
    }
    let feasible_guards: Vec<TileKey> = guard_keys
        .iter()
        .copied()
        .filter(|&key| feasible(key))
        .collect();
    let plan = inner
        .cache
        .prepare_sparse_job(stream.job_id, required_keys, &feasible_guards);
    // A concurrent eviction could have exposed an infeasible missing tile
    // between the snapshot above and prepare_sparse_job. Restore protection
    // for the old target in that rare case and fall back to a fresh job.
    if plan.required_missing.iter().any(|&key| !feasible(key)) {
        let restore_guards: Vec<TileKey> = old_wanted_keys
            .iter()
            .copied()
            .filter(|key| !old_required_keys.contains(key))
            .collect();
        let _ = inner
            .cache
            .prepare_sparse_job(stream.job_id, &old_required_keys, &restore_guards);
        return RetargetOutcome::NotApplicable;
    }
    if plan.required_missing.is_empty() {
        target.wanted.clear();
        target.required.clear();
        target.required_total = 0;
        target.required_saved = 0;
        // Keep the existing row limit: an active sequential decoder should
        // stop at the old target boundary and pause instead of scanning on to
        // the image bottom now that no accumulation is needed.
        target.target_complete = true;
        stream.target_complete.store(true, Ordering::Release);
        wait.revision = wait.revision.wrapping_add(1);
        let mut status = inner.status.lock().unwrap();
        if status.job_id == stream.job_id {
            status.active = false;
            status.done = 0;
            status.wanted = 0;
            status.roi = false;
        }
        *inner.active_spec.lock().unwrap() = None;
        drop(status);
        inner.cache.clear_sparse_protected(stream.job_id);
        stream.wake.notify_all();
        drop(target);
        drop(wait);
        (inner.notify)();
        return RetargetOutcome::Finished;
    }
    // Keep incomplete old target tiles so their in-flight progress completes,
    // plus any newly needed rows. Finished tiles are removed as soon as they
    // publish, so repeated retargeting does not accumulate completed work.
    let mut new_wanted: HashMap<(u32, u32), Arc<AccumTile>> = old_wanted
        .iter()
        .filter(|(_, tile)| !tile.is_finished())
        .map(|(&pos, tile)| (pos, Arc::clone(tile)))
        .collect();
    for &key in plan.required_missing.iter().chain(&plan.guard_missing) {
        let tile = old_wanted
            .get(&(key.tx, key.ty))
            .cloned()
            .unwrap_or_else(|| accum_tile_for_key(pyramid, display_level, key));
        new_wanted.insert((key.tx, key.ty), tile);
    }
    let max_y1 = new_wanted
        .values()
        .map(|tile| pyramid.canvas_rect(tile.key).3)
        .max()
        .unwrap_or(0);
    let required_missing: HashSet<TileKey> = plan.required_missing.iter().copied().collect();
    target.wanted = new_wanted;
    target.required = required_missing.clone();
    target.required_total = required_missing.len() as u32;
    target.required_saved = 0;
    target.row_limit = (max_y1 > 0).then_some(max_y1 as usize);
    target.target_complete = false;
    stream.target_complete.store(false, Ordering::Release);
    wait.exiting = false;
    wait.revision = wait.revision.wrapping_add(1);
    *inner.started.lock().unwrap() = Some(Instant::now());
    *inner.active_spec.lock().unwrap() = Some(ActiveSpec {
        job_id: stream.job_id,
        display_level,
        required: required_missing.clone(),
    });
    {
        let mut status = inner.status.lock().unwrap();
        if status.job_id == stream.job_id {
            status.active = true;
            status.wanted = required_missing.len() as u32;
            status.done = 0;
            status.roi = false;
            status.error = None;
        }
    }
    stream.wake.notify_all();
    drop(target);
    drop(wait);
    (inner.notify)();
    RetargetOutcome::Job(stream.job_id)
}

fn next_job_id(inner: &Inner, next: &mut u64) -> u64 {
    *next = next.wrapping_add(1).max(1);
    let id = *next;
    inner.latest_job.store(id, Ordering::Release);
    // Wake a paused streaming decoder so a superseding job does not have to
    // wait for the linger timeout before its coordinator can join it.
    if let Some(session) = inner.stream_session.lock().unwrap().as_ref() {
        session.cancel_wait();
    }
    id
}

fn coordinator_loop(inner: Arc<Inner>, spec_rx: Receiver<JobSpec>) {
    let mut running: Option<thread::JoinHandle<()>> = None;
    while let Ok(mut spec) = spec_rx.recv() {
        while let Ok(newer) = spec_rx.try_recv() {
            spec = newer;
        }
        if spec.job_id != inner.latest_job.load(Ordering::Acquire) {
            continue;
        }
        // Make sure the superseded decode has actually stopped before starting
        // the next one: two JPEG XL decoders running at once halve throughput
        // and multiply memory use. Small input chunks keep cancellation quick.
        if let Some(handle) = running.take() {
            let _ = handle.join();
        }
        if spec.job_id != inner.latest_job.load(Ordering::Acquire) {
            continue;
        }
        let job_inner = inner.clone();
        let fail_inner = inner.clone();
        let job_id = spec.job_id;
        match thread::Builder::new()
            .name(format!("gv-sparse-{job_id}"))
            .spawn(move || run_job(job_inner, spec))
        {
            Ok(handle) => running = Some(handle),
            Err(e) => {
                fail_inner.cache.clear_sparse_protected(job_id);
                let mut status = fail_inner.status.lock().unwrap();
                if status.job_id == job_id {
                    status.active = false;
                    status.error = Some(format!("could not start sparse job: {e}"));
                    *fail_inner.active_spec.lock().unwrap() = None;
                }
                drop(status);
                (fail_inner.notify)();
            }
        }
    }
}

struct PanicGuard {
    inner: Arc<Inner>,
    job_id: u64,
}

impl Drop for PanicGuard {
    fn drop(&mut self) {
        if thread::panicking() {
            self.inner.cache.clear_sparse_protected(self.job_id);
            // Detach a streaming session owned by this job so a later request
            // cannot retarget a dead decoder and clear the error state.
            let session = {
                let mut slot = self.inner.stream_session.lock().unwrap();
                if slot
                    .as_ref()
                    .is_some_and(|session| session.job_id == self.job_id)
                {
                    slot.take()
                } else {
                    None
                }
            };
            if let Some(session) = session {
                session.cancel_wait();
            }
            let mut status = self.inner.status.lock().unwrap();
            if status.job_id == self.job_id {
                status.active = false;
                status.error = Some("sparse decode thread panicked".into());
                *self.inner.active_spec.lock().unwrap() = None;
            }
            drop(status);
            (self.inner.notify)();
        }
    }
}

/// Bounding source-pixel rectangle `(x, y, width, height)` covering the
/// required visible tiles at the job's display level.
fn sparse_roi_rect(pyramid: &Pyramid, keys: &HashSet<TileKey>) -> Option<(u32, u32, u32, u32)> {
    let mut bounds: Option<(u32, u32, u32, u32)> = None;
    for &key in keys {
        let (x0, y0, x1, y1) = pyramid.canvas_rect(key);
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        bounds = Some(match bounds {
            None => (x0, y0, x1, y1),
            Some((bx0, by0, bx1, by1)) => (bx0.min(x0), by0.min(y0), bx1.max(x1), by1.max(y1)),
        });
    }
    let (x0, y0, x1, y1) = bounds?;
    Some((x0, y0, x1 - x0, y1 - y0))
}

/// Extracts the requested tiles covered by one scaled ROI decode. Layout
/// mismatches return `None` so the caller can fall back to streaming.
fn extract_roi_tiles(
    pyramid: &Pyramid,
    required: &HashSet<TileKey>,
    image: &RoiImage,
) -> Option<Vec<(TileKey, Arc<Vec<u8>>)>> {
    let scale = image.scale.max(1);
    if !image.x0.is_multiple_of(scale) || !image.y0.is_multiple_of(scale) {
        return None;
    }
    let disp_x0 = image.x0 / scale;
    let disp_y0 = image.y0 / scale;
    let img_w = image.width as usize;
    let img_h = image.height as usize;
    if image.rgb.len() != img_w.checked_mul(img_h)?.checked_mul(3)? {
        return None;
    }
    let mut plan: Vec<(TileKey, usize, usize, usize, usize)> = Vec::new();
    for &key in required {
        let tile_x0 = key.tx * TILE;
        let tile_y0 = key.ty * TILE;
        if tile_y0 < disp_y0 || tile_y0 >= disp_y0.saturating_add(image.height) {
            continue;
        }
        // Multi-region coarse views decode the viewport in tile-aligned
        // bands; tiles belonging to another band are simply not in this image.
        if tile_x0 < disp_x0 || tile_x0 >= disp_x0.saturating_add(image.width) {
            continue;
        }
        let dx = (tile_x0 - disp_x0) as usize;
        let dy = (tile_y0 - disp_y0) as usize;
        let (tw, th) = pyramid.tile_dims(key);
        let (tw, th) = (tw as usize, th as usize);
        if dx.checked_add(tw)? > img_w || dy.checked_add(th)? > img_h {
            return None;
        }
        plan.push((key, dx, dy, tw, th));
    }
    plan.sort_unstable_by_key(|(key, ..)| (key.ty, key.tx));
    let rgb = &image.rgb;
    let tiles: Vec<(TileKey, Arc<Vec<u8>>)> = plan
        .into_par_iter()
        .map(|(key, dx, dy, tw, th)| {
            let row_bytes = tw * 3;
            let mut data = Vec::with_capacity(row_bytes * th);
            for row in 0..th {
                let start = ((dy + row) * img_w + dx) * 3;
                data.extend_from_slice(&rgb[start..start + row_bytes]);
            }
            (key, Arc::new(data))
        })
        .collect();
    Some(tiles)
}

/// Returns true when decoding (only the visible source rectangle) through the
/// slabbed region decoder is predicted to finish sooner than a full-width
/// streaming scan down to the bottom of the requested tiles.
fn roi_beats_streaming(
    pyramid: &Pyramid,
    required: &HashSet<TileKey>,
    rect: (u32, u32, u32, u32),
    slab_count: usize,
) -> bool {
    let roi_pixels = rect.2 as u64 * rect.3 as u64;
    let Some(max_y1) = required
        .iter()
        .map(|&key| pyramid.canvas_rect(key).3 as u64)
        .max()
    else {
        return false;
    };
    // A streaming pass must decode every source pixel in full-width rows from
    // the top of the image down to the viewport's bottom edge.
    let stream_pixels = pyramid.width as u64 * max_y1;
    let roi_secs = roi_pixels as f64 / JXL_ROI_RATE
        + slab_count as f64 * JXL_ROI_SLAB_OVERHEAD_SECS
        + JXL_ROI_SETUP_SECS;
    let stream_secs = stream_pixels as f64 / JXL_STREAM_RATE;
    roi_secs <= stream_secs
}

/// Splits a region rectangle into tile-aligned sub-rectangles of at most
/// `max_region_pixels` source pixels. Row bands of full viewport width are
/// preferred; wide coarse viewports whose single tile row exceeds the budget
/// are split into a 2D grid of column/row bands. Returns `None` when even one
/// tile does not fit. Regions are ordered top-to-bottom, left-to-right.
fn plan_roi_regions(
    pyramid: &Pyramid,
    level: u32,
    (rx, ry, rw, rh): (u32, u32, u32, u32),
    max_region_pixels: u64,
) -> Option<Vec<(u32, u32, u32, u32)>> {
    if rw == 0 || rh == 0 {
        return None;
    }
    let cell_u64 = (TILE as u64).checked_shl(level.min(63))?;
    let cell = u32::try_from(cell_u64).ok()?.max(1);
    let cell_area = cell_u64.checked_mul(cell_u64)?;
    if cell_area > max_region_pixels {
        return None;
    }
    let cols_total = rw.div_ceil(cell);
    let rows_total = rh.div_ceil(cell);
    let mut best: Option<(u64, u64, u32, u32, u32)> = None;
    for rows_per in 1..=rows_total {
        let Some(row_cells) = cell_area.checked_mul(rows_per as u64) else {
            break;
        };
        let cols_fit = max_region_pixels / row_cells;
        if cols_fit == 0 {
            break;
        }
        let cols_per = u32::try_from(cols_fit).unwrap_or(u32::MAX).min(cols_total);
        let row_bands = rows_total.div_ceil(rows_per) as u64;
        let col_bands = cols_total.div_ceil(cols_per) as u64;
        let regions = row_bands.saturating_mul(col_bands);
        let area = cols_per as u64 * rows_per as u64;
        let key = (regions, u64::MAX - area, cols_per, rows_per, cols_total);
        let better = match best {
            None => true,
            Some((best_regions, best_inv_area, best_cols, _, _)) => {
                key.0 < best_regions
                    || (key.0 == best_regions
                        && (key.1 > best_inv_area
                            || (key.1 == best_inv_area && cols_per > best_cols)))
            }
        };
        if better {
            best = Some((regions, key.1, cols_per, rows_per, rows_total));
        }
    }
    let (_, _, cols_per, rows_per, _) = best?;
    let img_w = pyramid.width;
    let img_h = pyramid.height;
    let mut regions = Vec::new();
    let mut row_start = 0u32;
    while row_start < rows_total {
        let row_end = row_start.saturating_add(rows_per).min(rows_total);
        let y0 = ry.saturating_add(row_start.saturating_mul(cell));
        let y1 = ry.saturating_add(row_end.saturating_mul(cell)).min(img_h);
        if y0 < img_h && y1 > y0 {
            let mut col_start = 0u32;
            while col_start < cols_total {
                let col_end = col_start.saturating_add(cols_per).min(cols_total);
                let x0 = rx.saturating_add(col_start.saturating_mul(cell));
                let x1 = rx.saturating_add(col_end.saturating_mul(cell)).min(img_w);
                if x0 < img_w && x1 > x0 {
                    regions.push((x0, y0, x1 - x0, y1 - y0));
                }
                col_start = col_end;
            }
        }
        row_start = row_end;
    }
    (!regions.is_empty()).then_some(regions)
}

fn set_job_roi_flag(inner: &Inner, job_id: u64, roi: bool) {
    let mut status = inner.status.lock().unwrap();
    if status.job_id == job_id {
        status.roi = roi;
    }
}

fn run_job(inner: Arc<Inner>, spec: JobSpec) {
    let job_id = spec.job_id;
    let _panic = PanicGuard {
        inner: inner.clone(),
        job_id,
    };
    if let Ok(mut overview) = inner.overview.lock() {
        overview.begin_stream_job(job_id);
    }
    let control = JobControl::new(job_id, inner.latest_job.clone());
    let mut error: Option<String> = None;
    let mut required_saved = 0u32;
    let mut required_total = spec.required.len() as u32;

    // JPEG XL deep-zoom requests decode only the visible viewport's region
    // groups through the pure-Rust ROI decoder. Guard tiles are not decoded
    // here: region work must stay strictly inside the viewport. Coarse/whole-
    // image requests (and any ROI failure) keep using the libjxl streaming path.
    let roi_plan = if matches!(inner.kind, SourceKind::Jxl { .. }) {
        1u32.checked_shl(spec.display_level).and_then(|scale| {
            sparse_roi_rect(&inner.pyramid, &spec.required).and_then(|rect| {
                let pixels = rect.2 as u64 * rect.3 as u64;
                let total = inner.pyramid.width as u64 * inner.pyramid.height as u64;
                if pixels > JXL_ROI_MAX_PIXELS
                    || pixels.saturating_mul(2) > total
                    || !rect.0.is_multiple_of(scale)
                    || !rect.1.is_multiple_of(scale)
                {
                    return None;
                }
                let regions = plan_roi_regions(
                    &inner.pyramid,
                    spec.display_level,
                    rect,
                    JXL_ROI_SLAB_PIXELS,
                )?;
                if !roi_beats_streaming(&inner.pyramid, &spec.required, rect, regions.len()) {
                    return None;
                }
                Some((regions, scale))
            })
        })
    } else {
        None
    };

    let mut roi_done = false;
    if let Some((regions, scale)) = roi_plan {
        set_job_roi_flag(&inner, job_id, true);
        // ROI pixels are already composited/opaque RGB. Only the visible
        // viewport tiles are wanted for this job; guard tiles stay unrequested
        // instead of widening the decoded region outside the screen.
        let mut roi_spec = spec.clone();
        roi_spec.wanted = spec.required.clone();
        let accumulator = Arc::new(ExtremeAccumulator::new_roi(
            inner.clone(),
            control.clone(),
            roi_spec,
        ));
        required_total = accumulator.stream.target.read().unwrap().required_total;
        let path = inner.path.clone();
        let decode_control = control.clone();
        let roi_cache = inner.roi_cache.clone();
        let mut slabs_ok = !regions.is_empty();
        for (rx, ry, rw, rh) in regions {
            if control.canceled() || control.error().is_some() {
                slabs_ok = false;
                break;
            }
            if control.should_stop() {
                break;
            }
            let decoded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                jxl_roi::decode_region_scaled(
                    &path,
                    rx,
                    ry,
                    rw,
                    rh,
                    scale,
                    &roi_cache,
                    &decode_control,
                )
            }));
            let Ok(Ok(image)) = decoded else {
                slabs_ok = false;
                break;
            };
            if control.canceled() {
                slabs_ok = false;
                break;
            }
            let Some(tiles) = extract_roi_tiles(&inner.pyramid, &spec.required, &image) else {
                slabs_ok = false;
                break;
            };
            drop(image);
            if !tiles.is_empty() && !accumulator.complete_roi_batch(tiles) {
                slabs_ok = false;
                break;
            }
            if control.error().is_some() {
                slabs_ok = false;
                break;
            }
            required_saved = accumulator.required_saved();
            if required_saved >= required_total {
                break;
            }
        }
        if slabs_ok
            && control.error().is_none()
            && !control.canceled()
            && required_saved >= required_total
        {
            roi_done = true;
        }
        if !roi_done && !control.canceled() && control.error().is_none() {
            // The ROI decoder failed or panicked on an unusual JPEG XL file:
            // fall back to the streaming decoder for this job.
            set_job_roi_flag(&inner, job_id, false);
        }
    }

    // JPEG scans with DRI restart markers can be entered at a row-aligned
    // restart boundary above the viewport, skipping all earlier MCU rows.
    // This is still a full-width band decode, but avoids decoding from row 0.
    let mut jpeg_roi_done = false;
    if !roi_done
        && matches!(inner.kind, SourceKind::Jpeg)
        && !control.canceled()
        && control.error().is_none()
    {
        let plan = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            decode::jpeg::plan_restart_roi_cancellable(
                &inner.path,
                &inner.pyramid,
                spec.display_level,
                spec.wanted.iter().copied(),
                || control.should_stop(),
            )
        }));
        if let Ok(Ok(Some(plan))) = plan {
            set_job_roi_flag(&inner, job_id, true);
            let accumulator = Arc::new(ExtremeAccumulator::new(
                inner.clone(),
                control.clone(),
                spec.clone(),
            ));
            required_total = accumulator.stream.target.read().unwrap().required_total;
            let decoded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                decode::jpeg::decode_restart_roi(
                    &inner.path,
                    &plan,
                    accumulator.clone(),
                    control.clone(),
                )
            }));
            required_saved = accumulator.required_saved();
            if matches!(decoded, Ok(Ok(())))
                && !control.canceled()
                && control.error().is_none()
                && required_saved >= required_total
            {
                jpeg_roi_done = true;
            } else if !control.canceled() && control.error().is_none() {
                // Unusual restart layout or a decode inconsistency: retry the
                // same job with the ordinary sequential streaming decoder.
                set_job_roi_flag(&inner, job_id, false);
            }
        }
    }

    // JPEG XL coarse/whole-image views do not use ROI because the viewport
    // covers too much of the image to benefit from spatial skipping. Decode
    // only LF/DC groups first, publish a rough display-level viewport at once
    // (as provisional tiles), and let the normal full streaming pass refine
    // those tiles underneath. Unsupported layouts simply skip the preview.
    if !roi_done
        && spec.display_level >= 3
        && matches!(inner.kind, SourceKind::Jxl { .. })
        && !control.canceled()
        && control.error().is_none()
    {
        let factor_log2 = spec.display_level - 3;
        let level_info = inner.pyramid.level(spec.display_level);
        let preview_bytes = (level_info.width as u64)
            .checked_mul(level_info.height as u64)
            .and_then(|pixels| pixels.checked_mul(3))
            .unwrap_or(u64::MAX);
        let preview_working =
            jxl_roi::lf_preview_working_bytes(inner.pyramid.width, inner.pyramid.height)
                .unwrap_or(u64::MAX);
        if preview_bytes <= jxl_roi::MAX_LF_PREVIEW_BYTES
            && preview_working <= jxl_roi::MAX_LF_PREVIEW_WORKING_BYTES
        {
            let decoded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                jxl_roi::decode_lf_preview(&inner.path, factor_log2, &inner.roi_cache, &control)
            }));
            if let Ok(Ok(preview)) = decoded
                && !control.canceled()
                && control.error().is_none()
                && preview.width == level_info.width
                && preview.height == level_info.height
            {
                if let Ok(mut overview) = inner.overview.lock() {
                    overview.set_preview(preview.width, preview.height, &preview.rgb);
                }
                let image = RoiImage {
                    x0: 0,
                    y0: 0,
                    width: preview.width,
                    height: preview.height,
                    scale: 1,
                    rgb: preview.rgb,
                };
                if let Some(tiles) = extract_roi_tiles(&inner.pyramid, &spec.required, &image) {
                    let keys: Vec<TileKey> = tiles.iter().map(|(key, _)| *key).collect();
                    let items: Vec<OwnedBatchItem> = tiles
                        .into_iter()
                        .map(|(key, payload)| OwnedBatchItem {
                            key,
                            payload,
                            codec: TileCodec::Raw,
                        })
                        .collect();
                    if let Ok(outcomes) = inner.cache.publish_preview_batch(items, Some(job_id)) {
                        let mut preview_keys = inner.preview_keys.lock().unwrap();
                        let mut changed = false;
                        for (key, outcome) in keys.into_iter().zip(outcomes) {
                            if matches!(outcome, PublishOutcome::Published) {
                                preview_keys.insert(key);
                                changed = true;
                            }
                        }
                        drop(preview_keys);
                        if changed {
                            (inner.notify)();
                        }
                    }
                }
            }
        }
    }

    if !roi_done && !jpeg_roi_done && !control.canceled() && control.error().is_none() {
        let was_roi = {
            let status = inner.status.lock().unwrap();
            status.job_id == job_id && status.roi
        };
        if was_roi {
            set_job_roi_flag(&inner, job_id, false);
        }
        let accumulator = Arc::new(ExtremeAccumulator::new_stream(
            inner.clone(),
            control.clone(),
            spec,
        ));
        let sink: Arc<dyn RunSink> = accumulator.clone();
        if let Err(e) = decode::decode_source(&inner.path, inner.kind, sink, control.clone())
            && !control.canceled()
            && control.error().is_none()
        {
            error = Some(format!("{e:#}"));
        }
        if error.is_none() && control.error().is_some() {
            error = control.error();
        }
        // Detach the persistent scan before evaluating the outcome. Holding
        // the request lock makes this atomic with respect to retargeting.
        let requests = inner.requests.lock().unwrap();
        let mut session = inner.stream_session.lock().unwrap();
        let is_ours = session
            .as_ref()
            .is_some_and(|active| Arc::ptr_eq(active, &accumulator.stream));
        if is_ours {
            let mut wait = accumulator.stream.wait.lock().unwrap();
            wait.exiting = true;
            wait.revision = wait.revision.wrapping_add(1);
            accumulator.stream.wake.notify_all();
            drop(wait);
            *session = None;
        }
        drop(session);
        {
            // The target may have been retargeted one or more times since the
            // scan started, so read the current target's totals atomically.
            let target = accumulator.stream.target.read().unwrap();
            required_saved = target.required_saved;
            required_total = target.required_total;
        }
        if error.is_none() && control.error().is_some() {
            error = control.error();
        }
        if error.is_none() && !control.canceled() && required_saved < required_total {
            error = Some(format!(
                "sparse decode ended with {required_saved}/{required_total} visible tiles complete"
            ));
        }
        let mut status = inner.status.lock().unwrap();
        if status.job_id == job_id {
            status.active = false;
            status.done = required_saved;
            status.error = if control.canceled() {
                None
            } else {
                error.clone()
            };
            *inner.active_spec.lock().unwrap() = None;
        }
        drop(status);
        inner.cache.clear_sparse_protected(job_id);
        drop(requests);
        (inner.notify)();
        return;
    }
    if error.is_none() && control.error().is_some() {
        error = control.error();
    }

    if error.is_none() && !control.canceled() && required_saved < required_total {
        error = Some(format!(
            "sparse decode ended with {required_saved}/{required_total} visible tiles complete"
        ));
    }

    let requests = inner.requests.lock().unwrap();
    let mut status = inner.status.lock().unwrap();
    if status.job_id == job_id {
        status.active = false;
        status.done = required_saved;
        status.error = if control.canceled() {
            None
        } else {
            error.clone()
        };
        *inner.active_spec.lock().unwrap() = None;
    }
    drop(status);
    inner.cache.clear_sparse_protected(job_id);
    drop(requests);
    (inner.notify)();
}

enum AccumStorage {
    Rgb(Vec<u8>),
    Sums16(Vec<u16>),
    Sums32(Vec<u32>),
    Sums64(Vec<u64>),
}

struct AccumState {
    storage: AccumStorage,
    received: u64,
    finished: bool,
    /// Per-row coverage bits for level-0 pixels; rejects overlapping level-0
    /// runs so a tile cannot be finalized with gaps.
    claimed: Vec<u64>,
}

/// Claims `count` consecutive bits starting at `start` in row `row`. Returns
/// false when any bit was already claimed.
fn claim_span(
    bits: &mut [u64],
    words_per_row: usize,
    row: usize,
    start: usize,
    count: usize,
) -> bool {
    let mut x = start;
    let mut left = count;
    let base = row * words_per_row;
    while left > 0 {
        let word = x / 64;
        let bit = x % 64;
        let take = left.min(64 - bit);
        let mask = if take == 64 {
            u64::MAX
        } else {
            ((1u64 << take) - 1) << bit
        };
        let cell = &mut bits[base + word];
        if *cell & mask != 0 {
            return false;
        }
        *cell |= mask;
        x += take;
        left -= take;
    }
    true
}

struct AccumTile {
    key: TileKey,
    tw: u32,
    th: u32,
    origin_x: u32,
    origin_y: u32,
    expected_pixels: u64,
    state: Mutex<AccumState>,
}

impl AccumTile {
    fn new_with_dims(key: TileKey, tw: u32, th: u32, expected_pixels: u64, level: u32) -> Self {
        let pixels = tw as usize * th as usize;
        let storage = if level == 0 {
            AccumStorage::Rgb(vec![0u8; pixels * 3])
        } else if level <= 4 {
            // 16x16=256 source pixels max per block: 256*255 fits in u16.
            AccumStorage::Sums16(vec![0u16; pixels * 3])
        } else if level <= 12 {
            AccumStorage::Sums32(vec![0u32; pixels * 3])
        } else {
            AccumStorage::Sums64(vec![0u64; pixels * 3])
        };
        Self {
            key,
            tw,
            th,
            origin_x: key.tx * TILE,
            origin_y: key.ty * TILE,
            expected_pixels,
            state: Mutex::new(AccumState {
                storage,
                received: 0,
                finished: false,
                claimed: vec![0u64; th as usize * (tw as usize).div_ceil(64)],
            }),
        }
    }

    /// Adds a contiguous source segment belonging to this target tile. Returns
    /// the finished RGB tile when the last source pixel of the tile arrives.
    #[allow(clippy::too_many_arguments)]
    fn add_segment(
        &self,
        level: u32,
        local_y: usize,
        seg_x: i64,
        src: &[u8],
        channels: usize,
        img_w: u32,
        img_h: u32,
    ) -> Option<Vec<u8>> {
        if src.is_empty() || local_y >= self.th as usize {
            return None;
        }
        let n_pixels = src.len() / channels;
        if n_pixels == 0 {
            return None;
        }
        let src = &src[..n_pixels * channels];
        let mut state = self.state.lock().unwrap();
        if state.finished {
            return None;
        }
        let tw = self.tw as usize;
        let row_off = local_y * tw;
        // Level 0 maps source pixels 1:1 into the RGB tile. Copying the whole
        // row segment (or compositing RGBA once) avoids the generic per-block
        // loop and per-pixel sum path used by coarser levels.
        if level == 0 && matches!(state.storage, AccumStorage::Rgb(_)) {
            let local_x = seg_x - self.origin_x as i64;
            if local_x < 0 || local_x as usize >= tw {
                return None;
            }
            let local_x = local_x as usize;
            let count = n_pixels.min(tw - local_x);
            if count == 0 {
                return None;
            }
            let words_per_row = tw.div_ceil(64);
            if !claim_span(&mut state.claimed, words_per_row, local_y, local_x, count) {
                return None;
            }
            let dst = (row_off + local_x) * 3;
            {
                let AccumStorage::Rgb(rgb) = &mut state.storage else {
                    unreachable!()
                };
                if channels == 3 {
                    rgb[dst..dst + count * 3].copy_from_slice(&src[..count * 3]);
                } else {
                    for i in 0..count {
                        let s = &src[i * 4..i * 4 + 4];
                        let a = s[3] as u32;
                        let d = dst + i * 3;
                        if a == 255 {
                            rgb[d] = s[0];
                            rgb[d + 1] = s[1];
                            rgb[d + 2] = s[2];
                        } else if a == 0 {
                            rgb[d..d + 3].copy_from_slice(&BG);
                        } else {
                            let inv = 255 - a;
                            rgb[d] = ((s[0] as u32 * a + BG[0] as u32 * inv + 127) / 255) as u8;
                            rgb[d + 1] = ((s[1] as u32 * a + BG[1] as u32 * inv + 127) / 255) as u8;
                            rgb[d + 2] = ((s[2] as u32 * a + BG[2] as u32 * inv + 127) / 255) as u8;
                        }
                    }
                }
            }
            state.received += count as u64;
            if state.received >= self.expected_pixels {
                state.finished = true;
                let AccumStorage::Rgb(rgb) = &mut state.storage else {
                    unreachable!()
                };
                return Some(std::mem::take(rgb));
            }
            return None;
        }
        let shift = level.min(63);
        let scale = 1u128.checked_shl(level).unwrap_or(u128::MAX);
        let mut src_pos = 0usize;
        let mut cx = seg_x;
        let mut added = 0u64;
        while src_pos < src.len() {
            let available = (src.len() - src_pos) / channels;
            if available == 0 {
                break;
            }
            let lx = ((cx as u64) >> shift) as u32;
            let local_x = lx.saturating_sub(self.origin_x) as usize;
            let block_end = (lx as u128 + 1).saturating_mul(scale);
            let to_block_end = block_end.saturating_sub(cx as u128).min(available as u128) as usize;
            if to_block_end == 0 {
                break;
            }
            let n = available.min(to_block_end);
            if local_x >= tw {
                // Should not happen for valid clipped segments; skip safely
                // without crediting pixels toward tile completion.
                let skip = n * channels;
                src_pos += skip;
                cx += n as i64;
                continue;
            }
            let slice = &src[src_pos..src_pos + n * channels];
            let (sr, sg, sb) = sum_pixels(slice, n, channels);
            let dst = (row_off + local_x) * 3;
            match &mut state.storage {
                AccumStorage::Rgb(rgb) => {
                    // level 0 maps source pixels 1:1, so n is 1 here.
                    rgb[dst] = sr.min(255) as u8;
                    rgb[dst + 1] = sg.min(255) as u8;
                    rgb[dst + 2] = sb.min(255) as u8;
                }
                AccumStorage::Sums16(sums) => {
                    sums[dst] = sums[dst].saturating_add(sr.min(u16::MAX as u64) as u16);
                    sums[dst + 1] = sums[dst + 1].saturating_add(sg.min(u16::MAX as u64) as u16);
                    sums[dst + 2] = sums[dst + 2].saturating_add(sb.min(u16::MAX as u64) as u16);
                }
                AccumStorage::Sums32(sums) => {
                    sums[dst] = sums[dst].saturating_add(sr as u32);
                    sums[dst + 1] = sums[dst + 1].saturating_add(sg as u32);
                    sums[dst + 2] = sums[dst + 2].saturating_add(sb as u32);
                }
                AccumStorage::Sums64(sums) => {
                    sums[dst] = sums[dst].saturating_add(sr);
                    sums[dst + 1] = sums[dst + 1].saturating_add(sg);
                    sums[dst + 2] = sums[dst + 2].saturating_add(sb);
                }
            }
            src_pos += n * channels;
            cx += n as i64;
            added += n as u64;
        }
        state.received += added;
        if state.received >= self.expected_pixels {
            state.finished = true;
            Some(self.finalize(&mut state.storage, level, img_w, img_h))
        } else {
            None
        }
    }

    fn is_finished(&self) -> bool {
        self.state.lock().unwrap().finished
    }

    fn finalize(&self, storage: &mut AccumStorage, level: u32, img_w: u32, img_h: u32) -> Vec<u8> {
        let tw = self.tw as usize;
        let th = self.th as usize;
        match storage {
            AccumStorage::Rgb(rgb) => std::mem::take(rgb),
            AccumStorage::Sums16(sums) => {
                // Release the accumulator buffer as soon as the final tile is
                // built so completed coarse tiles do not retain 2-8x memory.
                let sums = std::mem::take(sums);
                average_sums(
                    sums.iter().map(|&v| v as u64),
                    tw,
                    th,
                    self.origin_x,
                    self.origin_y,
                    level,
                    img_w,
                    img_h,
                )
            }
            AccumStorage::Sums32(sums) => {
                let sums = std::mem::take(sums);
                average_sums(
                    sums.iter().map(|&v| v as u64),
                    tw,
                    th,
                    self.origin_x,
                    self.origin_y,
                    level,
                    img_w,
                    img_h,
                )
            }
            AccumStorage::Sums64(sums) => {
                let sums = std::mem::take(sums);
                average_sums(
                    sums.iter().copied(),
                    tw,
                    th,
                    self.origin_x,
                    self.origin_y,
                    level,
                    img_w,
                    img_h,
                )
            }
        }
    }
}

fn block_span(coord: u32, level: u32, limit: u32) -> u64 {
    let scale = 1u128.checked_shl(level).unwrap_or(u128::MAX);
    let start = ((coord as u128).saturating_mul(scale)).min(limit as u128);
    let end = ((coord as u128 + 1).saturating_mul(scale)).min(limit as u128);
    end.saturating_sub(start) as u64
}

#[allow(clippy::too_many_arguments)]
fn average_sums(
    sums: impl Iterator<Item = u64>,
    tw: usize,
    th: usize,
    origin_x: u32,
    origin_y: u32,
    level: u32,
    img_w: u32,
    img_h: u32,
) -> Vec<u8> {
    let x_span: Vec<u64> = (0..tw)
        .map(|lx| block_span(origin_x + lx as u32, level, img_w))
        .collect();
    let y_span: Vec<u64> = (0..th)
        .map(|ly| block_span(origin_y + ly as u32, level, img_h))
        .collect();
    let mut out = vec![0u8; tw * th * 3];
    let mut sums = sums;
    for (ly, &ay) in y_span.iter().enumerate() {
        for (lx, &ax) in x_span.iter().enumerate() {
            let area = (ax * ay).max(1);
            let half = area / 2;
            let off = (ly * tw + lx) * 3;
            for c in 0..3 {
                let sum = sums.next().unwrap_or(0);
                out[off + c] = ((sum.saturating_add(half)) / area).min(255) as u8;
            }
        }
    }
    out
}

/// Sums RGB values of `n` source pixels; RGBA is composited over [`BG`].
#[inline]
fn sum_pixels(src: &[u8], n: usize, channels: usize) -> (u64, u64, u64) {
    let mut sr = 0u64;
    let mut sg = 0u64;
    let mut sb = 0u64;
    if channels == 3 {
        let mut off = 0usize;
        for _ in 0..n {
            sr += src[off] as u64;
            sg += src[off + 1] as u64;
            sb += src[off + 2] as u64;
            off += 3;
        }
    } else {
        let mut off = 0usize;
        for _ in 0..n {
            let a = src[off + 3] as u32;
            if a == 255 {
                sr += src[off] as u64;
                sg += src[off + 1] as u64;
                sb += src[off + 2] as u64;
            } else if a == 0 {
                sr += BG[0] as u64;
                sg += BG[1] as u64;
                sb += BG[2] as u64;
            } else {
                let inv = 255 - a;
                sr += ((src[off] as u32 * a + BG[0] as u32 * inv + 127) / 255) as u64;
                sg += ((src[off + 1] as u32 * a + BG[1] as u32 * inv + 127) / 255) as u64;
                sb += ((src[off + 2] as u32 * a + BG[2] as u32 * inv + 127) / 255) as u64;
            }
            off += 4;
        }
    }
    (sr, sg, sb)
}

struct StreamTarget {
    /// Visible + guard tiles still being accumulated in this target. Tiles are
    /// removed as soon as they are published, so completed work does not
    /// accumulate across retargets.
    wanted: HashMap<(u32, u32), Arc<AccumTile>>,
    /// Visible tiles the current viewport is waiting for.
    required: HashSet<TileKey>,
    required_total: u32,
    required_saved: u32,
    /// Exclusive source-row limit for sequential decoders.
    row_limit: Option<usize>,
    target_complete: bool,
}

#[derive(Default)]
struct StreamWait {
    revision: u64,
    /// The worker timed out waiting for another target and is leaving; a
    /// concurrent retarget must fall back to a fresh job.
    exiting: bool,
}

/// Shared state between a running streaming accumulator and sparse requests
/// that want to extend the same scan to additional lower tile rows.
struct StreamControl {
    job_id: u64,
    display_level: u32,
    /// True only for real streaming jobs (not ROI batches or unit-test
    /// accumulators); paused persistent scans wait for new targets.
    persistent: bool,
    /// Highest source row delivered to this scan plus one. Per-scan so a
    /// canceled worker can never poison a replacement job's retarget checks.
    source_row: AtomicU32,
    target: RwLock<StreamTarget>,
    wait: Mutex<StreamWait>,
    wake: Condvar,
    target_complete: AtomicBool,
}

impl StreamControl {
    fn cancel_wait(&self) {
        let mut wait = self.wait.lock().unwrap();
        wait.revision = wait.revision.wrapping_add(1);
        wait.exiting = true;
        self.wake.notify_all();
    }
}

fn accum_tile_for_key(pyramid: &Pyramid, level: u32, key: TileKey) -> Arc<AccumTile> {
    let (x0, y0, x1, y1) = pyramid.canvas_rect(key);
    let (tw, th) = pyramid.tile_dims(key);
    let expected_pixels = (x1 - x0) as u64 * (y1 - y0) as u64;
    Arc::new(AccumTile::new_with_dims(
        key,
        tw,
        th,
        expected_pixels,
        level,
    ))
}

fn build_stream_control(
    pyramid: &Pyramid,
    job_id: u64,
    level: u32,
    persistent: bool,
    required: HashSet<TileKey>,
    wanted_keys: impl IntoIterator<Item = TileKey>,
) -> Arc<StreamControl> {
    let mut wanted = HashMap::new();
    let mut max_y1 = 0u32;
    for key in wanted_keys {
        if key.level != level || !pyramid.contains(key) {
            continue;
        }
        if wanted.contains_key(&(key.tx, key.ty)) {
            continue;
        }
        let (_, _, _, y1) = pyramid.canvas_rect(key);
        wanted.insert((key.tx, key.ty), accum_tile_for_key(pyramid, level, key));
        max_y1 = max_y1.max(y1);
    }
    let required_total = required.len() as u32;
    Arc::new(StreamControl {
        job_id,
        display_level: level,
        persistent,
        source_row: AtomicU32::new(0),
        target: RwLock::new(StreamTarget {
            wanted,
            required,
            required_total,
            required_saved: 0,
            row_limit: (max_y1 > 0).then_some(max_y1 as usize),
            target_complete: false,
        }),
        wait: Mutex::new(StreamWait::default()),
        wake: Condvar::new(),
        target_complete: AtomicBool::new(false),
    })
}

struct ExtremeAccumulator {
    inner: Arc<Inner>,
    control: Arc<JobControl>,
    job_id: u64,
    level: u32,
    channels: u8,
    stream: Arc<StreamControl>,
    saved: AtomicU32,
    /// Neighbor (guard) tiles that completed before the visible target. They
    /// are held out of the cache until every required visible tile is done,
    /// then published best-effort so neighbors never compete with the
    /// viewport for cache budget or decode priority.
    pending_neighbors: Mutex<Vec<(TileKey, Vec<u8>)>>,
    /// Folds completed requested tiles into coarser fallback tiles so zooming
    /// out (or a cached-ancestor draw while zooming in) has real detail ready.
    folder: Mutex<PyramidFolder>,
}

impl ExtremeAccumulator {
    fn new(inner: Arc<Inner>, control: Arc<JobControl>, spec: JobSpec) -> Self {
        let channels = match inner.kind {
            SourceKind::Jpeg => 3,
            SourceKind::Jxl { has_alpha } => {
                if has_alpha {
                    4
                } else {
                    3
                }
            }
        };
        Self::new_with_channels(inner, control, spec, channels)
    }

    fn new_with_channels(
        inner: Arc<Inner>,
        control: Arc<JobControl>,
        spec: JobSpec,
        channels: u8,
    ) -> Self {
        let stream = build_stream_control(
            &inner.pyramid,
            spec.job_id,
            spec.display_level,
            false,
            spec.required,
            spec.wanted,
        );
        let folder = Mutex::new(PyramidFolder::new(&inner.pyramid));
        Self {
            inner,
            control,
            job_id: spec.job_id,
            level: spec.display_level,
            channels,
            stream,
            saved: AtomicU32::new(0),
            pending_neighbors: Mutex::new(Vec::new()),
            folder,
        }
    }

    /// Streaming accumulator for a real sparse job. The initial target is
    /// installed in `inner.stream_session` so later requests can retarget the
    /// same scan instead of restarting it.
    fn new_stream(inner: Arc<Inner>, control: Arc<JobControl>, spec: JobSpec) -> Self {
        let channels = match inner.kind {
            SourceKind::Jpeg => 3,
            SourceKind::Jxl { has_alpha } => {
                if has_alpha {
                    4
                } else {
                    3
                }
            }
        };
        let stream = build_stream_control(
            &inner.pyramid,
            spec.job_id,
            spec.display_level,
            true,
            spec.required,
            spec.wanted,
        );
        *inner.stream_session.lock().unwrap() = Some(Arc::clone(&stream));
        let folder = Mutex::new(PyramidFolder::new(&inner.pyramid));
        Self {
            inner,
            control,
            job_id: spec.job_id,
            level: spec.display_level,
            channels,
            stream,
            saved: AtomicU32::new(0),
            pending_neighbors: Mutex::new(Vec::new()),
            folder,
        }
    }

    /// Accumulator state for the scaled ROI path: tiles are copied directly
    /// from the decoded display-resolution region, so no per-tile sum buffers
    /// or streaming accumulators are allocated.
    fn new_roi(inner: Arc<Inner>, control: Arc<JobControl>, spec: JobSpec) -> Self {
        let stream = build_stream_control(
            &inner.pyramid,
            spec.job_id,
            spec.display_level,
            false,
            spec.required,
            std::iter::empty(),
        );
        let folder = Mutex::new(PyramidFolder::new(&inner.pyramid));
        Self {
            inner,
            control,
            job_id: spec.job_id,
            level: spec.display_level,
            channels: 3,
            stream,
            saved: AtomicU32::new(0),
            pending_neighbors: Mutex::new(Vec::new()),
            folder,
        }
    }

    fn required_saved(&self) -> u32 {
        self.stream.target.read().unwrap().required_saved
    }

    /// Folds completed target tiles into their coarser ancestors, best-effort
    /// storing the built parents in the sparse cache. Folding runs after the
    /// visible tiles have been published and their progress reported, and all
    /// ancestors from the batch are published together with one cache lock.
    fn fold_tiles(&self, tiles: &[(TileKey, Arc<Vec<u8>>)]) {
        if tiles.is_empty() {
            return;
        }
        let max_level = self.inner.pyramid.max_level();
        let mut folder = self.folder.lock().unwrap();
        let mut built = Vec::new();
        let mut parents: Vec<(TileKey, Arc<Vec<u8>>)> = Vec::new();
        for (key, rgb) in tiles {
            if key.level >= max_level {
                continue;
            }
            if self.control.canceled() || self.control.error().is_some() {
                break;
            }
            folder.insert_and_fold(&self.inner.pyramid, *key, Arc::clone(rgb), &mut built);
            parents.append(&mut built);
        }
        drop(folder);
        if parents.is_empty() {
            return;
        }
        let parents: Vec<(TileKey, Arc<Vec<u8>>)> = parents
            .into_iter()
            .filter(|(key, _)| !self.inner.cache.has_final(*key))
            .collect();
        if parents.is_empty() {
            return;
        }
        let keys: Vec<TileKey> = parents.iter().map(|(key, _)| *key).collect();
        let items: Vec<OwnedBatchItem> = parents
            .into_iter()
            .map(|(key, payload)| OwnedBatchItem {
                key,
                payload,
                codec: TileCodec::Raw,
            })
            .collect();
        match self
            .inner
            .cache
            .publish_owned_batch(items, Some(self.job_id))
        {
            Ok(outcomes) => {
                let mut refined = Vec::new();
                let mut published_any = false;
                for (key, outcome) in keys.into_iter().zip(outcomes) {
                    match outcome {
                        PublishOutcome::Published => {
                            if self.take_preview_refinement(key) {
                                refined.push(key);
                            }
                            published_any = true;
                        }
                        PublishOutcome::Refined => {
                            self.take_preview_refinement(key);
                            refined.push(key);
                            published_any = true;
                        }
                        PublishOutcome::AlreadyPresent
                        | PublishOutcome::Rejected
                        | PublishOutcome::StaleJob => {}
                    }
                }
                if !refined.is_empty() {
                    self.note_refined(refined);
                }
                if published_any {
                    (self.inner.notify)();
                }
            }
            Err(_) => {
                // Folded ancestors are a best-effort cache; failing to store
                // one must never fail the visible viewport decode.
            }
        }
    }

    /// Marks `key` as refined if it ever held a provisional preview. Returns
    /// true once per refinement so the UI invalidates its cached texture even
    /// when the preview entry was evicted before the final tile arrived.
    fn take_preview_refinement(&self, key: TileKey) -> bool {
        self.inner.preview_keys.lock().unwrap().remove(&key)
    }

    fn note_refined(&self, keys: impl IntoIterator<Item = TileKey>) {
        self.inner.refined_tiles.lock().unwrap().extend(keys);
    }

    /// Records published visible tiles and returns true once every required
    /// visible tile of the current target is complete. Guard/neighbor tiles
    /// deliberately do not go through this function.
    fn note_published(&self, keys: &[TileKey]) -> bool {
        if keys.is_empty() {
            return false;
        }
        self.saved.fetch_add(keys.len() as u32, Ordering::AcqRel);
        let persistent = self.stream.persistent;
        let mut target = self.stream.target.write().unwrap();
        for key in keys {
            target.wanted.remove(&(key.tx, key.ty));
        }
        let required_count = keys
            .iter()
            .filter(|key| target.required.contains(*key))
            .count() as u32;
        let mut required_complete = false;
        if required_count > 0 {
            target.required_saved = target.required_saved.saturating_add(required_count);
            let done_required = target.required_saved;
            required_complete = done_required >= target.required_total;
            let mut status = self.inner.status.lock().unwrap();
            if status.job_id == self.job_id {
                status.done = done_required.min(target.required_total);
            }
            if required_complete && !target.target_complete {
                target.target_complete = true;
                self.stream.target_complete.store(true, Ordering::Release);
                if persistent {
                    // Pause the visible job while the decoder stays alive for
                    // a possible pan that extends the scan to lower rows.
                    if status.job_id == self.job_id {
                        status.active = false;
                    }
                    let mut active = self.inner.active_spec.lock().unwrap();
                    if active
                        .as_ref()
                        .is_some_and(|spec| spec.job_id == self.job_id)
                    {
                        *active = None;
                    }
                }
            }
        }
        drop(target);
        (self.inner.notify)();
        required_complete
    }

    /// Pauses a sequential decoder once the current target is complete and
    /// waits for a retarget that adds more rows, a cancellation, or the linger
    /// timeout. Returns true when a new target is ready to decode.
    fn wait_for_target(&self, control: &JobControl) -> bool {
        if !self.stream.persistent {
            return false;
        }
        let mut wait = self.stream.wait.lock().unwrap();
        let mut waited = false;
        loop {
            if control.should_stop() || wait.exiting {
                return false;
            }
            if !self.stream.target_complete.load(Ordering::Acquire) {
                if waited {
                    // A retarget woke us and installed a new unfinished target.
                    return true;
                }
                // The decoder reached its boundary without completing the
                // target. Re-entering it with the same boundary would spin
                // forever; end the pass so the caller reports the shortfall.
                wait.exiting = true;
                return false;
            }
            let rev = wait.revision;
            let (guard, timeout) = self.stream.wake.wait_timeout(wait, STREAM_LINGER).unwrap();
            wait = guard;
            waited = true;
            if wait.revision == rev
                && timeout.timed_out()
                && self.stream.target_complete.load(Ordering::Acquire)
            {
                wait.exiting = true;
                return false;
            }
        }
    }

    fn target_complete(&self) -> bool {
        self.stream.target_complete.load(Ordering::Acquire)
    }

    fn finish_tile(&self, key: TileKey, rgb: Vec<u8>) {
        if self.control.should_stop() || self.control.error().is_some() {
            return;
        }
        let (required, target_complete) = {
            let mut target = self.stream.target.write().unwrap();
            let required = target.required.contains(&key);
            let complete = target.target_complete;
            if !required {
                // A completed neighbor no longer belongs to the accumulation
                // map; it is either held back until the visible target is done
                // or published immediately in the post-visible phase.
                target.wanted.remove(&(key.tx, key.ty));
            }
            (required, complete)
        };
        if !required {
            if target_complete {
                self.publish_neighbor(key, rgb);
            } else {
                self.pending_neighbors.lock().unwrap().push((key, rgb));
                // Close the race with the last visible tile completing while
                // this neighbor was being queued.
                if self.stream.target_complete.load(Ordering::Acquire) {
                    self.flush_pending_neighbors();
                }
            }
            return;
        }

        let rgb = Arc::new(rgb);
        match self.inner.cache.publish_owned(
            key,
            Arc::clone(&rgb),
            TileCodec::Raw,
            Some(self.job_id),
        ) {
            Ok(PublishOutcome::Published | PublishOutcome::AlreadyPresent) => {
                if self.take_preview_refinement(key) {
                    self.note_refined([key]);
                }
            }
            Ok(PublishOutcome::Refined) => {
                self.take_preview_refinement(key);
                self.note_refined([key]);
            }
            Ok(PublishOutcome::StaleJob) => return,
            Ok(PublishOutcome::Rejected) => {
                self.control.set_error(format!(
                    "sparse cache budget is too small to hold the requested viewport (tile {key:?} was not stored); increase the sparse cache budget"
                ));
                return;
            }
            Err(e) => {
                self.control
                    .set_error(format!("sparse cache write failed for tile {key:?}: {e:#}"));
                return;
            }
        }
        // Report visible completion before doing best-effort ancestor folding
        // so the UI can load and draw the tile immediately.
        let visible_complete = self.note_published(&[key]);
        if self.control.error().is_none() {
            self.fold_tiles(&[(key, rgb)]);
        }
        // Neighbors are strictly later: only after every visible tile of the
        // target has been published and folded.
        if visible_complete {
            self.flush_pending_neighbors();
        }
    }

    /// Publishes a completed neighbor tile best-effort. Neighbor tiles never
    /// consume protected cache budget and a cache rejection is non-fatal.
    fn publish_neighbor(&self, key: TileKey, rgb: Vec<u8>) {
        if self.control.canceled() || self.control.error().is_some() {
            return;
        }
        let rgb = Arc::new(rgb);
        match self.inner.cache.publish_owned(
            key,
            Arc::clone(&rgb),
            TileCodec::Raw,
            Some(self.job_id),
        ) {
            Ok(PublishOutcome::Published | PublishOutcome::AlreadyPresent) => {
                if self.take_preview_refinement(key) {
                    self.note_refined([key]);
                }
            }
            Ok(PublishOutcome::Refined) => {
                self.take_preview_refinement(key);
                self.note_refined([key]);
            }
            Ok(PublishOutcome::Rejected | PublishOutcome::StaleJob) => return,
            Err(_) => return,
        }
        (self.inner.notify)();
        if self.control.error().is_none() && !self.control.canceled() {
            self.fold_tiles(&[(key, rgb)]);
        }
    }

    /// Publishes neighbor tiles that completed while the visible target was
    /// still in progress. Safe to call concurrently with the decoder threads.
    fn flush_pending_neighbors(&self) {
        loop {
            let pending = {
                let mut queue = self.pending_neighbors.lock().unwrap();
                std::mem::take(&mut *queue)
            };
            if pending.is_empty() {
                return;
            }
            for (key, rgb) in pending {
                self.publish_neighbor(key, rgb);
            }
        }
    }

    /// Publishes one ROI slab's display-resolution tiles in a single owned
    /// cache transaction, reports progress once, then folds ancestors.
    /// Returns false when the job was superseded or hit a cache failure.
    fn complete_roi_batch(&self, tiles: Vec<(TileKey, Arc<Vec<u8>>)>) -> bool {
        if tiles.is_empty() {
            return !self.control.canceled() && self.control.error().is_none();
        }
        if self.control.should_stop() || self.control.error().is_some() {
            return !self.control.canceled() && self.control.error().is_none();
        }
        let items: Vec<OwnedBatchItem> = tiles
            .iter()
            .map(|(key, payload)| OwnedBatchItem {
                key: *key,
                payload: Arc::clone(payload),
                codec: TileCodec::Raw,
            })
            .collect();
        let outcomes = match self
            .inner
            .cache
            .publish_owned_batch(items, Some(self.job_id))
        {
            Ok(outcomes) => outcomes,
            Err(e) => {
                self.control
                    .set_error(format!("sparse cache write failed: {e:#}"));
                return false;
            }
        };
        let mut published_keys: Vec<TileKey> = Vec::new();
        let mut published_tiles: Vec<(TileKey, Arc<Vec<u8>>)> = Vec::new();
        let mut refined_keys: Vec<TileKey> = Vec::new();
        let mut stale = false;
        for ((key, payload), outcome) in tiles.into_iter().zip(outcomes) {
            match outcome {
                PublishOutcome::Published => {
                    if self.take_preview_refinement(key) {
                        refined_keys.push(key);
                    }
                    published_keys.push(key);
                    published_tiles.push((key, payload));
                }
                PublishOutcome::Refined => {
                    self.take_preview_refinement(key);
                    refined_keys.push(key);
                    published_keys.push(key);
                    published_tiles.push((key, payload));
                }
                PublishOutcome::AlreadyPresent => {}
                PublishOutcome::StaleJob => stale = true,
                PublishOutcome::Rejected => {
                    // The publish call is not all-or-nothing: earlier items
                    // were stored. Record their progress/refinements below
                    // before returning the failure.
                    self.control.set_error(format!(
                        "sparse cache budget is too small to hold the requested viewport (tile {key:?} was not stored); increase the sparse cache budget"
                    ));
                }
            }
        }
        if !refined_keys.is_empty() {
            self.note_refined(refined_keys);
        }
        if !published_keys.is_empty() {
            self.note_published(&published_keys);
        }
        if self.control.error().is_none() {
            self.fold_tiles(&published_tiles);
        }
        !stale && self.control.error().is_none() && !self.control.canceled()
    }
}

impl RunSink for ExtremeAccumulator {
    fn dimensions(&self) -> (u32, u32) {
        (self.inner.pyramid.width, self.inner.pyramid.height)
    }

    fn channels(&self) -> u8 {
        self.channels
    }

    fn write_run(&self, _cursor: &mut ThreadCursor, x: i64, y: i64, num_pixels: usize, src: &[u8]) {
        if self.control.should_stop() || num_pixels == 0 || src.is_empty() {
            return;
        }
        let img_w = self.inner.pyramid.width as i64;
        let img_h = self.inner.pyramid.height as i64;
        if y < 0 || y >= img_h {
            return;
        }
        let channels = self.channels as usize;
        let Some(needed) = num_pixels.checked_mul(channels) else {
            return;
        };
        if src.len() < needed {
            return;
        }
        if self.control.should_stop() {
            return;
        }
        // Track the highest source row delivered so a retarget can tell
        // whether a newly requested tile can still be accumulated from rows
        // that have not been decoded yet. Shared rows only do one atomic max.
        let rows_done = (y as u32).saturating_add(1);
        if self.stream.source_row.load(Ordering::Relaxed) < rows_done {
            self.stream
                .source_row
                .fetch_max(rows_done, Ordering::AcqRel);
        }
        // Sample source rows at the overview's vertical bucket size so every
        // overview row receives at least one full row regardless of image
        // size (small images sample every row; huge images keep the low lock
        // traffic one-in-N sampling that libjxl parallel callbacks need).
        if y >= 0 && (y as u64).is_multiple_of(self.inner.overview_row_step) {
            let row = (y as u32).saturating_add(1).min(self.inner.pyramid.height);
            if self.inner.scan_row.load(Ordering::Relaxed) < row {
                self.inner.scan_row.fetch_max(row, Ordering::Relaxed);
            }
            if let Ok(mut overview) = self.inner.overview.lock() {
                overview.add_source_run(self.job_id, x, y, num_pixels, channels, src, BG);
            }
        }
        // Keep accumulating any remaining wanted (guard) tiles even after the
        // visible target is complete so they are not starved if a pan makes
        // them required while the decoder is still inside its input window.
        if self.stream.target.read().unwrap().wanted.is_empty() {
            return;
        }

        let x0 = x.max(0);
        let x1 = (x + num_pixels as i64).min(img_w);
        if x0 >= x1 {
            return;
        }
        let level = self.level;
        let shift = level.min(63);
        let ly = ((y as u64) >> shift) as u32;
        let ty = ly / TILE;
        let local_y = (ly % TILE) as usize;
        let tile_source_span = (TILE as u64).checked_shl(shift).unwrap_or(u64::MAX);
        let mut cx = x0;
        while cx < x1 {
            let lx = (cx as u64) >> shift;
            let tx = (lx / TILE as u64) as u32;
            let next_tile_src_x = (tx as u64 + 1).saturating_mul(tile_source_span);
            let seg_end = x1.min(next_tile_src_x.min(i64::MAX as u64) as i64);
            if seg_end <= cx {
                break;
            }
            let tile = self
                .stream
                .target
                .read()
                .unwrap()
                .wanted
                .get(&(tx, ty))
                .cloned();
            if let Some(tile) = tile {
                let src_off = (cx - x) as usize * channels;
                let src_end = (seg_end - x) as usize * channels;
                if src_end <= src.len()
                    && let Some(rgb) = tile.add_segment(
                        level,
                        local_y,
                        cx,
                        &src[src_off..src_end],
                        channels,
                        self.inner.pyramid.width,
                        self.inner.pyramid.height,
                    )
                {
                    self.finish_tile(tile.key, rgb);
                }
            }
            cx = seg_end;
        }
    }

    fn decode_row_limit(&self) -> Option<usize> {
        self.stream.target.read().unwrap().row_limit
    }

    fn wait_for_target(&self, control: &JobControl) -> bool {
        ExtremeAccumulator::wait_for_target(self, control)
    }

    fn target_complete(&self) -> bool {
        ExtremeAccumulator::target_complete(self)
    }

    fn active_tiles(&self) -> i32 {
        0
    }

    fn input_chunk_bytes(&self) -> Option<usize> {
        Some(EXTREME_INPUT_CHUNK)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn make_acc_with_target(
        pyramid: &Pyramid,
        cache: &Arc<ImageCache>,
        kind: SourceKind,
        level: u32,
        required: &[TileKey],
        wanted: &[TileKey],
    ) -> (Arc<ExtremeAccumulator>, Arc<JobControl>) {
        let overview = Arc::new(Mutex::new(Overview::new(pyramid.width, pyramid.height)));
        let overview_row_step = {
            let ov = overview.lock().unwrap();
            overview_row_step(pyramid.height, ov.height)
        };
        let inner = Arc::new(Inner {
            path: PathBuf::from("unused.jpg"),
            kind,
            pyramid: pyramid.clone(),
            cache: cache.clone(),
            overview,
            latest_job: Arc::new(AtomicU64::new(1)),
            requests: Mutex::new(1),
            status: Mutex::new(ExtremeStatus::default()),
            started: Mutex::new(None),
            roi_cache: jxl_roi::RoiCache::new(),
            scan_row: AtomicU32::new(0),
            overview_row_step,
            stream_session: Mutex::new(None),
            latest_generation: AtomicU64::new(0),
            active_spec: Mutex::new(None),
            preview_keys: Mutex::new(HashSet::new()),
            refined_tiles: Mutex::new(HashSet::new()),
            notify: Box::new(|| {}),
        });
        inner.overview.lock().unwrap().begin_stream_job(1);
        cache.set_sparse_protected(1, required.iter().copied());
        let control = JobControl::standalone(1);
        let required_set: HashSet<TileKey> = required.iter().copied().collect();
        let wanted_set: HashSet<TileKey> = wanted.iter().copied().collect();
        let spec = JobSpec {
            job_id: 1,
            display_level: level,
            required: required_set,
            wanted: wanted_set,
        };
        let acc = ExtremeAccumulator::new(inner, control.clone(), spec);
        (Arc::new(acc), control)
    }

    fn make_acc(
        pyramid: &Pyramid,
        cache: &Arc<ImageCache>,
        kind: SourceKind,
        level: u32,
        keys: &[TileKey],
    ) -> (Arc<ExtremeAccumulator>, Arc<JobControl>) {
        make_acc_with_target(pyramid, cache, kind, level, keys, keys)
    }

    #[test]
    fn neighbors_are_published_only_after_all_visible_tiles_complete() {
        // 768x256 -> three level-0 tiles in one row: left guard, visible
        // center, right guard.
        let pyramid = Pyramid::new(768, 256, 93).unwrap();
        let cache = ImageCache::new_sparse(&pyramid, 64);
        let left = TileKey::new(0, 0, 0);
        let visible = TileKey::new(0, 1, 0);
        let right = TileKey::new(0, 2, 0);
        let (acc, _control) = make_acc_with_target(
            &pyramid,
            &cache,
            SourceKind::Jpeg,
            0,
            &[visible],
            &[left, visible, right],
        );
        let mut cursor = ThreadCursor::default();
        let left_row = vec![11u8; 256 * 3];
        for y in 0..256 {
            acc.write_run(&mut cursor, 0, y, 256, &left_row);
        }
        // The left neighbor finished first, but must be held back: nothing is
        // cached and no visible progress is reported yet.
        assert!(!cache.has(left));
        assert_eq!(acc.pending_neighbors.lock().unwrap().len(), 1);
        assert_eq!(acc.required_saved(), 0);

        let visible_row = vec![22u8; 256 * 3];
        for y in 0..255 {
            acc.write_run(&mut cursor, 256, y, 256, &visible_row);
        }
        // Still incomplete visible target -> neighbor stays out of the cache.
        assert!(!cache.has(left));
        assert!(!cache.has(visible));

        // The last visible row completes the visible tile; the held neighbor
        // is published only after it.
        acc.write_run(&mut cursor, 256, 255, 256, &visible_row);
        assert!(cache.has_final(visible));
        assert!(cache.has(left));
        assert!(acc.pending_neighbors.lock().unwrap().is_empty());
        assert_eq!(acc.required_saved(), 1);
        assert!(
            cache
                .load_tile(left)
                .unwrap()
                .unwrap()
                .iter()
                .all(|&b| b == 11)
        );
        assert!(
            cache
                .load_tile(visible)
                .unwrap()
                .unwrap()
                .iter()
                .all(|&b| b == 22)
        );

        // A neighbor that only finishes after the visible target is published
        // immediately in the post-visible phase.
        let right_row = vec![33u8; 256 * 3];
        for y in 0..256 {
            acc.write_run(&mut cursor, 512, y, 256, &right_row);
        }
        assert!(cache.has_final(right));
    }

    #[test]
    fn accumulator_downsamples_level_one_exactly() {
        // 512x256 source -> level 1 is 256x128, one target tile.
        let pyramid = Pyramid::new(512, 256, 93).unwrap();
        let cache = ImageCache::new_sparse(&pyramid, 64);
        let key = TileKey::new(1, 0, 0);
        let (acc, _control) = make_acc(&pyramid, &cache, SourceKind::Jpeg, 1, &[key]);
        // Top half of the source is red, bottom half blue.
        let red = {
            let mut row = vec![0u8; 512 * 3];
            for px in row.as_chunks_mut::<3>().0 {
                px[0] = 255;
            }
            row
        };
        let blue = {
            let mut row = vec![0u8; 512 * 3];
            for px in row.as_chunks_mut::<3>().0 {
                px[2] = 255;
            }
            row
        };
        let mut cursor = ThreadCursor::default();
        for y in 0..256 {
            let row = if y < 128 { &red } else { &blue };
            acc.write_run(&mut cursor, 0, y, 512, row);
        }
        assert_eq!(acc.saved.load(Ordering::Acquire), 1);
        let rgb = cache.load_tile(key).unwrap().unwrap();
        let (w, h) = pyramid.tile_dims(key);
        assert_eq!((w, h), (256, 128));
        assert_eq!(rgb.len(), 256 * 128 * 3);
        // Row 63 averages source rows 126 and 127 -> red; row 64 averages 128+129 -> blue.
        let px = |x: usize, y: usize| {
            let off = (y * 256 + x) * 3;
            [rgb[off], rgb[off + 1], rgb[off + 2]]
        };
        assert_eq!(px(0, 63), [255, 0, 0]);
        assert_eq!(px(255, 63), [255, 0, 0]);
        assert_eq!(px(64, 64), [0, 0, 255]);
        assert_eq!(px(255, 64), [0, 0, 255]);
        let overview = acc.inner.overview.lock().unwrap();
        assert!(overview.version() > 1);
        // Every overview row is painted even for small images (no 32-row
        // sampling stripes when overview rows span fewer than 32 source rows).
        assert!(
            overview
                .copy_pixels()
                .as_chunks::<4>()
                .0
                .iter()
                .all(|p| p[3] == 255),
            "overview has unpainted rows"
        );
    }

    #[test]
    fn folding_replaces_provisional_parent_and_queues_refinement() {
        let pyramid = Pyramid::new(512, 512, 93).unwrap();
        let cache = ImageCache::new_sparse(&pyramid, 64);
        let parent = TileKey::new(1, 0, 0);
        let _ = cache.prepare_sparse_job(1, &[parent], &[]);
        let preview = Arc::new(vec![7u8; 256 * 256 * 3]);
        assert_eq!(
            cache
                .publish_preview_batch(
                    vec![OwnedBatchItem {
                        key: parent,
                        payload: preview,
                        codec: TileCodec::Raw,
                    }],
                    Some(1)
                )
                .unwrap(),
            vec![PublishOutcome::Published]
        );
        assert!(!cache.has_final(parent));
        let (acc, _control) = make_acc(&pyramid, &cache, SourceKind::Jpeg, 1, &[parent]);
        acc.inner.preview_keys.lock().unwrap().insert(parent);
        let child_payload = |v: u8| Arc::new(vec![v; 256 * 256 * 3]);
        let children = [
            (TileKey::new(0, 0, 0), child_payload(11)),
            (TileKey::new(0, 1, 0), child_payload(22)),
            (TileKey::new(0, 0, 1), child_payload(33)),
            (TileKey::new(0, 1, 1), child_payload(44)),
        ];
        acc.fold_tiles(&children);
        assert!(
            cache.has_final(parent),
            "folded parent should replace preview"
        );
        assert!(!acc.inner.preview_keys.lock().unwrap().contains(&parent));
        assert!(acc.inner.refined_tiles.lock().unwrap().contains(&parent));
        assert!(
            cache
                .prepare_sparse_job(2, &[parent], &[])
                .required_missing
                .is_empty()
        );
    }

    #[test]
    fn overview_row_step_covers_every_overview_row() {
        for &(img_w, img_h) in &[
            (512u32, 256u32),
            (8192, 8192),
            (218_985, 32_298),
            (1000, 100_000),
            (1, 32_000),
        ] {
            let overview = Overview::new(img_w, img_h);
            let step = overview_row_step(img_h, overview.height);
            let mut painted = vec![false; overview.height as usize];
            for y in (0..img_h).step_by(step as usize) {
                let oy = (y as u64 * overview.height as u64 / img_h as u64)
                    .min(overview.height as u64 - 1) as usize;
                painted[oy] = true;
            }
            assert!(
                painted.into_iter().all(|p| p),
                "step {step} leaves an overview row unpainted for {img_w}x{img_h}"
            );
        }
    }

    #[test]
    fn accumulator_level_zero_clips_negative_runs_and_edge_tiles() {
        // 300x2 -> level 0 has tiles (0,0) [256 px] and (1,0) [44 px].
        let pyramid = Pyramid::new(300, 2, 93).unwrap();
        let cache = ImageCache::new_sparse(&pyramid, 64);
        let key = TileKey::new(0, 1, 0);
        let (acc, _control) = make_acc(&pyramid, &cache, SourceKind::Jpeg, 0, &[key]);
        let row0: Vec<u8> = (0..300).flat_map(|x| [x as u8, 1, 2]).collect();
        let row1: Vec<u8> = (0..300).flat_map(|x| [x as u8, 3, 4]).collect();
        // Prepend 10 pixels to make the run start at x = -10 and verify the
        // clipped offset maps to the right source pixels.
        let mut run0 = vec![9u8; 10 * 3];
        run0.extend_from_slice(&row0);
        let mut run1 = vec![9u8; 10 * 3];
        run1.extend_from_slice(&row1);
        let mut cursor = ThreadCursor::default();
        acc.write_run(&mut cursor, -10, 0, 310, &run0);
        acc.write_run(&mut cursor, -10, 1, 310, &run1);
        assert_eq!(acc.saved.load(Ordering::Acquire), 1);
        let rgb = cache.load_tile(key).unwrap().unwrap();
        assert_eq!(rgb.len(), 44 * 2 * 3);
        assert_eq!(&rgb[0..3], &[0, 1, 2]);
        assert_eq!(&rgb[(43) * 3..(44) * 3], &[43, 1, 2]);
        assert_eq!(&rgb[44 * 3..44 * 3 + 3], &[0, 3, 4]);
        assert_eq!(&rgb[87 * 3..88 * 3], &[43, 3, 4]);
    }

    #[test]
    fn accumulator_coarse_level_matches_reference_box_average() {
        // Odd dimensions exercise clipped edge blocks and all four sides.
        let (width, height) = (515u32, 260u32);
        let pyramid = Pyramid::new(width, height, 93).unwrap();
        let cache = ImageCache::new_sparse(&pyramid, 64);
        let key = TileKey::new(2, 0, 0);
        let (acc, _control) = make_acc(&pyramid, &cache, SourceKind::Jpeg, 2, &[key]);
        let mut cursor = ThreadCursor::default();
        for y in 0..height {
            let row: Vec<u8> = (0..width)
                .flat_map(|x| [(x & 255) as u8, (y & 255) as u8, ((x + y) & 255) as u8])
                .collect();
            acc.write_run(&mut cursor, 0, y as i64, width as usize, &row);
        }
        assert_eq!(acc.saved.load(Ordering::Acquire), 1);
        let (tw, th) = pyramid.tile_dims(key);
        assert_eq!((tw, th), (129, 65));
        let rgb = cache.load_tile(key).unwrap().unwrap();
        for ly in 0..th {
            let sy0 = ly * 4;
            let sy1 = (sy0 + 4).min(height);
            for lx in 0..tw {
                let sx0 = lx * 4;
                let sx1 = (sx0 + 4).min(width);
                let count = (sx1 - sx0) * (sy1 - sy0);
                let mut sums = [0u32; 3];
                for y in sy0..sy1 {
                    for x in sx0..sx1 {
                        sums[0] += x & 255;
                        sums[1] += y & 255;
                        sums[2] += (x + y) & 255;
                    }
                }
                let off = ((ly * tw + lx) * 3) as usize;
                for c in 0..3 {
                    let expected = ((sums[c] + count / 2) / count) as u8;
                    assert_eq!(rgb[off + c], expected, "pixel ({lx},{ly}) channel {c}");
                }
            }
        }
    }

    #[test]
    fn accumulator_uses_sums64_for_very_coarse_levels() {
        let pyramid = Pyramid::new(8192, 4, 93).unwrap();
        let cache = ImageCache::new_sparse(&pyramid, 64);
        let key = TileKey::new(13, 0, 0);
        let (acc, _control) = make_acc(&pyramid, &cache, SourceKind::Jpeg, 13, &[key]);
        let mut cursor = ThreadCursor::default();
        for x_chunk in (0..8192).step_by(1024) {
            let row = vec![123u8; 1024 * 3];
            acc.write_run(&mut cursor, x_chunk as i64, 0, 1024, &row);
        }
        for y in 1..4 {
            let row = vec![123u8; 8192 * 3];
            acc.write_run(&mut cursor, 0, y, 8192, &row);
        }
        assert_eq!(acc.saved.load(Ordering::Acquire), 1);
        let rgb = cache.load_tile(key).unwrap().unwrap();
        let (tw, th) = pyramid.tile_dims(key);
        assert_eq!((tw, th), (1, 1));
        assert_eq!(rgb, vec![123u8; 3]);
    }

    #[test]
    fn real_image_extreme_streams_requested_tiles() {
        let Ok(path) = std::env::var("GV_TEST_IMAGE") else {
            return;
        };
        let path = PathBuf::from(path);
        let info = decode::inspect(&path).unwrap();
        let pyramid = Pyramid::new(info.width, info.height, 93).unwrap();
        let cache = ImageCache::new_sparse(&pyramid, 256);
        let builder = ExtremeBuilder::new(
            path,
            info.kind,
            pyramid.clone(),
            cache.clone(),
            Box::new(|| {}),
        )
        .unwrap();
        let level = std::env::var("GV_EXTREME_LEVEL")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(0)
            .min(pyramid.max_level());
        let lv = pyramid.level(level);
        let (tx, ty) = if let Ok(spec) = std::env::var("GV_EXTREME_TILE")
            && let Some((tx, ty)) = spec.split_once(',')
            && let (Ok(tx), Ok(ty)) = (tx.trim().parse::<u32>(), ty.trim().parse::<u32>())
        {
            (tx, ty)
        } else {
            (lv.tiles_x / 2, lv.tiles_y / 2)
        };
        let key = TileKey::new(level, tx.min(lv.tiles_x - 1), ty.min(lv.tiles_y - 1));
        let id = builder
            .request([key], [], 1, level)
            .expect("request accepted");
        assert!(id > 0);
        let timeout_s: u64 = std::env::var("GV_TEST_TIMEOUT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(180);
        let started = Instant::now();
        loop {
            let status = builder.status();
            if !status.active {
                assert!(status.error.is_none(), "job error: {:?}", status.error);
                break;
            }
            assert!(
                started.elapsed() < Duration::from_secs(timeout_s),
                "sparse job timed out: {status:?}"
            );
            thread::sleep(Duration::from_millis(20));
        }
        assert!(cache.has(key), "requested LOD tile was not cached");
        let (tw, th) = pyramid.tile_dims(key);
        let rgb = cache.load_tile(key).unwrap().unwrap();
        assert_eq!(rgb.len(), tw as usize * th as usize * 3);
        let final_status = builder.status();
        if !final_status.roi {
            // Streaming jobs paint the overview from source runs; ROI jobs
            // skip source-row accumulation and keep any existing preview.
            assert!(
                builder.overview().lock().unwrap().version() > 1,
                "overview should stream from source runs"
            );
        }
        assert!(builder.request([key], [], 2, level).is_none());
    }

    #[test]
    fn real_image_extreme_stream_retargets_downward() {
        let Ok(path) = std::env::var("GV_TEST_IMAGE") else {
            return;
        };
        if std::env::var_os("GV_TEST_RETARGET").is_none() {
            return;
        }
        let path = PathBuf::from(path);
        let info = decode::inspect(&path).unwrap();
        if !matches!(info.kind, SourceKind::Jpeg) {
            return;
        }
        let pyramid = Pyramid::new(info.width, info.height, 93).unwrap();
        let level = std::env::var("GV_EXTREME_LEVEL")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(2)
            .min(pyramid.max_level());
        let lv = pyramid.level(level);
        assert!(lv.tiles_y >= 2, "test needs at least two tile rows");
        if lv.tiles_y < 2 {
            return;
        }
        let cache = ImageCache::new_sparse(&pyramid, 256);
        let builder = ExtremeBuilder::new(
            path,
            info.kind,
            pyramid.clone(),
            cache.clone(),
            Box::new(|| {}),
        )
        .unwrap();
        let tx = lv.tiles_x / 2;
        let first = TileKey::new(level, tx, 0);
        let second = TileKey::new(level, tx, lv.tiles_y - 1);
        let started = Instant::now();
        let id1 = builder
            .request([first], [], 1, level)
            .expect("first request");
        // Wait for the persistent scan session to start and deliver at least
        // one row, then request a far lower tile. It must extend the same job
        // instead of restarting from row 0.
        let deadline = Instant::now() + Duration::from_secs(10);
        while builder.inner.stream_session.lock().unwrap().is_none() {
            assert!(Instant::now() < deadline, "stream session never started");
            thread::sleep(Duration::from_millis(2));
        }
        while builder.source_row() == 0 {
            assert!(Instant::now() < deadline, "stream produced no rows");
            thread::sleep(Duration::from_millis(2));
        }
        let id2 = builder
            .request([second], [], 2, level)
            .expect("retarget request");
        assert_eq!(id2, id1, "downward pan should keep the running scan");
        let timeout_s: u64 = std::env::var("GV_TEST_TIMEOUT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(180);
        loop {
            let status = builder.status();
            if !status.active && cache.has(first) && cache.has(second) {
                assert!(status.error.is_none(), "job error: {:?}", status.error);
                println!(
                    "retarget scan level {level} rows 0..{} same job {id2} took {:?}",
                    lv.tiles_y - 1,
                    started.elapsed()
                );
                break;
            }
            if status.error.is_some() {
                panic!("retarget failed: {:?}", status.error);
            }
            assert!(
                started.elapsed() < Duration::from_secs(timeout_s),
                "retarget scan timed out: {status:?}"
            );
            if !status.active && !cache.has(second) {
                // The first target may have completed and paused; a second
                // request within the linger window should wake the same scan.
                // If the tile appeared in the meantime, request is a no-op.
                if let Some(id3) = builder.request([second], [], 3, level) {
                    assert_eq!(id3, id1, "paused scan should be woken, not restarted");
                }
            }
            thread::sleep(Duration::from_millis(5));
        }
        let (tw, th) = pyramid.tile_dims(first);
        let rgb = cache.load_tile(first).unwrap().unwrap();
        assert_eq!(rgb.len(), tw as usize * th as usize * 3);
        let (tw, th) = pyramid.tile_dims(second);
        let rgb = cache.load_tile(second).unwrap().unwrap();
        assert_eq!(rgb.len(), tw as usize * th as usize * 3);
    }

    #[test]
    fn real_image_extreme_stream_wakes_paused_scan() {
        let Ok(path) = std::env::var("GV_TEST_IMAGE") else {
            return;
        };
        if std::env::var_os("GV_TEST_RETARGET_WAKE").is_none() {
            return;
        }
        let path = PathBuf::from(path);
        let info = decode::inspect(&path).unwrap();
        if !matches!(info.kind, SourceKind::Jpeg) {
            return;
        }
        let pyramid = Pyramid::new(info.width, info.height, 93).unwrap();
        let level = std::env::var("GV_EXTREME_LEVEL")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(2)
            .min(pyramid.max_level());
        let lv = pyramid.level(level);
        assert!(lv.tiles_y >= 2, "test needs at least two tile rows");
        if lv.tiles_y < 2 {
            return;
        }
        let cache = ImageCache::new_sparse(&pyramid, 256);
        let builder = ExtremeBuilder::new(
            path,
            info.kind,
            pyramid.clone(),
            cache.clone(),
            Box::new(|| {}),
        )
        .unwrap();
        let tx = lv.tiles_x / 2;
        let first = TileKey::new(level, tx, 0);
        let second = TileKey::new(level, tx, lv.tiles_y - 1);
        let started = Instant::now();
        let id1 = builder
            .request([first], [], 1, level)
            .expect("first request");
        let timeout_s: u64 = std::env::var("GV_TEST_TIMEOUT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(30);
        // Wait until the first target is fully cached and the job has paused.
        loop {
            let status = builder.status();
            if !status.active && cache.has(first) {
                break;
            }
            assert!(
                status.error.is_none(),
                "first phase failed: {:?}",
                status.error
            );
            assert!(started.elapsed() < Duration::from_secs(timeout_s));
            thread::sleep(Duration::from_millis(2));
        }
        let paused_at = started.elapsed();
        assert!(
            builder.inner.stream_session.lock().unwrap().is_some(),
            "scan should be lingering paused"
        );
        let id2 = builder
            .request([second], [], 2, level)
            .expect("wake paused scan");
        assert_eq!(id2, id1, "paused scan should be woken, not restarted");
        loop {
            let status = builder.status();
            if !status.active && cache.has(second) {
                assert!(status.error.is_none(), "job error: {:?}", status.error);
                println!(
                    "paused at {paused_at:?}, woke job {id2} for lower tile row and finished in {:?}",
                    started.elapsed()
                );
                break;
            }
            assert!(
                status.error.is_none(),
                "wake phase failed: {:?}",
                status.error
            );
            assert!(
                started.elapsed() < Duration::from_secs(timeout_s + 10),
                "woken scan timed out: {status:?}"
            );
            thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn real_image_extreme_jxl_roi_viewport() {
        let Ok(path) = std::env::var("GV_TEST_IMAGE") else {
            return;
        };
        let path = PathBuf::from(path);
        let info = decode::inspect(&path).unwrap();
        if !matches!(info.kind, SourceKind::Jxl { .. }) {
            return;
        }
        let pyramid = Pyramid::new(info.width, info.height, 93).unwrap();
        let cache = ImageCache::new_sparse(&pyramid, 256);
        let builder = ExtremeBuilder::new(
            path,
            info.kind,
            pyramid.clone(),
            cache.clone(),
            Box::new(|| {}),
        )
        .unwrap();
        let level = std::env::var("GV_EXTREME_LEVEL")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(0)
            .min(pyramid.max_level());
        let cols: u32 = std::env::var("GV_EXTREME_COLS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8);
        let rows: u32 = std::env::var("GV_EXTREME_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5);
        let lv = pyramid.level(level);
        let x0 = lv.tiles_x.saturating_sub(cols) / 2;
        let y0 = std::env::var("GV_EXTREME_Y")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or_else(|| lv.tiles_y.saturating_sub(rows) / 2)
            .min(lv.tiles_y.saturating_sub(rows.min(lv.tiles_y)));
        let mut keys = Vec::new();
        for ty in y0..(y0 + rows).min(lv.tiles_y) {
            for tx in x0..(x0 + cols).min(lv.tiles_x) {
                keys.push(TileKey::new(level, tx, ty));
            }
        }
        if std::env::var_os("GV_TEST_INITIAL_FIT").is_some() {
            // Simulate opening at fit view (streaming coarse tiles) and then
            // zooming into a region before the initial scan has finished.
            let fit_level = std::env::var("GV_EXTREME_FIT_LEVEL")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(7)
                .min(pyramid.max_level());
            let fit_lv = pyramid.level(fit_level);
            let fit_keys: Vec<TileKey> = (0..fit_lv.tiles_y)
                .flat_map(|ty| (0..fit_lv.tiles_x).map(move |tx| TileKey::new(fit_level, tx, ty)))
                .collect();
            assert!(builder.request(fit_keys, [], 1, fit_level).is_some());
            thread::sleep(Duration::from_millis(300));
            println!("initial fit active={}", builder.status().active);
        }
        let started = Instant::now();
        let id = builder
            .request(keys.clone(), [], 2, level)
            .expect("request");
        assert!(id > 0);
        let timeout_s: u64 = std::env::var("GV_TEST_TIMEOUT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(180);
        loop {
            let status = builder.status();
            if !status.active {
                assert!(status.error.is_none(), "job error: {:?}", status.error);
                let elapsed = started.elapsed();
                println!(
                    "ROI viewport level {level} tiles {} took {:?} (roi={})",
                    keys.len(),
                    elapsed,
                    status.roi
                );
                if std::env::var_os("GV_TEST_EXPECT_ROI").is_some() {
                    assert!(status.roi, "expected region-decode path");
                }
                break;
            }
            assert!(
                started.elapsed() < Duration::from_secs(timeout_s),
                "sparse job timed out: {status:?}"
            );
            thread::sleep(Duration::from_millis(5));
        }
        for &key in &keys {
            assert!(cache.has(key), "requested LOD tile {key:?} was not cached");
            let (tw, th) = pyramid.tile_dims(key);
            let rgb = cache.load_tile(key).unwrap().unwrap();
            assert_eq!(rgb.len(), tw as usize * th as usize * 3);
        }
        if std::env::var_os("GV_TEST_ROI_SECOND").is_some() {
            let x0 = if x0 + cols * 2 <= lv.tiles_x {
                x0 + cols
            } else {
                0
            };
            let mut keys2 = Vec::new();
            for ty in y0..(y0 + rows).min(lv.tiles_y) {
                for tx in x0..(x0 + cols).min(lv.tiles_x) {
                    keys2.push(TileKey::new(level, tx, ty));
                }
            }
            let started = Instant::now();
            assert!(builder.request(keys2.clone(), [], 3, level).is_some());
            loop {
                let status = builder.status();
                if !status.active {
                    assert!(status.error.is_none(), "job error: {:?}", status.error);
                    println!(
                        "ROI second viewport level {level} tiles {} took {:?} (roi={})",
                        keys2.len(),
                        started.elapsed(),
                        status.roi
                    );
                    break;
                }
                thread::sleep(Duration::from_millis(5));
            }
            for &key in &keys2 {
                assert!(cache.has(key), "second-view LOD tile {key:?} not cached");
            }
        }
    }

    /// Gated on GV_TEST_IMAGE and GV_TEST_ROI_PARITY: compare ROI-decoded
    /// tiles (including a region crossing composite-layer seams) against the
    /// same tiles produced by the libjxl streaming decoder.
    #[test]
    fn real_image_roi_tiles_match_streaming() {
        let Ok(path) = std::env::var("GV_TEST_IMAGE") else {
            return;
        };
        if std::env::var_os("GV_TEST_ROI_PARITY").is_none() {
            return;
        }
        let path = PathBuf::from(path);
        let info = decode::inspect(&path).unwrap();
        let SourceKind::Jxl { has_alpha } = info.kind else {
            return;
        };
        let pyramid = Pyramid::new(info.width, info.height, 93).unwrap();
        let level = std::env::var("GV_EXTREME_LEVEL")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(0)
            .min(pyramid.max_level());
        let lv = pyramid.level(level);
        let cols: u32 = std::env::var("GV_EXTREME_COLS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        let rows: u32 = std::env::var("GV_EXTREME_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3);
        let x0 = std::env::var("GV_EXTREME_X")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| lv.tiles_x.saturating_sub(cols) / 2);
        let y0 = std::env::var("GV_EXTREME_Y")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| lv.tiles_y.saturating_sub(rows) / 2);
        let keys: Vec<TileKey> = (y0..(y0 + rows).min(lv.tiles_y))
            .flat_map(|ty| {
                (x0..(x0 + cols).min(lv.tiles_x)).map(move |tx| TileKey::new(level, tx, ty))
            })
            .collect();
        assert!(!keys.is_empty());

        // ROI tiles through the sparse builder.
        let roi_cache = ImageCache::new_sparse(&pyramid, 256);
        let builder = ExtremeBuilder::new(
            path.clone(),
            info.kind,
            pyramid.clone(),
            roi_cache.clone(),
            Box::new(|| {}),
        )
        .unwrap();
        let started = Instant::now();
        assert!(builder.request(keys.clone(), [], 1, level).is_some());
        let timeout_s: u64 = std::env::var("GV_TEST_TIMEOUT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(180);
        loop {
            let status = builder.status();
            assert!(status.error.is_none(), "ROI job error: {:?}", status.error);
            assert!(
                started.elapsed() < Duration::from_secs(timeout_s),
                "ROI job timed out"
            );
            if !status.active {
                assert!(status.roi, "expected the region-decode path");
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }

        // Reference tiles via the full libjxl streaming decoder, stopping as
        // soon as the requested target completes.
        let ref_cache = ImageCache::new_sparse(&pyramid, 256);
        let ref_builder = ExtremeBuilder::new(
            path.clone(),
            info.kind,
            pyramid.clone(),
            ref_cache.clone(),
            Box::new(|| {}),
        )
        .unwrap();
        let required: HashSet<TileKey> = keys.iter().copied().collect();
        let control = JobControl::standalone(1);
        let spec = JobSpec {
            job_id: 1,
            display_level: level,
            required: required.clone(),
            wanted: required,
        };
        ref_cache.set_sparse_protected(1, keys.iter().copied());
        let acc = Arc::new(ExtremeAccumulator::new(
            ref_builder.inner.clone(),
            control.clone(),
            spec,
        ));
        let sink: Arc<dyn RunSink> = acc.clone();
        decode::jxl::decode_streaming(&path, has_alpha, sink, control.clone()).unwrap();
        assert_eq!(acc.required_saved(), keys.len() as u32);

        let mut differing_pixels = 0usize;
        let mut total_pixels = 0usize;
        let mut max_diff = 0u32;
        for &key in &keys {
            let roi = roi_cache.load_tile(key).unwrap().unwrap();
            let stream = ref_cache.load_tile(key).unwrap().unwrap();
            assert_eq!(roi.len(), stream.len());
            for (a, b) in roi
                .as_chunks::<3>()
                .0
                .iter()
                .zip(stream.as_chunks::<3>().0.iter())
            {
                total_pixels += 1;
                let d = (0..3).map(|c| a[c].abs_diff(b[c]) as u32).max().unwrap();
                if d > 0 {
                    differing_pixels += 1;
                    max_diff = max_diff.max(d);
                }
            }
        }
        println!(
            "ROI parity level {level} tiles {}: {total_pixels} pixels, {differing_pixels} differ, max channel diff {max_diff}",
            keys.len()
        );
        if !has_alpha {
            assert_eq!(
                differing_pixels, 0,
                "ROI tiles differ from streaming decode"
            );
        }
        drop(builder);
        drop(ref_builder);
    }

    #[test]
    fn real_image_extreme_jxl_fit_preview_refines() {
        let Ok(path) = std::env::var("GV_TEST_IMAGE") else {
            return;
        };
        if std::env::var_os("GV_TEST_FIT_PREVIEW").is_none() {
            return;
        }
        let path = PathBuf::from(path);
        let info = decode::inspect(&path).unwrap();
        if !matches!(info.kind, SourceKind::Jxl { .. }) {
            return;
        }
        let pyramid = Pyramid::new(info.width, info.height, 93).unwrap();
        let cache = ImageCache::new_sparse(&pyramid, 256);
        let builder = ExtremeBuilder::new(
            path,
            info.kind,
            pyramid.clone(),
            cache.clone(),
            Box::new(|| {}),
        )
        .unwrap();
        let level = std::env::var("GV_EXTREME_LEVEL")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(pyramid.max_level())
            .min(pyramid.max_level());
        let lv = pyramid.level(level);
        let keys: Vec<TileKey> = (0..lv.tiles_y)
            .flat_map(|ty| (0..lv.tiles_x).map(move |tx| TileKey::new(level, tx, ty)))
            .collect();
        let started = Instant::now();
        let id = builder
            .request(keys.clone(), [], 1, level)
            .expect("request");
        assert!(id > 0);
        let timeout_s: u64 = std::env::var("GV_TEST_TIMEOUT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(180);
        let mut preview_at = None;
        let mut preview_active = false;
        let mut preview_snapshot: Option<Vec<Vec<u8>>> = None;
        loop {
            let status = builder.status();
            if preview_at.is_none() && keys.iter().all(|&key| cache.has(key)) {
                preview_at = Some(started.elapsed());
                preview_active = status.active;
                preview_snapshot = Some(
                    keys.iter()
                        .map(|&key| cache.load_tile(key).unwrap().unwrap())
                        .collect(),
                );
                println!(
                    "fit preview level {level} tiles {} visible in {:?} (stream still active={preview_active}, done={}/{}, scan={:.1}%)",
                    keys.len(),
                    preview_at.unwrap(),
                    status.done,
                    status.wanted,
                    status.scan_percent
                );
            }
            if !status.active {
                assert!(status.error.is_none(), "job error: {:?}", status.error);
                println!(
                    "fit refine level {level} finished in {:?}",
                    started.elapsed()
                );
                break;
            }
            assert!(
                started.elapsed() < Duration::from_secs(timeout_s),
                "sparse job timed out: {status:?}"
            );
            thread::sleep(Duration::from_millis(5));
        }
        assert!(preview_at.is_some(), "fit preview tiles never appeared");
        assert!(
            preview_active,
            "streaming should continue refining preview tiles"
        );
        let refined = builder.take_refined_tiles();
        let refined_at = started.elapsed();
        let mut total_diff = 0u64;
        let mut total_bytes = 0u64;
        for (idx, &key) in keys.iter().enumerate() {
            assert!(cache.has(key), "fit tile {key:?} missing after refinement");
            assert!(
                refined.contains(&key),
                "fit tile {key:?} was not reported as refined"
            );
            let (tw, th) = pyramid.tile_dims(key);
            let rgb = cache.load_tile(key).unwrap().unwrap();
            assert_eq!(rgb.len(), tw as usize * th as usize * 3);
            if let Some(snapshot) = &preview_snapshot {
                let preview = &snapshot[idx];
                assert_eq!(preview.len(), rgb.len());
                total_diff += preview
                    .iter()
                    .zip(rgb.iter())
                    .map(|(&a, &b)| a.abs_diff(b) as u64)
                    .sum::<u64>();
                total_bytes += rgb.len() as u64;
            }
        }
        let mean_diff = total_diff as f64 / total_bytes.max(1) as f64;
        println!("fit preview mean abs channel diff vs final: {mean_diff:.3}");
        assert!(mean_diff < 16.0, "LF preview does not resemble final image");
        assert!(builder.overview().lock().unwrap().version() > 1);
        println!(
            "fit preview+refine level {level}: preview {:?}, refined {:?}",
            preview_at.unwrap(),
            refined_at
        );
    }

    #[test]
    fn real_image_extreme_jxl_stream_retargets_coarse_rows() {
        let Ok(path) = std::env::var("GV_TEST_IMAGE") else {
            return;
        };
        if std::env::var_os("GV_TEST_JXL_RETARGET").is_none() {
            return;
        }
        let path = PathBuf::from(path);
        let info = decode::inspect(&path).unwrap();
        if !matches!(info.kind, SourceKind::Jxl { .. }) {
            return;
        }
        let pyramid = Pyramid::new(info.width, info.height, 93).unwrap();
        let level = std::env::var("GV_EXTREME_LEVEL")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(6)
            .min(pyramid.max_level());
        let lv = pyramid.level(level);
        assert!(lv.tiles_y >= 2, "test needs at least two tile rows");
        if lv.tiles_y < 2 {
            return;
        }
        let cache = ImageCache::new_sparse(&pyramid, 256);
        let builder = ExtremeBuilder::new(
            path,
            info.kind,
            pyramid.clone(),
            cache.clone(),
            Box::new(|| {}),
        )
        .unwrap();
        let row_keys = |ty: u32| -> Vec<TileKey> {
            (0..lv.tiles_x)
                .map(|tx| TileKey::new(level, tx, ty))
                .collect()
        };
        let first = row_keys(0);
        let second = row_keys(lv.tiles_y - 1);
        let started = Instant::now();
        let id1 = builder
            .request(first.clone(), [], 1, level)
            .expect("request");
        let deadline = started + Duration::from_secs(30);
        loop {
            assert!(
                builder.error().is_none(),
                "preview/stream error: {:?}",
                builder.error()
            );
            if builder.inner.stream_session.lock().unwrap().is_some() && builder.source_row() > 0 {
                break;
            }
            assert!(Instant::now() < deadline, "stream session never started");
            thread::sleep(Duration::from_millis(5));
        }
        let id2 = builder
            .request(second.clone(), [], 2, level)
            .expect("retarget request");
        assert_eq!(id2, id1, "coarse JXL downward pan should keep the scan");
        let timeout_s: u64 = std::env::var("GV_TEST_TIMEOUT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(120);
        loop {
            let status = builder.status();
            if !status.active
                && first.iter().all(|&key| cache.has(key))
                && second.iter().all(|&key| cache.has(key))
            {
                assert!(status.error.is_none(), "job error: {:?}", status.error);
                println!(
                    "JXL retarget level {level} rows 0..{} kept job {id2}, took {:?}",
                    lv.tiles_y - 1,
                    started.elapsed()
                );
                break;
            }
            assert!(
                status.error.is_none(),
                "retarget failed: {:?}",
                status.error
            );
            assert!(
                started.elapsed() < Duration::from_secs(timeout_s),
                "JXL retarget timed out: {status:?}"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn restart_jpeg_extreme_uses_roi_and_matches_streaming() {
        let (w, h) = (512u16, 1024u16);
        let mut img = Vec::with_capacity(w as usize * h as usize * 3);
        for y in 0..h as usize {
            for x in 0..w as usize {
                img.extend_from_slice(&[
                    ((x * 5 + y * 3) % 256) as u8,
                    ((x * 2 + y * 7) % 256) as u8,
                    ((x * 11 + y * 13) % 256) as u8,
                ]);
            }
        }
        let mut bytes = Vec::new();
        let mut enc = jpeg_encoder::Encoder::new(&mut bytes, 86);
        enc.set_restart_interval(8);
        enc.encode(&img, w, h, jpeg_encoder::ColorType::Rgb)
            .unwrap();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "gigaviewer-extreme-restart-{}-{nonce}.jpg",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let info = decode::inspect(&path).unwrap();
        let pyramid = Pyramid::new(info.width, info.height, 93).unwrap();
        // Lower tile rows (including the image bottom), so the restart ROI
        // path skips the top rows and must still flush the bottom edge exactly.
        let keys = [TileKey::new(0, 1, 2), TileKey::new(0, 1, 3)];
        let cache = ImageCache::new_sparse(&pyramid, 64);
        let builder = ExtremeBuilder::new(
            path.clone(),
            info.kind,
            pyramid.clone(),
            cache.clone(),
            Box::new(|| {}),
        )
        .unwrap();
        let started = Instant::now();
        assert!(builder.request(keys, [], 1, 0).is_some());
        loop {
            let status = builder.status();
            if !status.active {
                assert!(status.error.is_none(), "job error: {:?}", status.error);
                assert!(status.roi, "restart-marked JPEG should use ROI");
                println!("restart JPEG ROI tiles took {:?}", started.elapsed());
                break;
            }
            assert!(started.elapsed() < Duration::from_secs(20));
            thread::sleep(Duration::from_millis(2));
        }
        let roi_tiles: Vec<Vec<u8>> = keys
            .iter()
            .map(|&key| cache.load_tile(key).unwrap().unwrap())
            .collect();

        // Reference: decode the whole JPEG sequentially into the same LOD tiles.
        let ref_cache = ImageCache::new_sparse(&pyramid, 64);
        let (acc, _control) = make_acc(&pyramid, &ref_cache, SourceKind::Jpeg, 0, &keys);
        let sink: Arc<dyn RunSink> = acc;
        let control = JobControl::standalone(1);
        decode::decode_source(&path, SourceKind::Jpeg, sink, control).unwrap();
        for (idx, &key) in keys.iter().enumerate() {
            let full_rgb = ref_cache.load_tile(key).unwrap().unwrap();
            assert_eq!(roi_tiles[idx].len(), full_rgb.len());
            assert_eq!(
                roi_tiles[idx], full_rgb,
                "restart ROI tile {key:?} differs from full decode"
            );
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn streaming_scan_retargets_to_lower_tile_rows_same_job() {
        // No DRI markers: forces the persistent streaming path rather than
        // restart-marker ROI. Width gives two level-1 tiles per row so the
        // retargeted target can have a different tile count than the initial
        // target (single tile vs two tiles).
        let (w, h) = (1024u16, 4096u16);
        let img: Vec<u8> = (0..w as usize * h as usize)
            .flat_map(|i| {
                [
                    (i % 251) as u8,
                    ((i * 3) % 253) as u8,
                    ((i * 7) % 255) as u8,
                ]
            })
            .collect();
        let mut bytes = Vec::new();
        let enc = jpeg_encoder::Encoder::new(&mut bytes, 82);
        enc.encode(&img, w, h, jpeg_encoder::ColorType::Rgb)
            .unwrap();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "gigaviewer-extreme-retarget-{}-{nonce}.jpg",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let info = decode::inspect(&path).unwrap();
        let pyramid = Pyramid::new(info.width, info.height, 93).unwrap();
        let level = 1;
        let lv = pyramid.level(level);
        assert_eq!(lv.tiles_x, 2);
        let cache = ImageCache::new_sparse(&pyramid, 64);
        let builder = ExtremeBuilder::new(
            path.clone(),
            info.kind,
            pyramid.clone(),
            cache.clone(),
            Box::new(|| {}),
        )
        .unwrap();
        let first = [TileKey::new(level, 0, 0), TileKey::new(level, 1, 0)];
        let second = [TileKey::new(level, 1, lv.tiles_y - 1)];
        let started = Instant::now();
        let id1 = builder.request(first, [], 1, level).expect("request");
        let deadline = started + Duration::from_secs(10);
        loop {
            assert!(builder.error().is_none());
            if builder.inner.stream_session.lock().unwrap().is_some() && builder.source_row() > 0 {
                break;
            }
            assert!(Instant::now() < deadline, "stream never started");
            thread::sleep(Duration::from_millis(1));
        }
        let id2 = builder
            .request(second, [], 2, level)
            .expect("retarget request");
        assert_eq!(id2, id1, "lower-row request should extend the same scan");
        loop {
            let status = builder.status();
            if !status.active
                && first.iter().all(|&key| cache.has(key))
                && second.iter().all(|&key| cache.has(key))
            {
                assert!(status.error.is_none(), "job error: {:?}", status.error);
                // The new target has one required tile while the initial
                // target had two; completion must not leave a stale count.
                assert_eq!(status.done, 1);
                assert_eq!(status.wanted, 1);
                break;
            }
            assert!(status.error.is_none(), "retarget error: {:?}", status.error);
            assert!(started.elapsed() < Duration::from_secs(20), "timed out");
            thread::sleep(Duration::from_millis(2));
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn streaming_job_publishes_visible_tiles_then_guard_neighbors() {
        let (w, h) = (1024u16, 256u16);
        let img: Vec<u8> = (0..w as usize * h as usize)
            .flat_map(|i| {
                [
                    (i % 251) as u8,
                    ((i * 3) % 253) as u8,
                    ((i * 7) % 255) as u8,
                ]
            })
            .collect();
        let mut bytes = Vec::new();
        let enc = jpeg_encoder::Encoder::new(&mut bytes, 82);
        enc.encode(&img, w, h, jpeg_encoder::ColorType::Rgb)
            .unwrap();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "gigaviewer-extreme-visible-first-{}-{nonce}.jpg",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let info = decode::inspect(&path).unwrap();
        let pyramid = Pyramid::new(info.width, info.height, 93).unwrap();
        let cache = ImageCache::new_sparse(&pyramid, 64);
        let builder = ExtremeBuilder::new(
            path.clone(),
            info.kind,
            pyramid.clone(),
            cache.clone(),
            Box::new(|| {}),
        )
        .unwrap();
        let visible = TileKey::new(0, 2, 0);
        let guard = TileKey::new(0, 1, 0);
        let started = Instant::now();
        assert_eq!(builder.request([visible], [guard], 1, 0), Some(1));
        loop {
            let status = builder.status();
            assert!(status.error.is_none(), "job error: {:?}", status.error);
            if !status.active {
                assert_eq!(status.done, 1);
                assert_eq!(status.wanted, 1);
                assert!(cache.has_final(visible));
                break;
            }
            assert!(started.elapsed() < Duration::from_secs(10), "timed out");
            thread::sleep(Duration::from_millis(2));
        }
        // Neighbors are flushed after the visible completion event.
        let deadline = Instant::now() + Duration::from_secs(2);
        while !cache.has_final(guard) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(
            cache.has_final(guard),
            "guard neighbor was not filled later"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn request_keeps_active_job_that_already_covers_view() {
        let pyramid = Pyramid::new(1024, 1024, 93).unwrap();
        let cache = ImageCache::new_sparse(&pyramid, 64);
        let builder = ExtremeBuilder::new(
            PathBuf::from("unused.jpg"),
            SourceKind::Jpeg,
            pyramid.clone(),
            cache,
            Box::new(|| {}),
        )
        .unwrap();
        let active_keys: HashSet<TileKey> = (0..3)
            .flat_map(|ty| (0..3).map(move |tx| TileKey::new(0, tx, ty)))
            .collect();
        builder.inner.latest_job.store(7, Ordering::Release);
        *builder.inner.status.lock().unwrap() = ExtremeStatus {
            active: true,
            job_id: 7,
            wanted: active_keys.len() as u32,
            ..ExtremeStatus::default()
        };
        *builder.inner.active_spec.lock().unwrap() = Some(ActiveSpec {
            job_id: 7,
            display_level: 0,
            required: active_keys.clone(),
        });
        // A view whose missing tiles are all inside the active pass returns the
        // same job id instead of superseding and restarting the decode.
        let subset: Vec<TileKey> = active_keys.iter().take(3).copied().collect();
        assert_eq!(builder.request(subset.clone(), [], 1, 0), Some(7));
        assert_eq!(builder.inner.latest_job.load(Ordering::Acquire), 7);
        // Guard tiles alone never start a pass.
        let guard = TileKey::new(0, 8, 8);
        assert_eq!(builder.request(subset.clone(), [guard], 1, 0), Some(7));
        // Once the visible subset is cached, requesting it is a no-op even
        // with guard tiles attached, and the active job id was never advanced.
        for &key in &subset {
            let (w, h) = pyramid.tile_dims(key);
            let rgb = vec![0u8; w as usize * h as usize * 3];
            builder
                .inner
                .cache
                .append_and_publish(key, &rgb, TileCodec::Raw)
                .unwrap();
        }
        assert_eq!(builder.request(subset, [guard], 2, 0), None);
        assert_eq!(builder.inner.latest_job.load(Ordering::Acquire), 7);
    }

    #[test]
    fn completed_tiles_fold_into_coarse_fallback_ancestors() {
        let pyramid = Pyramid::new(512, 512, 93).unwrap();
        let cache = ImageCache::new_sparse(&pyramid, 64);
        let keys: Vec<TileKey> = (0..2)
            .flat_map(|ty| (0..2).map(move |tx| TileKey::new(0, tx, ty)))
            .collect();
        let (acc, _control) = make_acc(&pyramid, &cache, SourceKind::Jpeg, 0, &keys);
        let mut cursor = ThreadCursor::default();
        let row = [10u8, 20, 30].repeat(512);
        for y in 0..512 {
            acc.write_run(&mut cursor, 0, y as i64, 512, &row);
        }
        assert_eq!(acc.saved.load(Ordering::Acquire), 4);
        // The 2x2 level-0 target tiles fold into the level-1 tile and keep
        // folding all the way to the 1x1 root, all without another decode.
        for level in 1..=pyramid.max_level() {
            let key = TileKey::new(level, 0, 0);
            let rgb = cache
                .load_tile(key)
                .unwrap()
                .unwrap_or_else(|| panic!("missing folded ancestor {key:?}"));
            let (tw, th) = pyramid.tile_dims(key);
            assert_eq!(rgb.len(), tw as usize * th as usize * 3);
            assert_eq!(&rgb[..3], &[10, 20, 30], "ancestor {key:?}");
        }
    }

    #[test]
    fn block_span_clips_edges() {
        assert_eq!(block_span(0, 1, 5), 2);
        assert_eq!(block_span(2, 1, 5), 1);
        assert_eq!(block_span(3, 1, 5), 0);
    }

    #[test]
    fn roi_rect_and_regions_cover_only_requested_tiles() {
        let pyramid = Pyramid::new(6000, 3000, 93).unwrap();
        let keys: HashSet<TileKey> = [
            TileKey::new(0, 1, 1),
            TileKey::new(0, 2, 1),
            TileKey::new(0, 1, 2),
            TileKey::new(0, 2, 2),
        ]
        .into_iter()
        .collect();
        let rect = sparse_roi_rect(&pyramid, &keys).unwrap();
        assert_eq!(rect, (256, 256, 512, 512));
        // One 256x256 tile is exactly 65,536 source pixels; a 2-tile budget
        // keeps full-width rows and splits this 2x2-tile rect into 2 bands.
        assert_eq!(
            plan_roi_regions(&pyramid, 0, rect, 256 * 256 * 2).unwrap(),
            vec![(256, 256, 512, 256), (256, 512, 512, 256),]
        );
        // A tile row wider than the budget is split into column bands.
        assert_eq!(
            plan_roi_regions(&pyramid, 0, (0, 0, 1024, 256), 256 * 256).unwrap(),
            vec![
                (0, 0, 256, 256),
                (256, 0, 256, 256),
                (512, 0, 256, 256),
                (768, 0, 256, 256),
            ]
        );
        // Level 1 tiles cover 512x512 source pixels each.
        let level1: HashSet<TileKey> = [TileKey::new(1, 0, 0), TileKey::new(1, 1, 0)]
            .into_iter()
            .collect();
        let rect1 = sparse_roi_rect(&pyramid, &level1).unwrap();
        assert_eq!(rect1, (0, 0, 1024, 512));
        assert_eq!(
            plan_roi_regions(&pyramid, 1, rect1, 1024 * 512).unwrap(),
            vec![(0, 0, 1024, 512)]
        );
        assert_eq!(
            plan_roi_regions(&pyramid, 1, rect1, 512 * 512).unwrap(),
            vec![(0, 0, 512, 512), (512, 0, 512, 512)]
        );
        // A region budget smaller than one tile cannot be planned.
        assert!(plan_roi_regions(&pyramid, 1, rect1, 512 * 512 - 1).is_none());

        // Coarse 15x6 viewport at level 3 of a 7 GP image: 377 MP total, a
        // single 2048-px tile row alone is 62.9 MP, so it must split 2D into
        // 5-column x 2-row bands (9 regions) and still beat streaming.
        let big = Pyramid::new(218_985, 32_298, 93).unwrap();
        let coarse: HashSet<TileKey> = (5..11)
            .flat_map(|ty| (45..60).map(move |tx| TileKey::new(3, tx, ty)))
            .collect();
        let coarse_rect = sparse_roi_rect(&big, &coarse).unwrap();
        assert_eq!(coarse_rect.2 as u64 * coarse_rect.3 as u64, 377_487_360);
        let regions = plan_roi_regions(&big, 3, coarse_rect, JXL_ROI_SLAB_PIXELS).unwrap();
        assert_eq!(regions.len(), 9);
        for &(x, y, w, h) in &regions {
            assert!(w as u64 * h as u64 <= JXL_ROI_SLAB_PIXELS);
            assert!(x < big.width && y < big.height);
            assert!(x + w <= big.width && y + h <= big.height);
        }
        assert!(roi_beats_streaming(
            &big,
            &coarse,
            coarse_rect,
            regions.len()
        ));
        // The whole fit-level image is far above the ROI cap and must stream.
        let fit = Pyramid::new(218_985, 32_298, 93).unwrap();
        let fit_keys: HashSet<TileKey> = (0..fit.level(7).tiles_x)
            .map(|tx| TileKey::new(7, tx, 0))
            .collect();
        let fit_rect = sparse_roi_rect(&fit, &fit_keys).unwrap();
        assert!(fit_rect.2 as u64 * fit_rect.3 as u64 > JXL_ROI_MAX_PIXELS);
        assert!(!roi_beats_streaming(&fit, &fit_keys, fit_rect, 147));
    }
}
