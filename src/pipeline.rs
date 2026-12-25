//! Streaming full-cache build pipeline shared by the GUI and `--build-cache`.
//!
//! The source is decoded exactly once. Completed tiles flow through one
//! coordinator:
//!
//! * full-resolution tiles fold the live overview and feed a parallel pyramid
//!   folder (coarse raw levels are persisted immediately),
//! * fine tiles are JPEG-encoded by a worker pool, with viewport tiles
//!   prioritized over background work,
//! * a batching cache writer appends payloads in contiguous writes and
//!   publishes index slots through a writable memory mapping.
//!
//! The UI never waits for the whole build: overview pixels and finished tiles
//! become available as soon as they are produced.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, bounded, select};

use crate::assembler::{AssemblerShared, JobControl, RawTile};
use crate::cache::{BatchItem, CacheSpec, ImageCache, encode_tile_jpeg_into, prune_cache_root};
use crate::decode::{self, SourceKind};
use crate::extreme::ExtremeBuilder;
use crate::fold::{FoldJob, FoldSchedule, complete_fold};
use crate::overview::Overview;
use crate::pyramid::{Pyramid, TileCodec, TileKey};

/// Maximum raw pixels queued for JPEG encoding. Bounds memory while still
/// letting the encoder pool absorb bursts from the decoder.
const MAX_ENCODE_QUEUE: usize = 384;
/// Raw full-resolution tiles waiting for the coordinator.
const BASE_QUEUE: usize = 128;
/// Completed fold jobs waiting for a folder worker.
const FOLD_QUEUE: usize = 128;
/// Folded parent tiles waiting for the coordinator.
const FOLD_RESULT_QUEUE: usize = 128;
/// Encoded/raw tiles waiting for the batching cache writer.
const SAVE_QUEUE: usize = 512;
/// Reusable encoded-buffer pool bound (buffers are dropped when full).
const MAX_POOLED_BUFFERS: usize = 64;

/// Snapshot of pipeline progress for the HUD.
#[derive(Clone, Debug, Default)]
pub struct PipelineStatus {
    pub active: bool,
    /// True when the active job uses the bounded sparse on-demand path.
    pub extreme: bool,
    /// True when the active sparse job decodes only a JPEG XL region.
    pub roi: bool,
    pub saved_tiles: u32,
    pub total_tiles: u32,
    /// Source-image scan progress for the sparse path (0-100).
    pub scan_percent: f32,
    pub base_done: u32,
    pub base_total: u32,
    pub elapsed_ms: u64,
    pub bytes_written: u64,
    pub error: Option<String>,
}

impl PipelineStatus {
    pub fn fraction(&self) -> f32 {
        if self.total_tiles == 0 {
            return 0.0;
        }
        (self.saved_tiles as f32 / self.total_tiles as f32).clamp(0.0, 1.0)
    }
}

pub struct PipelineShared {
    pub pyramid: Pyramid,
    pub cache: Arc<ImageCache>,
    pub overview: Arc<Mutex<Overview>>,
    pub control: Arc<JobControl>,
    complete: AtomicBool,
    shutdown: AtomicBool,
    /// Number of tiles present in the cache (including pre-existing slots).
    pub saved_tiles: AtomicU32,
    pub total_tiles: u32,
    pub base_tiles_total: u32,
    pub base_tiles_saved: AtomicU32,
    pub bytes_written: AtomicU64,
    started_at: Instant,
    pub elapsed_ms: AtomicU64,
    notify: Box<dyn Fn() + Send + Sync>,
    was_already_complete: bool,
    last_notify: Mutex<Option<Instant>>,
}

impl PipelineShared {
    pub fn is_complete(&self) -> bool {
        self.complete.load(Ordering::Acquire)
    }

    pub fn is_active(&self) -> bool {
        !self.is_complete() && self.control.error().is_none() && !self.control.should_stop()
    }

    pub fn was_already_complete(&self) -> bool {
        self.was_already_complete
    }

    pub fn error(&self) -> Option<String> {
        self.control.error()
    }

    pub fn overview(&self) -> &Arc<Mutex<Overview>> {
        &self.overview
    }

    pub fn base_progress(&self) -> (u32, u32) {
        (
            self.base_tiles_saved.load(Ordering::Relaxed),
            self.base_tiles_total,
        )
    }

    pub fn progress_fraction(&self) -> f32 {
        if self.total_tiles == 0 {
            return 1.0;
        }
        (self.saved_tiles.load(Ordering::Relaxed) as f32 / self.total_tiles as f32).clamp(0.0, 1.0)
    }

    pub fn status(&self) -> PipelineStatus {
        PipelineStatus {
            active: self.is_active(),
            extreme: false,
            roi: false,
            saved_tiles: self.saved_tiles.load(Ordering::Acquire),
            total_tiles: self.total_tiles,
            scan_percent: 0.0,
            base_done: self.base_tiles_saved.load(Ordering::Relaxed),
            base_total: self.base_tiles_total,
            elapsed_ms: self.started_at.elapsed().as_millis() as u64,
            bytes_written: self.cache.data_bytes(),
            error: self.error(),
        }
    }

    pub fn set_error(&self, message: String) {
        self.control.set_error(message);
        self.shutdown.store(true, Ordering::Release);
        self.notify_now();
    }

    fn is_shutting_down(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    fn cancel(&self) {
        self.shutdown.store(true, Ordering::Release);
        self.control.request_stop();
        self.notify_now();
    }

    fn refresh_stats(&self) {
        self.bytes_written
            .store(self.cache.data_bytes(), Ordering::Relaxed);
        self.elapsed_ms.store(
            self.started_at.elapsed().as_millis() as u64,
            Ordering::Relaxed,
        );
    }

    fn record_batch(&self, saved: u32, base_saved: u32) {
        if saved > 0 {
            self.saved_tiles.fetch_add(saved, Ordering::AcqRel);
            if base_saved > 0 {
                self.base_tiles_saved
                    .fetch_add(base_saved, Ordering::Relaxed);
            }
        }
        self.refresh_stats();
        self.notify_throttled();
    }

    fn notify_throttled(&self) {
        let now = Instant::now();
        let should_notify = {
            let Ok(mut last) = self.last_notify.lock() else {
                return;
            };
            if last.is_none_or(|t| now.duration_since(t) >= Duration::from_millis(16)) {
                *last = Some(now);
                true
            } else {
                false
            }
        };
        if should_notify {
            (self.notify)();
        }
    }

    fn notify_now(&self) {
        if let Ok(mut last) = self.last_notify.lock() {
            *last = Some(Instant::now());
        }
        (self.notify)();
    }
}

struct EncTask {
    key: TileKey,
    raw: Arc<Vec<u8>>,
}

struct SaveItem {
    key: TileKey,
    payload: Arc<Vec<u8>>,
}

struct QueueState {
    urgent: VecDeque<EncTask>,
    normal: VecDeque<EncTask>,
    /// Urgent tile keys mapped to their priority rank (lower = nearer centre).
    urgent_keys: std::collections::HashMap<TileKey, u32>,
    closed: bool,
    aborted: bool,
}

impl QueueState {
    fn len(&self) -> usize {
        self.urgent.len() + self.normal.len()
    }
}

/// JPEG encoder work queue with viewport-priority reordering.
struct EncoderQueue {
    state: Mutex<QueueState>,
    cv: Condvar,
}

impl EncoderQueue {
    fn new() -> Self {
        Self {
            state: Mutex::new(QueueState {
                urgent: VecDeque::new(),
                normal: VecDeque::new(),
                urgent_keys: std::collections::HashMap::new(),
                closed: false,
                aborted: false,
            }),
            cv: Condvar::new(),
        }
    }

    /// Blocks while the queue is full so decoder backpressure bounds memory.
    fn submit(&self, task: EncTask, shared: &PipelineShared) -> bool {
        let mut state = self.state.lock().unwrap();
        loop {
            if state.closed
                || state.aborted
                || shared.is_shutting_down()
                || shared.control.should_stop()
            {
                return false;
            }
            if state.len() < MAX_ENCODE_QUEUE {
                if state.urgent_keys.contains_key(&task.key) {
                    state.urgent.push_back(task);
                } else {
                    state.normal.push_back(task);
                }
                self.cv.notify_one();
                return true;
            }
            let (next, _) = self
                .cv
                .wait_timeout(state, Duration::from_millis(20))
                .unwrap();
            state = next;
        }
    }

    fn pop(&self, shared: &PipelineShared) -> Option<EncTask> {
        let mut state = self.state.lock().unwrap();
        loop {
            if state.aborted || shared.control.should_stop() {
                return None;
            }
            if !state.urgent.is_empty() {
                let best = state
                    .urgent
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, task)| {
                        state
                            .urgent_keys
                            .get(&task.key)
                            .copied()
                            .unwrap_or(u32::MAX)
                    })
                    .map(|(index, _)| index)?;
                let task = state.urgent.remove(best)?;
                self.cv.notify_one();
                return Some(task);
            }
            if let Some(task) = state.normal.pop_front() {
                self.cv.notify_one();
                return Some(task);
            }
            if state.closed || shared.is_shutting_down() {
                return None;
            }
            let (next, _) = self
                .cv
                .wait_timeout(state, Duration::from_millis(25))
                .unwrap();
            state = next;
        }
    }

    fn set_urgent(&self, keys: impl IntoIterator<Item = TileKey>) {
        let keys: std::collections::HashMap<TileKey, u32> = keys
            .into_iter()
            .enumerate()
            .map(|(rank, key)| (key, rank as u32))
            .collect();
        let mut state = self.state.lock().unwrap();
        if state.urgent_keys == keys {
            return;
        }
        state.urgent_keys = keys;
        let old_urgent = std::mem::take(&mut state.urgent);
        let old_normal = std::mem::take(&mut state.normal);
        for task in old_urgent.into_iter().chain(old_normal) {
            if state.urgent_keys.contains_key(&task.key) {
                state.urgent.push_back(task);
            } else {
                state.normal.push_back(task);
            }
        }
        {
            let QueueState {
                urgent,
                urgent_keys,
                ..
            } = &mut *state;
            urgent
                .make_contiguous()
                .sort_by_key(|task| urgent_keys.get(&task.key).copied().unwrap_or(u32::MAX));
        }
        self.cv.notify_all();
    }

    fn close(&self) {
        let mut state = self.state.lock().unwrap();
        state.closed = true;
        self.cv.notify_all();
    }

    fn abort(&self) {
        let mut state = self.state.lock().unwrap();
        state.aborted = true;
        state.urgent.clear();
        state.normal.clear();
        self.cv.notify_all();
    }
}

struct SpawnGuard {
    shared: Arc<PipelineShared>,
    queue: Arc<EncoderQueue>,
    threads: Vec<JoinHandle<()>>,
    armed: bool,
}

impl Drop for SpawnGuard {
    fn drop(&mut self) {
        if self.armed {
            self.shared.shutdown.store(true, Ordering::Release);
            self.shared.control.request_stop();
            self.queue.abort();
            for handle in self.threads.drain(..) {
                let _ = handle.join();
            }
        }
    }
}

/// Handle to a running (or already complete) full-image streaming build.
pub struct FullPipeline {
    shared: Arc<PipelineShared>,
    encoder_queue: Arc<EncoderQueue>,
    decoder: Option<JoinHandle<()>>,
    threads: Vec<JoinHandle<()>>,
}

impl FullPipeline {
    pub fn start(
        source_path: PathBuf,
        kind: SourceKind,
        pyramid: Pyramid,
        cache: Arc<ImageCache>,
        notify: Box<dyn Fn() + Send + Sync>,
    ) -> Result<Self> {
        let initial_present = cache.present_tiles().min(pyramid.total_tiles);
        let already_complete = cache.is_complete() || initial_present == pyramid.total_tiles;
        let level0 = pyramid.level(0);
        let base_tiles_total = level0.tiles_x * level0.tiles_y;
        let mut base_present = 0u32;
        if already_complete {
            base_present = base_tiles_total;
        } else if initial_present > 0 {
            for ty in 0..level0.tiles_y {
                for tx in 0..level0.tiles_x {
                    if cache.has(TileKey::new(0, tx, ty)) {
                        base_present += 1;
                    }
                }
            }
        }
        let overview = Arc::new(Mutex::new(Overview::new(pyramid.width, pyramid.height)));
        let shared = Arc::new(PipelineShared {
            pyramid: pyramid.clone(),
            cache: cache.clone(),
            overview,
            control: JobControl::standalone(1),
            complete: AtomicBool::new(already_complete),
            shutdown: AtomicBool::new(false),
            saved_tiles: AtomicU32::new(initial_present),
            total_tiles: pyramid.total_tiles,
            base_tiles_total,
            base_tiles_saved: AtomicU32::new(base_present),
            bytes_written: AtomicU64::new(cache.data_bytes()),
            started_at: Instant::now(),
            elapsed_ms: AtomicU64::new(0),
            notify,
            was_already_complete: already_complete,
            last_notify: Mutex::new(None),
        });
        let encoder_queue = Arc::new(EncoderQueue::new());
        if already_complete {
            return Ok(Self {
                shared,
                encoder_queue,
                decoder: None,
                threads: Vec::new(),
            });
        }

        let cores = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let encoder_count = (cores * 3 / 4).clamp(2, 24);
        let fold_count = (cores / 4).clamp(2, 8);
        let quality = pyramid.cache_quality;

        // Declared before channels and workers so an early error drops the
        // channels before the guard joins the already-spawned threads.
        let mut guard = SpawnGuard {
            shared: shared.clone(),
            queue: encoder_queue.clone(),
            threads: Vec::new(),
            armed: true,
        };

        let (base_tx, base_rx) = bounded::<RawTile>(BASE_QUEUE);
        let (fold_tx, fold_rx) = bounded::<FoldJob>(FOLD_QUEUE);
        let (fold_result_tx, fold_result_rx) = bounded::<RawTile>(FOLD_RESULT_QUEUE);
        let (save_tx, save_rx) = bounded::<SaveItem>(SAVE_QUEUE);
        let (pool_tx, pool_rx) = bounded::<Vec<u8>>(MAX_POOLED_BUFFERS);
        let (done_tx, done_rx) = bounded::<Result<(), String>>(1);
        // Keep a clone alive in the coordinator so `done_rx` never becomes
        // perpetually ready as disconnected after the decoder's single result.
        let done_keepalive = done_tx.clone();

        let spawn =
            |guard: &mut SpawnGuard, name: String, f: Box<dyn FnOnce() + Send>| -> Result<()> {
                match thread::Builder::new().name(name).spawn(f) {
                    Ok(handle) => {
                        guard.threads.push(handle);
                        Ok(())
                    }
                    Err(e) => Err(anyhow::anyhow!("could not start thread: {e}")),
                }
            };

        // Decoder: source -> full-resolution tiles -> base channel. It keeps
        // only the job control and its channels, never the cache/shared state,
        // so a detached decoder winding down after drop cannot keep a
        // session-only disk cache alive.
        {
            let pyr = pyramid.clone();
            let control = shared.control.clone();
            let path = source_path.clone();
            spawn(
                &mut guard,
                "gv-decoder".into(),
                Box::new(move || {
                    let decoder_tx = DecoderSenderGuard { tx: Some(done_tx) };
                    let channels = match kind {
                        SourceKind::Jpeg => 3,
                        SourceKind::Jxl { has_alpha } => {
                            if has_alpha {
                                4
                            } else {
                                3
                            }
                        }
                    };
                    let assembler = AssemblerShared::new(pyr, channels, base_tx, control.clone());
                    let outcome =
                        match decode::decode_source(&path, kind, assembler, control.clone()) {
                            Ok(()) => {
                                if control.should_stop() {
                                    Err("decoder stopped".to_string())
                                } else if let Some(error) = control.error() {
                                    Err(error)
                                } else {
                                    Ok(())
                                }
                            }
                            Err(e) => {
                                if control.should_stop() {
                                    Err("decoder stopped".to_string())
                                } else {
                                    Err(format!("{e:#}"))
                                }
                            }
                        };
                    if let Some(tx) = &decoder_tx.tx {
                        let _ = tx.send(outcome);
                    }
                }),
            )?;
        }

        // Encoder workers: encode fine JPEG tiles into pooled buffers.
        for i in 0..encoder_count {
            let shared = shared.clone();
            let queue = encoder_queue.clone();
            let pyr = pyramid.clone();
            let save_tx = save_tx.clone();
            let pool_rx = pool_rx.clone();
            spawn(
                &mut guard,
                format!("gv-enc-{i}"),
                Box::new(move || {
                    let _panic = ThreadPanicGuard {
                        shared: shared.clone(),
                        name: "encoder",
                    };
                    encoder_loop(queue, shared, pyr, quality, save_tx, pool_rx);
                }),
            )?;
        }

        // Fold workers: downsample completed 2x2 groups on CPU worker threads.
        for i in 0..fold_count {
            let shared = shared.clone();
            let pyr = pyramid.clone();
            let rx = fold_rx.clone();
            let tx = fold_result_tx.clone();
            spawn(
                &mut guard,
                format!("gv-fold-{i}"),
                Box::new(move || {
                    let _panic = ThreadPanicGuard {
                        shared: shared.clone(),
                        name: "fold",
                    };
                    fold_worker_loop(rx, tx, shared, pyr);
                }),
            )?;
        }
        drop(fold_rx);
        drop(fold_result_tx);
        drop(pool_rx);

        // Batched cache writer: coalesces payloads into contiguous data writes
        // and publishes index slots through the writable index mapping.
        {
            let shared = shared.clone();
            let cache = cache.clone();
            let pyr = pyramid.clone();
            spawn(
                &mut guard,
                "gv-cache-writer".into(),
                Box::new(move || {
                    let _panic = ThreadPanicGuard {
                        shared: shared.clone(),
                        name: "cache writer",
                    };
                    cache_writer_loop(save_rx, shared, cache, pyr, pool_tx);
                }),
            )?;
        }

        // Coordinator: overview, folding, persistence routing, completion.
        {
            let shared = shared.clone();
            let pyr = pyramid.clone();
            let queue = encoder_queue.clone();
            spawn(
                &mut guard,
                "gv-coord".into(),
                Box::new(move || {
                    let _panic = ThreadPanicGuard {
                        shared: shared.clone(),
                        name: "coordinator",
                    };
                    coordinator_loop(
                        shared,
                        pyr,
                        queue,
                        base_rx,
                        fold_tx,
                        fold_result_rx,
                        save_tx,
                        done_rx,
                        done_keepalive,
                    );
                }),
            )?;
        }

        guard.armed = false;
        let mut handles = std::mem::take(&mut guard.threads);
        let decoder = if handles.is_empty() {
            None
        } else {
            // The decoder is spawned first.
            Some(handles.remove(0))
        };
        Ok(Self {
            shared,
            encoder_queue,
            decoder,
            threads: handles,
        })
    }

    pub fn shared(&self) -> &Arc<PipelineShared> {
        &self.shared
    }

    /// Reorders queued encoding work so the current viewport's missing tiles
    /// are produced first. Replaces the previous priority set.
    pub fn set_urgent(&self, keys: impl IntoIterator<Item = TileKey>) {
        if self.shared.is_complete() {
            return;
        }
        self.encoder_queue.set_urgent(keys);
    }

    pub fn cancel(&self) {
        self.shared.cancel();
        self.encoder_queue.abort();
    }
}

impl Drop for FullPipeline {
    fn drop(&mut self) {
        self.cancel();
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
        // A decoder inside a whole-file ProcessInput call only notices stop
        // from the output callback and finishes at the next decoder event.
        // Joining it would freeze the UI when replacing or closing an image,
        // so let it wind down on its own; it no longer writes anything.
        let _ = self.decoder.take();
    }
}

/// The active build strategy for an image session.
pub enum Pipeline {
    Full(FullPipeline),
    Extreme(ExtremeBuilder),
}

impl Pipeline {
    /// Borrows the full-image pipeline when this session uses one-pass
    /// pre-caching (the default).
    pub fn full(&self) -> Option<&FullPipeline> {
        match self {
            Self::Full(full) => Some(full),
            Self::Extreme(_) => None,
        }
    }

    pub fn start(
        source_path: PathBuf,
        kind: SourceKind,
        pyramid: Pyramid,
        cache: Arc<ImageCache>,
        notify: Box<dyn Fn() + Send + Sync>,
    ) -> Result<Self> {
        Ok(Self::Full(FullPipeline::start(
            source_path,
            kind,
            pyramid,
            cache,
            notify,
        )?))
    }

    pub fn start_extreme(
        source_path: PathBuf,
        kind: SourceKind,
        pyramid: Pyramid,
        cache: Arc<ImageCache>,
        notify: Box<dyn Fn() + Send + Sync>,
    ) -> Result<Self> {
        Ok(Self::Extreme(ExtremeBuilder::new(
            source_path,
            kind,
            pyramid,
            cache,
            notify,
        )?))
    }

    pub fn overview(&self) -> &Arc<Mutex<Overview>> {
        match self {
            Self::Full(full) => full.shared.overview(),
            Self::Extreme(extreme) => extreme.overview(),
        }
    }

    pub fn status(&self) -> PipelineStatus {
        match self {
            Self::Full(full) => full.shared.status(),
            Self::Extreme(extreme) => {
                let s = extreme.status();
                PipelineStatus {
                    active: s.active,
                    extreme: true,
                    roi: s.roi,
                    saved_tiles: s.done,
                    total_tiles: s.wanted,
                    scan_percent: s.scan_percent,
                    base_done: 0,
                    base_total: 0,
                    elapsed_ms: s.elapsed_ms,
                    bytes_written: s.bytes_written,
                    error: s.error,
                }
            }
        }
    }

    pub fn is_active(&self) -> bool {
        match self {
            Self::Full(full) => full.shared.is_active(),
            Self::Extreme(extreme) => extreme.is_active(),
        }
    }

    pub fn is_complete(&self) -> bool {
        match self {
            Self::Full(full) => full.shared.is_complete(),
            // The sparse path is idle between viewport requests.
            Self::Extreme(extreme) => !extreme.is_active(),
        }
    }

    pub fn is_sparse(&self) -> bool {
        matches!(self, Self::Extreme(_))
    }

    /// Visible-tile coverage promise of the active sparse job, if any.
    pub fn sparse_active_required(&self) -> Option<(u32, std::collections::HashSet<TileKey>)> {
        match self {
            Self::Extreme(extreme) => extreme.active_required(),
            Self::Full(_) => None,
        }
    }

    pub fn error(&self) -> Option<String> {
        match self {
            Self::Full(full) => full.shared.error(),
            Self::Extreme(extreme) => extreme.error(),
        }
    }

    /// Reorders queued full-build encoding toward the current viewport.
    pub fn set_urgent(&self, keys: impl IntoIterator<Item = TileKey>) {
        if let Self::Full(full) = self {
            full.set_urgent(keys);
        }
    }

    /// Requests missing viewport (and nearby guard) tiles from the sparse
    /// on-demand builder. An active job that already covers the request is
    /// kept running instead of restarting the source pass.
    pub fn request_sparse(
        &self,
        visible: impl IntoIterator<Item = TileKey>,
        guard: impl IntoIterator<Item = TileKey>,
        generation: u64,
        display_level: u32,
    ) -> Option<u64> {
        match self {
            Self::Extreme(extreme) => extreme.request(visible, guard, generation, display_level),
            Self::Full(_) => None,
        }
    }

    /// Cancels the active sparse job (no-op for the full build).
    pub fn cancel_sparse(&self) {
        if let Self::Extreme(extreme) = self {
            extreme.cancel();
        }
    }

    /// Drains sparse tiles whose final decode replaced a provisional preview.
    pub fn take_refined_tiles(&self) -> Vec<TileKey> {
        match self {
            Self::Extreme(extreme) => extreme.take_refined_tiles(),
            Self::Full(_) => Vec::new(),
        }
    }

    #[cfg(test)]
    pub fn was_already_complete(&self) -> bool {
        match self {
            Self::Full(full) => full.shared.was_already_complete(),
            Self::Extreme(_) => false,
        }
    }
}

/// Builds the source into a complete persistent disk cache and returns the
/// running full pipeline. Used by tests.
#[cfg(test)]
pub fn build_pipeline(
    source_path: &Path,
    cache_root: &Path,
    cache_budget_mb: u64,
    force_rebuild: bool,
    notify: Box<dyn Fn() + Send + Sync>,
) -> Result<(Pipeline, Arc<ImageCache>)> {
    build_pipeline_with_quality(
        source_path,
        cache_root,
        cache_budget_mb,
        force_rebuild,
        crate::pyramid::CACHE_JPEG_QUALITY,
        notify,
    )
}

pub fn build_pipeline_with_quality(
    source_path: &Path,
    cache_root: &Path,
    cache_budget_mb: u64,
    force_rebuild: bool,
    jpeg_quality: u8,
    notify: Box<dyn Fn() + Send + Sync>,
) -> Result<(Pipeline, Arc<ImageCache>)> {
    let info = decode::inspect(source_path)?;
    let pyramid = Pyramid::new(info.width, info.height, jpeg_quality)?;
    let spec = CacheSpec::for_source(source_path, &pyramid)?;
    let expected_dir = cache_root.join(spec.dir_name());
    let cache = ImageCache::open_or_create(cache_root, spec, force_rebuild)?;
    if cache.dir != expected_dir {
        bail!(
            "cache directory {} is in use by another GigaViewer process; \
             close it or choose another --cache-dir",
            expected_dir.display()
        );
    }
    if cache_budget_mb > 0 {
        prune_cache_root(
            cache_root,
            &cache.dir,
            cache_budget_mb.saturating_mul(1024 * 1024),
        );
    }
    let pipeline = Pipeline::start(
        source_path.to_path_buf(),
        info.kind,
        pyramid,
        cache.clone(),
        notify,
    )?;
    Ok((pipeline, cache))
}

struct ThreadPanicGuard {
    shared: Arc<PipelineShared>,
    name: &'static str,
}

/// Sends a failure result if the decoder thread unwinds. Holds only the
/// done-channel sender (no cache or shared state) so it is safe on a detached
/// decoder winding down after the pipeline dropped.
struct DecoderSenderGuard {
    tx: Option<Sender<Result<(), String>>>,
}

impl Drop for DecoderSenderGuard {
    fn drop(&mut self) {
        if thread::panicking()
            && let Some(tx) = self.tx.take()
        {
            let _ = tx.send(Err("decoder thread panicked".into()));
        }
    }
}

impl Drop for ThreadPanicGuard {
    fn drop(&mut self) {
        if thread::panicking() {
            self.shared
                .set_error(format!("{} thread panicked", self.name));
        }
    }
}

/// Runs background encode/fold work at below-normal scheduling priority so
/// the decoder and live preview keep most of the CPU. Best-effort only.
fn lower_current_thread_priority() {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut core::ffi::c_void;
            fn SetThreadPriority(thread: *mut core::ffi::c_void, priority: i32) -> i32;
        }
        const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
        // Safety: GetCurrentThread returns a pseudo-handle for this thread.
        unsafe {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn setpriority(which: i32, who: u32, prio: i32) -> i32;
        }
        // PRIO_PROCESS with who == 0 changes the calling thread's nice value
        // on Linux (nice values are per-thread there).
        unsafe {
            setpriority(0, 0, 10);
        }
    }
}

fn encoder_loop(
    queue: Arc<EncoderQueue>,
    shared: Arc<PipelineShared>,
    pyramid: Pyramid,
    quality: u8,
    save_tx: Sender<SaveItem>,
    pool_rx: Receiver<Vec<u8>>,
) {
    lower_current_thread_priority();
    while let Some(task) = queue.pop(&shared) {
        if shared.control.should_stop() {
            break;
        }
        let (w, h) = pyramid.tile_dims(task.key);
        let mut out = match pool_rx.try_recv() {
            Ok(mut buf) => {
                buf.clear();
                buf
            }
            Err(_) => Vec::with_capacity((w as usize * h as usize) / 2 + 1024),
        };
        if let Err(e) = encode_tile_jpeg_into(&task.raw, w, h, quality, &mut out) {
            shared.set_error(format!("encoding tile {:?}: {e:#}", task.key));
            break;
        }
        if shared.control.should_stop() {
            break;
        }
        let item = SaveItem {
            key: task.key,
            payload: Arc::new(out),
        };
        if !send_with_stop(&save_tx, item, &shared) {
            break;
        }
    }
}

fn fold_worker_loop(
    rx: Receiver<FoldJob>,
    tx: Sender<RawTile>,
    shared: Arc<PipelineShared>,
    pyramid: Pyramid,
) {
    lower_current_thread_priority();
    loop {
        if shared.is_shutting_down() || shared.control.should_stop() {
            break;
        }
        let job = match rx.recv_timeout(Duration::from_millis(25)) {
            Ok(job) => job,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        if shared.is_shutting_down() || shared.control.should_stop() {
            break;
        }
        let (key, pixels) = complete_fold(&pyramid, job);
        if !send_with_stop(&tx, RawTile { key, pixels }, &shared) {
            break;
        }
    }
}

fn cache_writer_loop(
    rx: Receiver<SaveItem>,
    shared: Arc<PipelineShared>,
    cache: Arc<ImageCache>,
    pyramid: Pyramid,
    pool_tx: Sender<Vec<u8>>,
) {
    const MAX_BATCH_ITEMS: usize = 1024;
    const MAX_BATCH_BYTES: usize = 4 << 20;
    const MAX_POOLED_CAPACITY: usize = 128 << 10;
    let mut batch: Vec<SaveItem> = Vec::with_capacity(MAX_BATCH_ITEMS);
    loop {
        if shared.control.should_stop() {
            break;
        }
        let first = match rx.recv_timeout(Duration::from_millis(25)) {
            Ok(item) => item,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        let mut bytes = first.payload.len();
        batch.push(first);
        while batch.len() < MAX_BATCH_ITEMS && bytes < MAX_BATCH_BYTES {
            match rx.try_recv() {
                Ok(item) => {
                    bytes += item.payload.len();
                    batch.push(item);
                }
                Err(_) => break,
            }
        }
        if shared.control.should_stop() {
            break;
        }
        let codecs: Vec<TileCodec> = batch
            .iter()
            .map(|item| pyramid.level(item.key.level).codec)
            .collect();
        let items: Vec<BatchItem<'_>> = batch
            .iter()
            .enumerate()
            .map(|(i, item)| BatchItem {
                key: item.key,
                payload: item.payload.as_slice(),
                codec: codecs[i],
            })
            .collect();
        let append_result = cache.append_batch(&items);
        drop(items);
        drop(codecs);
        match append_result {
            Ok(published) => {
                let mut saved = 0u32;
                let mut base_saved = 0u32;
                for (item, was_new) in batch.iter().zip(published) {
                    if was_new {
                        saved += 1;
                        if item.key.level == 0 {
                            base_saved += 1;
                        }
                    }
                }
                shared.record_batch(saved, base_saved);
            }
            Err(e) => {
                shared.set_error(format!("cache write failed: {e:#}"));
                break;
            }
        }
        // Recycle encoded payload buffers back to the encoder pool instead
        // of repeatedly allocating/freeing one heap block per tile.
        for item in batch.drain(..) {
            if let Ok(vec) = Arc::try_unwrap(item.payload)
                && vec.capacity() <= MAX_POOLED_CAPACITY
            {
                let _ = pool_tx.try_send(vec);
            }
        }
    }
}

fn send_with_stop<T>(tx: &Sender<T>, mut msg: T, shared: &PipelineShared) -> bool {
    loop {
        match tx.send_timeout(msg, Duration::from_millis(20)) {
            Ok(()) => return true,
            Err(crossbeam_channel::SendTimeoutError::Timeout(returned)) => {
                if shared.is_shutting_down() || shared.control.should_stop() {
                    return false;
                }
                msg = returned;
            }
            Err(crossbeam_channel::SendTimeoutError::Disconnected(_)) => return false,
        }
    }
}

struct CoordinatorState {
    schedule: FoldSchedule,
    base_received: u32,
    folded_received: u32,
    fold_queued_or_in_flight: u32,
    base_closed: bool,
    fold_results_closed: bool,
    decoder_done: Option<std::result::Result<(), String>>,
    /// Fold jobs waiting for capacity in `fold_tx`. Keeping this queue on the
    /// coordinator avoids blocking the sole consumer of `fold_result_rx`.
    pending_folds: VecDeque<FoldJob>,
}

impl CoordinatorState {
    fn produced(&self) -> u32 {
        self.base_received + self.folded_received
    }
}

#[allow(clippy::too_many_arguments)]
fn coordinator_loop(
    shared: Arc<PipelineShared>,
    pyramid: Pyramid,
    queue: Arc<EncoderQueue>,
    base_rx: Receiver<RawTile>,
    fold_tx: Sender<FoldJob>,
    fold_result_rx: Receiver<RawTile>,
    save_tx: Sender<SaveItem>,
    done_rx: Receiver<Result<(), String>>,
    _done_keepalive: Sender<Result<(), String>>,
) {
    let mut state = CoordinatorState {
        schedule: FoldSchedule::new(&pyramid),
        base_received: 0,
        folded_received: 0,
        fold_queued_or_in_flight: 0,
        base_closed: false,
        fold_results_closed: false,
        decoder_done: None,
        pending_folds: VecDeque::new(),
    };
    // Empty channels whose sending ends stay alive in this scope. Once a real
    // input closes, selecting the corresponding never-ready receiver prevents
    // crossbeam's disconnected-ready Err from busy-spinning the loop.
    let (_base_never_tx, base_never_rx) = bounded::<RawTile>(0);
    let (_fold_never_tx, fold_never_rx) = bounded::<RawTile>(0);
    let mut last_progress = Instant::now();
    let mut last_saved = shared.saved_tiles.load(Ordering::Acquire);
    let mut failure: Option<String> = None;

    loop {
        if shared.control.should_stop() {
            break;
        }
        if !flush_pending_folds(&mut state, &fold_tx, &shared) {
            failure = Some("pyramid fold workers stopped unexpectedly".into());
            break;
        }

        if let Some(Err(error)) = &state.decoder_done {
            if !shared.control.should_stop() {
                failure = Some(error.clone());
            }
            break;
        }

        // Completion: every tile produced and persisted.
        if state.produced() == shared.total_tiles
            && matches!(state.decoder_done, Some(Ok(())))
            && shared.saved_tiles.load(Ordering::Acquire) >= shared.total_tiles
        {
            break;
        }

        // Detect an impossible stall after decoding ended: no more fold jobs
        // can arrive, so missing tiles indicate a decode/assembly failure.
        if matches!(state.decoder_done, Some(Ok(())))
            && state.base_closed
            && state.base_received == shared.base_tiles_total
            && state.fold_queued_or_in_flight == 0
            && state.pending_folds.is_empty()
            && state.produced() < shared.total_tiles
        {
            failure = Some(format!(
                "decoder finished with {}/{} tiles",
                state.produced(),
                shared.total_tiles
            ));
            break;
        }

        let base_rx_ref = if state.base_closed {
            &base_never_rx
        } else {
            &base_rx
        };
        let fold_rx_ref = if state.fold_results_closed {
            &fold_never_rx
        } else {
            &fold_result_rx
        };
        select! {
            recv(base_rx_ref) -> msg => {
                match msg {
                    Ok(tile) => {
                        if !handle_tile(
                            &shared,
                            &pyramid,
                            &mut state,
                            &queue,
                            &save_tx,
                            tile,
                        ) {
                            if !shared.control.should_stop() {
                                failure = Some("pipeline stopped unexpectedly".into());
                            }
                            break;
                        }
                        state.base_received += 1;
                        last_progress = Instant::now();
                    }
                    Err(_) => state.base_closed = true,
                }
            },
            recv(fold_rx_ref) -> msg => {
                match msg {
                    Ok(tile) => {
                        if state.fold_queued_or_in_flight > 0 {
                            state.fold_queued_or_in_flight -= 1;
                        }
                        if !handle_tile(
                            &shared,
                            &pyramid,
                            &mut state,
                            &queue,
                            &save_tx,
                            tile,
                        ) {
                            if !shared.control.should_stop() {
                                failure = Some("pipeline stopped unexpectedly".into());
                            }
                            break;
                        }
                        state.folded_received += 1;
                        last_progress = Instant::now();
                    }
                    Err(_) => {
                        state.fold_results_closed = true;
                        if state.produced() < shared.total_tiles && !shared.control.should_stop() {
                            failure = Some("pyramid fold workers stopped unexpectedly".into());
                            break;
                        }
                    }
                }
            },
            recv(done_rx) -> msg => {
                match msg {
                    Ok(result) => state.decoder_done = Some(result),
                    Err(_) => {
                        if state.decoder_done.is_none() {
                            state.decoder_done = Some(Err("decoder thread panicked".into()));
                        }
                    }
                }
            },
            default(Duration::from_millis(15)) => {}
        }
        if failure.is_some() {
            break;
        }
        if !flush_pending_folds(&mut state, &fold_tx, &shared) {
            failure = Some("pyramid fold workers stopped unexpectedly".into());
            break;
        }

        let saved = shared.saved_tiles.load(Ordering::Acquire);
        if saved != last_saved {
            last_saved = saved;
            last_progress = Instant::now();
        } else if state.produced() == shared.total_tiles
            && matches!(state.decoder_done, Some(Ok(())))
            && last_progress.elapsed() > Duration::from_secs(15)
        {
            failure = Some("timed out waiting for cache writers".into());
            break;
        }

        if state.base_closed
            && state.fold_results_closed
            && state.produced() < shared.total_tiles
            && !shared.control.should_stop()
        {
            // Channels closed while work remains: workers died unexpectedly.
            failure = Some(format!(
                "pipeline stopped after {}/{} tiles",
                state.produced(),
                shared.total_tiles
            ));
            break;
        }
    }

    let success = failure.is_none()
        && !shared.control.should_stop()
        && state.produced() == shared.total_tiles
        && matches!(state.decoder_done, Some(Ok(())))
        && shared.saved_tiles.load(Ordering::Acquire) >= shared.total_tiles;

    if let Some(message) = failure {
        // An intentional cancel/stop is not an error; worker panic guards may
        // already have recorded the real message via control.
        if !shared.control.should_stop() && shared.error().is_none() {
            shared.set_error(message);
        }
    } else if success {
        match shared.cache.mark_complete() {
            Ok(()) => shared.complete.store(true, Ordering::Release),
            Err(e) => shared.set_error(format!("could not finalize cache: {e:#}")),
        }
        shared.refresh_stats();
        shared.notify_now();
        queue.close();
    } else if !shared.control.should_stop() && shared.error().is_none() {
        shared.set_error("pipeline stopped before completing the image".into());
    }

    // Signal all workers to wind down and release channel endpoints.
    shared.shutdown.store(true, Ordering::Release);
    if !success {
        queue.abort();
    } else {
        queue.close();
    }
    drop(fold_tx);
    drop(save_tx);
}

fn flush_pending_folds(
    state: &mut CoordinatorState,
    fold_tx: &Sender<FoldJob>,
    shared: &PipelineShared,
) -> bool {
    while let Some(job) = state.pending_folds.pop_front() {
        match fold_tx.try_send(job) {
            Ok(()) => {
                state.fold_queued_or_in_flight += 1;
            }
            Err(crossbeam_channel::TrySendError::Full(job)) => {
                state.pending_folds.push_front(job);
                break;
            }
            Err(crossbeam_channel::TrySendError::Disconnected(_)) => {
                return shared.control.should_stop() || shared.is_shutting_down();
            }
        }
    }
    true
}

fn handle_tile(
    shared: &Arc<PipelineShared>,
    pyramid: &Pyramid,
    state: &mut CoordinatorState,
    queue: &Arc<EncoderQueue>,
    save_tx: &Sender<SaveItem>,
    tile: RawTile,
) -> bool {
    if shared.control.should_stop() {
        return false;
    }
    if tile.key.level == 0 {
        let (x0, y0, x1, y1) = pyramid.canvas_rect(tile.key);
        if let Ok(mut overview) = shared.overview.lock() {
            overview.add_fullres_tile(x0, y0, x1 - x0, y1 - y0, &tile.pixels);
        }
    }

    // Skip work for tiles already persisted by an earlier interrupted run.
    let already_cached = shared.cache.has(tile.key);
    if !already_cached {
        match pyramid.level(tile.key.level).codec {
            TileCodec::Raw => {
                let save = SaveItem {
                    key: tile.key,
                    payload: tile.pixels.clone(),
                };
                if !send_with_stop(save_tx, save, shared) {
                    return false;
                }
            }
            TileCodec::Jpeg => {
                let task = EncTask {
                    key: tile.key,
                    raw: tile.pixels.clone(),
                };
                if !queue.submit(task, shared) {
                    return false;
                }
            }
        }
    }

    if let Some(job) = state
        .schedule
        .insert(pyramid, tile.key, tile.pixels.clone())
    {
        state.pending_folds.push_back(job);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn real_image_pipeline_memory_builds_complete() {
        // Mirrors the default GUI path (RAM-only full cache) and guards against
        // builds that stall or abort part-way with missing tiles. Kept on its
        // own env var so it is not run concurrently with the other real-image
        // tests (each one decodes the whole source into memory).
        let Ok(path) = std::env::var("GV_TEST_MEMORY_IMAGE") else {
            return;
        };
        let path = PathBuf::from(path);
        let info = decode::inspect(&path).unwrap();
        let pyramid = Pyramid::new(info.width, info.height, 93).unwrap();
        let cache = ImageCache::new_memory(&pyramid);
        let pipeline = Pipeline::start(
            path,
            info.kind,
            pyramid.clone(),
            cache.clone(),
            Box::new(|| {}),
        )
        .unwrap();
        let shared = pipeline.full().expect("full pipeline").shared().clone();
        assert!(!shared.was_already_complete());
        let timeout_s = std::env::var("GV_TEST_TIMEOUT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(180);
        let started = Instant::now();
        while !shared.is_complete() {
            if let Some(error) = shared.error() {
                panic!(
                    "in-memory pipeline error after {:.1}s: {error}",
                    started.elapsed().as_secs_f64()
                );
            }
            assert!(
                started.elapsed() < Duration::from_secs(timeout_s),
                "in-memory pipeline timed out: {:?}",
                shared.status()
            );
            thread::sleep(Duration::from_millis(25));
        }
        assert!(shared.error().is_none());
        assert_eq!(cache.present_tiles(), pyramid.total_tiles);
        assert!(cache.is_memory());
        for (level, lv) in pyramid.levels.iter().enumerate() {
            for (tx, ty) in [(0, 0), (lv.tiles_x - 1, lv.tiles_y - 1)] {
                assert!(
                    cache.has(TileKey::new(level as u32, tx, ty)),
                    "level {level} tile ({tx},{ty}) missing from RAM cache"
                );
            }
        }
        // Every level's coarse corner tile decodes straight from the RAM cache.
        let root = TileKey::new(pyramid.max_level(), 0, 0);
        let rgb = cache.load_tile(root).unwrap().expect("root tile cached");
        let (rw, rh) = pyramid.tile_dims(root);
        assert_eq!(rgb.len(), rw as usize * rh as usize * 3);
    }

    #[test]
    fn real_image_pipeline_builds_and_reuses_cache() {
        let Ok(path) = std::env::var("GV_TEST_IMAGE") else {
            return;
        };
        let path = PathBuf::from(path);
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "gigaviewer-pipeline-test-{}-{nonce}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);

        let (pipeline, cache) = build_pipeline(&path, &root, 0, false, Box::new(|| {})).unwrap();
        let shared = pipeline.full().expect("full pipeline").shared().clone();
        let timeout_s: u64 = std::env::var("GV_TEST_TIMEOUT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(180);
        let started = Instant::now();
        while !shared.is_complete() {
            if let Some(error) = shared.error() {
                panic!(
                    "pipeline error after {:.1}s: {error}",
                    started.elapsed().as_secs_f64()
                );
            }
            assert!(
                started.elapsed() < Duration::from_secs(timeout_s),
                "pipeline timed out: {:?}",
                shared.status()
            );
            thread::sleep(Duration::from_millis(25));
        }
        assert_eq!(cache.present_tiles(), cache.pyramid.total_tiles);
        assert!(shared.error().is_none());
        drop(shared);
        drop(pipeline);
        drop(cache);

        let (reopened, cache2) = build_pipeline(&path, &root, 0, false, Box::new(|| {})).unwrap();
        assert!(reopened.was_already_complete());
        assert_eq!(cache2.present_tiles(), cache2.pyramid.total_tiles);
        drop(reopened);
        let _ = std::fs::remove_dir_all(&root);
    }
}
