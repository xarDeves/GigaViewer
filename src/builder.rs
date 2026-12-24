//! Demand-driven (viewport) tile builder.
//!
//! Instead of eagerly decoding and storing the whole image, the GUI tells the
//! builder exactly which tiles it needs for the settled viewport and guard
//! band at the current display LOD. A background job scans the source and
//! persists only:
//!
//! * the requested tiles at the displayed resolution (JPEG tiles, or raw RGB
//!   when the requested LOD is already a coarse level), and
//! * coarse pyramid levels that fall out of folding completed 2x2 groups.
//!
//! Full-resolution tiles outside the requested area are never assembled,
//! encoded, or written. When the view changes, the job is canceled at the next
//! decoder check and a new job supersedes it; superseded jobs wind down on
//! their own threads while the new job starts immediately.
//!
//! JPEG XL has no public region-decode API, so a JXL job still scans from the
//! top; it stops early as soon as all requested tiles are complete and skips
//! all other output work. JPEG jobs stream scanlines and stop at the last
//! needed row.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, Sender, bounded, select, unbounded};

use crate::assembler::{AssemblerShared, JobControl, RawTile, TileMask};
use crate::cache::{ImageCache, encode_tile_jpeg};
use crate::decode::{self, SourceKind};
use crate::fold::PyramidFolder;
use crate::overview::Overview;
use crate::pyramid::{Pyramid, TileCodec, TileKey};

/// Snapshot of the demand builder's current (or last) job.
#[derive(Clone, Debug, Default)]
pub struct JobStatus {
    pub active: bool,
    pub job_id: u64,
    pub generation: u64,
    pub display_level: u32,
    /// Number of tiles requested by this job.
    pub wanted: u32,
    /// Requested tiles persisted so far.
    pub done: u32,
    /// True when this job is the lower-priority neighbor/guard prefetch.
    pub guard: bool,
    pub elapsed_ms: u64,
    pub bytes_start: u64,
    pub bytes_written: u64,
    pub error: Option<String>,
}

impl JobStatus {
    pub fn fraction(&self) -> f32 {
        if self.wanted == 0 {
            return 0.0;
        }
        (self.done as f32 / self.wanted as f32).clamp(0.0, 1.0)
    }
}

#[derive(Clone)]
struct JobSpec {
    job_id: u64,
    display_level: u32,
    wanted: HashSet<TileKey>,
    needed_l0: Arc<TileMask>,
}

struct Inner {
    path: PathBuf,
    kind: SourceKind,
    pyramid: Pyramid,
    cache: Arc<ImageCache>,
    overview: Arc<Mutex<Overview>>,
    latest_job: Arc<AtomicU64>,
    /// Serializes job id allocation, status replacement and cancellation.
    requests: Mutex<u64>,
    status: Mutex<JobStatus>,
    notify: Box<dyn Fn() + Send + Sync>,
}

/// Handle to the demand builder service. Dropping it cancels any running job.
pub struct DemandBuilder {
    inner: Arc<Inner>,
    spec_tx: Sender<JobSpec>,
}

impl Drop for DemandBuilder {
    fn drop(&mut self) {
        self.cancel();
    }
}

impl DemandBuilder {
    pub fn new(
        path: PathBuf,
        kind: SourceKind,
        pyramid: Pyramid,
        cache: Arc<ImageCache>,
        notify: Box<dyn Fn() + Send + Sync>,
    ) -> Result<Self> {
        let overview = Arc::new(Mutex::new(Overview::new(pyramid.width, pyramid.height)));
        let inner = Arc::new(Inner {
            path,
            kind,
            pyramid,
            cache,
            overview,
            latest_job: Arc::new(AtomicU64::new(0)),
            requests: Mutex::new(0),
            status: Mutex::new(JobStatus::default()),
            notify,
        });
        let (spec_tx, spec_rx) = unbounded::<JobSpec>();
        let coordinator_inner = inner.clone();
        thread::Builder::new()
            .name("gv-builder-coord".into())
            .spawn(move || coordinator_loop(coordinator_inner, spec_rx))
            .context("could not start tile builder coordinator")?;
        Ok(Self { inner, spec_tx })
    }

    pub fn overview(&self) -> &Arc<Mutex<Overview>> {
        &self.inner.overview
    }

    pub fn status(&self) -> JobStatus {
        self.inner.status.lock().unwrap().clone()
    }

    pub fn is_active(&self) -> bool {
        self.inner.status.lock().unwrap().active
    }

    /// Cancels any running job, clears stale status, and invalidates queued
    /// requests. Safe to call on every view change.
    pub fn cancel(&self) {
        let mut request = self.inner.requests.lock().unwrap();
        next_job_id(&self.inner, &mut request);
        let mut status = self.inner.status.lock().unwrap();
        let had_state = status.active || status.error.is_some();
        status.active = false;
        status.error = None;
        drop(status);
        drop(request);
        if had_state {
            (self.inner.notify)();
        }
    }

    /// Requests that the given tiles (all at `display_level`) be produced.
    /// Returns the new job id, or `None` if nothing is missing from the cache
    /// or the request could not be queued.
    pub fn request(
        &self,
        wanted: impl IntoIterator<Item = TileKey>,
        generation: u64,
        display_level: u32,
        guard: bool,
    ) -> Option<u64> {
        let pyramid = &self.inner.pyramid;
        let mut missing: HashSet<TileKey> = HashSet::new();
        for key in wanted {
            if key.level == display_level && pyramid.contains(key) && !self.inner.cache.has(key) {
                missing.insert(key);
            }
        }
        if missing.is_empty() {
            return None;
        }
        let mask = plan_mask(pyramid, &missing, display_level)?;
        let wanted_count = missing.len() as u32;
        let bytes_start = self.inner.cache.data_bytes();

        // Hold the request lock across id allocation, status publication and
        // queueing so a concurrent cancel cannot be reordered into the middle.
        let mut request = self.inner.requests.lock().unwrap();
        let job_id = next_job_id(&self.inner, &mut request);
        {
            let mut status = self.inner.status.lock().unwrap();
            *status = JobStatus {
                active: true,
                job_id,
                generation,
                display_level,
                wanted: wanted_count,
                done: 0,
                guard,
                elapsed_ms: 0,
                bytes_start,
                bytes_written: 0,
                error: None,
            };
        }
        let spec = JobSpec {
            job_id,
            display_level,
            wanted: missing,
            needed_l0: Arc::new(mask),
        };
        if self.spec_tx.send(spec).is_err() {
            let mut status = self.inner.status.lock().unwrap();
            if status.job_id == job_id {
                status.active = false;
                status.error = Some("tile builder coordinator stopped".into());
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

/// Allocates the next job id and publishes it as the latest job. Caller must
/// hold `inner.requests`.
fn next_job_id(inner: &Inner, next: &mut u64) -> u64 {
    *next = next.wrapping_add(1).max(1);
    let id = *next;
    inner.latest_job.store(id, Ordering::Release);
    id
}

/// Computes the full-resolution tile mask needed for a set of target tiles at
/// `display_level`. Returns `None` if no valid target tiles were supplied.
fn plan_mask(pyramid: &Pyramid, wanted: &HashSet<TileKey>, display_level: u32) -> Option<TileMask> {
    let level0 = pyramid.level(0);
    let tiles_x0 = level0.tiles_x as u64;
    let tiles_y0 = level0.tiles_y as u64;
    let mut mask = TileMask::new(level0.tiles_x, level0.tiles_y)?;
    let mut any = false;
    for key in wanted {
        if key.level != display_level || !pyramid.contains(*key) {
            continue;
        }
        let x0 = (key.tx as u64)
            .checked_shl(display_level)
            .unwrap_or(u64::MAX)
            .min(tiles_x0) as u32;
        let x1 = ((key.tx as u64 + 1)
            .checked_shl(display_level)
            .unwrap_or(u64::MAX))
        .min(tiles_x0) as u32;
        let y0 = (key.ty as u64)
            .checked_shl(display_level)
            .unwrap_or(u64::MAX)
            .min(tiles_y0) as u32;
        let y1 = ((key.ty as u64 + 1)
            .checked_shl(display_level)
            .unwrap_or(u64::MAX))
        .min(tiles_y0) as u32;
        for ty in y0..y1 {
            for tx in x0..x1 {
                any |= mask.set(tx, ty);
            }
        }
    }
    any.then_some(mask)
}

fn coordinator_loop(inner: Arc<Inner>, spec_rx: Receiver<JobSpec>) {
    while let Ok(mut spec) = spec_rx.recv() {
        while let Ok(newer) = spec_rx.try_recv() {
            spec = newer;
        }
        if spec.job_id != inner.latest_job.load(Ordering::Acquire) {
            continue;
        }
        let job_inner = inner.clone();
        let fail_inner = inner.clone();
        let job_id = spec.job_id;
        if let Err(e) = thread::Builder::new()
            .name(format!("gv-job-{job_id}"))
            .spawn(move || run_job(job_inner, spec))
        {
            let mut status = fail_inner.status.lock().unwrap();
            if status.job_id == job_id {
                status.active = false;
                status.error = Some(format!("could not start builder job thread: {e}"));
            }
            drop(status);
            (fail_inner.notify)();
        }
    }
}

struct EncTask {
    key: TileKey,
    raw: Arc<Vec<u8>>,
}

struct SaveLite {
    key: TileKey,
    payload: Arc<Vec<u8>>,
}

fn cores() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

struct PanicGuard {
    control: Arc<JobControl>,
    name: &'static str,
}

impl Drop for PanicGuard {
    fn drop(&mut self) {
        if thread::panicking() {
            self.control
                .set_error(format!("{} thread panicked", self.name));
        }
    }
}

struct DecoderDoneGuard(Arc<AtomicBool>);

impl Drop for DecoderDoneGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn run_job(inner: Arc<Inner>, spec: JobSpec) {
    let job_id = spec.job_id;
    let started = Instant::now();
    let control = JobControl::new(job_id, inner.latest_job.clone());
    if let Err(message) = execute_job(&inner, &spec, &control)
        && !control.canceled()
    {
        control.set_error(message);
    }

    let error = control.error();
    let mut status = inner.status.lock().unwrap();
    if status.job_id == job_id {
        status.active = false;
        if !control.canceled() {
            status.error = error;
        }
        status.elapsed_ms = started.elapsed().as_millis() as u64;
        status.bytes_written = inner.cache.data_bytes().saturating_sub(status.bytes_start);
    }
    drop(status);
    (inner.notify)();
}

struct BuilderChannels {
    raw_rx: Receiver<RawTile>,
    save_rx: Receiver<SaveLite>,
    enc_tx: Option<Sender<EncTask>>,
    decoder_done: Arc<AtomicBool>,
}

fn execute_job(
    inner: &Arc<Inner>,
    spec: &JobSpec,
    control: &Arc<JobControl>,
) -> std::result::Result<(), String> {
    let pyramid = inner.pyramid.clone();
    let quality = pyramid.cache_quality;
    let (raw_tx, raw_rx) = bounded::<RawTile>(64);
    let (save_tx, save_rx) = unbounded::<SaveLite>();
    let (enc_tx, enc_rx) = unbounded::<EncTask>();
    let decoder_done = Arc::new(AtomicBool::new(false));

    // Encoder workers: only tiles selected for persistence ever arrive here.
    let encoder_count = (cores() / 4).clamp(2, 6);
    let mut encoder_handles = Vec::with_capacity(encoder_count);
    for i in 0..encoder_count {
        let rx = enc_rx.clone();
        let tx = save_tx.clone();
        let ctrl = control.clone();
        let pyr = pyramid.clone();
        match thread::Builder::new()
            .name(format!("gv-benc-{i}"))
            .spawn(move || encoder_loop(rx, tx, ctrl, pyr, quality))
        {
            Ok(handle) => encoder_handles.push(handle),
            Err(e) => {
                drop(enc_tx);
                drop(enc_rx);
                drop(save_tx);
                drop(save_rx);
                drop(raw_tx);
                drop(raw_rx);
                for handle in encoder_handles {
                    let _ = handle.join();
                }
                return Err(format!("could not start encoder worker: {e}"));
            }
        }
    }
    drop(enc_rx);
    drop(save_tx);

    // Writer thread: ingest raw tiles, fold the live overview and coarse
    // pyramid, and persist only the requested/fallback tiles.
    let channels = BuilderChannels {
        raw_rx,
        save_rx,
        enc_tx: Some(enc_tx),
        decoder_done: decoder_done.clone(),
    };
    let writer_handle = {
        let inner = inner.clone();
        let ctrl = control.clone();
        let pyr = pyramid.clone();
        let spec = spec.clone();
        thread::Builder::new()
            .name("gv-bwriter".into())
            .spawn(move || {
                let _panic = PanicGuard {
                    control: ctrl.clone(),
                    name: "writer",
                };
                writer_loop(inner, ctrl, pyr, channels, spec);
            })
    };
    let writer_handle = match writer_handle {
        Ok(handle) => handle,
        Err(e) => {
            drop(raw_tx);
            drop(decoder_done);
            for handle in encoder_handles {
                let _ = handle.join();
            }
            return Err(format!("could not start writer thread: {e}"));
        }
    };

    // Decoder thread. Moving `raw_tx` into the closure guarantees the raw
    // channel disconnects when decoding ends, even on panic.
    let decoder_handle = {
        let path = inner.path.clone();
        let kind = inner.kind;
        let pyr = pyramid.clone();
        let ctrl = control.clone();
        let done = decoder_done.clone();
        let needed_l0 = spec.needed_l0.clone();
        thread::Builder::new()
            .name("gv-bdecoder".into())
            .spawn(move || {
                let _done = DecoderDoneGuard(done);
                let _panic = PanicGuard {
                    control: ctrl.clone(),
                    name: "decoder",
                };
                let channel_count = match kind {
                    SourceKind::Jpeg => 3,
                    SourceKind::Jxl { has_alpha } => {
                        if has_alpha {
                            4
                        } else {
                            3
                        }
                    }
                };
                let assembler = AssemblerShared::new_with_mask(
                    pyr,
                    channel_count,
                    raw_tx,
                    ctrl.clone(),
                    Some(needed_l0),
                );
                if let Err(e) = decode::decode_source(&path, kind, assembler, ctrl.clone())
                    && !ctrl.canceled()
                    && ctrl.error().is_none()
                {
                    ctrl.set_error(format!("{e:#}"));
                }
            })
    };
    let decoder_handle = match decoder_handle {
        Ok(handle) => handle,
        Err(e) => {
            let message = format!("could not start decoder thread: {e}");
            control.set_error(message.clone());
            // The failed closure dropped its `raw_tx`; mark decoding done so
            // the already-running writer can finish and exit.
            decoder_done.store(true, Ordering::Release);
            drop(decoder_done);
            let _ = writer_handle.join();
            for handle in encoder_handles {
                let _ = handle.join();
            }
            return Err(message);
        }
    };
    drop(decoder_done);

    let decoder_result = decoder_handle.join();
    let writer_result = writer_handle.join();
    let mut encoder_panicked = false;
    for handle in encoder_handles {
        if handle.join().is_err() {
            encoder_panicked = true;
        }
    }
    if decoder_result.is_err() {
        return Err("decoder thread panicked".into());
    }
    if writer_result.is_err() {
        return Err("writer thread panicked".into());
    }
    if encoder_panicked {
        return Err("encoder worker panicked".into());
    }
    Ok(())
}

fn encoder_loop(
    rx: Receiver<EncTask>,
    tx: Sender<SaveLite>,
    control: Arc<JobControl>,
    pyramid: Pyramid,
    quality: u8,
) {
    let _panic = PanicGuard {
        control: control.clone(),
        name: "encoder",
    };
    while let Ok(task) = rx.recv() {
        if control.canceled() {
            continue;
        }
        let (w, h) = pyramid.tile_dims(task.key);
        match encode_tile_jpeg(&task.raw, w, h, quality) {
            Ok(jpeg) => {
                let save = SaveLite {
                    key: task.key,
                    payload: Arc::new(jpeg),
                };
                if tx.send(save).is_err() {
                    break;
                }
            }
            Err(e) => control.set_error(format!("encoding tile {:?}: {e:#}", task.key)),
        }
    }
}

struct WriterState {
    inner: Arc<Inner>,
    control: Arc<JobControl>,
    pyramid: Pyramid,
    wanted: HashSet<TileKey>,
    target_level: u32,
    target_total: u32,
    folder: PyramidFolder,
    built_buf: Vec<(TileKey, Arc<Vec<u8>>)>,
    satisfied: HashSet<TileKey>,
    targets_done: u32,
    enc_tx: Option<Sender<EncTask>>,
    started: Instant,
    last_notify: Instant,
    stop_signaled: bool,
}

fn writer_loop(
    inner: Arc<Inner>,
    control: Arc<JobControl>,
    pyramid: Pyramid,
    channels: BuilderChannels,
    spec: JobSpec,
) {
    let started = Instant::now();
    let target_total = spec.wanted.len() as u32;
    let folder = PyramidFolder::new(&pyramid);
    let BuilderChannels {
        raw_rx,
        save_rx,
        enc_tx,
        decoder_done,
    } = channels;
    let mut ws = WriterState {
        inner,
        control,
        pyramid,
        wanted: spec.wanted,
        target_level: spec.display_level,
        target_total,
        folder,
        built_buf: Vec::new(),
        satisfied: HashSet::new(),
        targets_done: 0,
        enc_tx,
        started,
        last_notify: Instant::now(),
        stop_signaled: false,
    };

    let mut raw_open = true;
    let mut fatal = false;
    let mut encoders_lost = false;
    loop {
        if fatal || encoders_lost {
            break;
        }
        if decoder_done.load(Ordering::Acquire) && !raw_open {
            break;
        }
        if raw_open {
            select! {
                recv(raw_rx) -> msg => match msg {
                    Ok(tile) => ws.process_raw(tile),
                    Err(_) => raw_open = false,
                },
                recv(save_rx) -> msg => match msg {
                    Ok(save) => ws.process_save(save),
                    Err(_) => encoders_lost = true,
                },
                default(Duration::from_millis(12)) => {}
            }
        } else {
            select! {
                recv(save_rx) -> msg => match msg {
                    Ok(save) => ws.process_save(save),
                    Err(_) => encoders_lost = true,
                },
                default(Duration::from_millis(4)) => {}
            }
        }
        if ws.control.error().is_some() {
            fatal = true;
        }
        ws.tick();
    }

    if encoders_lost && !ws.control.canceled() && ws.control.error().is_none() {
        ws.fail("encoder workers stopped unexpectedly".into());
    }
    // Close the encoder queue; workers finish queued tasks (unless canceled)
    // and exit, which disconnects `save_rx`.
    drop(ws.enc_tx.take());
    if !fatal && !encoders_lost {
        while let Ok(save) = save_rx.recv() {
            ws.process_save(save);
            ws.tick();
        }
    }
    ws.finish();
}

impl WriterState {
    fn fail(&mut self, message: String) {
        self.control.set_error(message);
    }

    fn tick(&mut self) {
        if self.last_notify.elapsed() >= Duration::from_millis(55) {
            self.last_notify = Instant::now();
            self.publish_status();
            (self.inner.notify)();
        }
    }

    fn publish_status(&mut self) {
        let mut status = self.inner.status.lock().unwrap();
        if status.job_id == self.control.job_id {
            status.done = self.targets_done;
            status.elapsed_ms = self.started.elapsed().as_millis() as u64;
            status.bytes_written = self
                .inner
                .cache
                .data_bytes()
                .saturating_sub(status.bytes_start);
            if self.control.canceled() && status.active {
                status.active = false;
            }
        }
    }

    fn maybe_signal_done(&mut self) {
        if self.targets_done >= self.target_total && !self.stop_signaled {
            self.stop_signaled = true;
            if !self.control.canceled() {
                self.control.request_stop();
            }
            self.publish_status();
            (self.inner.notify)();
        }
    }

    fn mark_target(&mut self, key: TileKey) {
        if key.level == self.target_level
            && self.wanted.contains(&key)
            && self.satisfied.insert(key)
        {
            self.targets_done += 1;
            self.maybe_signal_done();
        }
    }

    fn handle_built(&mut self, key: TileKey, raw: Arc<Vec<u8>>) {
        if self.control.canceled() || self.control.error().is_some() {
            return;
        }
        let codec = self.pyramid.level(key.level).codec;
        let is_target = key.level == self.target_level && self.wanted.contains(&key);
        match codec {
            TileCodec::Raw => {
                if key.level >= self.pyramid.raw_from_level
                    && let Err(e) = self
                        .inner
                        .cache
                        .append_and_publish(key, &raw, TileCodec::Raw)
                {
                    self.fail(format!("cache write failed for tile {:?}: {e:#}", key));
                    return;
                }
                if is_target {
                    self.mark_target(key);
                }
            }
            TileCodec::Jpeg => {
                // Persist requested target tiles and, as a progressive fallback
                // hierarchy, coarser levels that complete while folding the
                // pyramid from already-finished target tiles.
                let save_fallback =
                    key.level > self.target_level && key.level < self.pyramid.raw_from_level;
                if is_target || save_fallback {
                    let Some(tx) = self.enc_tx.as_ref() else {
                        self.fail("encoder workers stopped unexpectedly".into());
                        return;
                    };
                    if tx.send(EncTask { key, raw }).is_err() {
                        self.fail("encoder workers stopped unexpectedly".into());
                    }
                }
            }
        }
    }

    fn process_save(&mut self, save: SaveLite) {
        if self.control.canceled() || self.control.error().is_some() {
            return;
        }
        if let Err(e) =
            self.inner
                .cache
                .append_and_publish(save.key, &save.payload, TileCodec::Jpeg)
        {
            self.fail(format!("cache write failed for tile {:?}: {e:#}", save.key));
            return;
        }
        self.mark_target(save.key);
    }

    fn process_raw(&mut self, tile: RawTile) {
        if self.control.canceled() || self.control.error().is_some() {
            return;
        }
        debug_assert_eq!(tile.key.level, 0);
        let (x0, y0, x1, y1) = self.pyramid.canvas_rect(tile.key);
        if let Ok(mut overview) = self.inner.overview.lock() {
            overview.add_fullres_tile(x0, y0, x1 - x0, y1 - y0, &tile.pixels);
        }

        // Persist the full-resolution tile if it is itself a target and fold
        // all newly completed parents, persisting those according to policy.
        self.handle_built(tile.key, tile.pixels.clone());
        if self.control.error().is_some() {
            return;
        }
        self.folder
            .insert_and_fold(&self.pyramid, tile.key, tile.pixels, &mut self.built_buf);
        for index in 0..self.built_buf.len() {
            let (key, raw) = (self.built_buf[index].0, self.built_buf[index].1.clone());
            self.handle_built(key, raw);
            if self.control.error().is_some() {
                break;
            }
        }
        self.built_buf.clear();
        self.maybe_signal_done();
    }

    fn finish(&mut self) {
        if !self.control.canceled()
            && self.control.error().is_none()
            && self.targets_done < self.target_total
        {
            self.fail(format!(
                "rendering ended with {}/{} tiles complete",
                self.targets_done, self.target_total
            ));
        }
        self.publish_status();
        (self.inner.notify)();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::CacheSpec;
    use std::path::Path;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_root(tag: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "gigaviewer-demand-{tag}-{}-{nonce}",
            std::process::id()
        ))
    }

    #[test]
    fn plan_mask_covers_descendants() {
        // 1024x1024 image: 4x4 level-0 tiles, 2x2 level-1 tiles.
        let pyramid = Pyramid::new(1024, 1024, 93).unwrap();
        let mut wanted = HashSet::new();
        wanted.insert(TileKey::new(1, 0, 0));
        let mask = plan_mask(&pyramid, &wanted, 1).unwrap();
        assert!(mask.contains(0, 0));
        assert!(mask.contains(1, 1));
        assert!(!mask.contains(2, 0));
        assert!(!mask.contains(0, 2));

        // Adding a second level-1 target extends the union by its descendants.
        wanted.insert(TileKey::new(1, 1, 0));
        let mask = plan_mask(&pyramid, &wanted, 1).unwrap();
        assert!(mask.contains(2, 1));
        assert!(!mask.contains(2, 2));

        // Targets at another level are ignored by the mask planner.
        let wrong_level: HashSet<TileKey> = [TileKey::new(2, 0, 0)].into_iter().collect();
        assert!(plan_mask(&pyramid, &wrong_level, 1).is_none());
    }

    #[test]
    fn status_fraction_is_bounded() {
        let status = JobStatus {
            wanted: 4,
            done: 2,
            ..Default::default()
        };
        assert!((status.fraction() - 0.5).abs() < 1e-6);
        assert_eq!(JobStatus::default().fraction(), 0.0);
    }

    #[test]
    fn demand_job_creates_requested_tiles() {
        let Ok(path) = std::env::var("GV_TEST_IMAGE") else {
            return;
        };
        let path = PathBuf::from(path);
        let info = decode::inspect(&path).unwrap();
        let pyramid =
            Pyramid::new(info.width, info.height, crate::pyramid::CACHE_JPEG_QUALITY).unwrap();
        let root = temp_root("job");
        let _ = std::fs::remove_dir_all(&root);
        let spec = CacheSpec::for_source(&path, &pyramid).unwrap();
        let cache = ImageCache::open_or_create(&root, spec, false).unwrap();
        let builder = DemandBuilder::new(
            path,
            info.kind,
            pyramid.clone(),
            cache.clone(),
            Box::new(|| {}),
        )
        .unwrap();

        // Request every tile at the coarsest level whose image fits in one tile,
        // or a specific rectangle via GV_TEST_TILES="level,tx0,ty0,tx1,ty1".
        let (level, wanted): (u32, Vec<TileKey>) = if let Ok(spec) = std::env::var("GV_TEST_TILES")
        {
            let parts: Vec<u32> = spec.split(',').map(|p| p.trim().parse().unwrap()).collect();
            assert_eq!(parts.len(), 5, "GV_TEST_TILES=level,tx0,ty0,tx1,ty1");
            let (level, x0, y0, x1, y1) = (parts[0], parts[1], parts[2], parts[3], parts[4]);
            let mut keys = Vec::new();
            for ty in y0..=y1 {
                for tx in x0..=x1 {
                    let key = TileKey::new(level, tx, ty);
                    if pyramid.contains(key) {
                        keys.push(key);
                    }
                }
            }
            (level, keys)
        } else {
            let level = pyramid
                .levels
                .iter()
                .position(|lv| lv.tiles_x <= 2 && lv.tiles_y <= 2)
                .unwrap() as u32;
            let lv = pyramid.level(level);
            let mut keys = Vec::new();
            for ty in 0..lv.tiles_y {
                for tx in 0..lv.tiles_x {
                    keys.push(TileKey::new(level, tx, ty));
                }
            }
            (level, keys)
        };
        let expected = wanted.len();
        let id = builder
            .request(wanted.clone(), 1, level, false)
            .expect("request accepted");
        assert!(id > 0);
        let timeout_s: u64 = std::env::var("GV_TEST_TIMEOUT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(60);
        let started = Instant::now();
        loop {
            let status = builder.status();
            if !status.active {
                assert!(status.error.is_none(), "job error: {:?}", status.error);
                break;
            }
            assert!(
                started.elapsed() < Duration::from_secs(timeout_s),
                "demand job timed out: {status:?}"
            );
            thread::sleep(Duration::from_millis(20));
        }
        let present = wanted.iter().filter(|key| cache.has(**key)).count();
        assert_eq!(present, expected);
        assert!(cache.data_bytes() > 0);
        // A second request for the same tiles is a no-op because all are cached.
        assert!(builder.request(wanted, 2, level, false).is_none());
        drop(builder);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn request_rejects_wrong_level_and_missing_files_do_not_panic() {
        let pyramid = Pyramid::new(300, 300, 93).unwrap();
        // No cache is needed to verify planning rejects wrong-level targets;
        // construct a cache in a temp dir for the public request path.
        let root = temp_root("reject");
        let spec = CacheSpec {
            width: 300,
            height: 300,
            pyramid: pyramid.clone(),
            source_size: 0,
            source_mtime_ns: 0,
            source_hash: 1,
            stem: "reject".into(),
        };
        let cache = ImageCache::open_or_create(&root, spec, false).unwrap();
        let builder = DemandBuilder::new(
            Path::new("unused.jpg").to_path_buf(),
            SourceKind::Jpeg,
            pyramid,
            cache,
            Box::new(|| {}),
        )
        .unwrap();
        // Level 1 target passed with display_level 0 must be ignored.
        assert!(
            builder
                .request([TileKey::new(1, 0, 0)], 1, 0, false)
                .is_none()
        );
        assert!(
            builder
                .request([TileKey::new(0, 99, 99)], 1, 0, false)
                .is_none()
        );
        drop(builder);
        let _ = std::fs::remove_dir_all(&root);
    }
}
