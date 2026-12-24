//! Eager full-cache build pipeline (`--build-cache`).
//!
//! A source decoder emits full-resolution RGB tiles. Encoder workers persist
//! fine levels as JPEG (raw RGB for coarse levels), while a single writer adds
//! tiles to the cache, folds the live overview, and builds the coarse mip
//! levels from completed 2x2 tile groups.
//!
//! The GUI uses the demand-driven [`crate::builder::DemandBuilder`] instead;
//! both share the streaming assembler and pyramid folder.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, bounded, unbounded};

use crate::assembler::{AssemblerShared, JobControl, RawTile};
use crate::cache::{CacheSpec, ImageCache, encode_tile_jpeg, prune_cache_root};
use crate::decode::{self, SourceKind};
use crate::fold::PyramidFolder;
use crate::overview::Overview;
use crate::pyramid::{CACHE_JPEG_QUALITY, Pyramid, TileCodec, TileKey};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TileOrigin {
    /// A full-resolution tile produced directly by the source decoder.
    Stream,
    /// A coarser tile constructed by the pyramid folder.
    Pyramid,
}

struct SaveJob {
    key: TileKey,
    payload: Arc<Vec<u8>>,
    raw: Arc<Vec<u8>>,
    origin: TileOrigin,
}

pub struct PipelineShared {
    pub pyramid: Pyramid,
    pub cache: Arc<ImageCache>,
    pub overview: Mutex<Overview>,
    pub control: Arc<JobControl>,
    complete: AtomicBool,
    /// Decoder outcome: 0 = running, 1 = finished successfully, 2 = failed.
    decode_state: AtomicU8,
    /// Tiles processed in this run (for progress display).
    pub saved_tiles: AtomicU32,
    pub total_tiles: u32,
    pub base_tiles_total: u32,
    pub base_tiles_saved: AtomicU32,
    pub bytes_written: AtomicU64,
    started_at: Instant,
    pub elapsed_ms: AtomicU64,
    notify: Box<dyn Fn() + Send + Sync>,
    was_already_complete: bool,
}

impl PipelineShared {
    pub fn is_complete(&self) -> bool {
        self.complete.load(Ordering::Acquire)
    }

    pub fn was_already_complete(&self) -> bool {
        self.was_already_complete
    }

    pub fn error(&self) -> Option<String> {
        self.control.error()
    }

    pub fn set_error(&self, message: String) {
        self.control.set_error(message);
        (self.notify)();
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

    fn refresh_stats(&self) {
        self.bytes_written
            .store(self.cache.data_bytes(), Ordering::Relaxed);
        self.elapsed_ms.store(
            self.started_at.elapsed().as_millis() as u64,
            Ordering::Relaxed,
        );
    }
}

pub struct Pipeline;

impl Pipeline {
    /// Starts a full background build unless the cache is already complete.
    pub fn start(
        source_path: PathBuf,
        kind: SourceKind,
        pyramid: Pyramid,
        cache: Arc<ImageCache>,
        notify: Box<dyn Fn() + Send + Sync>,
    ) -> Result<Arc<PipelineShared>> {
        let already_complete = cache.is_complete();
        let base_tiles_total = pyramid.level(0).tiles_x * pyramid.level(0).tiles_y;
        let shared = Arc::new(PipelineShared {
            pyramid: pyramid.clone(),
            cache: cache.clone(),
            overview: Mutex::new(Overview::new(pyramid.width, pyramid.height)),
            control: JobControl::standalone(1),
            complete: AtomicBool::new(already_complete),
            decode_state: AtomicU8::new(if already_complete { 1 } else { 0 }),
            saved_tiles: AtomicU32::new(if already_complete {
                pyramid.total_tiles
            } else {
                0
            }),
            total_tiles: pyramid.total_tiles,
            base_tiles_total,
            base_tiles_saved: AtomicU32::new(if already_complete {
                base_tiles_total
            } else {
                0
            }),
            bytes_written: AtomicU64::new(cache.data_bytes()),
            started_at: Instant::now(),
            elapsed_ms: AtomicU64::new(0),
            notify,
            was_already_complete: already_complete,
        });
        if already_complete {
            return Ok(shared);
        }
        spawn_build(source_path, kind, pyramid, shared.clone())?;
        Ok(shared)
    }
}

/// Builds a complete eager cache for `source_path`, then returns the running
/// (or already complete) pipeline handle.
pub fn build_pipeline(
    source_path: &Path,
    cache_root: &Path,
    cache_budget_mb: u64,
    force_rebuild: bool,
    notify: Box<dyn Fn() + Send + Sync>,
) -> Result<(Arc<PipelineShared>, Arc<ImageCache>)> {
    let info = decode::inspect(source_path)?;
    let pyramid = Pyramid::new(info.width, info.height, CACHE_JPEG_QUALITY)?;
    let spec = CacheSpec::for_source(source_path, &pyramid)?;
    let cache = ImageCache::open_or_create(cache_root, spec, force_rebuild)?;
    if cache_budget_mb > 0 {
        prune_cache_root(
            cache_root,
            &cache.dir,
            cache_budget_mb.saturating_mul(1024 * 1024),
        );
    }
    Pipeline::start(
        source_path.to_path_buf(),
        info.kind,
        pyramid.clone(),
        cache.clone(),
        notify,
    )
    .map(|shared| (shared, cache))
}

fn cores() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

fn spawn_named(
    name: String,
    f: impl FnOnce() + Send + 'static,
) -> std::io::Result<thread::JoinHandle<()>> {
    thread::Builder::new().name(name).spawn(f)
}

fn spawn_build(
    source_path: PathBuf,
    kind: SourceKind,
    pyramid: Pyramid,
    shared: Arc<PipelineShared>,
) -> Result<()> {
    let quality = pyramid.cache_quality;
    let (stream_tx, stream_rx) = bounded::<RawTile>(64);
    let (parent_tx, parent_rx) = unbounded::<RawTile>();
    let (writer_tx, writer_rx) = bounded::<SaveJob>(1024);

    let stream_encoders = (cores() / 4).clamp(2, 6);
    let parent_encoders = (cores() / 10).clamp(1, 3);
    let mut encoder_handles = Vec::new();

    // Spawn order matters for cleanup: encoder pools first, then the decoder,
    // and the writer last (it owns `parent_tx`, which closes the parent pool).
    for i in 0..stream_encoders {
        let rx = stream_rx.clone();
        let tx = writer_tx.clone();
        let shared = shared.clone();
        let pyr = pyramid.clone();
        match spawn_named(format!("gv-enc-{i}"), move || {
            let _panic = ThreadPanicGuard {
                shared: shared.clone(),
                name: "cache encoder",
            };
            encoder_loop(rx, tx, pyr, quality, shared, TileOrigin::Stream)
        }) {
            Ok(handle) => encoder_handles.push(handle),
            Err(e) => {
                drop((
                    stream_tx, parent_tx, writer_tx, stream_rx, parent_rx, writer_rx,
                ));
                for handle in encoder_handles {
                    let _ = handle.join();
                }
                return Err(e).context("could not start cache encoder worker");
            }
        }
    }

    let decoder_handle = {
        let shared = shared.clone();
        let pyr = pyramid.clone();
        let decode_stream_tx = stream_tx.clone();
        match spawn_named("gv-decoder".into(), move || {
            let guard = DecodeStateGuard {
                shared: shared.clone(),
            };
            let _panic = ThreadPanicGuard {
                shared: shared.clone(),
                name: "decoder",
            };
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
            let control = shared.control.clone();
            let assembler = AssemblerShared::new(pyr, channels, decode_stream_tx, control.clone());
            let state = match decode::decode_source(&source_path, kind, assembler, control) {
                Ok(()) if shared.error().is_none() => 1,
                Ok(()) => 2,
                Err(e) => {
                    shared.set_error(format!("{e:#}"));
                    2
                }
            };
            shared.decode_state.store(state, Ordering::Release);
            drop(guard);
        }) {
            Ok(handle) => handle,
            Err(e) => {
                drop((
                    stream_tx, parent_tx, writer_tx, stream_rx, parent_rx, writer_rx,
                ));
                for handle in encoder_handles {
                    let _ = handle.join();
                }
                return Err(e).context("could not start source decoder thread");
            }
        }
    };

    for i in 0..parent_encoders {
        let rx = parent_rx.clone();
        let tx = writer_tx.clone();
        let worker_shared = shared.clone();
        let pyr = pyramid.clone();
        match spawn_named(format!("gv-penc-{i}"), move || {
            let _panic = ThreadPanicGuard {
                shared: worker_shared.clone(),
                name: "pyramid encoder",
            };
            encoder_loop(rx, tx, pyr, quality, worker_shared, TileOrigin::Pyramid)
        }) {
            Ok(handle) => encoder_handles.push(handle),
            Err(e) => {
                shared.control.request_stop();
                drop((
                    stream_tx, parent_tx, writer_tx, stream_rx, parent_rx, writer_rx,
                ));
                let _ = decoder_handle.join();
                for handle in encoder_handles {
                    let _ = handle.join();
                }
                return Err(e).context("could not start pyramid encoder worker");
            }
        }
    }
    drop(stream_rx);
    drop(parent_rx);

    let writer_handle = {
        let worker_shared = shared.clone();
        let pyr = pyramid.clone();
        match spawn_named("gv-writer".into(), move || {
            let _panic = ThreadPanicGuard {
                shared: worker_shared.clone(),
                name: "writer",
            };
            writer_loop(writer_rx, worker_shared, pyr, parent_tx)
        }) {
            Ok(handle) => handle,
            Err(e) => {
                shared.control.request_stop();
                drop((stream_tx, writer_tx));
                let _ = decoder_handle.join();
                for handle in encoder_handles {
                    let _ = handle.join();
                }
                return Err(e).context("could not start cache writer thread");
            }
        }
    };
    drop((stream_tx, writer_tx));
    drop((decoder_handle, writer_handle, encoder_handles));
    Ok(())
}

/// Marks a panicking decoder as failed so the writer cannot wait forever.
struct ThreadPanicGuard {
    shared: Arc<PipelineShared>,
    name: &'static str,
}

impl Drop for ThreadPanicGuard {
    fn drop(&mut self) {
        if thread::panicking() {
            self.shared
                .set_error(format!("{} thread panicked", self.name));
        }
    }
}

struct DecodeStateGuard {
    shared: Arc<PipelineShared>,
}

impl Drop for DecodeStateGuard {
    fn drop(&mut self) {
        if self.shared.decode_state.load(Ordering::Acquire) == 0 {
            self.shared
                .set_error("decoder thread stopped before completing".into());
            self.shared.decode_state.store(2, Ordering::Release);
        }
    }
}

fn encoder_loop(
    rx: Receiver<RawTile>,
    tx: Sender<SaveJob>,
    pyramid: Pyramid,
    quality: u8,
    shared: Arc<PipelineShared>,
    origin: TileOrigin,
) {
    while let Ok(tile) = rx.recv() {
        if shared.error().is_some() {
            continue;
        }
        let (w, h) = pyramid.tile_dims(tile.key);
        let payload: Arc<Vec<u8>> = match pyramid.level(tile.key.level).codec {
            TileCodec::Raw => tile.pixels.clone(),
            TileCodec::Jpeg => match encode_tile_jpeg(&tile.pixels, w, h, quality) {
                Ok(jpeg) => Arc::new(jpeg),
                Err(e) => {
                    shared.set_error(format!("encoding tile {:?}: {e:#}", tile.key));
                    continue;
                }
            },
        };
        let job = SaveJob {
            key: tile.key,
            payload,
            raw: tile.pixels,
            origin,
        };
        if tx.send(job).is_err() {
            break;
        }
    }
}

fn writer_loop(
    rx: Receiver<SaveJob>,
    shared: Arc<PipelineShared>,
    pyramid: Pyramid,
    parent_tx: Sender<RawTile>,
) {
    let mut folder = PyramidFolder::new(&pyramid);
    let mut built_parents = Vec::new();
    let mut processed: u32 = 0;
    let mut last_notify = Instant::now();

    loop {
        if shared.error().is_some() {
            break;
        }
        let job = match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(job) => job,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        if job.origin == TileOrigin::Stream {
            debug_assert_eq!(job.key.level, 0);
            let (x0, y0, x1, y1) = pyramid.canvas_rect(job.key);
            shared
                .overview
                .lock()
                .unwrap()
                .add_fullres_tile(x0, y0, x1 - x0, y1 - y0, &job.raw);
            folder.insert_and_fold(&pyramid, job.key, job.raw.clone(), &mut built_parents);
            let send_failed = built_parents.iter().any(|(key, pixels)| {
                parent_tx
                    .send(RawTile {
                        key: *key,
                        pixels: pixels.clone(),
                    })
                    .is_err()
            });
            if send_failed {
                shared.set_error("pyramid encoder pool stopped unexpectedly".into());
                break;
            }
        }

        let expected_codec = pyramid.level(job.key.level).codec;
        match shared
            .cache
            .append_and_publish(job.key, &job.payload, expected_codec)
        {
            Ok(_) => {}
            Err(e) => {
                shared.set_error(format!("cache write failed for tile {:?}: {e:#}", job.key));
                break;
            }
        }
        processed += 1;
        shared.saved_tiles.store(processed, Ordering::Relaxed);
        if job.key.level == 0 {
            shared.base_tiles_saved.fetch_add(1, Ordering::Relaxed);
        }
        shared.refresh_stats();
        if processed >= pyramid.total_tiles {
            break;
        }
        if last_notify.elapsed() >= Duration::from_millis(60) {
            last_notify = Instant::now();
            (shared.notify)();
        }
    }

    // The decoder thread may still be finishing its post-scan checks after
    // emitting the last tile. Only mark the cache complete once it succeeded.
    if shared.error().is_none() && processed >= pyramid.total_tiles {
        while shared.decode_state.load(Ordering::Acquire) == 0 && shared.error().is_none() {
            thread::sleep(Duration::from_millis(2));
        }
        if shared.error().is_none() && shared.decode_state.load(Ordering::Acquire) != 1 {
            shared.set_error("decoder did not finish successfully".into());
        }
    }

    if shared.error().is_none() {
        if processed >= pyramid.total_tiles {
            match shared.cache.mark_complete() {
                Ok(()) => shared.complete.store(true, Ordering::Release),
                Err(e) => shared.set_error(format!("could not finalize cache: {e:#}")),
            }
        } else if !shared.control.should_stop() {
            shared.set_error("build pipeline stopped before all tiles were produced".into());
        }
    }
    shared.refresh_stats();
    (shared.notify)();
}
