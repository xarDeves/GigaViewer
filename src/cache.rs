//! Tile cache with in-memory and persistent disk backends.
//!
//! The default backend is in-memory: the whole tile pyramid is held in RAM for
//! the current image session and freed when the image closes. No cache files
//! are created on disk in that mode.
//!
//! Disk caches live in `<cache_root>/<name>-<fingerprint>-q<quality>/`:
//!
//! * `index.bin` - a 256-byte header followed by one fixed 16-byte slot per tile
//!   (all pyramid levels, row-major per level). A slot stores the payload's
//!   byte offset/length in `tiles.dat` and its codec. Within one process slots
//!   are published with a release store of the offset, so readers can consume
//!   tiles as soon as they are written.
//! * `tiles.dat` - append-only, 8-byte aligned payload records. Fine levels are
//!   stored as 4:4:4 JPEG tiles; coarse levels are raw RGB for instant loading.
//!
//! A persistent disk cache survives restarts and an interrupted build resumes
//! by filling missing slots. A session-only disk cache (used when "retain disk
//! cache after closing" is off) lives in a `~session-...` directory and is
//! deleted when the image closes. An OS advisory lock (`lock`) keeps two
//! processes from racing on the same directory; the second uses a private
//! session directory instead.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use memmap2::MmapMut;

use crate::pyramid::{Pyramid, TILE, TileCodec, TileKey};

const INDEX_MAGIC: &[u8; 8] = b"GVIDX001";
const INDEX_HEADER_LEN: u64 = 256;
const INDEX_VERSION: u32 = 1;
const DATA_START: u64 = 4096;
const ENTRY_BYTES: u64 = 16;
const MAX_TILE_BYTES: u32 = 32 * 1024 * 1024;
const SESSION_PREFIX: &str = "~session-";
/// Allocation granularity for the in-memory cache store. Chunks never move,
/// so appending never reallocates or copies the whole cache, and at most one
/// partially filled chunk is unused at the tail.
const MEM_CHUNK_SIZE: usize = 8 << 20;
/// Bounds for the bounded sparse in-memory cache used by the on-demand path.
pub const MIN_SPARSE_CACHE_MB: u64 = 64;
pub const MAX_SPARSE_CACHE_MB: u64 = 65_536;

// Header field offsets.
const OFF_VERSION: u64 = 8;
const OFF_TILE_SIZE: u64 = 12;
const OFF_WIDTH: u64 = 16;
const OFF_HEIGHT: u64 = 20;
const OFF_LEVEL_COUNT: u64 = 24;
const OFF_RAW_FROM: u64 = 28;
const OFF_ENTRY_COUNT: u64 = 32;
const OFF_DATA_START: u64 = 40;
const OFF_SOURCE_SIZE: u64 = 48;
const OFF_SOURCE_MTIME: u64 = 56;
const OFF_SOURCE_HASH: u64 = 64;
const OFF_FLAGS: u64 = 72;
const OFF_QUALITY: u64 = 80;
const FLAG_COMPLETE: u64 = 1;

/// Information that ties a cache directory to a specific source file.
#[derive(Clone, Debug)]
pub struct CacheSpec {
    pub width: u32,
    pub height: u32,
    pub pyramid: Pyramid,
    pub source_size: u64,
    pub source_mtime_ns: u64,
    pub source_hash: u64,
    pub stem: String,
}

impl CacheSpec {
    pub fn for_source(path: &Path, pyramid: &Pyramid) -> Result<Self> {
        let canonical =
            fs::canonicalize(path).with_context(|| format!("cannot resolve {}", path.display()))?;
        let meta = fs::metadata(&canonical)
            .with_context(|| format!("cannot stat {}", canonical.display()))?;
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let size = meta.len();
        let path_str = canonical.to_string_lossy();
        let mut h = fnv1a(0xcbf2_9ce4_8422_2325, path_str.as_bytes());
        h = fnv_u64(h, size);
        h = fnv_u64(h, mtime_ns);
        let stem = sanitize_stem(
            canonical
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("image"),
        );
        Ok(Self {
            width: pyramid.width,
            height: pyramid.height,
            pyramid: pyramid.clone(),
            source_size: size,
            source_mtime_ns: mtime_ns,
            source_hash: h,
            stem,
        })
    }

    pub fn dir_name(&self) -> String {
        format!(
            "{}-{:016x}-q{}",
            self.stem, self.source_hash, self.pyramid.cache_quality
        )
    }
}

fn fnv1a(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

fn fnv_u64(hash: u64, value: u64) -> u64 {
    fnv1a(hash, &value.to_le_bytes())
}

fn sanitize_stem(s: &str) -> String {
    let mut out: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .take(32)
        .collect();
    if out.is_empty() {
        out.push_str("image");
    }
    out
}

/// Fixed 16-byte index slot, laid out directly over the memory-mapped index
/// file (or an owned slice in memory mode). Publishing the offset with a
/// release store makes the payload visible to readers without a separate
/// index write syscall.
#[repr(C)]
struct IndexSlot {
    offset: AtomicU64,
    len: AtomicU32,
    codec: AtomicU32,
}

impl IndexSlot {
    fn new() -> Self {
        Self {
            offset: AtomicU64::new(0),
            len: AtomicU32::new(0),
            codec: AtomicU32::new(0),
        }
    }
}

/// Descriptor for a tile payload appended to the cache.
pub struct BatchItem<'a> {
    pub key: TileKey,
    pub payload: &'a [u8],
    pub codec: TileCodec,
}

struct DiskFiles {
    // Drop order matters: unmap/close the data/index handles before releasing
    // the OS lock, so another process cannot take ownership while old handles
    // or writable mappings are still alive.
    index_mmap: MmapMut,
    index_file: File,
    data_file: File,
    // Held open (and OS-locked) for the lifetime of the cache; dropped last.
    _lock_file: Arc<File>,
}

struct DiskStore {
    dir: PathBuf,
    files: Option<DiskFiles>,
    purge_on_drop: bool,
}

impl DiskStore {
    fn files(&self) -> &DiskFiles {
        self.files
            .as_ref()
            .expect("disk cache files are live until drop")
    }
}

impl Drop for DiskStore {
    fn drop(&mut self) {
        // Unmap and close the lock/index/data handles before removing the
        // directory; Windows refuses to delete open or mapped files.
        self.files.take();
        if self.purge_on_drop {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }
}

struct MemStore {
    slots: Box<[IndexSlot]>,
    /// Fixed-size payload chunks. Logical offsets match the disk layout
    /// (starting at `DATA_START`), so physical offset = logical - `DATA_START`.
    chunks: RwLock<Vec<Box<[u8]>>>,
}

struct SparseEntry {
    data: Arc<Vec<u8>>,
    codec: TileCodec,
    last_used: u64,
    /// Rough LF-preview tile waiting to be replaced by a final decode.
    provisional: bool,
    /// Content revision, bumped whenever this tile's payload changes. Reads
    /// that refresh LRU recency do not change it, so a loader can detect a
    /// payload refined or evicted while its load was in flight.
    revision: u64,
}

/// One loaded tile payload together with its content state.
#[derive(Clone)]
pub struct LoadedTile {
    pub rgb: Arc<Vec<u8>>,
    pub revision: u64,
    pub provisional: bool,
}

/// Result of publishing one owned tile payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublishOutcome {
    Published,
    /// A final tile replaced an earlier provisional preview tile.
    Refined,
    AlreadyPresent,
    /// The payload was invalid for the cache budget or could not be stored.
    Rejected,
    /// The sparse job that produced the tile is no longer active.
    StaleJob,
}

/// One shared tile payload ready to publish without copying.
pub struct OwnedBatchItem {
    pub key: TileKey,
    pub payload: Arc<Vec<u8>>,
    pub codec: TileCodec,
}

/// Missing tiles computed atomically while installing sparse job protection.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SparseJobPlan {
    pub required_missing: Vec<TileKey>,
    pub guard_missing: Vec<TileKey>,
}

struct SparseState {
    entries: HashMap<u32, SparseEntry>,
    bytes: u64,
    tick: u64,
    /// Monotonic counter used for sparse tile content revisions.
    next_revision: u64,
    /// Tile ids of the currently active sparse viewport job; eviction skips
    /// them so a job does not evict its own requested tiles while filling.
    protected: HashSet<u32>,
    protected_job: u64,
    /// Min-heap of `(last_used, tile id)` for O(log n) LRU victim selection.
    /// Entries can be stale (touched/published again, protected, or evicted);
    /// the eviction loop validates each popped entry against `entries`.
    lru: BinaryHeap<Reverse<(u64, u32)>>,
}

/// Bounded LRU store for the on-demand sparse path. It has no dense per-tile
/// index: only payloads for tiles that are currently cached exist in memory.
struct SparseStore {
    state: Mutex<SparseState>,
    budget_bytes: u64,
}

impl SparseState {
    /// Re-inserts currently protected entries into the eviction heap once they
    /// stop being protected. Protected entries are skipped (and discarded from
    /// the heap) while a job is running, so this keeps them evictable later.
    fn compact_lru_if_needed(&mut self) {
        let limit = self.entries.len().saturating_mul(4).saturating_add(1024);
        if self.lru.len() > limit {
            self.lru = self
                .entries
                .iter()
                .map(|(&id, entry)| Reverse((entry.last_used, id)))
                .collect();
        }
    }

    fn release_protected(&mut self) {
        let released: Vec<u32> = self.protected.drain().collect();
        for id in released {
            if let Some(entry) = self.entries.get(&id) {
                self.lru.push(Reverse((entry.last_used, id)));
            }
        }
        self.compact_lru_if_needed();
    }

    fn mark_used(&mut self, id: u32) {
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        if let Some(entry) = self.entries.get_mut(&id) {
            entry.last_used = tick;
            self.lru.push(Reverse((tick, id)));
        }
        self.compact_lru_if_needed();
    }

    /// Evicts least-recently-used unprotected entries until `need_bytes` fits.
    /// Returns false when the budget cannot be satisfied without evicting a
    /// protected entry.
    fn make_room(&mut self, budget_bytes: u64, need_bytes: u64) -> bool {
        while self.bytes.saturating_add(need_bytes) > budget_bytes {
            let Some(Reverse((tick, id))) = self.lru.pop() else {
                return false;
            };
            if self.protected.contains(&id) {
                continue;
            }
            let current = self
                .entries
                .get(&id)
                .is_some_and(|entry| entry.last_used == tick);
            if !current {
                continue;
            }
            if let Some(entry) = self.entries.remove(&id) {
                self.bytes = self.bytes.saturating_sub(entry.data.len() as u64);
            }
        }
        true
    }
}

enum Store {
    Disk(DiskStore),
    Mem(MemStore),
    Sparse(SparseStore),
}

pub struct ImageCache {
    /// Disk cache directory; empty for an in-memory cache.
    pub dir: PathBuf,
    pub pyramid: Pyramid,
    store: Store,
    /// Serializes appends; holds the next payload write offset.
    write_pos: Mutex<u64>,
    data_bytes: AtomicU64,
    present_tiles: AtomicU32,
    complete: AtomicBool,
}

impl ImageCache {
    /// Creates a fresh in-memory cache. No filesystem paths are touched.
    pub fn new_memory(pyramid: &Pyramid) -> Arc<Self> {
        let count = pyramid.total_tiles as usize;
        let slots: Vec<IndexSlot> = (0..count).map(|_| IndexSlot::new()).collect();
        Arc::new(Self {
            dir: PathBuf::new(),
            pyramid: pyramid.clone(),
            store: Store::Mem(MemStore {
                slots: slots.into_boxed_slice(),
                chunks: RwLock::new(Vec::new()),
            }),
            write_pos: Mutex::new(DATA_START),
            data_bytes: AtomicU64::new(0),
            present_tiles: AtomicU32::new(0),
            complete: AtomicBool::new(false),
        })
    }

    /// Creates a fresh bounded sparse in-memory cache with no dense index.
    /// Only tiles requested/decoded by the sparse path are ever stored.
    pub fn new_sparse(pyramid: &Pyramid, budget_mb: u64) -> Arc<Self> {
        let budget_mb = budget_mb.clamp(MIN_SPARSE_CACHE_MB, MAX_SPARSE_CACHE_MB);
        Self::new_sparse_with_bytes(pyramid, budget_mb.saturating_mul(1024 * 1024))
    }

    fn new_sparse_with_bytes(pyramid: &Pyramid, budget_bytes: u64) -> Arc<Self> {
        Arc::new(Self {
            dir: PathBuf::new(),
            pyramid: pyramid.clone(),
            store: Store::Sparse(SparseStore {
                state: Mutex::new(SparseState {
                    entries: HashMap::new(),
                    bytes: 0,
                    tick: 0,
                    next_revision: 0,
                    protected: HashSet::new(),
                    protected_job: 0,
                    lru: BinaryHeap::new(),
                }),
                budget_bytes: budget_bytes.max(1),
            }),
            write_pos: Mutex::new(DATA_START),
            data_bytes: AtomicU64::new(0),
            present_tiles: AtomicU32::new(0),
            complete: AtomicBool::new(false),
        })
    }

    /// Opens an existing persistent disk cache for this source or creates a
    /// fresh one. If another process already owns the shared cache, a private
    /// session directory is created under `cache_root` instead.
    pub fn open_or_create(
        cache_root: &Path,
        spec: CacheSpec,
        force_rebuild: bool,
    ) -> Result<Arc<Self>> {
        fs::create_dir_all(cache_root)
            .with_context(|| format!("cannot create cache directory {}", cache_root.display()))?;
        let dir = cache_root.join(spec.dir_name());
        fs::create_dir_all(&dir)
            .with_context(|| format!("cannot create cache directory {}", dir.display()))?;

        let lock_file = Arc::new(open_lock_file(&dir)?);
        let cache = match lock_file.try_lock() {
            Ok(()) => {
                if force_rebuild {
                    clear_cache_files(&dir)?;
                }
                if let Some(cache) = Self::try_open(&dir, &spec, lock_file.clone(), false)? {
                    touch_last_used(&dir);
                    return Ok(Arc::new(cache));
                }
                clear_cache_files(&dir)?;
                Self::create(&dir, &spec, lock_file, false)?
            }
            Err(TryLockError::WouldBlock) => Self::create_private(cache_root, &spec)?,
            Err(TryLockError::Error(e)) => {
                return Err(e)
                    .with_context(|| format!("cannot lock cache directory {}", dir.display()));
            }
        };
        touch_last_used(&cache.dir);
        Ok(Arc::new(cache))
    }

    /// Creates a fresh session-only disk cache that is deleted when the last
    /// reference to it is dropped. It never reuses or modifies a persistent
    /// cache directory.
    pub fn open_session(cache_root: &Path, spec: CacheSpec) -> Result<Arc<Self>> {
        fs::create_dir_all(cache_root)
            .with_context(|| format!("cannot create cache directory {}", cache_root.display()))?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = cache_root.join(format!(
            "{SESSION_PREFIX}{}-p{}-{nonce:x}",
            spec.dir_name(),
            std::process::id()
        ));
        fs::create_dir_all(&dir)
            .with_context(|| format!("cannot create session cache {}", dir.display()))?;
        let lock_file = Arc::new(open_lock_file(&dir)?);
        match lock_file.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                bail!("session cache lock unexpectedly busy: {}", dir.display());
            }
            Err(TryLockError::Error(e)) => {
                return Err(e)
                    .with_context(|| format!("cannot lock session cache {}", dir.display()));
            }
        }
        let cache = Self::create(&dir, &spec, lock_file, true)?;
        touch_last_used(&dir);
        Ok(Arc::new(cache))
    }

    /// Creates an isolated persistent cache when another process owns the
    /// shared one.
    fn create_private(cache_root: &Path, spec: &CacheSpec) -> Result<Self> {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = cache_root.join(format!(
            "{SESSION_PREFIX}{}-p{}-{nonce:x}",
            spec.dir_name(),
            std::process::id()
        ));
        fs::create_dir_all(&dir)
            .with_context(|| format!("cannot create session cache {}", dir.display()))?;
        let lock_file = match open_lock_file(&dir) {
            Ok(file) => Arc::new(file),
            Err(e) => {
                let _ = fs::remove_dir_all(&dir);
                return Err(e);
            }
        };
        match lock_file.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                let _ = fs::remove_dir_all(&dir);
                bail!("session cache lock unexpectedly busy: {}", dir.display());
            }
            Err(TryLockError::Error(e)) => {
                let _ = fs::remove_dir_all(&dir);
                return Err(e)
                    .with_context(|| format!("cannot lock session cache {}", dir.display()));
            }
        }
        // A collision with another process's shared cache is still only a
        // private session cache: purge it when this process closes the image.
        let cache = Self::create(&dir, spec, lock_file, true)?;
        touch_last_used(&dir);
        Ok(cache)
    }

    fn try_open(
        dir: &Path,
        spec: &CacheSpec,
        lock_file: Arc<File>,
        purge_on_drop: bool,
    ) -> Result<Option<Self>> {
        let index_path = dir.join("index.bin");
        let data_path = dir.join("tiles.dat");
        if !index_path.is_file() || !data_path.is_file() {
            return Ok(None);
        }
        let Ok(index_file) = OpenOptions::new().read(true).write(true).open(&index_path) else {
            return Ok(None);
        };
        let Ok(data_file) = OpenOptions::new().read(true).write(true).open(&data_path) else {
            return Ok(None);
        };
        let Ok(idx_meta) = fs::metadata(&index_path) else {
            return Ok(None);
        };
        let Ok(data_meta) = fs::metadata(&data_path) else {
            return Ok(None);
        };
        let count = spec.pyramid.total_tiles as usize;
        let need_len = INDEX_HEADER_LEN + count as u64 * ENTRY_BYTES;
        if idx_meta.len() < need_len || data_meta.len() < DATA_START {
            return Ok(None);
        }
        let Ok(need_len_usize) = usize::try_from(need_len) else {
            return Ok(None);
        };
        // Safety: the index file is exclusively locked by this process; the
        // mapping stays alive inside `DiskStore` for all atomic slot access.
        let Ok(index_mmap) = (unsafe { MmapMut::map_mut(&index_file) }) else {
            return Ok(None);
        };
        if index_mmap.len() < need_len_usize {
            return Ok(None);
        }
        let header = &index_mmap[..INDEX_HEADER_LEN as usize];
        let header_matches = &header[0..8] == INDEX_MAGIC
            && le_u32(&header[OFF_VERSION as usize..]) == INDEX_VERSION
            && le_u32(&header[OFF_TILE_SIZE as usize..]) == TILE
            && le_u32(&header[OFF_WIDTH as usize..]) == spec.width
            && le_u32(&header[OFF_HEIGHT as usize..]) == spec.height
            && le_u32(&header[OFF_LEVEL_COUNT as usize..]) == spec.pyramid.levels.len() as u32
            && le_u32(&header[OFF_RAW_FROM as usize..]) == spec.pyramid.raw_from_level
            && le_u32(&header[OFF_QUALITY as usize..]) == spec.pyramid.cache_quality as u32
            && le_u64(&header[OFF_ENTRY_COUNT as usize..]) == spec.pyramid.total_tiles as u64
            && le_u64(&header[OFF_DATA_START as usize..]) == DATA_START
            && le_u64(&header[OFF_SOURCE_SIZE as usize..]) == spec.source_size
            && le_u64(&header[OFF_SOURCE_MTIME as usize..]) == spec.source_mtime_ns
            && le_u64(&header[OFF_SOURCE_HASH as usize..]) == spec.source_hash;
        if !header_matches {
            return Ok(None);
        }
        let raw = &index_mmap[INDEX_HEADER_LEN as usize..need_len_usize];
        let mut max_end = DATA_START;
        let mut present = 0u32;
        let mut slot_index = 0usize;
        for level in &spec.pyramid.levels {
            for ty in 0..level.tiles_y {
                for tx in 0..level.tiles_x {
                    let Some(b) = raw.get(slot_index * 16..slot_index * 16 + 16) else {
                        return Ok(None);
                    };
                    slot_index += 1;
                    let off = le_u64(&b[0..8]);
                    let len = le_u32(&b[8..12]);
                    let codec = le_u32(&b[12..16]);
                    if off != 0 {
                        let Some(codec) = TileCodec::from_u32(codec) else {
                            return Ok(None);
                        };
                        if off < DATA_START || len == 0 || len > MAX_TILE_BYTES {
                            return Ok(None);
                        }
                        let Some(end) = off.checked_add(len as u64) else {
                            return Ok(None);
                        };
                        if end > data_meta.len() {
                            return Ok(None);
                        }
                        if codec == TileCodec::Raw {
                            let tw = TILE.min(level.width.saturating_sub(tx * TILE));
                            let th = TILE.min(level.height.saturating_sub(ty * TILE));
                            let expected = tw as u64 * th as u64 * 3;
                            if len as u64 != expected {
                                return Ok(None);
                            }
                        }
                        max_end = max_end.max(align8(end));
                        present += 1;
                    }
                }
            }
        }
        if slot_index != count {
            return Ok(None);
        }
        // A cache is complete only when every slot is present. Never trust the
        // completion flag alone: a crashed or damaged index can retain the
        // flag while slots are missing, and those tiles must be rebuilt.
        let complete = present == spec.pyramid.total_tiles;
        Ok(Some(Self {
            dir: dir.to_path_buf(),
            pyramid: spec.pyramid.clone(),
            store: Store::Disk(DiskStore {
                dir: dir.to_path_buf(),
                files: Some(DiskFiles {
                    _lock_file: lock_file,
                    index_file,
                    data_file,
                    index_mmap,
                }),
                purge_on_drop,
            }),
            write_pos: Mutex::new(max_end),
            data_bytes: AtomicU64::new(max_end - DATA_START),
            present_tiles: AtomicU32::new(present),
            complete: AtomicBool::new(complete),
        }))
    }

    fn create(
        dir: &Path,
        spec: &CacheSpec,
        lock_file: Arc<File>,
        purge_on_drop: bool,
    ) -> Result<Self> {
        let index_path = dir.join("index.bin");
        let data_path = dir.join("tiles.dat");
        let count = spec.pyramid.total_tiles as usize;
        let index_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&index_path)
            .with_context(|| format!("cannot create {}", index_path.display()))?;
        let total_index_len = INDEX_HEADER_LEN + count as u64 * ENTRY_BYTES;
        let total_index_len_usize = usize::try_from(total_index_len)
            .map_err(|_| anyhow!("cache index is too large for this platform"))?;
        index_file.set_len(total_index_len)?;

        let mut header = [0u8; INDEX_HEADER_LEN as usize];
        header[0..8].copy_from_slice(INDEX_MAGIC);
        put_u32(&mut header[OFF_VERSION as usize..], INDEX_VERSION);
        put_u32(&mut header[OFF_TILE_SIZE as usize..], TILE);
        put_u32(&mut header[OFF_WIDTH as usize..], spec.width);
        put_u32(&mut header[OFF_HEIGHT as usize..], spec.height);
        put_u32(
            &mut header[OFF_LEVEL_COUNT as usize..],
            spec.pyramid.levels.len() as u32,
        );
        put_u32(
            &mut header[OFF_RAW_FROM as usize..],
            spec.pyramid.raw_from_level,
        );
        put_u64(
            &mut header[OFF_ENTRY_COUNT as usize..],
            spec.pyramid.total_tiles as u64,
        );
        put_u64(&mut header[OFF_DATA_START as usize..], DATA_START);
        put_u64(&mut header[OFF_SOURCE_SIZE as usize..], spec.source_size);
        put_u64(
            &mut header[OFF_SOURCE_MTIME as usize..],
            spec.source_mtime_ns,
        );
        put_u64(&mut header[OFF_SOURCE_HASH as usize..], spec.source_hash);
        put_u64(&mut header[OFF_FLAGS as usize..], 0);
        put_u32(
            &mut header[OFF_QUALITY as usize..],
            spec.pyramid.cache_quality as u32,
        );
        // Safety: fresh, exclusively owned file with exactly this fixed length.
        let mut index_mmap = unsafe { MmapMut::map_mut(&index_file) }
            .with_context(|| format!("cannot map {}", index_path.display()))?;
        if index_mmap.len() < total_index_len_usize {
            bail!("mapped index file is shorter than expected");
        }
        index_mmap[..INDEX_HEADER_LEN as usize].copy_from_slice(&header);
        // Slots are zeroed by extending the fresh file; explicitly clear them
        // in case the filesystem does not guarantee zero fill for the mapping.
        for i in 0..count {
            // Safety: the offset lies inside the mapped index file, which is
            // exclusively owned here and kept alive in `DiskStore`.
            let slot = unsafe {
                &mut *(index_mmap.as_mut_ptr().add(INDEX_HEADER_LEN as usize) as *mut IndexSlot)
                    .add(i)
            };
            slot.offset.store(0, Ordering::Relaxed);
            slot.len.store(0, Ordering::Relaxed);
            slot.codec.store(0, Ordering::Relaxed);
        }

        let data_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&data_path)
            .with_context(|| format!("cannot create {}", data_path.display()))?;
        data_file.set_len(DATA_START)?;

        Ok(Self {
            dir: dir.to_path_buf(),
            pyramid: spec.pyramid.clone(),
            store: Store::Disk(DiskStore {
                dir: dir.to_path_buf(),
                files: Some(DiskFiles {
                    _lock_file: lock_file,
                    index_file,
                    data_file,
                    index_mmap,
                }),
                purge_on_drop,
            }),
            write_pos: Mutex::new(DATA_START),
            data_bytes: AtomicU64::new(0),
            present_tiles: AtomicU32::new(0),
            complete: AtomicBool::new(false),
        })
    }

    pub fn is_memory(&self) -> bool {
        matches!(self.store, Store::Mem(_) | Store::Sparse(_))
    }

    pub fn is_sparse(&self) -> bool {
        matches!(self.store, Store::Sparse(_))
    }

    pub fn is_disk(&self) -> bool {
        matches!(self.store, Store::Disk(_))
    }

    /// Protects the active sparse job's requested tiles from LRU eviction.
    #[cfg(test)]
    pub fn set_sparse_protected(&self, job_id: u64, keys: impl IntoIterator<Item = TileKey>) {
        if let Store::Sparse(sparse) = &self.store {
            let mut state = sparse.state.lock().unwrap();
            state.release_protected();
            state.protected_job = job_id;
            for key in keys {
                if self.pyramid.contains(key) {
                    state.protected.insert(self.pyramid.entry_id(key));
                }
            }
        }
    }

    /// Clears protection only when `job_id` still owns it (so an old canceled
    /// job cannot clear a newer job's protection).
    pub fn clear_sparse_protected(&self, job_id: u64) {
        if let Store::Sparse(sparse) = &self.store {
            let mut state = sparse.state.lock().unwrap();
            if state.protected_job == job_id {
                state.release_protected();
                state.protected_job = 0;
            }
        }
    }

    /// Atomically classifies which required and guard tiles are currently
    /// missing and installs sparse job protection for the required tiles.
    /// Presence checks and protection happen under one sparse-state lock, so a
    /// concurrent publisher cannot evict a tile between "already cached" and
    /// "protected".
    ///
    /// Only required (visible) tiles are protected against eviction. Guard
    /// neighbors are classified as missing so they can be accumulated during
    /// the same source scan, but they are published only after the visible
    /// target completes and are never reserved in the cache budget beforehand.
    pub fn prepare_sparse_job(
        &self,
        job_id: u64,
        required: &[TileKey],
        guard: &[TileKey],
    ) -> SparseJobPlan {
        let mut plan = SparseJobPlan::default();
        let Store::Sparse(sparse) = &self.store else {
            plan.required_missing
                .extend(required.iter().copied().filter(|k| !self.has(*k)));
            plan.guard_missing
                .extend(guard.iter().copied().filter(|k| !self.has(*k)));
            return plan;
        };
        let mut state = sparse.state.lock().unwrap();
        state.release_protected();
        state.protected_job = job_id;
        let needs_final = |state: &SparseState, id: u32| {
            state.entries.get(&id).is_none_or(|entry| entry.provisional)
        };
        for &key in required {
            if !self.pyramid.contains(key) {
                continue;
            }
            let id = self.pyramid.entry_id(key);
            let newly_protected = state.protected.insert(id);
            if newly_protected && needs_final(&state, id) {
                plan.required_missing.push(key);
            }
        }
        for &key in guard {
            if !self.pyramid.contains(key) {
                continue;
            }
            let id = self.pyramid.entry_id(key);
            if !state.protected.contains(&id)
                && needs_final(&state, id)
                && !plan.required_missing.contains(&key)
            {
                plan.guard_missing.push(key);
            }
        }
        plan
    }

    pub fn is_complete(&self) -> bool {
        !self.is_sparse() && self.complete.load(Ordering::Acquire)
    }

    /// Number of tile slots published in the index so far.
    pub fn present_tiles(&self) -> u32 {
        self.present_tiles.load(Ordering::Acquire)
    }

    #[inline]
    fn slot(&self, id: usize) -> &IndexSlot {
        debug_assert!(id < self.pyramid.total_tiles as usize);
        match &self.store {
            Store::Disk(disk) => {
                // Safety: the pointer lies inside the mapped index file owned
                // by `DiskStore`, which outlives every use of `self`.
                let base = disk
                    .files()
                    .index_mmap
                    .as_ptr()
                    .wrapping_add(INDEX_HEADER_LEN as usize)
                    as *const IndexSlot;
                unsafe { &*base.add(id) }
            }
            Store::Mem(mem) => &mem.slots[id],
            Store::Sparse(_) => unreachable!("sparse cache has no dense slots"),
        }
    }

    pub fn entry(&self, key: TileKey) -> Option<(u64, u32, TileCodec)> {
        if !self.pyramid.contains(key) || self.is_sparse() {
            return None;
        }
        let slot = self.slot(self.pyramid.entry_id(key) as usize);
        let offset = slot.offset.load(Ordering::Acquire);
        if offset == 0 {
            return None;
        }
        let len = slot.len.load(Ordering::Relaxed);
        let codec = TileCodec::from_u32(slot.codec.load(Ordering::Relaxed))?;
        Some((offset, len, codec))
    }

    /// Read-only presence probe for any usable tile, including a rough
    /// provisional preview. Use [`Self::has_final`] when deciding whether a
    /// tile still needs exact decoding. Consumption through
    /// [`Self::load_tile_arc_versioned`] refreshes LRU recency; presence
    /// polling does not.
    pub fn has(&self, key: TileKey) -> bool {
        if !self.pyramid.contains(key) {
            return false;
        }
        if let Store::Sparse(sparse) = &self.store {
            let id = self.pyramid.entry_id(key);
            return sparse.state.lock().unwrap().entries.contains_key(&id);
        }
        self.entry(key).is_some()
    }

    /// True only when the tile is present at final quality. Provisional LF
    /// preview tiles are usable for display but still need refinement.
    pub fn has_final(&self, key: TileKey) -> bool {
        if !self.pyramid.contains(key) {
            return false;
        }
        if let Store::Sparse(sparse) = &self.store {
            let id = self.pyramid.entry_id(key);
            return sparse
                .state
                .lock()
                .unwrap()
                .entries
                .get(&id)
                .is_some_and(|entry| !entry.provisional);
        }
        self.entry(key).is_some()
    }

    /// Current content revision of a cached tile, or `None` when absent.
    /// Non-sparse entries are immutable once published and report revision 0.
    pub fn tile_revision(&self, key: TileKey) -> Option<u64> {
        if !self.pyramid.contains(key) {
            return None;
        }
        if let Store::Sparse(sparse) = &self.store {
            let id = self.pyramid.entry_id(key);
            return sparse
                .state
                .lock()
                .unwrap()
                .entries
                .get(&id)
                .map(|entry| entry.revision);
        }
        self.entry(key).map(|_| 0)
    }

    pub fn data_bytes(&self) -> u64 {
        self.data_bytes.load(Ordering::Relaxed)
    }

    pub fn dir_size_bytes(&self) -> u64 {
        match &self.store {
            Store::Disk(disk) => {
                fs::metadata(disk.dir.join("index.bin")).map_or(0, |m| m.len())
                    + fs::metadata(disk.dir.join("tiles.dat")).map_or(0, |m| m.len())
            }
            Store::Mem(_) | Store::Sparse(_) => self.data_bytes.load(Ordering::Relaxed),
        }
    }

    /// Appends a payload and publishes its index entry. If the tile already
    /// exists, nothing is written and `Ok(false)` is returned.
    #[cfg(test)]
    pub fn append_and_publish(
        &self,
        key: TileKey,
        payload: &[u8],
        codec: TileCodec,
    ) -> Result<bool> {
        let published = self.append_batch(&[BatchItem {
            key,
            payload,
            codec,
        }])?;
        Ok(published[0])
    }

    /// Appends many tile payloads with one contiguous data write (or one
    /// in-memory copy) and publishes their index slots through the writable
    /// index mapping / slot atomics. Returns one flag per input item
    /// indicating whether it was new.
    pub fn append_batch(&self, items: &[BatchItem<'_>]) -> Result<Vec<bool>> {
        let mut result = vec![false; items.len()];
        if items.is_empty() {
            return Ok(result);
        }
        if let Store::Sparse(sparse) = &self.store {
            let mut state = sparse.state.lock().unwrap();
            // Validate the whole batch before mutating the cache so an invalid
            // item cannot leave a partial append or stale stats behind.
            let mut accepted: Vec<(usize, u32, u64, TileCodec)> = Vec::new();
            let mut seen = std::collections::HashSet::new();
            for (item_idx, item) in items.iter().enumerate() {
                if !self.pyramid.contains(item.key) {
                    bail!("tile {:?} outside pyramid", item.key);
                }
                let len = u32::try_from(item.payload.len())
                    .ok()
                    .filter(|&len| len > 0 && len <= MAX_TILE_BYTES)
                    .ok_or_else(|| anyhow!("invalid tile payload length {}", item.payload.len()))?;
                let id = self.pyramid.entry_id(item.key);
                if state.entries.contains_key(&id) || !seen.insert(id) {
                    continue;
                }
                accepted.push((item_idx, id, len as u64, item.codec));
            }
            for (item_idx, id, stored_len, codec) in accepted {
                // A single payload larger than the whole budget is skipped
                // without evicting anything.
                if stored_len > sparse.budget_bytes {
                    continue;
                }
                if !state.make_room(sparse.budget_bytes, stored_len) {
                    // Budget is full of protected tiles; skip this tile.
                    continue;
                }
                state.tick = state.tick.wrapping_add(1);
                let tick = state.tick;
                state.next_revision = state.next_revision.wrapping_add(1).max(1);
                let revision = state.next_revision;
                state.entries.insert(
                    id,
                    SparseEntry {
                        data: Arc::new(items[item_idx].payload.to_vec()),
                        codec,
                        last_used: tick,
                        provisional: false,
                        revision,
                    },
                );
                state.lru.push(Reverse((tick, id)));
                state.bytes = state.bytes.saturating_add(stored_len);
                result[item_idx] = true;
            }
            self.data_bytes.store(state.bytes, Ordering::Relaxed);
            self.present_tiles
                .store(state.entries.len() as u32, Ordering::Relaxed);
            drop(state);
            return Ok(result);
        }
        struct Pending {
            item: usize,
            id: usize,
            len: u32,
            aligned: usize,
        }
        let mut pending: Vec<Pending> = Vec::with_capacity(items.len());
        let mut seen = std::collections::HashSet::with_capacity(items.len());
        let mut total_bytes = 0usize;
        {
            let mut pos = self.write_pos.lock().unwrap();
            if *pos < DATA_START {
                bail!("invalid cache write position");
            }
            for (item_idx, item) in items.iter().enumerate() {
                if !self.pyramid.contains(item.key) {
                    bail!("tile {:?} outside pyramid", item.key);
                }
                let len = u32::try_from(item.payload.len())
                    .ok()
                    .filter(|&len| len > 0 && len <= MAX_TILE_BYTES)
                    .ok_or_else(|| anyhow!("invalid tile payload length {}", item.payload.len()))?;
                let id = self.pyramid.entry_id(item.key) as usize;
                if self.slot(id).offset.load(Ordering::Acquire) != 0 || !seen.insert(id) {
                    continue;
                }
                let aligned = align8(len as u64) as usize;
                total_bytes = total_bytes
                    .checked_add(aligned)
                    .ok_or_else(|| anyhow!("cache batch size overflow"))?;
                pending.push(Pending {
                    item: item_idx,
                    id,
                    len,
                    aligned,
                });
            }
            if pending.is_empty() {
                return Ok(result);
            }
            let base = *pos;
            let next_pos = base
                .checked_add(total_bytes as u64)
                .ok_or_else(|| anyhow!("cache offset overflow"))?;
            match &self.store {
                Store::Disk(disk) => {
                    let mut buf = Vec::new();
                    buf.try_reserve_exact(total_bytes)
                        .map_err(|_| anyhow!("cannot allocate {total_bytes} byte cache batch"))?;
                    buf.resize(total_bytes, 0);
                    let mut rel = 0usize;
                    for p in &pending {
                        let payload = items[p.item].payload;
                        buf[rel..rel + payload.len()].copy_from_slice(payload);
                        rel += p.aligned;
                    }
                    write_all_at(&disk.files().data_file, base, &buf)?;
                }
                Store::Mem(mem) => {
                    let start = usize::try_from(
                        base.checked_sub(DATA_START)
                            .ok_or_else(|| anyhow!("invalid in-memory cache offset"))?,
                    )
                    .map_err(|_| anyhow!("cache offset exceeds address space"))?;
                    let end = start
                        .checked_add(total_bytes)
                        .ok_or_else(|| anyhow!("cache size overflow"))?;
                    let mut chunks = mem.chunks.write().unwrap();
                    let needed_chunks = end.div_ceil(MEM_CHUNK_SIZE);
                    while chunks.len() < needed_chunks {
                        chunks.push(vec![0u8; MEM_CHUNK_SIZE].into_boxed_slice());
                    }
                    let mut rel = 0usize;
                    for p in &pending {
                        let payload = items[p.item].payload;
                        let mut off = start + rel;
                        let mut src = payload;
                        while !src.is_empty() {
                            let chunk_idx = off / MEM_CHUNK_SIZE;
                            let chunk_off = off % MEM_CHUNK_SIZE;
                            let n = (MEM_CHUNK_SIZE - chunk_off).min(src.len());
                            chunks[chunk_idx][chunk_off..chunk_off + n].copy_from_slice(&src[..n]);
                            src = &src[n..];
                            off += n;
                        }
                        rel += p.aligned;
                    }
                }
                Store::Sparse(_) => unreachable!("sparse cache handled above"),
            }
            let mut rel = 0u64;
            for p in &pending {
                let slot = self.slot(p.id);
                let codec = items[p.item].codec as u32;
                slot.len.store(p.len, Ordering::Relaxed);
                slot.codec.store(codec, Ordering::Relaxed);
                // Release publishes the offset together with len/codec and the
                // data bytes written above; readers use an Acquire load.
                slot.offset.store(base + rel, Ordering::Release);
                result[p.item] = true;
                rel += p.aligned as u64;
            }
            *pos = next_pos;
            self.data_bytes
                .store(next_pos - DATA_START, Ordering::Relaxed);
            self.present_tiles
                .fetch_add(pending.len() as u32, Ordering::AcqRel);
        }
        Ok(result)
    }

    /// Publishes owned payloads. Sparse storage moves each payload into its
    /// `Arc` without copying; other stores use the regular append path.
    /// When `job` is set, sparse writes are rejected with
    /// [`PublishOutcome::StaleJob`] unless that job still owns cache
    /// protection, so a canceled worker cannot evict or publish behind a newer
    /// viewport job.
    pub fn publish_owned_batch(
        &self,
        items: Vec<OwnedBatchItem>,
        job: Option<u64>,
    ) -> Result<Vec<PublishOutcome>> {
        self.publish_owned_batch_inner(items, job, true, false)
    }

    /// Publishes rough preview tiles. Existing entries (final or preview) are
    /// left untouched; only missing tiles are inserted as provisional.
    pub fn publish_preview_batch(
        &self,
        items: Vec<OwnedBatchItem>,
        job: Option<u64>,
    ) -> Result<Vec<PublishOutcome>> {
        self.publish_owned_batch_inner(items, job, false, true)
    }

    fn publish_owned_batch_inner(
        &self,
        items: Vec<OwnedBatchItem>,
        job: Option<u64>,
        replace_provisional: bool,
        mark_provisional: bool,
    ) -> Result<Vec<PublishOutcome>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if let Store::Sparse(sparse) = &self.store {
            let mut validated = Vec::with_capacity(items.len());
            for item in items {
                if !self.pyramid.contains(item.key) {
                    bail!("tile {:?} outside pyramid", item.key);
                }
                let len = u32::try_from(item.payload.len())
                    .ok()
                    .filter(|&len| len > 0 && len <= MAX_TILE_BYTES)
                    .ok_or_else(|| anyhow!("invalid tile payload length {}", item.payload.len()))?;
                let id = self.pyramid.entry_id(item.key);
                validated.push((id, len as u64, item.codec, item.payload));
            }
            let mut results = Vec::with_capacity(validated.len());
            let mut state = sparse.state.lock().unwrap();
            if let Some(job) = job
                && state.protected_job != job
            {
                return Ok(vec![PublishOutcome::StaleJob; validated.len()]);
            }
            for (id, stored_len, codec, payload) in validated {
                if let Some(existing) = state.entries.get(&id) {
                    if replace_provisional && existing.provisional {
                        let old_len = existing.data.len() as u64;
                        let growth = stored_len.saturating_sub(old_len);
                        if stored_len > sparse.budget_bytes
                            || (growth > 0 && !state.make_room(sparse.budget_bytes, growth))
                        {
                            results.push(PublishOutcome::Rejected);
                            continue;
                        }
                        state.tick = state.tick.wrapping_add(1);
                        let tick = state.tick;
                        state.next_revision = state.next_revision.wrapping_add(1).max(1);
                        let revision = state.next_revision;
                        if let Some(entry) = state.entries.get_mut(&id) {
                            entry.data = payload;
                            entry.codec = codec;
                            entry.last_used = tick;
                            entry.provisional = false;
                            entry.revision = revision;
                        }
                        state.lru.push(Reverse((tick, id)));
                        state.bytes = state
                            .bytes
                            .saturating_sub(old_len)
                            .saturating_add(stored_len);
                        results.push(PublishOutcome::Refined);
                    } else {
                        results.push(PublishOutcome::AlreadyPresent);
                    }
                    continue;
                }
                if stored_len > sparse.budget_bytes
                    || !state.make_room(sparse.budget_bytes, stored_len)
                {
                    results.push(PublishOutcome::Rejected);
                    continue;
                }
                state.tick = state.tick.wrapping_add(1);
                let tick = state.tick;
                state.next_revision = state.next_revision.wrapping_add(1).max(1);
                let revision = state.next_revision;
                state.entries.insert(
                    id,
                    SparseEntry {
                        data: payload,
                        codec,
                        last_used: tick,
                        provisional: mark_provisional,
                        revision,
                    },
                );
                state.lru.push(Reverse((tick, id)));
                state.bytes = state.bytes.saturating_add(stored_len);
                results.push(PublishOutcome::Published);
            }
            // make_room can evict entries even when the incoming tile is
            // ultimately rejected, so always refresh the observable stats.
            self.data_bytes.store(state.bytes, Ordering::Relaxed);
            self.present_tiles
                .store(state.entries.len() as u32, Ordering::Relaxed);
            return Ok(results);
        }
        if mark_provisional {
            bail!("provisional preview tiles require a sparse cache");
        }
        let pending: Vec<BatchItem<'_>> = items
            .iter()
            .map(|item| BatchItem {
                key: item.key,
                payload: item.payload.as_slice(),
                codec: item.codec,
            })
            .collect();
        let published = self.append_batch(&pending)?;
        Ok(published
            .into_iter()
            .map(|new| {
                if new {
                    PublishOutcome::Published
                } else {
                    PublishOutcome::AlreadyPresent
                }
            })
            .collect())
    }

    pub fn publish_owned(
        &self,
        key: TileKey,
        payload: Arc<Vec<u8>>,
        codec: TileCodec,
        job: Option<u64>,
    ) -> Result<PublishOutcome> {
        Ok(self
            .publish_owned_batch(
                vec![OwnedBatchItem {
                    key,
                    payload,
                    codec,
                }],
                job,
            )?
            .into_iter()
            .next()
            .unwrap_or(PublishOutcome::Rejected))
    }

    /// Reads and decodes a tile into shared RGB pixels. Sparse raw hits return
    /// the cached `Arc` without copying; JPEG payloads are decoded into a new
    /// buffer.
    #[cfg(test)]
    pub fn load_tile_arc(&self, key: TileKey) -> Result<Option<Arc<Vec<u8>>>> {
        Ok(self.load_tile_arc_versioned(key)?.map(|tile| tile.rgb))
    }

    /// Reads and decodes a tile, also reporting the content revision and
    /// whether the payload is a provisional preview. Callers that hand the
    /// pixels to another thread can compare the revision before using them.
    pub fn load_tile_arc_versioned(&self, key: TileKey) -> Result<Option<LoadedTile>> {
        if !self.pyramid.contains(key) {
            return Ok(None);
        }
        let (w, h) = self.pyramid.tile_dims(key);
        let expected = w as usize * h as usize * 3;
        if let Store::Sparse(sparse) = &self.store {
            let id = self.pyramid.entry_id(key);
            let (data, codec, revision, provisional) = {
                let mut state = sparse.state.lock().unwrap();
                let Some(entry) = state.entries.get(&id) else {
                    return Ok(None);
                };
                let data = entry.data.clone();
                let codec = entry.codec;
                let revision = entry.revision;
                let provisional = entry.provisional;
                state.mark_used(id);
                (data, codec, revision, provisional)
            };
            let rgb = match codec {
                TileCodec::Raw => {
                    if data.len() != expected {
                        bail!(
                            "tile {key:?} has {} raw bytes, expected {expected}",
                            data.len()
                        );
                    }
                    data
                }
                TileCodec::Jpeg => Arc::new(decode_tile_jpeg(&data, w, h)?),
            };
            if rgb.len() != expected {
                bail!(
                    "tile {key:?} decoded to {} bytes, expected {expected}",
                    rgb.len()
                );
            }
            return Ok(Some(LoadedTile {
                rgb,
                revision,
                provisional,
            }));
        }
        let Some((offset, len, codec)) = self.entry(key) else {
            return Ok(None);
        };
        let raw = match &self.store {
            Store::Disk(disk) => {
                let mut raw = vec![0u8; len as usize];
                read_exact_at(&disk.files().data_file, offset, &mut raw)
                    .with_context(|| format!("cache read failed for tile {key:?}"))?;
                raw
            }
            Store::Mem(mem) => {
                let start = usize::try_from(
                    offset
                        .checked_sub(DATA_START)
                        .ok_or_else(|| anyhow!("invalid in-memory cache offset"))?,
                )
                .map_err(|_| anyhow!("cache offset exceeds address space"))?;
                let end = start
                    .checked_add(len as usize)
                    .ok_or_else(|| anyhow!("cache read range overflow"))?;
                let chunks = mem.chunks.read().unwrap();
                if end > chunks.len().saturating_mul(MEM_CHUNK_SIZE) {
                    bail!("in-memory cache read out of range for tile {key:?}");
                }
                let mut raw = vec![0u8; len as usize];
                let mut copied = 0usize;
                while copied < raw.len() {
                    let off = start + copied;
                    let chunk_idx = off / MEM_CHUNK_SIZE;
                    let chunk_off = off % MEM_CHUNK_SIZE;
                    let n = (MEM_CHUNK_SIZE - chunk_off).min(raw.len() - copied);
                    raw[copied..copied + n]
                        .copy_from_slice(&chunks[chunk_idx][chunk_off..chunk_off + n]);
                    copied += n;
                }
                raw
            }
            Store::Sparse(_) => unreachable!("sparse cache handled above"),
        };
        let rgb = match codec {
            TileCodec::Raw => {
                if raw.len() != expected {
                    bail!(
                        "tile {key:?} has {} raw bytes, expected {expected}",
                        raw.len()
                    );
                }
                raw
            }
            TileCodec::Jpeg => decode_tile_jpeg(&raw, w, h)?,
        };
        if rgb.len() != expected {
            bail!(
                "tile {key:?} decoded to {} bytes, expected {expected}",
                rgb.len()
            );
        }
        Ok(Some(LoadedTile {
            rgb: Arc::new(rgb),
            revision: 0,
            provisional: false,
        }))
    }

    /// Reads and decodes a tile into RGB pixels. Returns `Ok(None)` if the tile
    /// has not been produced yet. Prefer [`load_tile_arc`] on hot paths so
    /// sparse raw payloads are not copied.
    #[cfg(test)]
    pub fn load_tile(&self, key: TileKey) -> Result<Option<Vec<u8>>> {
        Ok(self
            .load_tile_arc(key)?
            .map(|pixels| pixels.as_ref().clone()))
    }

    pub fn mark_complete(&self) -> Result<()> {
        if self.is_sparse() || self.complete.load(Ordering::Acquire) {
            return Ok(());
        }
        let _guard = self.write_pos.lock().unwrap();
        if let Store::Disk(disk) = &self.store {
            let mut flags = [0u8; 8];
            put_u64(&mut flags, FLAG_COMPLETE);
            write_all_at(&disk.files().index_file, OFF_FLAGS, &flags)?;
        }
        // Tile payloads were written before their index slots were published.
        // Avoid a multi-second full-cache flush on the interactive completion
        // path.
        self.complete.store(true, Ordering::Release);
        Ok(())
    }
}

fn open_lock_file(dir: &Path) -> Result<File> {
    let path = dir.join("lock");
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .with_context(|| format!("cannot open cache lock {}", path.display()))
}

fn clear_cache_files(dir: &Path) -> Result<()> {
    for name in ["index.bin", "tiles.dat"] {
        let path = dir.join(name);
        match fs::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(e).with_context(|| format!("cannot remove {}", path.display()));
            }
        }
    }
    Ok(())
}

/// Encodes RGB pixels into `out`, preserving the buffer capacity for reuse.
pub fn encode_tile_jpeg_into(
    rgb: &[u8],
    width: u32,
    height: u32,
    quality: u8,
    out: &mut Vec<u8>,
) -> Result<()> {
    use jpeg_encoder::{ColorType, Encoder, SamplingFactor};
    let (Ok(w), Ok(h)) = (u16::try_from(width), u16::try_from(height)) else {
        bail!("tile dimensions {width}x{height} exceed JPEG limits");
    };
    if rgb.len() != width as usize * height as usize * 3 {
        bail!(
            "tile encode input has {} bytes for {width}x{height} RGB",
            rgb.len()
        );
    }
    out.clear();
    let mut enc = Encoder::new(&mut *out, quality);
    enc.set_sampling_factor(SamplingFactor::R_4_4_4);
    enc.encode(rgb, w, h, ColorType::Rgb)
        .map_err(|e| anyhow!("JPEG tile encode failed: {e:?}"))?;
    Ok(())
}

#[cfg(test)]
pub fn encode_tile_jpeg(rgb: &[u8], width: u32, height: u32, quality: u8) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity((width as usize * height as usize) / 2 + 1024);
    encode_tile_jpeg_into(rgb, width, height, quality, &mut out)?;
    Ok(out)
}

pub fn decode_tile_jpeg(jpeg: &[u8], expect_w: u32, expect_h: u32) -> Result<Vec<u8>> {
    use zune_jpeg::JpegDecoder;
    use zune_jpeg::zune_core::bytestream::ZCursor;
    use zune_jpeg::zune_core::options::DecoderOptions;
    if expect_w == 0 || expect_h == 0 {
        bail!("invalid expected tile dimensions");
    }
    let opts = DecoderOptions::default()
        .set_max_width(expect_w as usize)
        .set_max_height(expect_h as usize);
    let mut dec = JpegDecoder::new_with_options(ZCursor::new(jpeg), opts);
    let rgb = dec
        .decode()
        .map_err(|e| anyhow!("JPEG tile decode failed: {e:?}"))?;
    Ok(rgb)
}

fn touch_last_used(dir: &Path) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let _ = fs::write(dir.join("last_used"), secs.to_string());
}

fn last_used_time(dir: &Path) -> SystemTime {
    dir.join("last_used")
        .metadata()
        .and_then(|m| m.modified())
        .unwrap_or(UNIX_EPOCH)
}

fn dir_size(path: &Path) -> u64 {
    let mut sum = 0u64;
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_dir() {
            sum = sum.saturating_add(dir_size(&entry.path()));
        } else if file_type.is_file()
            && let Ok(meta) = entry.metadata()
        {
            sum = sum.saturating_add(meta.len());
        }
    }
    sum
}

fn is_hex_len(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_shared_cache_name(name: &str) -> bool {
    let Some((prefix, quality)) = name.rsplit_once("-q") else {
        return false;
    };
    if quality.is_empty() || !quality.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let Some((stem, hash)) = prefix.rsplit_once('-') else {
        return false;
    };
    !stem.is_empty() && is_hex_len(hash, 16)
}

fn is_private_cache_name(name: &str) -> bool {
    let Some((base, tail)) = name.rsplit_once("-p") else {
        return false;
    };
    let Some((pid, nonce)) = tail.split_once('-') else {
        return false;
    };
    !pid.is_empty()
        && pid.bytes().all(|b| b.is_ascii_digit())
        && !nonce.is_empty()
        && nonce.bytes().all(|b| b.is_ascii_hexdigit())
        && is_shared_cache_name(base)
}

fn is_cache_dir_name(name: &str) -> bool {
    if let Some(rest) = name.strip_prefix(SESSION_PREFIX) {
        is_private_cache_name(rest)
    } else {
        is_shared_cache_name(name) || is_private_cache_name(name)
    }
}

fn looks_like_cache_dir(path: &Path) -> bool {
    let named_cache = path
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(is_cache_dir_name);
    named_cache
        && (path.join("index.bin").is_file()
            || path.join("tiles.dat").is_file()
            || path.join("lock").is_file())
}

fn dir_modified_recently(path: &Path, age: Duration) -> bool {
    path.metadata()
        .and_then(|meta| meta.modified())
        .ok()
        .and_then(|modified| modified.elapsed().ok())
        .is_some_and(|elapsed| elapsed < age)
}

/// Tries to remove a cache directory not owned by a running process. The
/// directory is renamed out of the cache namespace while its lock is held, so
/// a new opener cannot observe a half-deleted cache at the same path.
fn try_remove_cache_dir(path: &Path) -> bool {
    let lock_path = path.join("lock");
    let lock = match OpenOptions::new().read(true).write(true).open(&lock_path) {
        Ok(lock) => lock,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            // A cache directory being created has no lock file for a brief
            // window; leave fresh lockless directories for their creator.
            if dir_modified_recently(path, Duration::from_secs(5)) {
                return false;
            }
            match OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(lock) => lock,
                Err(_) => return false,
            }
        }
        Err(_) => return false,
    };
    if lock.try_lock().is_err() {
        return false;
    }
    let Some(parent) = path.parent() else {
        return false;
    };
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("cache");
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let quarantine = parent.join(format!(
        "{SESSION_PREFIX}del-{name}-p{}-{nonce:x}",
        std::process::id()
    ));
    let renamed = fs::rename(path, &quarantine).is_ok();
    drop(lock);
    if renamed {
        match fs::remove_dir_all(&quarantine) {
            Ok(()) => true,
            Err(e) if e.kind() == io::ErrorKind::NotFound => true,
            Err(_) => false,
        }
    } else {
        fs::remove_dir_all(path).is_ok()
    }
}

/// Evicts least-recently-used cache directories until the total size of
/// `cache_root` is within `budget_bytes` (if non-zero). `keep_dir` and caches
/// locked by running GigaViewer processes are never evicted.
pub fn prune_cache_root(cache_root: &Path, keep_dir: &Path, budget_bytes: u64) {
    if budget_bytes == 0 {
        return;
    }
    let Ok(rd) = fs::read_dir(cache_root) else {
        return;
    };
    let mut dirs: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    let mut total = dir_size(keep_dir);
    for entry in rd.flatten() {
        let path = entry.path();
        if entry.file_type().is_ok_and(|t| t.is_dir())
            && path != keep_dir
            && looks_like_cache_dir(&path)
        {
            let size = dir_size(&path);
            total = total.saturating_add(size);
            dirs.push((last_used_time(&path), size, path));
        }
    }
    if total <= budget_bytes {
        return;
    }
    dirs.sort_by_key(|(time, _, _)| *time);
    for (_, size, path) in dirs {
        if total <= budget_bytes {
            break;
        }
        // Only evict caches that are not owned by another process.
        if try_remove_cache_dir(&path) {
            total = total.saturating_sub(size);
        }
    }
}

/// Removes stale session-only disk caches left behind by crashed processes.
/// Locked directories (a live viewer) are left untouched.
pub fn cleanup_stale_sessions(cache_root: &Path) -> usize {
    let Ok(rd) = fs::read_dir(cache_root) else {
        return 0;
    };
    let mut removed = 0usize;
    for entry in rd.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !name.starts_with(SESSION_PREFIX)
            || !entry.file_type().is_ok_and(|t| t.is_dir())
            || !looks_like_cache_dir(&entry.path())
        {
            continue;
        }
        if try_remove_cache_dir(&entry.path()) {
            removed += 1;
        }
    }
    removed
}

/// Deletes every cache directory under `cache_root` that is not locked by a
/// running process. Returns the number of directories removed.
pub fn clear_unlocked_cache_root(cache_root: &Path) -> usize {
    let Ok(rd) = fs::read_dir(cache_root) else {
        return 0;
    };
    let mut removed = 0usize;
    for entry in rd.flatten() {
        let path = entry.path();
        if entry.file_type().is_ok_and(|t| t.is_dir())
            && looks_like_cache_dir(&path)
            && try_remove_cache_dir(&path)
        {
            removed += 1;
        }
    }
    removed
}

// ---------------------------------------------------------------------------
// Cross-platform positioned file I/O
// ---------------------------------------------------------------------------

#[cfg(windows)]
fn write_all_at(file: &File, mut offset: u64, mut buf: &[u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_write(buf, offset) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::WriteZero, "short write")),
            Ok(n) => {
                offset += n as u64;
                buf = &buf[n..];
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(unix)]
fn write_all_at(file: &File, mut offset: u64, mut buf: &[u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        match file.write_at(buf, offset) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::WriteZero, "short write")),
            Ok(n) => {
                offset += n as u64;
                buf = &buf[n..];
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short read")),
            Ok(n) => {
                offset += n as u64;
                buf = &mut buf[n..];
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(unix)]
fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        match file.read_at(buf, offset) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short read")),
            Ok(n) => {
                offset += n as u64;
                buf = &mut buf[n..];
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn align8(v: u64) -> u64 {
    (v + 7) & !7
}

fn le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn le_u64(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

fn put_u32(b: &mut [u8], v: u32) {
    b[0..4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(b: &mut [u8], v: u64) {
    b[0..8].copy_from_slice(&v.to_le_bytes());
}

pub fn default_cache_root() -> PathBuf {
    if let Ok(p) = std::env::var("GIGAVIEWER_CACHE_DIR")
        && !p.trim().is_empty()
    {
        return PathBuf::from(p.trim());
    }
    #[cfg(windows)]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA")
            && !local.trim().is_empty()
        {
            return PathBuf::from(local.trim()).join("gigaviewer").join("cache");
        }
        if let Ok(profile) = std::env::var("USERPROFILE")
            && !profile.trim().is_empty()
        {
            return PathBuf::from(profile.trim())
                .join("AppData")
                .join("Local")
                .join("gigaviewer")
                .join("cache");
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
            && !xdg.trim().is_empty()
        {
            return PathBuf::from(xdg.trim()).join("gigaviewer");
        }
        if let Ok(home) = std::env::var("HOME")
            && !home.trim().is_empty()
        {
            return PathBuf::from(home.trim()).join(".cache").join("gigaviewer");
        }
    }
    std::env::temp_dir().join("gigaviewer-cache")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(tag: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "gigaviewer-test-{tag}-{}-{nonce}",
            std::process::id()
        ))
    }

    fn spec_for(pyramid: Pyramid, hash: u64) -> CacheSpec {
        CacheSpec {
            width: pyramid.width,
            height: pyramid.height,
            pyramid,
            source_size: 123,
            source_mtime_ns: 456,
            source_hash: hash,
            stem: "unit".into(),
        }
    }

    #[test]
    fn memory_cache_roundtrip() {
        let pyramid = Pyramid::new(700, 300, 93).unwrap();
        let cache = ImageCache::new_memory(&pyramid);
        assert!(cache.is_memory());
        assert!(!cache.is_complete());

        let k0 = TileKey::new(0, 0, 0);
        let k1 = TileKey::new(0, 2, 1);
        let (w0, h0) = pyramid.tile_dims(k0);
        let (w1, h1) = pyramid.tile_dims(k1);
        let raw0 = vec![21u8; w0 as usize * h0 as usize * 3];
        let raw1 = vec![42u8; w1 as usize * h1 as usize * 3];
        let jpg1 = encode_tile_jpeg(&raw1, w1, h1, 93).unwrap();
        let items = [
            BatchItem {
                key: k0,
                payload: &raw0,
                codec: TileCodec::Raw,
            },
            BatchItem {
                key: k1,
                payload: &jpg1,
                codec: TileCodec::Jpeg,
            },
        ];
        let published = cache.append_batch(&items).unwrap();
        assert_eq!(published, vec![true, true]);
        assert_eq!(cache.present_tiles(), 2);
        assert!(cache.data_bytes() > 0);
        assert_eq!(cache.load_tile(k0).unwrap().unwrap(), raw0);
        let decoded = cache.load_tile(k1).unwrap().unwrap();
        assert_eq!(decoded.len(), raw1.len());

        // Duplicate appends are ignored.
        assert!(!cache.append_and_publish(k0, &raw0, TileCodec::Raw).unwrap());
        cache.mark_complete().unwrap();
        assert!(cache.is_complete());
    }

    #[test]
    fn sparse_cache_evicts_lru_and_skips_oversized_payloads() {
        let pyramid = Pyramid::new(1024, 1024, 93).unwrap();
        let k0 = TileKey::new(0, 0, 0);
        let k1 = TileKey::new(0, 1, 0);
        let k2 = TileKey::new(0, 2, 0);
        let (w, h) = pyramid.tile_dims(k0);
        let tile_bytes = w as usize * h as usize * 3;
        let cache = ImageCache::new_sparse_with_bytes(&pyramid, (tile_bytes * 2) as u64);
        assert!(cache.is_sparse());
        assert!(cache.is_memory());
        assert!(!cache.is_disk());
        assert!(!cache.is_complete());
        let p0 = vec![10u8; tile_bytes];
        let p1 = vec![20u8; tile_bytes];
        let p2 = vec![30u8; tile_bytes];
        assert!(cache.append_and_publish(k0, &p0, TileCodec::Raw).unwrap());
        assert!(cache.append_and_publish(k1, &p1, TileCodec::Raw).unwrap());
        assert_eq!(cache.present_tiles(), 2);
        // Touching k0 makes k1 the least-recently used entry.
        assert_eq!(cache.load_tile(k0).unwrap().unwrap(), p0);
        assert_eq!(cache.data_bytes(), (tile_bytes * 2) as u64);
        // k2 forces one eviction; k0 stays because it was just read.
        assert!(cache.append_and_publish(k2, &p2, TileCodec::Raw).unwrap());
        assert!(cache.has(k0));
        assert!(!cache.has(k1));
        assert!(cache.has(k2));
        assert_eq!(cache.present_tiles(), 2);
        assert!(cache.data_bytes() <= (tile_bytes * 2) as u64);
        assert_eq!(cache.load_tile(k2).unwrap().unwrap(), p2);
        assert!(cache.load_tile(k1).unwrap().is_none());
        // Duplicate writes are no-ops and never exceed the budget.
        assert!(!cache.append_and_publish(k2, &p2, TileCodec::Raw).unwrap());

        // A payload larger than the whole budget is skipped rather than
        // breaking the bound.
        let tiny = ImageCache::new_sparse_with_bytes(&pyramid, 8);
        assert!(!tiny.append_and_publish(k0, &p0, TileCodec::Raw).unwrap());
        assert_eq!(tiny.present_tiles(), 0);
        assert_eq!(tiny.data_bytes(), 0);

        // Oversized payload on a populated cache must not evict anything.
        let tiny2 = ImageCache::new_sparse_with_bytes(&pyramid, (tile_bytes * 2) as u64);
        tiny2.append_and_publish(k0, &p0, TileCodec::Raw).unwrap();
        tiny2.append_and_publish(k1, &p1, TileCodec::Raw).unwrap();
        let before = tiny2.data_bytes();
        let oversized = vec![9u8; tile_bytes * 2 + 1];
        assert!(
            !tiny2
                .append_and_publish(k2, &oversized, TileCodec::Raw)
                .unwrap()
        );
        assert!(tiny2.has(k0));
        assert!(tiny2.has(k1));
        assert!(!tiny2.has(k2));
        assert_eq!(tiny2.present_tiles(), 2);
        assert_eq!(tiny2.data_bytes(), before);

        // Invalid batch items fail atomically with no partial publish or stale
        // statistics.
        let bad_items = [
            BatchItem {
                key: k2,
                payload: &p2,
                codec: TileCodec::Raw,
            },
            BatchItem {
                key: k0,
                payload: &[],
                codec: TileCodec::Raw,
            },
        ];
        assert!(tiny2.append_batch(&bad_items).is_err());
        assert!(!tiny2.has(k2));
        assert_eq!(tiny2.present_tiles(), 2);
        assert_eq!(tiny2.data_bytes(), before);

        // Out-of-range keys return None instead of panicking.
        let bad_key = TileKey::new(pyramid.max_level() + 1, 0, 0);
        assert!(tiny2.load_tile(bad_key).unwrap().is_none());
        assert!(tiny2.load_tile(TileKey::new(0, 99, 99)).unwrap().is_none());
    }

    #[test]
    fn load_tile_rejects_out_of_range_keys_without_panicking() {
        let pyramid = Pyramid::new(300, 200, 93).unwrap();
        let bad = TileKey::new(pyramid.max_level() + 1, 0, 0);
        let memory = ImageCache::new_memory(&pyramid);
        assert!(memory.load_tile(bad).unwrap().is_none());
        assert!(
            memory
                .load_tile(TileKey::new(u32::MAX, 0, 0))
                .unwrap()
                .is_none()
        );
        let sparse = ImageCache::new_sparse_with_bytes(&pyramid, 1024);
        assert!(sparse.load_tile(bad).unwrap().is_none());
        let root = temp_root("bad-key-disk");
        let spec = spec_for(pyramid, 88);
        let disk = ImageCache::open_or_create(&root, spec, false).unwrap();
        assert!(disk.load_tile(bad).unwrap().is_none());
        drop(disk);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn sparse_protection_keeps_active_viewport_tiles_from_eviction() {
        let pyramid = Pyramid::new(1024, 1024, 93).unwrap();
        let keys: Vec<TileKey> = (0..4).map(|tx| TileKey::new(0, tx, 0)).collect();
        let (w, h) = pyramid.tile_dims(keys[0]);
        let tile_bytes = w as usize * h as usize * 3;
        let cache = ImageCache::new_sparse_with_bytes(&pyramid, (tile_bytes * 2) as u64);
        let payloads: Vec<Vec<u8>> = (0..4).map(|i| vec![(i + 1) as u8; tile_bytes]).collect();
        cache
            .append_and_publish(keys[0], &payloads[0], TileCodec::Raw)
            .unwrap();
        cache
            .append_and_publish(keys[1], &payloads[1], TileCodec::Raw)
            .unwrap();
        // Job 7 protects key 0; adding key 2 must evict key 1 instead.
        cache.set_sparse_protected(7, [keys[0], keys[2]]);
        // An old job cannot clear the current protection.
        cache.clear_sparse_protected(6);
        cache
            .append_and_publish(keys[2], &payloads[2], TileCodec::Raw)
            .unwrap();
        assert!(cache.has(keys[0]));
        assert!(!cache.has(keys[1]));
        assert!(cache.has(keys[2]));
        cache.clear_sparse_protected(7);
        // Now key 0 is evictable again (least recently used).
        cache
            .append_and_publish(keys[3], &payloads[3], TileCodec::Raw)
            .unwrap();
        assert!(!cache.has(keys[0]));
        assert!(cache.has(keys[2]));
        assert!(cache.has(keys[3]));
    }

    #[test]
    fn memory_cache_crosses_chunk_boundaries() {
        let pyramid = Pyramid::new(2000, 2000, 93).unwrap();
        let cache = ImageCache::new_memory(&pyramid);
        let lv = pyramid.level(0);
        let mut payloads: Vec<(TileKey, Vec<u8>)> = Vec::new();
        for ty in 0..lv.tiles_y {
            for tx in 0..lv.tiles_x {
                let key = TileKey::new(0, tx, ty);
                let (w, h) = pyramid.tile_dims(key);
                let fill = ((tx * 13 + ty * 7) % 251) as u8;
                payloads.push((key, vec![fill; w as usize * h as usize * 3]));
            }
        }
        let total: usize = payloads
            .iter()
            .map(|(_, p)| align8(p.len() as u64) as usize)
            .sum();
        assert!(total > MEM_CHUNK_SIZE);
        let items: Vec<BatchItem<'_>> = payloads
            .iter()
            .map(|(key, payload)| BatchItem {
                key: *key,
                payload,
                codec: TileCodec::Raw,
            })
            .collect();
        let published = cache.append_batch(&items).unwrap();
        assert!(published.iter().all(|&new| new));
        assert_eq!(cache.present_tiles(), lv.tiles_x * lv.tiles_y);
        for (key, payload) in &payloads {
            assert_eq!(
                cache.load_tile(*key).unwrap().as_deref(),
                Some(payload.as_slice())
            );
        }
    }

    #[test]
    fn session_disk_cache_is_deleted_on_drop() {
        let root = temp_root("session");
        let pyramid = Pyramid::new(300, 200, 93).unwrap();
        let spec = spec_for(pyramid.clone(), 501);
        let cache = ImageCache::open_session(&root, spec.clone()).unwrap();
        let dir = cache.dir.clone();
        assert!(dir.starts_with(&root));
        assert!(cache.is_disk());
        let key = TileKey::new(0, 0, 0);
        let (w, h) = pyramid.tile_dims(key);
        let raw = vec![3u8; w as usize * h as usize * 3];
        cache.append_and_publish(key, &raw, TileCodec::Raw).unwrap();
        assert!(dir.join("index.bin").is_file());
        assert!(dir.join("tiles.dat").is_file());
        drop(cache);
        assert!(!dir.exists(), "session cache directory must be purged");

        // A persistent cache in the same root is untouched by cleanup.
        let persistent = ImageCache::open_or_create(&root, spec, false).unwrap();
        let keep = persistent.dir.clone();
        drop(persistent);
        assert!(keep.is_dir());
        assert_eq!(cleanup_stale_sessions(&root), 0);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn stale_session_dirs_are_cleaned_but_locked_ones_kept() {
        let root = temp_root("stale-session");
        let pyramid = Pyramid::new(300, 200, 93).unwrap();
        let spec = spec_for(pyramid, 77);
        let live = ImageCache::open_session(&root, spec.clone()).unwrap();
        let live_dir = live.dir.clone();
        let dead_dir = root.join(format!("{SESSION_PREFIX}{}-p1-deadbeef", spec.dir_name()));
        fs::create_dir_all(&dead_dir).unwrap();
        // A stale owned session dir has a lock file; stale lockless dirs are
        // also removable once they are old enough.
        fs::write(dead_dir.join("lock"), b"").unwrap();
        // An unrelated user directory that merely starts with the session
        // prefix must never be treated as a stale cache.
        let unrelated = root.join(format!("{SESSION_PREFIX}backup"));
        fs::create_dir_all(&unrelated).unwrap();
        fs::write(unrelated.join("notes.txt"), b"keep me").unwrap();
        assert_eq!(cleanup_stale_sessions(&root), 1);
        assert!(!dead_dir.exists());
        assert!(unrelated.is_dir());
        assert!(live_dir.is_dir(), "locked live session must be kept");
        drop(live);
        assert!(!live_dir.exists());
        let _ = fs::remove_dir_all(&root);
    }

    fn fill_missing_raw(cache: &ImageCache) {
        for level in 0..=cache.pyramid.max_level() {
            let lv = cache.pyramid.level(level);
            for ty in 0..lv.tiles_y {
                for tx in 0..lv.tiles_x {
                    let key = TileKey::new(level, tx, ty);
                    if cache.has(key) {
                        continue;
                    }
                    let (w, h) = cache.pyramid.tile_dims(key);
                    let raw = vec![0u8; w as usize * h as usize * 3];
                    cache.append_and_publish(key, &raw, TileCodec::Raw).unwrap();
                }
            }
        }
    }

    #[test]
    fn append_read_roundtrip_and_reopen() {
        let root = temp_root("roundtrip");
        let pyramid = Pyramid::new(300, 200, 93).unwrap();
        let spec = spec_for(pyramid.clone(), 999);
        let cache = ImageCache::open_or_create(&root, spec.clone(), false).unwrap();
        let key = TileKey::new(0, 0, 0);
        let (w, h) = pyramid.tile_dims(key);
        let raw = vec![77u8; w as usize * h as usize * 3];
        assert!(cache.append_and_publish(key, &raw, TileCodec::Raw).unwrap());
        assert!(!cache.append_and_publish(key, &raw, TileCodec::Raw).unwrap());
        assert_eq!(cache.load_tile(key).unwrap().unwrap(), raw);
        fill_missing_raw(&cache);
        cache.mark_complete().unwrap();
        drop(cache);

        let reopened = ImageCache::open_or_create(&root, spec, false).unwrap();
        assert!(reopened.is_complete());
        assert_eq!(reopened.load_tile(key).unwrap().unwrap(), raw);
        drop(reopened);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn concurrent_owner_gets_private_cache() {
        let root = temp_root("lock");
        let pyramid = Pyramid::new(300, 200, 93).unwrap();
        let spec = spec_for(pyramid, 42);
        let first = ImageCache::open_or_create(&root, spec.clone(), false).unwrap();
        let second = ImageCache::open_or_create(&root, spec.clone(), false).unwrap();
        assert_ne!(first.dir, second.dir);
        assert!(second.dir.starts_with(&root));
        let third = ImageCache::open_or_create(&root, spec, true).unwrap();
        assert_ne!(third.dir, first.dir);
        assert_ne!(third.dir, second.dir);
        drop((first, second, third));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn corrupted_index_is_rebuilt() {
        let root = temp_root("corrupt");
        let pyramid = Pyramid::new(300, 200, 93).unwrap();
        let spec = spec_for(pyramid, 7);
        let cache = ImageCache::open_or_create(&root, spec.clone(), false).unwrap();
        let dir = cache.dir.clone();
        drop(cache);
        fs::write(dir.join("index.bin"), b"garbage").unwrap();
        let rebuilt = ImageCache::open_or_create(&root, spec, false).unwrap();
        assert!(!rebuilt.is_complete());
        assert_eq!(rebuilt.data_bytes(), 0);
        drop(rebuilt);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn raw_payload_length_mismatch_invalidates_index_on_open() {
        let root = temp_root("raw-len");
        let pyramid = Pyramid::new(300, 200, 93).unwrap();
        let spec = spec_for(pyramid.clone(), 25);
        let cache = ImageCache::open_or_create(&root, spec.clone(), false).unwrap();
        let key = TileKey::new(0, 0, 0);
        let (w, h) = pyramid.tile_dims(key);
        let good = vec![7u8; w as usize * h as usize * 3];
        cache
            .append_and_publish(key, &good, TileCodec::Raw)
            .unwrap();
        cache.mark_complete().unwrap();
        let dir = cache.dir.clone();
        drop(cache);
        // Corrupt the payload length in the index to a structurally valid but
        // wrong Raw length; reopening must reject and rebuild the cache.
        let index_path = dir.join("index.bin");
        let mut index = fs::read(&index_path).unwrap();
        let slot = INDEX_HEADER_LEN as usize;
        index[slot + 8..slot + 12].copy_from_slice(&((good.len() - 3) as u32).to_le_bytes());
        fs::write(&index_path, index).unwrap();
        let rebuilt = ImageCache::open_or_create(&root, spec, false).unwrap();
        assert!(!rebuilt.is_complete());
        assert_eq!(rebuilt.present_tiles(), 0);
        assert_eq!(rebuilt.data_bytes(), 0);
        drop(rebuilt);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn jpeg_tile_roundtrip() {
        let w = 37u32;
        let h = 23u32;
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                rgb.push((x * 7) as u8);
                rgb.push((y * 11) as u8);
                rgb.push(((x + y) * 5) as u8);
            }
        }
        let jpg = encode_tile_jpeg(&rgb, w, h, 93).unwrap();
        assert!(jpg.len() > 100);
        let dec = decode_tile_jpeg(&jpg, w, h).unwrap();
        assert_eq!(dec.len(), rgb.len());
        // Decoding with a smaller expected size must be rejected.
        assert!(decode_tile_jpeg(&jpg, w - 1, h).is_err());
    }

    #[test]
    fn prune_skips_locked_and_keeps_current() {
        let root = temp_root("prune");
        let pyramid = Pyramid::new(300, 200, 93).unwrap();
        let keep = ImageCache::open_or_create(&root, spec_for(pyramid.clone(), 1), false).unwrap();
        let active =
            ImageCache::open_or_create(&root, spec_for(pyramid.clone(), 2), false).unwrap();
        // `active` is locked by this process just like another running
        // GigaViewer instance, so eviction must skip it.
        prune_cache_root(&root, &keep.dir, 1);
        assert!(keep.dir.is_dir());
        assert!(active.dir.is_dir());
        drop((keep, active));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn batch_append_publishes_and_reopens() {
        let root = temp_root("batch");
        let pyramid = Pyramid::new(700, 300, 93).unwrap();
        let spec = spec_for(pyramid.clone(), 1234);
        let cache = ImageCache::open_or_create(&root, spec.clone(), false).unwrap();
        let k0 = TileKey::new(0, 0, 0);
        let k1 = TileKey::new(0, 2, 1);
        let (w0, h0) = pyramid.tile_dims(k0);
        let (w1, h1) = pyramid.tile_dims(k1);
        let p0 = vec![11u8; w0 as usize * h0 as usize * 3];
        let p1 = vec![99u8; w1 as usize * h1 as usize * 3];
        let items = [
            BatchItem {
                key: k0,
                payload: &p0,
                codec: TileCodec::Raw,
            },
            BatchItem {
                key: k1,
                payload: &p1,
                codec: TileCodec::Raw,
            },
            BatchItem {
                key: k0,
                payload: &p0,
                codec: TileCodec::Raw,
            },
        ];
        let published = cache.append_batch(&items).unwrap();
        assert_eq!(published, vec![true, true, false]);
        assert_eq!(cache.present_tiles(), 2);
        assert_eq!(cache.load_tile(k0).unwrap().unwrap(), p0);
        assert_eq!(cache.load_tile(k1).unwrap().unwrap(), p1);
        fill_missing_raw(&cache);
        cache.mark_complete().unwrap();
        drop(cache);

        let reopened = ImageCache::open_or_create(&root, spec, false).unwrap();
        assert!(reopened.is_complete());
        assert_eq!(reopened.present_tiles(), pyramid.total_tiles);
        assert_eq!(reopened.load_tile(k0).unwrap().unwrap(), p0);
        assert_eq!(reopened.load_tile(k1).unwrap().unwrap(), p1);
        drop(reopened);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn prune_evicts_old_unlocked_caches() {
        let root = temp_root("prune-old");
        let pyramid = Pyramid::new(300, 200, 93).unwrap();
        let keep = ImageCache::open_or_create(&root, spec_for(pyramid.clone(), 10), false).unwrap();
        let old = ImageCache::open_or_create(&root, spec_for(pyramid, 11), false).unwrap();
        let old_dir = old.dir.clone();
        // Write a little payload so the eviction has something to reclaim.
        let key = TileKey::new(0, 0, 0);
        let (w, h) = old.pyramid.tile_dims(key);
        let raw = vec![1u8; w as usize * h as usize * 3];
        old.append_and_publish(key, &raw, TileCodec::Raw).unwrap();
        drop(old);
        let budget = dir_size(&keep.dir) + 16;
        prune_cache_root(&root, &keep.dir, budget);
        assert!(keep.dir.is_dir(), "current cache must never be evicted");
        assert!(!old_dir.exists(), "unlocked old cache should be evicted");
        drop(keep);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn clear_unlocked_cache_root_keeps_owned_cache() {
        let root = temp_root("clear");
        let pyramid = Pyramid::new(300, 200, 93).unwrap();
        let owned =
            ImageCache::open_or_create(&root, spec_for(pyramid.clone(), 20), false).unwrap();
        let other_dir = {
            let other = ImageCache::open_or_create(&root, spec_for(pyramid, 21), false).unwrap();
            let dir = other.dir.clone();
            drop(other);
            dir
        };
        assert!(other_dir.is_dir());
        // Unrelated directories under a user-supplied cache root must never be
        // deleted just because they contain a file named `lock`/`index.bin`.
        let unrelated = root.join("notes");
        fs::create_dir_all(&unrelated).unwrap();
        fs::write(unrelated.join("lock"), b"not a cache").unwrap();
        let false_positive = root.join("album-q93");
        fs::create_dir_all(&false_positive).unwrap();
        fs::write(false_positive.join("index.bin"), b"not a cache").unwrap();
        assert_eq!(clear_unlocked_cache_root(&root), 1);
        assert!(!other_dir.exists());
        assert!(owned.dir.is_dir(), "locked current cache must be kept");
        assert!(unrelated.is_dir());
        assert!(false_positive.is_dir());
        drop(owned);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cache_directory_includes_jpeg_quality() {
        let pyramid93 = Pyramid::new(300, 200, 93).unwrap();
        let pyramid97 = Pyramid::new(300, 200, 97).unwrap();
        assert_ne!(
            spec_for(pyramid93, 5).dir_name(),
            spec_for(pyramid97, 5).dir_name()
        );
    }

    #[test]
    fn sparse_owned_batch_shares_payloads_and_honors_job_tokens() {
        let pyramid = Pyramid::new(1024, 1024, 93).unwrap();
        let k0 = TileKey::new(0, 0, 0);
        let k1 = TileKey::new(0, 1, 0);
        let k2 = TileKey::new(0, 2, 0);
        let k3 = TileKey::new(0, 3, 0);
        let (w, h) = pyramid.tile_dims(k0);
        let tile_bytes = w as usize * h as usize * 3;
        let cache = ImageCache::new_sparse_with_bytes(&pyramid, (tile_bytes * 2) as u64);
        let p0 = Arc::new(vec![10u8; tile_bytes]);
        let p1 = Arc::new(vec![20u8; tile_bytes]);
        let p2 = Arc::new(vec![30u8; tile_bytes]);
        let p3 = Arc::new(vec![40u8; tile_bytes]);

        // A job that does not own protection cannot publish.
        assert_eq!(
            cache
                .publish_owned(k0, p0.clone(), TileCodec::Raw, Some(4))
                .unwrap(),
            PublishOutcome::StaleJob
        );

        let plan = cache.prepare_sparse_job(5, &[k0, k1], &[k2]);
        assert_eq!(plan.required_missing, vec![k0, k1]);
        assert_eq!(plan.guard_missing, vec![k2]);

        let items = vec![
            OwnedBatchItem {
                key: k0,
                payload: p0.clone(),
                codec: TileCodec::Raw,
            },
            OwnedBatchItem {
                key: k1,
                payload: p1.clone(),
                codec: TileCodec::Raw,
            },
            OwnedBatchItem {
                key: k2,
                payload: p2.clone(),
                codec: TileCodec::Raw,
            },
        ];
        assert_eq!(
            cache.publish_owned_batch(items, Some(5)).unwrap(),
            vec![
                PublishOutcome::Published,
                PublishOutcome::Published,
                // The two-tile budget is full of protected tiles.
                PublishOutcome::Rejected,
            ]
        );
        // Raw sparse loads return the same allocation that was published.
        let loaded = cache.load_tile_arc(k0).unwrap().unwrap();
        assert!(Arc::ptr_eq(&loaded, &p0));
        assert!(cache.has(k0));
        assert!(cache.has(k1));
        assert!(!cache.has(k2));

        // A newer job protects only k2; k0/k1 become evictable.
        let plan = cache.prepare_sparse_job(6, &[k2], &[]);
        assert_eq!(plan.required_missing, vec![k2]);
        assert_eq!(
            cache
                .publish_owned(k2, p2.clone(), TileCodec::Raw, Some(6))
                .unwrap(),
            PublishOutcome::Published
        );
        // k0 was touched by the load above, so k1 is the LRU victim.
        assert!(cache.has(k0));
        assert!(!cache.has(k1));
        assert!(cache.has(k2));
        // The superseded job can no longer publish or evict anything.
        assert_eq!(
            cache
                .publish_owned(k3, p3, TileCodec::Raw, Some(5))
                .unwrap(),
            PublishOutcome::StaleJob
        );
        assert!(!cache.has(k3));
        assert_eq!(
            cache
                .publish_owned(k0, p0, TileCodec::Raw, Some(6))
                .unwrap(),
            PublishOutcome::AlreadyPresent
        );
    }

    #[test]
    fn provisional_tiles_are_missing_for_refinement_and_revision_changes() {
        let pyramid = Pyramid::new(1024, 1024, 93).unwrap();
        let k0 = TileKey::new(0, 0, 0);
        let (w, h) = pyramid.tile_dims(k0);
        let tile_bytes = w as usize * h as usize * 3;
        let cache = ImageCache::new_sparse_with_bytes(&pyramid, (tile_bytes * 2) as u64);
        let preview = Arc::new(vec![10u8; tile_bytes]);
        let final_tile = Arc::new(vec![30u8; tile_bytes]);
        let _ = cache.prepare_sparse_job(1, &[k0], &[]);
        assert_eq!(
            cache
                .publish_preview_batch(
                    vec![OwnedBatchItem {
                        key: k0,
                        payload: preview.clone(),
                        codec: TileCodec::Raw,
                    }],
                    Some(1)
                )
                .unwrap(),
            vec![PublishOutcome::Published]
        );
        assert!(cache.has(k0));
        assert!(!cache.has_final(k0));
        let preview_revision = cache.tile_revision(k0).unwrap();
        let plan = cache.prepare_sparse_job(2, &[k0], &[]);
        assert_eq!(plan.required_missing, vec![k0]);
        assert_eq!(
            cache
                .publish_owned(k0, final_tile.clone(), TileCodec::Raw, Some(2))
                .unwrap(),
            PublishOutcome::Refined
        );
        assert!(cache.has_final(k0));
        let final_revision = cache.tile_revision(k0).unwrap();
        assert_ne!(preview_revision, final_revision);
        let loaded = cache.load_tile_arc_versioned(k0).unwrap().unwrap();
        assert!(!loaded.provisional);
        assert_eq!(loaded.revision, final_revision);
        assert!(Arc::ptr_eq(&loaded.rgb, &final_tile));
    }

    #[test]
    fn refinement_payload_growth_obeys_budget_and_updates_stats_on_reject() {
        let pyramid = Pyramid::new(1024, 1024, 93).unwrap();
        let k0 = TileKey::new(0, 0, 0);
        let k1 = TileKey::new(0, 1, 0);
        let (w, h) = pyramid.tile_dims(k0);
        let t = w as usize * h as usize * 3;
        let cache = ImageCache::new_sparse_with_bytes(&pyramid, (t * 3) as u64);
        let _ = cache.prepare_sparse_job(1, &[k0, k1], &[]);
        let preview = |v: u8| Arc::new(vec![v; t]);
        assert_eq!(
            cache
                .publish_preview_batch(
                    vec![
                        OwnedBatchItem {
                            key: k0,
                            payload: preview(1),
                            codec: TileCodec::Raw,
                        },
                        OwnedBatchItem {
                            key: k1,
                            payload: preview(2),
                            codec: TileCodec::Raw,
                        },
                    ],
                    Some(1)
                )
                .unwrap(),
            vec![PublishOutcome::Published, PublishOutcome::Published]
        );
        // Growing the first preview to 2*t fits exactly (3*t total).
        assert_eq!(
            cache
                .publish_owned(k0, Arc::new(vec![3u8; 2 * t]), TileCodec::Raw, Some(1))
                .unwrap(),
            PublishOutcome::Refined
        );
        assert_eq!(cache.data_bytes(), (3 * t) as u64);
        // Growing the second one would exceed the budget; the refinement is
        // rejected without breaking the bytes accounting.
        assert_eq!(
            cache
                .publish_owned(k1, Arc::new(vec![4u8; 2 * t]), TileCodec::Raw, Some(1))
                .unwrap(),
            PublishOutcome::Rejected
        );
        assert_eq!(cache.data_bytes(), (3 * t) as u64);
        assert!(!cache.has_final(k1));
        assert_eq!(cache.present_tiles(), 2);

        // Evict-then-reject: make_room evicts k1 before discovering that the
        // protected k0 cannot be evicted; stats must still reflect the eviction.
        let cache = ImageCache::new_sparse_with_bytes(&pyramid, (t * 3) as u64);
        let _ = cache.prepare_sparse_job(10, &[k0], &[]);
        assert_eq!(
            cache
                .publish_owned(k0, Arc::new(vec![5u8; 2 * t]), TileCodec::Raw, Some(10))
                .unwrap(),
            PublishOutcome::Published
        );
        cache.clear_sparse_protected(10);
        let k2 = TileKey::new(0, 2, 0);
        assert_eq!(
            cache
                .publish_owned(k1, Arc::new(vec![6u8; t]), TileCodec::Raw, None)
                .unwrap(),
            PublishOutcome::Published
        );
        assert_eq!(cache.data_bytes(), (3 * t) as u64);
        let _ = cache.prepare_sparse_job(11, &[k0, k2], &[]);
        assert_eq!(
            cache
                .publish_owned(k2, Arc::new(vec![7u8; 2 * t]), TileCodec::Raw, Some(11))
                .unwrap(),
            PublishOutcome::Rejected
        );
        assert!(!cache.has(k1));
        assert!(cache.has_final(k0));
        assert_eq!(cache.data_bytes(), (2 * t) as u64);
        assert_eq!(cache.present_tiles(), 1);
    }

    #[test]
    fn preview_tiles_are_provisional_and_refined_in_place() {
        let pyramid = Pyramid::new(1024, 1024, 93).unwrap();
        let k0 = TileKey::new(0, 0, 0);
        let k1 = TileKey::new(0, 1, 0);
        let (w, h) = pyramid.tile_dims(k0);
        let tile_bytes = w as usize * h as usize * 3;
        let cache = ImageCache::new_sparse_with_bytes(&pyramid, (tile_bytes * 4) as u64);
        let preview0 = Arc::new(vec![10u8; tile_bytes]);
        let preview1 = Arc::new(vec![20u8; tile_bytes]);
        let final0 = Arc::new(vec![30u8; tile_bytes]);
        let final1 = Arc::new(vec![40u8; tile_bytes]);
        let _plan = cache.prepare_sparse_job(7, &[k0, k1], &[]);
        let items = |a: &Arc<Vec<u8>>, b: &Arc<Vec<u8>>| {
            vec![
                OwnedBatchItem {
                    key: k0,
                    payload: a.clone(),
                    codec: TileCodec::Raw,
                },
                OwnedBatchItem {
                    key: k1,
                    payload: b.clone(),
                    codec: TileCodec::Raw,
                },
            ]
        };
        assert_eq!(
            cache
                .publish_preview_batch(items(&preview0, &preview1), Some(7))
                .unwrap(),
            vec![PublishOutcome::Published, PublishOutcome::Published]
        );
        let loaded = cache.load_tile_arc(k0).unwrap().unwrap();
        assert!(Arc::ptr_eq(&loaded, &preview0));
        // A second preview pass never overwrites a provisional or final tile.
        assert_eq!(
            cache
                .publish_preview_batch(items(&final0, &final1), Some(7))
                .unwrap(),
            vec![
                PublishOutcome::AlreadyPresent,
                PublishOutcome::AlreadyPresent
            ]
        );
        let loaded = cache.load_tile_arc(k0).unwrap().unwrap();
        assert!(Arc::ptr_eq(&loaded, &preview0));
        // Final decode replaces provisional payloads in place and reports it.
        assert_eq!(
            cache
                .publish_owned_batch(items(&final0, &final1), Some(7))
                .unwrap(),
            vec![PublishOutcome::Refined, PublishOutcome::Refined]
        );
        let loaded = cache.load_tile_arc(k0).unwrap().unwrap();
        assert!(Arc::ptr_eq(&loaded, &final0));
        let loaded = cache.load_tile_arc(k1).unwrap().unwrap();
        assert!(Arc::ptr_eq(&loaded, &final1));
        // Once refined, later decodes see a normal already-present tile.
        assert_eq!(
            cache
                .publish_owned_batch(items(&preview0, &preview1), Some(7))
                .unwrap(),
            vec![
                PublishOutcome::AlreadyPresent,
                PublishOutcome::AlreadyPresent
            ]
        );
        let loaded = cache.load_tile_arc(k0).unwrap().unwrap();
        assert!(Arc::ptr_eq(&loaded, &final0));
        assert_eq!(
            cache.load_tile(k0).unwrap().unwrap(),
            vec![30u8; tile_bytes]
        );
    }

    #[test]
    fn guard_tiles_are_classified_but_not_protected_in_the_cache_budget() {
        let pyramid = Pyramid::new(1024, 1024, 93).unwrap();
        let k0 = TileKey::new(0, 0, 0);
        let k1 = TileKey::new(0, 1, 0);
        let k3 = TileKey::new(0, 3, 0);
        let (w, h) = pyramid.tile_dims(k0);
        let t = w as usize * h as usize * 3;
        let cache = ImageCache::new_sparse_with_bytes(&pyramid, (t * 2) as u64);

        // k1 starts as a provisional preview owned by an older job.
        let _ = cache.prepare_sparse_job(1, &[k1], &[]);
        assert_eq!(
            cache
                .publish_preview_batch(
                    vec![OwnedBatchItem {
                        key: k1,
                        payload: Arc::new(vec![1u8; t]),
                        codec: TileCodec::Raw,
                    }],
                    Some(1)
                )
                .unwrap(),
            vec![PublishOutcome::Published]
        );

        // A new visible target protects only k0. k1 is a provisional guard
        // neighbor: it is listed as needing final data, but must not be
        // protected or reserved in the cache budget.
        let plan = cache.prepare_sparse_job(2, &[k0], &[k1]);
        assert_eq!(plan.required_missing, vec![k0]);
        assert_eq!(plan.guard_missing, vec![k1]);
        // Fill the other slot with an unprotected newer tile.
        assert_eq!(
            cache
                .publish_owned(k3, Arc::new(vec![3u8; t]), TileCodec::Raw, None)
                .unwrap(),
            PublishOutcome::Published
        );
        // Publishing the visible tile must be able to evict the unprotected
        // guard preview (the older LRU entry) instead of failing or evicting
        // based on neighbor protection.
        assert_eq!(
            cache
                .publish_owned(k0, Arc::new(vec![0u8; t]), TileCodec::Raw, Some(2))
                .unwrap(),
            PublishOutcome::Published
        );
        assert!(cache.has_final(k0));
        assert!(cache.has_final(k3));
        assert!(
            !cache.has(k1),
            "unprotected guard preview should be evicted first"
        );
    }

    #[test]
    fn prepare_sparse_job_protects_cached_tiles_before_recheck() {
        let pyramid = Pyramid::new(1024, 1024, 93).unwrap();
        let k0 = TileKey::new(0, 0, 0);
        let k1 = TileKey::new(0, 1, 0);
        let k2 = TileKey::new(0, 2, 0);
        let (w, h) = pyramid.tile_dims(k0);
        let tile_bytes = w as usize * h as usize * 3;
        let cache = ImageCache::new_sparse_with_bytes(&pyramid, (tile_bytes * 2) as u64);
        let p0 = Arc::new(vec![1u8; tile_bytes]);
        let p1 = Arc::new(vec![2u8; tile_bytes]);
        let p2 = Arc::new(vec![3u8; tile_bytes]);
        cache.append_and_publish(k0, &p0, TileCodec::Raw).unwrap();
        cache.append_and_publish(k1, &p1, TileCodec::Raw).unwrap();
        // k0 is already cached: it must be reported present but still
        // protected so filling the newly missing k2 cannot evict it.
        let plan = cache.prepare_sparse_job(9, &[k0, k2], &[]);
        assert_eq!(plan.required_missing, vec![k2]);
        assert_eq!(
            cache
                .publish_owned(k2, p2, TileCodec::Raw, Some(9))
                .unwrap(),
            PublishOutcome::Published
        );
        assert!(cache.has(k0));
        assert!(!cache.has(k1));
        assert!(cache.has(k2));
    }
}
