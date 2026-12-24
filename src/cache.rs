//! Persistent multi-resolution tile cache.
//!
//! Two files per source image live in `<cache_root>/<name>-<fingerprint>/`:
//!
//! * `index.bin` - a 256-byte header followed by one fixed 16-byte slot per tile
//!   (all pyramid levels, row-major per level). A slot stores the payload's
//!   byte offset/length in `tiles.dat` and its codec. Within one process slots
//!   are published with a release store of the offset, so readers can consume
//!   tiles as soon as they are written.
//! * `tiles.dat` - append-only, 8-byte aligned payload records. Fine levels are
//!   stored as 4:4:4 JPEG tiles (quality 93 by default); coarse levels are raw
//!   RGB for instant loading.
//!
//! A third file, `lock`, is held with an OS advisory lock by the owning
//! process. If a second GigaViewer process wants the same image cache, it uses
//! a private session directory instead of racing on the shared files.
//!
//! The cache survives restarts. An interrupted build resumes: existing slots
//! are reused and missing tiles are filled by a background scan.

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};

use crate::pyramid::{Pyramid, TILE, TileCodec, TileKey};

const INDEX_MAGIC: &[u8; 8] = b"GVIDX001";
const INDEX_HEADER_LEN: u64 = 256;
const INDEX_VERSION: u32 = 1;
const DATA_START: u64 = 4096;
const ENTRY_BYTES: u64 = 16;
const MAX_TILE_BYTES: u32 = 32 * 1024 * 1024;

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
        format!("{}-{:016x}", self.stem, self.source_hash)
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

struct IndexSlot {
    offset: AtomicU64,
    len: AtomicU32,
    codec: AtomicU32,
}

impl IndexSlot {
    fn empty() -> Self {
        Self {
            offset: AtomicU64::new(0),
            len: AtomicU32::new(0),
            codec: AtomicU32::new(0),
        }
    }
}

pub struct ImageCache {
    pub dir: PathBuf,
    pub index_path: PathBuf,
    pub data_path: PathBuf,
    pub pyramid: Pyramid,
    // Held open (and OS-locked) for the lifetime of the cache.
    _lock_file: Arc<File>,
    index_file: File,
    data_file: File,
    entries: Vec<IndexSlot>,
    /// Serializes appends; holds the next data-file write offset.
    write_pos: Mutex<u64>,
    data_bytes: AtomicU64,
    complete: AtomicBool,
}

impl ImageCache {
    /// Opens an existing cache directory for this source or creates a fresh
    /// one. If another process already owns the shared cache, a private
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
        match lock_file.try_lock() {
            Ok(()) => {
                if force_rebuild {
                    clear_cache_files(&dir)?;
                }
                if let Some(cache) = Self::try_open(&dir, &spec, lock_file.clone())? {
                    touch_last_used(&dir);
                    return Ok(Arc::new(cache));
                }
                clear_cache_files(&dir)?;
                let cache = Self::create(&dir, &spec, lock_file)?;
                touch_last_used(&dir);
                Ok(Arc::new(cache))
            }
            Err(TryLockError::WouldBlock) => Self::create_private(cache_root, &spec),
            Err(TryLockError::Error(e)) => {
                Err(e).with_context(|| format!("cannot lock cache directory {}", dir.display()))
            }
        }
    }

    /// Creates an isolated cache when another process owns the shared one.
    fn create_private(cache_root: &Path, spec: &CacheSpec) -> Result<Arc<Self>> {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = cache_root.join(format!(
            "{}-p{}-{nonce:x}",
            spec.dir_name(),
            std::process::id()
        ));
        fs::create_dir_all(&dir)
            .with_context(|| format!("cannot create session cache {}", dir.display()))?;
        let lock_file = Arc::new(open_lock_file(&dir)?);
        if let Err(TryLockError::WouldBlock) = lock_file.try_lock() {
            bail!("session cache lock unexpectedly busy: {}", dir.display());
        }
        let cache = Self::create(&dir, spec, lock_file)?;
        touch_last_used(&dir);
        Ok(Arc::new(cache))
    }

    fn try_open(dir: &Path, spec: &CacheSpec, lock_file: Arc<File>) -> Result<Option<Self>> {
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
        let mut header = [0u8; INDEX_HEADER_LEN as usize];
        if read_exact_at(&index_file, 0, &mut header).is_err() {
            return Ok(None);
        }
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
        let count = spec.pyramid.total_tiles as usize;
        let need_len = INDEX_HEADER_LEN + count as u64 * ENTRY_BYTES;
        let Ok(idx_meta) = fs::metadata(&index_path) else {
            return Ok(None);
        };
        let Ok(data_meta) = fs::metadata(&data_path) else {
            return Ok(None);
        };
        if idx_meta.len() < need_len || data_meta.len() < DATA_START {
            return Ok(None);
        }
        let Some(raw_len) = (count as u64)
            .checked_mul(ENTRY_BYTES)
            .and_then(|n| usize::try_from(n).ok())
        else {
            return Ok(None);
        };
        let mut raw = vec![0u8; raw_len];
        if read_exact_at(&index_file, INDEX_HEADER_LEN, &mut raw).is_err() {
            return Ok(None);
        }
        let mut entries = Vec::with_capacity(count);
        let mut max_end = DATA_START;
        for i in 0..count {
            let b = &raw[i * 16..(i + 1) * 16];
            let off = le_u64(&b[0..8]);
            let len = le_u32(&b[8..12]);
            let codec = le_u32(&b[12..16]);
            if off != 0 {
                if off < DATA_START
                    || len == 0
                    || len > MAX_TILE_BYTES
                    || TileCodec::from_u32(codec).is_none()
                {
                    return Ok(None);
                }
                let Some(end) = off.checked_add(len as u64) else {
                    return Ok(None);
                };
                if end > data_meta.len() {
                    return Ok(None);
                }
                max_end = max_end.max(align8(end));
            }
            entries.push(IndexSlot {
                offset: AtomicU64::new(off),
                len: AtomicU32::new(len),
                codec: AtomicU32::new(codec),
            });
        }
        let complete = (le_u64(&header[OFF_FLAGS as usize..]) & FLAG_COMPLETE) != 0;
        Ok(Some(Self {
            dir: dir.to_path_buf(),
            index_path,
            data_path,
            pyramid: spec.pyramid.clone(),
            _lock_file: lock_file,
            index_file,
            data_file,
            entries,
            write_pos: Mutex::new(max_end),
            data_bytes: AtomicU64::new(max_end - DATA_START),
            complete: AtomicBool::new(complete),
        }))
    }

    fn create(dir: &Path, spec: &CacheSpec, lock_file: Arc<File>) -> Result<Self> {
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
        write_all_at(&index_file, 0, &header)
            .with_context(|| format!("cannot write {}", index_path.display()))?;

        let data_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&data_path)
            .with_context(|| format!("cannot create {}", data_path.display()))?;
        data_file.set_len(DATA_START)?;

        let entries = (0..count).map(|_| IndexSlot::empty()).collect();
        Ok(Self {
            dir: dir.to_path_buf(),
            index_path,
            data_path,
            pyramid: spec.pyramid.clone(),
            _lock_file: lock_file,
            index_file,
            data_file,
            entries,
            write_pos: Mutex::new(DATA_START),
            data_bytes: AtomicU64::new(0),
            complete: AtomicBool::new(false),
        })
    }

    pub fn is_complete(&self) -> bool {
        self.complete.load(Ordering::Acquire)
    }

    pub fn entry(&self, key: TileKey) -> Option<(u64, u32, TileCodec)> {
        if !self.pyramid.contains(key) {
            return None;
        }
        let slot = &self.entries[self.pyramid.entry_id(key) as usize];
        let offset = slot.offset.load(Ordering::Acquire);
        if offset == 0 {
            return None;
        }
        let len = slot.len.load(Ordering::Relaxed);
        let codec = TileCodec::from_u32(slot.codec.load(Ordering::Relaxed))?;
        Some((offset, len, codec))
    }

    pub fn has(&self, key: TileKey) -> bool {
        self.entry(key).is_some()
    }

    pub fn data_bytes(&self) -> u64 {
        self.data_bytes.load(Ordering::Relaxed)
    }

    pub fn dir_size_bytes(&self) -> u64 {
        fs::metadata(&self.index_path).map(|m| m.len()).unwrap_or(0)
            + fs::metadata(&self.data_path).map(|m| m.len()).unwrap_or(0)
    }

    /// Appends a payload and publishes its index entry. If the tile already
    /// exists, nothing is written and `Ok(false)` is returned.
    pub fn append_and_publish(
        &self,
        key: TileKey,
        payload: &[u8],
        codec: TileCodec,
    ) -> Result<bool> {
        if !self.pyramid.contains(key) {
            bail!("tile {key:?} outside pyramid");
        }
        let len = u32::try_from(payload.len())
            .ok()
            .filter(|&len| len > 0 && len <= MAX_TILE_BYTES)
            .ok_or_else(|| anyhow!("invalid tile payload length {}", payload.len()))?;
        let id = self.pyramid.entry_id(key) as usize;
        let slot = &self.entries[id];
        if slot.offset.load(Ordering::Acquire) != 0 {
            return Ok(false);
        }
        let mut pos = self.write_pos.lock().unwrap();
        // Re-check under the append lock: another thread may have published
        // this slot while we waited for the lock.
        if slot.offset.load(Ordering::Acquire) != 0 {
            return Ok(false);
        }
        let offset = *pos;
        if offset < DATA_START {
            bail!("invalid cache write position");
        }
        write_all_at(&self.data_file, offset, payload)?;
        let aligned = align8(payload.len() as u64);
        let next_pos = offset
            .checked_add(aligned)
            .ok_or_else(|| anyhow!("cache file offset overflow"))?;

        let mut record = [0u8; 16];
        put_u64(&mut record[0..8], offset);
        put_u32(&mut record[8..12], len);
        put_u32(&mut record[12..16], codec as u32);
        // If this index write fails, the append lock is released without
        // advancing `pos`, so the next append reuses the orphaned payload
        // space and the partial record is never published in memory.
        write_all_at(
            &self.index_file,
            INDEX_HEADER_LEN + id as u64 * ENTRY_BYTES,
            &record,
        )?;
        *pos = next_pos;
        self.data_bytes
            .store(next_pos - DATA_START, Ordering::Relaxed);

        slot.len.store(len, Ordering::Relaxed);
        slot.codec.store(codec as u32, Ordering::Relaxed);
        // Release store publishes the offset together with len/codec and the
        // data bytes written above; readers pair it with an Acquire load. Keep
        // the append lock until the slot is published so competing writers
        // cannot append the same tile twice.
        slot.offset.store(offset, Ordering::Release);
        drop(pos);
        Ok(true)
    }

    /// Reads and decodes a tile into RGB pixels. Returns `Ok(None)` if the tile
    /// has not been produced yet.
    pub fn load_tile(&self, key: TileKey) -> Result<Option<Vec<u8>>> {
        let Some((offset, len, codec)) = self.entry(key) else {
            return Ok(None);
        };
        let mut raw = vec![0u8; len as usize];
        read_exact_at(&self.data_file, offset, &mut raw)
            .with_context(|| format!("cache read failed for tile {key:?}"))?;
        let (w, h) = self.pyramid.tile_dims(key);
        let expected = w as usize * h as usize * 3;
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
        Ok(Some(rgb))
    }

    pub fn mark_complete(&self) -> Result<()> {
        if self.complete.load(Ordering::Acquire) {
            return Ok(());
        }
        let _guard = self.write_pos.lock().unwrap();
        // Make the payload data durable before publishing the completion flag.
        self.data_file.sync_data()?;
        let mut flags = [0u8; 8];
        put_u64(&mut flags, FLAG_COMPLETE);
        write_all_at(&self.index_file, OFF_FLAGS, &flags)?;
        self.index_file.sync_data()?;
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

pub fn encode_tile_jpeg(rgb: &[u8], width: u32, height: u32, quality: u8) -> Result<Vec<u8>> {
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
    let mut out = Vec::with_capacity((width as usize * height as usize) / 2 + 1024);
    let mut enc = Encoder::new(&mut out, quality);
    enc.set_sampling_factor(SamplingFactor::R_4_4_4);
    enc.encode(rgb, w, h, ColorType::Rgb)
        .map_err(|e| anyhow!("JPEG tile encode failed: {e:?}"))?;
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
            && path.join("index.bin").is_file()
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
        let lock_path = path.join("lock");
        let Ok(lock) = OpenOptions::new().read(true).write(true).open(&lock_path) else {
            continue;
        };
        if lock.try_lock().is_err() {
            continue;
        }
        if fs::remove_dir_all(&path).is_ok() {
            total = total.saturating_sub(size);
        }
        drop(lock);
    }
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
    fn append_read_roundtrip_and_reopen() {
        let root = temp_root("roundtrip");
        let pyramid = Pyramid::new(300, 200, 93).unwrap();
        let spec = spec_for(pyramid.clone(), 999);
        let cache = ImageCache::open_or_create(&root, spec.clone(), false).unwrap();
        let key = TileKey::new(0, 0, 0);
        let (w, h) = pyramid.tile_dims(key);
        let raw = vec![77u8; w as usize * h as usize * 3];
        assert_eq!(pyramid.level(0).codec, TileCodec::Raw);
        assert!(cache.append_and_publish(key, &raw, TileCodec::Raw).unwrap());
        assert!(!cache.append_and_publish(key, &raw, TileCodec::Raw).unwrap());
        assert_eq!(cache.load_tile(key).unwrap().unwrap(), raw);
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
}
