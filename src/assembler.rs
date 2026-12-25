//! Streaming pixel assembly into 256x256 tiles.
//!
//! Decoder callback threads write horizontal runs straight into per-tile
//! buffers. Completion is tracked with an atomic pixel counter, so the hot
//! path takes no mutexes; only tile creation and removal touch the sharded
//! map.

use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crossbeam_channel::{SendTimeoutError, Sender};

use crate::pyramid::{Pyramid, TILE, TileKey};

/// Cooperative cancellation/completion/error signal shared by the GUI, a
/// running decode job, and its writer/assembler.
pub struct JobControl {
    pub job_id: u64,
    pub latest_job: Arc<AtomicU64>,
    stop: AtomicBool,
    error: Mutex<Option<String>>,
}

impl JobControl {
    /// A standalone control that is not superseded by other job requests.
    pub fn standalone(job_id: u64) -> Arc<Self> {
        let latest = Arc::new(AtomicU64::new(job_id));
        Self::new(job_id, latest)
    }

    pub fn new(job_id: u64, latest_job: Arc<AtomicU64>) -> Arc<Self> {
        Arc::new(Self {
            job_id,
            latest_job,
            stop: AtomicBool::new(false),
            error: Mutex::new(None),
        })
    }

    /// True when a newer job id has superseded this job.
    pub fn canceled(&self) -> bool {
        self.job_id != self.latest_job.load(Ordering::Acquire)
    }

    pub fn should_stop(&self) -> bool {
        self.stop.load(Ordering::Acquire) || self.canceled()
    }

    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
    }

    pub fn error(&self) -> Option<String> {
        self.error.lock().unwrap().clone()
    }

    /// Records the first error and stops the job.
    pub fn set_error(&self, message: String) {
        let mut error = self.error.lock().unwrap();
        if error.is_none() {
            *error = Some(message);
        }
        drop(error);
        self.stop.store(true, Ordering::Release);
    }
}

/// A completed full-resolution tile ready to be persisted / folded upwards.
pub struct RawTile {
    pub key: TileKey,
    pub pixels: Arc<Vec<u8>>,
}

struct TileBuf {
    w: u32,
    h: u32,
    total: u32,
    /// Single atomic completion word: bits 0..32 hold the number of pixels
    /// reserved so far, bits 32..63 the number of writers currently copying
    /// (excluding `TAKEN`), and bit 63 marks the buffer as completed and taken.
    /// Keeping reservation and writer registration in one atomic update, and
    /// flipping `TAKEN` in the same update that drops the active count to zero,
    /// prevents a later writer from registering/reserving in the gap between a
    /// "last" writer's decrement and its completion check.
    state: AtomicU64,
    /// Per-row pixel coverage bitmaps (4 words = 256 bits per row). A bit is
    /// set atomically before a writer copies; duplicate/overlapping runs are
    /// rejected instead of racing on the same destination bytes.
    row_bits: Box<[AtomicU64]>,
    /// Stable pointer to the pixel allocation owned by `pixels`.
    data: *mut u8,
    pixels: UnsafeCell<Vec<u8>>,
}

// Safety: writers only touch disjoint byte ranges through `data`, which is
// derived once from the owned allocation before sharing. The `Vec` itself is
// only taken by the writer that atomically sets `TAKEN` once every registered
// writer has finished copying and every pixel is reserved; registration is
// impossible afterwards, so no writer can alias the take.
unsafe impl Send for TileBuf {}
unsafe impl Sync for TileBuf {}

impl TileBuf {
    const TAKEN: u64 = 1 << 63;
    const ACTIVE_SHIFT: u32 = 32;
    const COUNT_MASK: u64 = 0xFFFF_FFFF;
    const ACTIVE_MASK: u64 = 0x7FFF_FFFF;

    fn new(w: u32, h: u32) -> Self {
        let total = w * h;
        let mut pixels = vec![0u8; total as usize * 3];
        let data = pixels.as_mut_ptr();
        let row_bits = (0..h as usize * 4)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            w,
            h,
            total,
            state: AtomicU64::new(0),
            row_bits,
            data,
            pixels: UnsafeCell::new(pixels),
        }
    }

    /// Atomically claims the bits of one horizontal run, rejecting any overlap
    /// with pixels already claimed by another run.
    fn claim_run(&self, ly: usize, lx: usize, n: usize) -> bool {
        if ly >= self.h as usize || lx + n > self.w as usize {
            return false;
        }
        let mut x = lx;
        let mut left = n;
        while left > 0 {
            let word = x / 64;
            let bit = x % 64;
            let take = left.min(64 - bit);
            let mask = if take == 64 {
                u64::MAX
            } else {
                ((1u64 << take) - 1) << bit
            };
            let cell = &self.row_bits[ly * 4 + word];
            let mut cur = cell.load(Ordering::Relaxed);
            loop {
                if cur & mask != 0 {
                    return false;
                }
                match cell.compare_exchange_weak(
                    cur,
                    cur | mask,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(actual) => cur = actual,
                }
            }
            x += take;
            left -= take;
        }
        true
    }

    /// Atomically registers a writer and reserves `n` pixels for its run.
    /// Returns false when the buffer is already taken or the reservation would
    /// exceed the tile's pixel count (overlapping/duplicate run).
    #[inline]
    fn reserve_run(&self, n: u32) -> bool {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            if cur & Self::TAKEN != 0 {
                return false;
            }
            let reserved = cur & Self::COUNT_MASK;
            let Some(new_reserved) = reserved.checked_add(n as u64) else {
                return false;
            };
            if new_reserved > self.total as u64 {
                return false;
            }
            let active = (cur >> Self::ACTIVE_SHIFT) & Self::ACTIVE_MASK;
            if active >= Self::ACTIVE_MASK {
                return false;
            }
            let next = new_reserved | ((active + 1) << Self::ACTIVE_SHIFT);
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Marks a registered writer's copy complete. Returns true exactly once:
    /// when it was the final active writer, every pixel was reserved, and the
    /// buffer has been atomically marked `TAKEN` so it is safe to move the
    /// pixel buffer out.
    #[inline]
    fn finish_run(&self) -> bool {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let reserved = cur & Self::COUNT_MASK;
            let active = (cur >> Self::ACTIVE_SHIFT) & Self::ACTIVE_MASK;
            debug_assert!(active >= 1, "finish_run without a matching reserve_run");
            let new_active = active.saturating_sub(1);
            let take = new_active == 0 && reserved == self.total as u64 && cur & Self::TAKEN == 0;
            let mut next = reserved | (new_active << Self::ACTIVE_SHIFT);
            if take {
                next |= Self::TAKEN;
            }
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return take,
                Err(actual) => cur = actual,
            }
        }
    }
}

/// Per-thread last-tile cache so consecutive callbacks for the same tile
/// avoid hashing and locking the shard map (and avoid cloning the `Arc`).
#[derive(Default)]
pub struct ThreadCursor {
    last: Option<((u32, u32), Arc<TileBuf>)>,
}

type TilePos = (u32, u32);
type TileMap = HashMap<TilePos, Arc<TileBuf>>;

/// Shared tile assembler used by decoder callback threads and the JPEG
/// scanline loop.
pub struct AssemblerShared {
    pyramid: Pyramid,
    stream_tx: Sender<RawTile>,
    shards: Vec<Mutex<TileMap>>,
    channels: u8,
    bg: [u8; 3],
    active_count: AtomicI32,
    control: Arc<JobControl>,
}

const SHARDS: usize = 64;

impl AssemblerShared {
    pub fn new(
        pyramid: Pyramid,
        channels: u8,
        stream_tx: Sender<RawTile>,
        control: Arc<JobControl>,
    ) -> Arc<Self> {
        assert!(channels == 3 || channels == 4, "unsupported channel count");
        let shards = (0..SHARDS).map(|_| Mutex::new(HashMap::new())).collect();
        Arc::new(Self {
            pyramid,
            stream_tx,
            shards,
            channels,
            bg: [11, 12, 15], // Keep in sync with the viewer background.
            active_count: AtomicI32::new(0),
            control,
        })
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.pyramid.width, self.pyramid.height)
    }

    pub fn channels(&self) -> u8 {
        self.channels
    }

    pub fn active_tiles(&self) -> i32 {
        self.active_count.load(Ordering::Acquire)
    }

    fn shard(&self, tx: u32, ty: u32) -> &Mutex<TileMap> {
        let hash = tx
            .wrapping_mul(0x9E37_79B9)
            .wrapping_add(ty.wrapping_mul(0x85EB_CA77));
        &self.shards[(hash as usize) & (SHARDS - 1)]
    }

    fn ensure_tile<'a>(&self, cursor: &'a mut ThreadCursor, tx: u32, ty: u32) -> &'a TileBuf {
        let hit = matches!(
            &cursor.last,
            Some(((last_tx, last_ty), _)) if *last_tx == tx && *last_ty == ty
        );
        if !hit {
            let tile = {
                let mut map = self.shard(tx, ty).lock().unwrap();
                if let Some(tile) = map.get(&(tx, ty)) {
                    tile.clone()
                } else {
                    let (w, h) = self.pyramid.tile_dims(TileKey::new(0, tx, ty));
                    let tile = Arc::new(TileBuf::new(w, h));
                    map.insert((tx, ty), tile.clone());
                    self.active_count.fetch_add(1, Ordering::AcqRel);
                    tile
                }
            };
            cursor.last = Some(((tx, ty), tile));
        }
        &cursor.last.as_ref().unwrap().1
    }

    fn send_tile(&self, tile: RawTile) {
        let mut tile = tile;
        loop {
            match self.stream_tx.send_timeout(tile, Duration::from_millis(20)) {
                Ok(()) => return,
                Err(SendTimeoutError::Timeout(returned)) => {
                    if self.control.should_stop() {
                        return;
                    }
                    tile = returned;
                }
                Err(SendTimeoutError::Disconnected(_)) => return,
            }
        }
    }

    /// Writes a horizontal run of pixels. `x` and `y` are full-resolution
    /// canvas coordinates; `src` has `channels` bytes per pixel.
    pub fn write_run(
        &self,
        cursor: &mut ThreadCursor,
        x: i64,
        y: i64,
        num_pixels: usize,
        src: &[u8],
    ) {
        if self.control.should_stop() || num_pixels == 0 || src.is_empty() {
            return;
        }
        let img_w = self.pyramid.width as i64;
        let img_h = self.pyramid.height as i64;
        if y < 0 || y >= img_h {
            return;
        }
        let channels = self.channels as usize;
        if num_pixels
            .checked_mul(channels)
            .is_none_or(|needed| src.len() < needed)
        {
            return;
        }

        // Clip the run horizontally to the image.
        let mut skip = 0usize;
        let mut cx = x;
        if cx < 0 {
            let amount = (-cx).min(num_pixels as i64) as usize;
            skip += amount;
            cx += amount as i64;
        }
        let max_pixels = num_pixels.saturating_sub(skip);
        if max_pixels == 0 || cx >= img_w {
            return;
        }
        let available = (img_w - cx).min(max_pixels as i64) as usize;
        let ty = (y / TILE as i64) as u32;
        let ly = (y % TILE as i64) as usize;

        let mut remaining = available;
        let mut src_px = skip;
        while remaining > 0 {
            let tx = (cx / TILE as i64) as u32;
            let lx = (cx % TILE as i64) as usize;
            let tile_w = TILE.min(self.pyramid.width - tx * TILE) as usize;
            let n = remaining.min(tile_w - lx);
            let src_slice = &src[src_px * channels..(src_px + n) * channels];

            let mut completed: Option<Vec<u8>> = None;
            {
                let tile = self.ensure_tile(cursor, tx, ty);
                let valid = ly < tile.h as usize && lx + n <= tile.w as usize;
                if valid {
                    let dest_offset = (ly * tile.w as usize + lx) * 3;
                    // Register this writer and reserve its pixels in one atomic
                    // update so the final writer cannot finalize while another
                    // run is about to be registered.
                    if !tile.reserve_run(n as u32) || !tile.claim_run(ly, lx, n) {
                        self.control.set_error(format!(
                            "tile ({tx},{ty}) received overlapping or duplicate pixel runs"
                        ));
                        return;
                    }
                    // Safety: `valid` proves the destination range lies inside
                    // the tile's RGB allocation. Reservations are unique and
                    // bounded by `total`, so disjoint pixel runs write disjoint
                    // bytes, and `data` stays valid until the writer that sets
                    // TAKEN moves the Vec out after every registered writer has
                    // finished copying.
                    unsafe {
                        let dest = tile.data.add(dest_offset);
                        match channels {
                            3 => std::ptr::copy_nonoverlapping(src_slice.as_ptr(), dest, n * 3),
                            4 => composite_rgba_to_rgb_ptr(src_slice.as_ptr(), dest, n, self.bg),
                            _ => unreachable!("channel count validated in constructor"),
                        }
                    }
                    if tile.finish_run() {
                        // Safety: finish_run() atomically set TAKEN, which is
                        // only possible once every registered writer completed
                        // its copy (AcqRel on `state`) and all pixels are
                        // reserved. No later writer can register, so this is
                        // the unique owner of the pixel buffer.
                        completed = Some(unsafe { std::mem::take(&mut *tile.pixels.get()) });
                    }
                }
            }
            if let Some(pixels) = completed {
                let removed = self
                    .shard(tx, ty)
                    .lock()
                    .unwrap()
                    .remove(&(tx, ty))
                    .is_some();
                if removed {
                    self.active_count.fetch_sub(1, Ordering::AcqRel);
                }
                cursor.last = None;
                self.send_tile(RawTile {
                    key: TileKey::new(0, tx, ty),
                    pixels: Arc::new(pixels),
                });
            }
            cx += n as i64;
            src_px += n;
            remaining -= n;
        }
    }
}

impl crate::decode::RunSink for AssemblerShared {
    fn dimensions(&self) -> (u32, u32) {
        AssemblerShared::dimensions(self)
    }

    fn channels(&self) -> u8 {
        AssemblerShared::channels(self)
    }

    fn write_run(&self, cursor: &mut ThreadCursor, x: i64, y: i64, num_pixels: usize, src: &[u8]) {
        AssemblerShared::write_run(self, cursor, x, y, num_pixels, src);
    }

    fn active_tiles(&self) -> i32 {
        AssemblerShared::active_tiles(self)
    }
}

/// Composites straight-alpha RGBA pixels over `bg` into packed RGB (rounded
/// to nearest). # Safety: `src` must point to at least `n * 4` readable bytes
/// and `dst` to at least `n * 3` writable bytes, with no overlap.
#[inline]
unsafe fn composite_rgba_to_rgb_ptr(src: *const u8, dst: *mut u8, n: usize, bg: [u8; 3]) {
    let mut s = src;
    let mut d = dst;
    for _ in 0..n {
        // Safety: caller guarantees `n` pixels in both buffers.
        unsafe {
            let a = *s.add(3) as u32;
            if a == 255 {
                *d = *s;
                *d.add(1) = *s.add(1);
                *d.add(2) = *s.add(2);
            } else if a == 0 {
                *d = bg[0];
                *d.add(1) = bg[1];
                *d.add(2) = bg[2];
            } else {
                let inv = 255 - a;
                *d = ((*s as u32 * a + bg[0] as u32 * inv + 127) / 255) as u8;
                *d.add(1) = ((*s.add(1) as u32 * a + bg[1] as u32 * inv + 127) / 255) as u8;
                *d.add(2) = ((*s.add(2) as u32 * a + bg[2] as u32 * inv + 127) / 255) as u8;
            }
            s = s.add(4);
            d = d.add(3);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyramid::TILE;
    use crossbeam_channel::{Receiver, unbounded};

    fn setup(
        width: u32,
        height: u32,
        channels: u8,
    ) -> (Arc<AssemblerShared>, Arc<JobControl>, Receiver<RawTile>) {
        let pyramid = Pyramid::new(width, height, 93).unwrap();
        let (tx, rx) = unbounded();
        let control = JobControl::standalone(1);
        let assembler = AssemblerShared::new(pyramid, channels, tx, control.clone());
        (assembler, control, rx)
    }

    #[test]
    fn assembles_tiles_across_boundaries_and_edges() {
        let (assembler, _control, rx) = setup(300, 260, 3);
        let mut cursor = ThreadCursor::default();
        // Build row-major RGB for the whole 300x260 image.
        let mut image = vec![0u8; 300 * 260 * 3];
        for y in 0..260usize {
            for x in 0..300usize {
                let off = (y * 300 + x) * 3;
                image[off] = x as u8;
                image[off + 1] = y as u8;
                image[off + 2] = (x + y) as u8;
            }
        }
        for y in 0..260usize {
            let row = &image[y * 300 * 3..(y + 1) * 300 * 3];
            assembler.write_run(&mut cursor, 0, y as i64, 300, row);
        }
        assert_eq!(assembler.active_tiles(), 0);
        let mut tiles: Vec<RawTile> = rx.try_iter().collect();
        tiles.sort_by_key(|t| (t.key.ty, t.key.tx));
        assert_eq!(tiles.len(), 4);
        let expected_keys = [
            TileKey::new(0, 0, 0),
            TileKey::new(0, 1, 0),
            TileKey::new(0, 0, 1),
            TileKey::new(0, 1, 1),
        ];
        for (tile, expected_key) in tiles.iter().zip(expected_keys) {
            assert_eq!(tile.key, expected_key);
            let (tw, th) = assembler.pyramid.tile_dims(tile.key);
            assert_eq!(tile.pixels.len(), tw as usize * th as usize * 3);
            // Verify every pixel inside the tile.
            for ly in 0..th as usize {
                for lx in 0..tw as usize {
                    let gx = tile.key.tx as usize * TILE as usize + lx;
                    let gy = tile.key.ty as usize * TILE as usize + ly;
                    let off = (ly * tw as usize + lx) * 3;
                    assert_eq!(
                        &tile.pixels[off..off + 3],
                        &image[(gy * 300 + gx) * 3..(gy * 300 + gx) * 3 + 3]
                    );
                }
            }
        }
    }

    #[test]
    fn writes_are_clipped_and_out_of_range_rows_ignored() {
        // 600x600 -> 3x3 level-0 tiles.
        let (assembler, _control, rx) = setup(600, 600, 3);
        let mut cursor = ThreadCursor::default();
        for y in 0..600usize {
            let row = vec![(y % 251) as u8; 600 * 3];
            assembler.write_run(&mut cursor, 0, y as i64, 600, &row);
        }
        let tiles: Vec<RawTile> = rx.try_iter().collect();
        assert_eq!(tiles.len(), 9);
        assert_eq!(tiles[0].pixels.len(), TILE as usize * TILE as usize * 3);

        // Negative x coordinates are clipped without panicking.
        let (assembler2, _control, rx2) = setup(300, 256, 3);
        let mut cursor2 = ThreadCursor::default();
        let row = vec![9u8; 300 * 3];
        assembler2.write_run(&mut cursor2, -10, 0, 300, &row);
        assert_eq!(rx2.try_iter().count(), 0);
        assembler2.write_run(&mut cursor2, 0, 999, 300, &row);
        assert_eq!(rx2.try_iter().count(), 0);
    }

    #[test]
    fn concurrent_runs_complete_tiles_once() {
        let (assembler, _control, rx) = setup(512, 512, 3);
        let width = 512usize;
        let row = vec![77u8; width * 3];
        let row = Arc::new(row);
        let threads: Vec<_> = (0..4)
            .map(|t| {
                let assembler = assembler.clone();
                let row = row.clone();
                std::thread::spawn(move || {
                    let mut cursor = ThreadCursor::default();
                    // Each thread writes every fourth row, split into runs that
                    // cross tile boundaries.
                    let mut y = t;
                    while y < 512 {
                        for chunk in (0..width).step_by(97) {
                            let n = (width - chunk).min(97);
                            assembler.write_run(
                                &mut cursor,
                                chunk as i64,
                                y as i64,
                                n,
                                &row[chunk * 3..(chunk + n) * 3],
                            );
                        }
                        y += 4;
                    }
                })
            })
            .collect();
        for handle in threads {
            handle.join().unwrap();
        }
        assert_eq!(assembler.active_tiles(), 0);
        let tiles: Vec<RawTile> = rx.try_iter().collect();
        assert_eq!(tiles.len(), 4);
        for tile in tiles {
            assert_eq!(tile.pixels.len(), TILE as usize * TILE as usize * 3);
            assert!(tile.pixels.iter().all(|&b| b == 77));
        }
    }

    #[test]
    fn late_registration_cannot_race_a_finalizing_writer() {
        // A registers and finishes while the tile is still incomplete, then B
        // registers and reserves the remaining pixels before A's completion
        // decision could take effect. Only B may take the buffer.
        let buf = TileBuf::new(2, 1);
        assert!(buf.reserve_run(1));
        assert!(!buf.finish_run());
        assert!(buf.reserve_run(1));
        assert!(buf.finish_run());
        let pixels = unsafe { std::mem::take(&mut *buf.pixels.get()) };
        assert_eq!(pixels.len(), 2 * 3);
        // Once taken, later writers are rejected instead of stealing an empty
        // buffer.
        assert!(!buf.reserve_run(1));

        // Interleaved writers: neither the first nor the second completion may
        // take the buffer while the other registered writer is still copying.
        let buf = TileBuf::new(2, 1);
        assert!(buf.reserve_run(1));
        assert!(buf.reserve_run(1));
        assert!(!buf.finish_run());
        assert!(buf.finish_run());
        let pixels = unsafe { std::mem::take(&mut *buf.pixels.get()) };
        assert_eq!(pixels.len(), 2 * 3);

        // Over-reservation (duplicate/overlapping runs) is rejected without
        // corrupting the reservation count.
        let buf = TileBuf::new(2, 1);
        assert!(buf.reserve_run(1));
        assert!(buf.reserve_run(1));
        assert!(!buf.reserve_run(1));
        assert!(!buf.finish_run());
        assert!(buf.finish_run());
        assert_eq!(unsafe { (&*buf.pixels.get()).len() }, 2 * 3);
    }

    #[test]
    fn overlapping_runs_are_rejected_instead_of_corrupting_a_tile() {
        let (assembler, control, rx) = setup(2, 1, 3);
        let mut cursor = ThreadCursor::default();
        let px = [10u8, 20, 30];
        assembler.write_run(&mut cursor, 0, 0, 1, &px);
        assert!(control.error().is_none());
        // Same pixel again: aggregate count equals the tile size, so count-only
        // detection would miss it; the coverage bitmap must reject it.
        assembler.write_run(&mut cursor, 0, 0, 1, &px);
        assert!(control.error().is_some());
        assert_eq!(rx.try_iter().count(), 0);
        // The job is stopped; the missing second pixel is never finalized.
        assembler.write_run(&mut cursor, 1, 0, 1, &px);
        assert_eq!(rx.try_iter().count(), 0);
    }

    #[test]
    fn concurrent_writers_never_yield_empty_tiles() {
        // Reproduces the registration/finalization race under contention:
        // many threads split rows into short runs and complete tiles while
        // others are still about to register runs for the same tile.
        let (assembler, control, rx) = setup(512, 256, 3);
        let row = Arc::new(vec![123u8; 512 * 3]);
        let mut handles = Vec::new();
        for t in 0..8usize {
            let assembler = assembler.clone();
            let row = row.clone();
            handles.push(std::thread::spawn(move || {
                let mut cursor = ThreadCursor::default();
                let mut y = t;
                while y < 256 {
                    let mut x = 0usize;
                    while x < 512 {
                        let n = ((x + t * 13) % 17 + 1).min(512 - x);
                        assembler.write_run(
                            &mut cursor,
                            x as i64,
                            y as i64,
                            n,
                            &row[x * 3..(x + n) * 3],
                        );
                        x += n;
                        std::thread::yield_now();
                    }
                    y += 8;
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        assert!(control.error().is_none(), "{:?}", control.error());
        let tiles: Vec<RawTile> = rx.try_iter().collect();
        assert_eq!(tiles.len(), 2);
        for tile in tiles {
            assert_eq!(tile.pixels.len(), TILE as usize * TILE as usize * 3);
            assert!(tile.pixels.iter().all(|&b| b == 123));
        }
    }

    #[test]
    fn rgba_is_composited_over_background() {
        let (assembler, _control, rx) = setup(2, 1, 4);
        let mut cursor = ThreadCursor::default();
        let pixels = [
            255, 0, 0, 255, 0, 0, 0, 0, 10, 20, 30, 128, 200, 100, 50, 64,
        ];
        assembler.write_run(&mut cursor, 0, 0, 2, &pixels[..8]);
        // First run completes the 2-pixel-wide tile.
        let tile = rx.recv().unwrap();
        assert_eq!(tile.pixels.as_slice(), &[255, 0, 0, 11, 12, 15]);

        // Partial alpha: round((10*128 + 11*127)/255) = 11, and so on.
        let (assembler, _control, rx) = setup(1, 1, 4);
        let mut cursor = ThreadCursor::default();
        assembler.write_run(&mut cursor, 0, 0, 1, &pixels[8..12]);
        let tile = rx.recv().unwrap();
        assert_eq!(tile.pixels.as_slice(), &[10, 16, 23]);
    }
}
