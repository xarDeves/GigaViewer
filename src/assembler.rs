//! Streaming pixel assembly into 256x256 tiles.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Mutex};

use crossbeam_channel::Sender;

use crate::pyramid::{Pyramid, TILE, TileKey};

/// Cooperative cancellation/completion/error signal shared by the GUI, a
/// running decode job, and its writer/assembler.
pub struct JobControl {
    pub job_id: u64,
    pub latest_job: Arc<std::sync::atomic::AtomicU64>,
    stop: AtomicBool,
    error: Mutex<Option<String>>,
}

impl JobControl {
    /// A standalone control that is not superseded by other job requests.
    pub fn standalone(job_id: u64) -> Arc<Self> {
        let latest = Arc::new(std::sync::atomic::AtomicU64::new(job_id));
        Self::new(job_id, latest)
    }

    pub fn new(job_id: u64, latest_job: Arc<std::sync::atomic::AtomicU64>) -> Arc<Self> {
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

/// Compact row-major bitset over full-resolution tiles.
pub struct TileMask {
    tiles_x: u32,
    tiles_y: u32,
    bits: Vec<u64>,
}

impl TileMask {
    pub fn new(tiles_x: u32, tiles_y: u32) -> Option<Self> {
        let count = tiles_x as u64 * tiles_y as u64;
        let words = usize::try_from(count.div_ceil(64)).ok()?;
        let mut bits = Vec::new();
        bits.try_reserve_exact(words).ok()?;
        bits.resize(words, 0);
        Some(Self {
            tiles_x,
            tiles_y,
            bits,
        })
    }

    /// Marks a tile as needed; returns true if it was not marked before.
    pub fn set(&mut self, tx: u32, ty: u32) -> bool {
        if tx >= self.tiles_x || ty >= self.tiles_y {
            return false;
        }
        let idx = ty as usize * self.tiles_x as usize + tx as usize;
        let word = &mut self.bits[idx / 64];
        let bit = 1u64 << (idx % 64);
        let was_set = (*word & bit) != 0;
        *word |= bit;
        !was_set
    }

    pub fn contains(&self, tx: u32, ty: u32) -> bool {
        if tx >= self.tiles_x || ty >= self.tiles_y {
            return false;
        }
        let idx = ty as usize * self.tiles_x as usize + tx as usize;
        (self.bits[idx / 64] & (1u64 << (idx % 64))) != 0
    }
}

/// Per-thread "last tile" cache so consecutive callbacks for the same tile
/// avoid hashing and locking the shard map.
#[derive(Default)]
pub struct ThreadCursor {
    last: Option<(u32, u32, Arc<ActiveTile>)>,
}

struct TileState {
    pixels: Vec<u8>,
    received: u32,
}

type TilePos = (u32, u32);
type TileMap = HashMap<TilePos, Arc<ActiveTile>>;

struct ActiveTile {
    w: u32,
    total: u32,
    state: Mutex<TileState>,
}

impl ActiveTile {
    fn new(w: u32, h: u32) -> Self {
        let total = w * h;
        Self {
            w,
            total,
            state: Mutex::new(TileState {
                pixels: vec![0u8; total as usize * 3],
                received: 0,
            }),
        }
    }
}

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
    /// Optional mask over full-resolution tiles. Pixels outside the mask are
    /// ignored, so demand jobs do not even copy or fold parts of the scan that
    /// are not ancestors of their targets.
    needed_l0: Option<Arc<TileMask>>,
}

const SHARDS: usize = 64;

impl AssemblerShared {
    pub fn new(
        pyramid: Pyramid,
        channels: u8,
        stream_tx: Sender<RawTile>,
        control: Arc<JobControl>,
    ) -> Arc<Self> {
        Self::new_with_mask(pyramid, channels, stream_tx, control, None)
    }

    pub fn new_with_mask(
        pyramid: Pyramid,
        channels: u8,
        stream_tx: Sender<RawTile>,
        control: Arc<JobControl>,
        needed_l0: Option<Arc<TileMask>>,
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
            needed_l0,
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

    fn get_tile(&self, cursor: &mut ThreadCursor, tx: u32, ty: u32) -> Arc<ActiveTile> {
        if let Some((last_tx, last_ty, tile)) = &cursor.last
            && *last_tx == tx
            && *last_ty == ty
        {
            return tile.clone();
        }
        let mut map = self.shard(tx, ty).lock().unwrap();
        let tile = map
            .entry((tx, ty))
            .or_insert_with(|| {
                let (w, h) = self.pyramid.tile_dims(TileKey::new(0, tx, ty));
                self.active_count.fetch_add(1, Ordering::AcqRel);
                Arc::new(ActiveTile::new(w, h))
            })
            .clone();
        drop(map);
        cursor.last = Some((tx, ty, tile.clone()));
        tile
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

            let needed = self
                .needed_l0
                .as_ref()
                .is_none_or(|mask| mask.contains(tx, ty));
            if needed {
                let tile = self.get_tile(cursor, tx, ty);
                let src_slice = &src[src_px * channels..(src_px + n) * channels];
                let completed = {
                    let mut state = tile.state.lock().unwrap();
                    if state.received >= tile.total {
                        None
                    } else {
                        let dest_offset = (ly * tile.w as usize + lx) * 3;
                        let dest = &mut state.pixels[dest_offset..dest_offset + n * 3];
                        match channels {
                            3 => dest.copy_from_slice(src_slice),
                            4 => composite_rgba_to_rgb(src_slice, dest, self.bg),
                            _ => unreachable!("channel count validated in constructor"),
                        }
                        state.received += n as u32;
                        (state.received >= tile.total).then(|| std::mem::take(&mut state.pixels))
                    }
                };
                if let Some(pixels) = completed {
                    let key = (tx, ty);
                    let removed = self.shard(tx, ty).lock().unwrap().remove(&key).is_some();
                    if removed {
                        self.active_count.fetch_sub(1, Ordering::AcqRel);
                    }
                    cursor.last = None;
                    let raw = RawTile {
                        key: TileKey::new(0, tx, ty),
                        pixels: Arc::new(pixels),
                    };
                    let _ = self.stream_tx.send(raw);
                }
            }
            cx += n as i64;
            src_px += n;
            remaining -= n;
        }
    }
}

/// Composites straight-alpha RGBA pixels over `bg` (rounded to nearest).
#[inline]
fn composite_rgba_to_rgb(src: &[u8], dst: &mut [u8], bg: [u8; 3]) {
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
    {
        let a = s[3] as u32;
        if a == 255 {
            d.copy_from_slice(&s[..3]);
        } else if a == 0 {
            d.copy_from_slice(&bg);
        } else {
            let inv = 255 - a;
            d[0] = ((s[0] as u32 * a + bg[0] as u32 * inv + 127) / 255) as u8;
            d[1] = ((s[1] as u32 * a + bg[1] as u32 * inv + 127) / 255) as u8;
            d[2] = ((s[2] as u32 * a + bg[2] as u32 * inv + 127) / 255) as u8;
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
        mask: Option<Arc<TileMask>>,
    ) -> (Arc<AssemblerShared>, Arc<JobControl>, Receiver<RawTile>) {
        let pyramid = Pyramid::new(width, height, 93).unwrap();
        let (tx, rx) = unbounded();
        let control = JobControl::standalone(1);
        let assembler =
            AssemblerShared::new_with_mask(pyramid, channels, tx, control.clone(), mask);
        (assembler, control, rx)
    }

    #[test]
    fn assembles_tiles_across_boundaries_and_edges() {
        let (assembler, _control, rx) = setup(300, 260, 3, None);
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
    fn mask_skips_unneeded_tiles_and_clips_runs() {
        // 600x600 -> 3x3 level-0 tiles; only tile (1,1) is needed.
        let mut mask = TileMask::new(3, 3).unwrap();
        assert!(mask.set(1, 1));
        assert!(!mask.set(1, 1));
        let (assembler, _control, rx) = setup(600, 600, 3, Some(Arc::new(mask)));
        let mut cursor = ThreadCursor::default();
        for y in 0..600usize {
            let row = vec![(y % 251) as u8; 600 * 3];
            assembler.write_run(&mut cursor, 0, y as i64, 600, &row);
        }
        let tiles: Vec<RawTile> = rx.try_iter().collect();
        assert_eq!(tiles.len(), 1);
        assert_eq!(tiles[0].key, TileKey::new(0, 1, 1));
        assert_eq!(tiles[0].pixels.len(), TILE as usize * TILE as usize * 3);

        // Negative x coordinates are clipped without panicking.
        let (assembler2, _control, rx2) = setup(300, 256, 3, None);
        let mut cursor2 = ThreadCursor::default();
        let row = vec![9u8; 300 * 3];
        assembler2.write_run(&mut cursor2, -10, 0, 300, &row);
        assert_eq!(rx2.try_iter().count(), 0);
    }

    #[test]
    fn rgba_is_composited_over_background() {
        let (assembler, _control, rx) = setup(2, 1, 4, None);
        let mut cursor = ThreadCursor::default();
        let pixels = [
            255, 0, 0, 255, 0, 0, 0, 0, 10, 20, 30, 128, 200, 100, 50, 64,
        ];
        assembler.write_run(&mut cursor, 0, 0, 2, &pixels[..8]);
        // First run completes the 2-pixel-wide tile.
        let tile = rx.recv().unwrap();
        assert_eq!(tile.pixels.as_slice(), &[255, 0, 0, 11, 12, 15]);

        // Partial alpha: round((10*128 + 11*127)/255) = 11, and so on.
        let (assembler, _control, rx) = setup(1, 1, 4, None);
        let mut cursor = ThreadCursor::default();
        assembler.write_run(&mut cursor, 0, 0, 1, &pixels[8..12]);
        let tile = rx.recv().unwrap();
        assert_eq!(tile.pixels.as_slice(), &[10, 16, 23]);
    }
}
