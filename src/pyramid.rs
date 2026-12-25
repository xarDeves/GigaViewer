//! Tile pyramid geometry and level-of-detail math.

use anyhow::{Result, bail};

/// Tile edge length in level-local pixels.
pub const TILE: u32 = 256;

/// Levels whose pixel count is at or below this threshold are persisted as raw
/// RGB (fast, lossless); finer levels are persisted as high-quality JPEG tiles.
pub const RAW_LEVEL_MAX_PIXELS: u64 = 24_000_000;

/// Quality used for the on-disk JPEG tile cache. 4:4:4 sampling is used so the
/// cache does not introduce chroma subsampling on top of the source image.
pub const CACHE_JPEG_QUALITY: u8 = 93;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum TileCodec {
    Raw = 0,
    Jpeg = 1,
}

impl TileCodec {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Raw),
            1 => Some(Self::Jpeg),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileKey {
    pub level: u32,
    pub tx: u32,
    pub ty: u32,
}

impl TileKey {
    pub fn new(level: u32, tx: u32, ty: u32) -> Self {
        Self { level, tx, ty }
    }

    /// The coarser (2x downsampled) tile that this tile contributes to.
    /// Level numbers grow towards coarser resolutions.
    pub fn parent(self) -> TileKey {
        TileKey::new(self.level + 1, self.tx / 2, self.ty / 2)
    }

    /// Position (0..4, row-major) of this tile inside its 2x2 quadruple.
    pub fn child_slot(self) -> usize {
        ((self.ty & 1) * 2 + (self.tx & 1)) as usize
    }
}

#[derive(Clone, Debug)]
pub struct LevelInfo {
    pub width: u32,
    pub height: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    /// First entry index of this level in the cache index / flattened tile id.
    pub entry_offset: u32,
    pub codec: TileCodec,
}

#[derive(Clone, Debug)]
pub struct Pyramid {
    pub width: u32,
    pub height: u32,
    pub levels: Vec<LevelInfo>,
    pub total_tiles: u32,
    pub raw_from_level: u32,
    pub cache_quality: u8,
}

impl Pyramid {
    pub fn new(width: u32, height: u32, cache_quality: u8) -> Result<Self> {
        if width == 0 || height == 0 {
            bail!("image has zero dimensions");
        }
        let max_pixels = width as u64 * height as u64;
        let raw_from_level = if max_pixels <= RAW_LEVEL_MAX_PIXELS {
            0
        } else {
            let mut level = 0u32;
            loop {
                let (w, h) = scaled_dims(width, height, level);
                if w as u64 * h as u64 <= RAW_LEVEL_MAX_PIXELS || (w == 1 && h == 1) {
                    break level;
                }
                level += 1;
            }
        };

        let mut levels = Vec::new();
        let mut entry_offset = 0u32;
        let mut level = 0u32;
        loop {
            let (w, h) = scaled_dims(width, height, level);
            let tiles_x = w.div_ceil(TILE);
            let tiles_y = h.div_ceil(TILE);
            let tiles = tiles_x as u64 * tiles_y as u64;
            let tiles = u32::try_from(tiles)
                .ok()
                .filter(|t| entry_offset.checked_add(*t).is_some())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "image ({width}x{height}) is too large for the tile pyramid index"
                    )
                })?;
            let codec = if level >= raw_from_level {
                TileCodec::Raw
            } else {
                TileCodec::Jpeg
            };
            levels.push(LevelInfo {
                width: w,
                height: h,
                tiles_x,
                tiles_y,
                entry_offset,
                codec,
            });
            entry_offset += tiles;
            if w == 1 && h == 1 {
                break;
            }
            level += 1;
        }
        Ok(Self {
            width,
            height,
            levels,
            total_tiles: entry_offset,
            raw_from_level,
            cache_quality,
        })
    }

    /// Rejects pyramid sizes whose dense full-image cache index would be
    /// unreasonably large (for example a crafted extreme-aspect JXL header).
    /// The sparse path has no dense index and is not subject to this limit.
    pub fn validate_full_cache_size(&self) -> Result<()> {
        const MAX_FULL_CACHE_TILES: u32 = 8_000_000;
        if self.total_tiles > MAX_FULL_CACHE_TILES {
            bail!(
                "image requires {} tiles, which exceeds the Whole image cache limit of {} tiles; \
                 switch to On-demand sparse loading",
                self.total_tiles,
                MAX_FULL_CACHE_TILES
            );
        }
        Ok(())
    }

    pub fn max_level(&self) -> u32 {
        (self.levels.len() - 1) as u32
    }

    pub fn level(&self, level: u32) -> &LevelInfo {
        &self.levels[level as usize]
    }

    pub fn contains(&self, key: TileKey) -> bool {
        key.level < self.levels.len() as u32
            && key.tx < self.levels[key.level as usize].tiles_x
            && key.ty < self.levels[key.level as usize].tiles_y
    }

    /// Flattened cache entry id (also the index slot).
    pub fn entry_id(&self, key: TileKey) -> u32 {
        let lv = self.level(key.level);
        lv.entry_offset + key.ty * lv.tiles_x + key.tx
    }

    /// Valid pixel size of a tile (edge tiles are smaller).
    pub fn tile_dims(&self, key: TileKey) -> (u32, u32) {
        let lv = self.level(key.level);
        let x0 = key.tx * TILE;
        let y0 = key.ty * TILE;
        (
            lv.width.saturating_sub(x0).min(TILE),
            lv.height.saturating_sub(y0).min(TILE),
        )
    }

    /// Tile rectangle in level-local pixels: (x, y, w, h).
    pub fn tile_rect_in_level(&self, key: TileKey) -> (u32, u32, u32, u32) {
        let (w, h) = self.tile_dims(key);
        (key.tx * TILE, key.ty * TILE, w, h)
    }

    /// Tile rectangle in full-resolution image coordinates: (x0, y0, x1, y1).
    pub fn canvas_rect(&self, key: TileKey) -> (u32, u32, u32, u32) {
        let scale = 1u64 << key.level.min(63);
        let (lx, ly, w, h) = self.tile_rect_in_level(key);
        let x0 = (lx as u64 * scale).min(self.width as u64) as u32;
        let y0 = (ly as u64 * scale).min(self.height as u64) as u32;
        let x1 = ((lx as u64 + w as u64) * scale).min(self.width as u64) as u32;
        let y1 = ((ly as u64 + h as u64) * scale).min(self.height as u64) as u32;
        (x0, y0, x1, y1)
    }

    /// Ancestor tile `steps` levels coarser. Steps beyond the root clamp to
    /// the coarsest level; tile coordinates safely become zero.
    pub fn ancestor(&self, key: TileKey, steps: u32) -> TileKey {
        let level = key.level.saturating_add(steps).min(self.max_level());
        let actual = level - key.level;
        if actual >= 32 {
            TileKey::new(level, 0, 0)
        } else {
            TileKey::new(level, key.tx >> actual, key.ty >> actual)
        }
    }

    /// Chooses the LOD level to sample a tile grid. `scale` is screen points per
    /// full-resolution image pixel; `ppp` is physical pixels per point.
    ///
    /// Rounds `log2(1 / (scale * ppp))` to the nearest level so the tile-texture
    /// pixel footprint on screen stays within roughly [0.71, 1.41) physical
    /// pixels. That avoids both grossly over-sampling the screen (the old
    /// floor-only rule picked up to 4x more texels than the view could show at
    /// power-of-two boundaries) and heavy magnification.
    pub fn display_level(&self, scale: f32, ppp: f32) -> u32 {
        let s = (scale * ppp).max(1e-9);
        let lod = (-s.log2()).round().max(0.0);
        (lod as u32).min(self.max_level())
    }
}

/// Dimensions of level `level` (2^-level scaling, rounded up).
pub fn scaled_dims(width: u32, height: u32, level: u32) -> (u32, u32) {
    let shift = level.min(63);
    let round = (1u64 << shift) - 1;
    let w = ((width as u64 + round) >> shift).max(1) as u32;
    let h = ((height as u64 + round) >> shift).max(1) as u32;
    (w, h)
}

/// Fine tiles at `parent.level - 1` that combine into a coarse parent tile.
pub fn parent_children(pyramid: &Pyramid, parent: TileKey) -> Vec<TileKey> {
    if parent.level == 0 {
        return Vec::new();
    }
    let child_level = parent.level - 1;
    let lv = pyramid.level(child_level);
    let mut out = Vec::with_capacity(4);
    for dy in 0..2 {
        for dx in 0..2 {
            let tx = parent.tx * 2 + dx;
            let ty = parent.ty * 2 + dy;
            if tx < lv.tiles_x && ty < lv.tiles_y {
                out.push(TileKey::new(child_level, tx, ty));
            }
        }
    }
    out
}

/// Downsample a 2x2 block of child tiles into one parent tile using rounded
/// box averages.
///
/// `children` holds up to four child tiles indexed by `dy * 2 + dx`; each entry
/// is `(width, height, rgb)`. Missing children (or pixels outside edge tiles)
/// are skipped. `pw` and `ph` are the parent tile's pixel dimensions.
pub fn downsample_children(children: &[Option<(u32, u32, &[u8])>; 4], pw: u32, ph: u32) -> Vec<u8> {
    // Fast path for interior tiles: every child is a full 256x256 tile and the
    // parent is also full size, so each child maps exactly to one 128x128
    // quadrant of the parent. This is the overwhelmingly common case.
    let full = pw == TILE && ph == TILE && children.iter().all(|child| {
        matches!(child, Some((w, h, rgb)) if *w == TILE && *h == TILE && rgb.len() >= TILE as usize * TILE as usize * 3)
    });
    if full {
        let mut out = vec![0u8; TILE as usize * TILE as usize * 3];
        let half = (TILE / 2) as usize;
        let stride_bytes = TILE as usize * 3;
        for (slot, child) in children.iter().enumerate() {
            let Some((_, _, src)) = child else {
                continue;
            };
            let dx = slot % 2;
            let dy = slot / 2;
            let dst_off = (dy * half * TILE as usize + dx * half) * 3;
            // Safety: `out` is 256x256x3 bytes, the destination quadrant is
            // 128x128 pixels inside it, and `src` was checked above to hold a
            // full 256x256x3 child tile.
            unsafe {
                downsample_quadrant(src.as_ptr(), out.as_mut_ptr().add(dst_off), stride_bytes);
            }
        }
        return out;
    }

    let mut out = vec![0u8; pw as usize * ph as usize * 3];
    let mut cw = [0usize; 4];
    let mut ch = [0usize; 4];
    for (i, child) in children.iter().enumerate() {
        if let Some((w, h, _)) = *child {
            cw[i] = w as usize;
            ch[i] = h as usize;
        }
    }
    for py in 0..ph as usize {
        for px in 0..pw as usize {
            let mut sum = [0u32; 3];
            let mut count = 0u32;
            for (dx, dy) in [(0usize, 0usize), (1, 0), (0, 1), (1, 1)] {
                let cx = px * 2 + dx;
                let cy = py * 2 + dy;
                let slot_x = cx / TILE as usize;
                let slot_y = cy / TILE as usize;
                if slot_x > 1 || slot_y > 1 {
                    continue;
                }
                let slot = slot_y * 2 + slot_x;
                let lx = cx % TILE as usize;
                let ly = cy % TILE as usize;
                if lx >= cw[slot] || ly >= ch[slot] {
                    continue;
                }
                let Some((_, _, rgb)) = children[slot] else {
                    continue;
                };
                let off = (ly * cw[slot] + lx) * 3;
                if off + 3 > rgb.len() {
                    continue;
                }
                sum[0] += rgb[off] as u32;
                sum[1] += rgb[off + 1] as u32;
                sum[2] += rgb[off + 2] as u32;
                count += 1;
            }
            let dst = (py * pw as usize + px) * 3;
            if count == 0 {
                continue;
            }
            let half = count / 2;
            for c in 0..3 {
                out[dst + c] = ((sum[c] + half) / count) as u8;
            }
        }
    }
    out
}

/// Downsamples one full 256x256 RGB child tile into a 128x128 quadrant.
/// # Safety
/// `src` must point to at least 256*256*3 readable bytes, `dst` to at least
/// 128 rows of 128 RGB pixels starting at a 256-pixel-wide row stride.
#[inline]
unsafe fn downsample_quadrant(src: *const u8, dst: *mut u8, dst_stride_bytes: usize) {
    const SRC_STRIDE: usize = TILE as usize * 3;
    const HALF: usize = (TILE / 2) as usize;
    for y in 0..HALF {
        // Safety: y < 128, source rows 2y and 2y+1 are inside 256 rows.
        let r0 = unsafe { src.add(y * 2 * SRC_STRIDE) };
        let r1 = unsafe { r0.add(SRC_STRIDE) };
        let drow = unsafe { dst.add(y * dst_stride_bytes) };
        for x in 0..HALF {
            // Safety: x < 128; each iteration reads 6 bytes per row (two RGB
            // pixels) within the 256-pixel row and writes 3 bytes within the
            // 128-pixel destination row.
            unsafe {
                let s0 = r0.add(x * 6);
                let s1 = r1.add(x * 6);
                let d = drow.add(x * 3);
                let r = *s0 as u16 + *s0.add(3) as u16 + *s1 as u16 + *s1.add(3) as u16;
                let g =
                    *s0.add(1) as u16 + *s0.add(4) as u16 + *s1.add(1) as u16 + *s1.add(4) as u16;
                let b =
                    *s0.add(2) as u16 + *s0.add(5) as u16 + *s1.add(2) as u16 + *s1.add(5) as u16;
                *d = ((r + 2) >> 2) as u8;
                *d.add(1) = ((g + 2) >> 2) as u8;
                *d.add(2) = ((b + 2) >> 2) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pyramid(width: u32, height: u32) -> Pyramid {
        Pyramid::new(width, height, CACHE_JPEG_QUALITY).unwrap()
    }

    #[test]
    fn pyramid_levels_and_ids() {
        let p = pyramid(218_985, 32_298);
        let tile_sum: u32 = p.levels.iter().map(|l| l.tiles_x * l.tiles_y).sum();
        assert_eq!(p.total_tiles, tile_sum);
        let k = TileKey::new(0, 855, 126);
        assert!(p.contains(k));
        assert_eq!(p.tile_dims(k), (218_985 - 855 * 256, 32_298 - 126 * 256));
        assert_eq!(p.entry_id(k), 126 * 856 + 855);
        // LOD is rounded to the nearest level: one texel maps to 0.71..1.41
        // physical pixels instead of oversampling up to 2x.
        assert_eq!(p.display_level(0.0175, 1.0), 6);
        assert_eq!(p.display_level(0.0175, 2.0), 5);
        assert_eq!(p.display_level(1.0, 1.0), 0);
        assert_eq!(p.display_level(0.75, 1.0), 0);
        assert_eq!(p.display_level(0.70, 1.0), 1);
        assert_eq!(p.display_level(0.5, 1.0), 1);
        assert_eq!(p.display_level(4.0, 1.0), 0);
    }

    #[test]
    fn rejects_zero_and_oversized_images() {
        assert!(Pyramid::new(0, 10, 93).is_err());
        assert!(Pyramid::new(10, 0, 93).is_err());
        assert!(Pyramid::new(u32::MAX, u32::MAX, 93).is_err());
    }

    #[test]
    fn full_cache_limit_rejects_extreme_aspect_headers() {
        // A header like 2^30 x 65536 fits the u32 tile-id space but would need
        // a multi-gigabyte dense index in Whole image mode.
        let extreme = Pyramid::new(1 << 30, 65536, 93).unwrap();
        assert!(extreme.validate_full_cache_size().is_err());
        // The 7 GP panorama and a 100 GP square remain within the full limit.
        assert!(
            Pyramid::new(218_985, 32_298, 93)
                .unwrap()
                .validate_full_cache_size()
                .is_ok()
        );
        assert!(
            Pyramid::new(100_000, 100_000, 93)
                .unwrap()
                .validate_full_cache_size()
                .is_ok()
        );
    }

    #[test]
    fn ancestor_clamps_at_root() {
        let p = pyramid(3000, 1500);
        let leaf = TileKey::new(0, 11, 5);
        assert_eq!(p.ancestor(leaf, 1), TileKey::new(1, 5, 2));
        assert_eq!(p.ancestor(leaf, 99), TileKey::new(p.max_level(), 0, 0));
    }

    #[test]
    fn child_combination_covers_edges() {
        let p = pyramid(700, 300);
        // Level 1 dimensions 350x150, two tiles in x, one in y.
        let parent = TileKey::new(1, 0, 0);
        let kids = parent_children(&p, parent);
        assert_eq!(kids.len(), 4);
        assert_eq!(p.tile_dims(kids[0]), (256, 256));
        assert_eq!(p.tile_dims(kids[3]), (256, 44));
        assert_eq!(p.tile_dims(parent), (256, 150));

        let parent2 = TileKey::new(1, 1, 0);
        let kids2 = parent_children(&p, parent2);
        assert_eq!(kids2.len(), 2);
        assert_eq!(p.tile_dims(parent2), (94, 150));
        assert_eq!(kids2[1].parent(), parent2);
        assert_eq!(kids2[1].child_slot(), 2);
    }

    #[test]
    fn downsample_averages_available_pixels() {
        let children: [Option<(u32, u32, &[u8])>; 4] = [
            Some((
                2,
                2,
                &[0, 0, 0, 100, 100, 100, 100, 100, 100, 200, 200, 200],
            )),
            None,
            None,
            None,
        ];
        let out = downsample_children(&children, 2, 2);
        // Top-left parent pixel averages the four pixel corners.
        assert_eq!(out, vec![100, 100, 100, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn downsample_reads_each_child_in_its_own_quadrant() {
        // 512x512 parent tile of 256x256 built from four 256x256 children
        // with distinct constant colors: top-left red, top-right green,
        // bottom-left blue, bottom-right white.
        let red = [255u8, 0, 0].repeat(256 * 256);
        let green = [0u8, 255, 0].repeat(256 * 256);
        let blue = [0u8, 0, 255].repeat(256 * 256);
        let white = vec![255u8; 256 * 256 * 3];
        let children: [Option<(u32, u32, &[u8])>; 4] = [
            Some((256, 256, &red)),
            Some((256, 256, &green)),
            Some((256, 256, &blue)),
            Some((256, 256, &white)),
        ];
        let out = downsample_children(&children, 256, 256);
        let px = |x: usize, y: usize| {
            let off = (y * 256 + x) * 3;
            [out[off], out[off + 1], out[off + 2]]
        };
        assert_eq!(px(0, 0), [255, 0, 0]);
        assert_eq!(px(127, 127), [255, 0, 0]);
        assert_eq!(px(128, 0), [0, 255, 0]);
        assert_eq!(px(255, 0), [0, 255, 0]);
        assert_eq!(px(0, 255), [0, 0, 255]);
        assert_eq!(px(255, 255), [255, 255, 255]);
        // px=127 maps to source pixels in the left child; px=128 crosses into
        // the right child on the same parent row.
        assert_eq!(px(127, 0), [255, 0, 0]);
        assert_eq!(px(128, 0), [0, 255, 0]);
    }
}
