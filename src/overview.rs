//! A tiny, progressively updated overview of the whole image.
//!
//! While the first scan of a huge image is running, completed full-resolution
//! tiles are folded into this low-resolution image so the window shows the
//! picture appearing in real time. It is also the bottom fallback layer when
//! the exact tile at the current LOD is not ready yet.

use crate::pyramid::TILE;

/// Longest side of the overview texture in pixels.
pub const OVERVIEW_MAX_SIDE: u32 = 1024;

pub struct Overview {
    pub width: u32,
    pub height: u32,
    img_w: u32,
    img_h: u32,
    tiles_x: u32,
    tiles_y: u32,
    /// Bitset of full-resolution tiles already folded in, so re-delivered tiles
    /// from overlapping jobs never double-weight the running averages. Created
    /// lazily: the extreme streaming path never uses it and huge pyramids would
    /// otherwise allocate a dense full-resolution tile bitset up front.
    folded: Option<Vec<u64>>,
    sum_r: Vec<u64>,
    sum_g: Vec<u64>,
    sum_b: Vec<u64>,
    count: Vec<u64>,
    /// Straight RGBA pixels (alpha always 255; transparent areas were already
    /// composited over the viewer background).
    pixels: Vec<u8>,
    version: u64,
    /// Latest extreme streaming job owning the accumulator arrays. A new job
    /// resets the running sums (untouched display pixels keep their old values)
    /// so restarted/overlapping decodes never double-weight source rows.
    stream_job: u64,
}

impl Overview {
    pub fn new(img_w: u32, img_h: u32) -> Self {
        let scale = (OVERVIEW_MAX_SIDE as f64 / img_w.max(img_h).max(1) as f64).min(1.0);
        let width = ((img_w as f64 * scale).round() as u32).clamp(1, OVERVIEW_MAX_SIDE);
        let height = ((img_h as f64 * scale).round() as u32).clamp(1, OVERVIEW_MAX_SIDE);
        let n = width as usize * height as usize;
        let _tiles_y = img_h.max(1).div_ceil(TILE);
        Self {
            width,
            height,
            img_w,
            img_h,
            tiles_x: img_w.max(1).div_ceil(TILE),
            tiles_y: _tiles_y,
            folded: None,
            sum_r: vec![0; n],
            sum_g: vec![0; n],
            sum_b: vec![0; n],
            count: vec![0; n],
            pixels: vec![0; n * 4],
            version: 1,
            stream_job: 0,
        }
    }

    fn is_folded(&self, tx: u32, ty: u32) -> bool {
        if tx >= self.tiles_x || ty >= self.tiles_y {
            return true;
        }
        let Some(folded) = &self.folded else {
            return false;
        };
        let idx = ty as usize * self.tiles_x as usize + tx as usize;
        (folded[idx / 64] & (1u64 << (idx % 64))) != 0
    }

    fn mark_folded(&mut self, tx: u32, ty: u32) {
        if tx >= self.tiles_x || ty >= self.tiles_y {
            return;
        }
        let idx = ty as usize * self.tiles_x as usize + tx as usize;
        let words = (self.tiles_x as usize * self.tiles_y as usize).div_ceil(64);
        let folded = self.folded.get_or_insert_with(|| vec![0; words]);
        folded[idx / 64] |= 1u64 << (idx % 64);
    }

    /// Starts a new streaming source job. Running sums for subsequent
    /// `add_source_run` calls are reset, while already painted display pixels
    /// remain visible until the new job updates them. Older job ids are
    /// ignored by `add_source_run`, so overlapping canceled decoders cannot
    /// corrupt the new job's overview.
    pub fn begin_stream_job(&mut self, job_id: u64) {
        if job_id == 0 || job_id <= self.stream_job {
            return;
        }
        self.stream_job = job_id;
        self.sum_r.fill(0);
        self.sum_g.fill(0);
        self.sum_b.fill(0);
        self.count.fill(0);
        self.folded = None;
    }

    /// Version 1 means "empty"; every fold that touches pixels increments it.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Copies the RGBA overview pixels for GPU upload.
    pub fn copy_pixels(&self) -> Vec<u8> {
        self.pixels.clone()
    }

    /// Installs a rough whole-image RGB preview (for example a JPEG XL LF/DC
    /// decode) as the visible overview. Running accumulators are reset so
    /// subsequent source rows or folded tiles refine the preview cleanly.
    pub fn set_preview(&mut self, src_w: u32, src_h: u32, rgb: &[u8]) -> bool {
        if src_w == 0
            || src_h == 0
            || rgb.len() < src_w as usize * src_h as usize * 3
            || self.width == 0
            || self.height == 0
        {
            return false;
        }
        let ow = self.width as u64;
        let oh = self.height as u64;
        let sw = src_w as u64;
        let sh = src_h as u64;
        for oy in 0..self.height as usize {
            let sy = (((oy as u64 * 2 + 1) * sh) / (oh * 2)).min(sh - 1) as usize;
            let src_row = sy * src_w as usize;
            let dst_row = oy * self.width as usize;
            for ox in 0..self.width as usize {
                let sx = (((ox as u64 * 2 + 1) * sw) / (ow * 2)).min(sw - 1) as usize;
                let s = (src_row + sx) * 3;
                let d = (dst_row + ox) * 4;
                self.pixels[d] = rgb[s];
                self.pixels[d + 1] = rgb[s + 1];
                self.pixels[d + 2] = rgb[s + 2];
                self.pixels[d + 3] = 255;
            }
        }
        self.sum_r.fill(0);
        self.sum_g.fill(0);
        self.sum_b.fill(0);
        self.count.fill(0);
        self.folded = None;
        self.version += 1;
        true
    }

    /// Fold a completed full-resolution RGB tile into the overview. `x0, y0`
    /// must be tile-aligned and `w, h` the tile's canvas size. Each tile is
    /// folded at most once; re-delivered tiles are ignored so running means
    /// never drift when jobs overlap or restart.
    pub fn add_fullres_tile(&mut self, x0: u32, y0: u32, w: u32, h: u32, rgb: &[u8]) {
        if w == 0 || h == 0 || rgb.len() < w as usize * h as usize * 3 {
            return;
        }
        debug_assert_eq!(rgb.len(), w as usize * h as usize * 3);
        let dedupe = is_tile_aligned(x0, y0);
        let tx = x0 / TILE;
        let ty = y0 / TILE;
        if dedupe && self.is_folded(tx, ty) {
            return;
        }
        let x1 = (x0 as u64 + w as u64).min(self.img_w as u64);
        let y1 = (y0 as u64 + h as u64).min(self.img_h as u64);
        let x0 = (x0 as u64).min(x1);
        let y0 = (y0 as u64).min(y1);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let iw = self.img_w as u64;
        let ih = self.img_h as u64;
        let ow = self.width as u64;
        let oh = self.height as u64;

        // Overview pixel range whose footprints [ox*iw/ow, (ox+1)*iw/ow)
        // can intersect [x0, x1).
        let ox0 = ((x0 * ow) / iw) as u32;
        let ox1 = (((x1 - 1) * ow) / iw) as u32;
        let oy0 = ((y0 * oh) / ih) as u32;
        let oy1 = (((y1 - 1) * oh) / ih) as u32;

        let mut touched = false;
        for oy in oy0..=oy1.min(self.height - 1) {
            let fy0 = (oy as u64 * ih) as f64 / oh as f64;
            let fy1 = ((oy as u64 + 1) * ih) as f64 / oh as f64;
            let sy0 = (fy0.floor() as i64).max(y0 as i64);
            let sy1 = (fy1.ceil() as i64).min(y1 as i64);
            if sy0 >= sy1 {
                continue;
            }
            for ox in ox0..=ox1.min(self.width - 1) {
                let fx0 = (ox as u64 * iw) as f64 / ow as f64;
                let fx1 = ((ox as u64 + 1) * iw) as f64 / ow as f64;
                let sx0 = (fx0.floor() as i64).max(x0 as i64);
                let sx1 = (fx1.ceil() as i64).min(x1 as i64);
                if sx0 >= sx1 {
                    continue;
                }
                // Sample a capped grid inside the intersection between this
                // tile and the overview pixel footprint.
                let sw = (sx1 - sx0) as u32;
                let sh = (sy1 - sy0) as u32;
                let nx = sw.clamp(1, 6);
                let ny = sh.clamp(1, 6);
                let mut r = 0u32;
                let mut g = 0u32;
                let mut b = 0u32;
                let mut n = 0u32;
                for j in 0..ny {
                    let py = sy0 + ((j as i64 * 2 + 1) * sh as i64) / (ny as i64 * 2);
                    let ly = (py.clamp(y0 as i64, y1 as i64 - 1) - y0 as i64) as u32;
                    for i in 0..nx {
                        let px = sx0 + ((i as i64 * 2 + 1) * sw as i64) / (nx as i64 * 2);
                        let lx = (px.clamp(x0 as i64, x1 as i64 - 1) - x0 as i64) as u32;
                        let off = (ly * w + lx) as usize * 3;
                        r += rgb[off] as u32;
                        g += rgb[off + 1] as u32;
                        b += rgb[off + 2] as u32;
                        n += 1;
                    }
                }
                if n == 0 {
                    continue;
                }
                // Weight each tile's contribution by the intersection area it
                // covers inside this overview pixel so a tile covering most of
                // an unaligned pixel footprint dominates its small neighbour.
                let weight = sw as u64 * sh as u64;
                let n = n as u64;
                let weighted =
                    |sample_sum: u32| -> u64 { (sample_sum as u64 * weight + n / 2) / n };
                let idx = oy as usize * self.width as usize + ox as usize;
                self.sum_r[idx] += weighted(r);
                self.sum_g[idx] += weighted(g);
                self.sum_b[idx] += weighted(b);
                self.count[idx] += weight;
                let cnt = self.count[idx];
                let pr = ((self.sum_r[idx] + cnt / 2) / cnt) as u8;
                let pg = ((self.sum_g[idx] + cnt / 2) / cnt) as u8;
                let pb = ((self.sum_b[idx] + cnt / 2) / cnt) as u8;
                let doff = idx * 4;
                self.pixels[doff] = pr;
                self.pixels[doff + 1] = pg;
                self.pixels[doff + 2] = pb;
                self.pixels[doff + 3] = 255;
                touched = true;
            }
        }
        if touched {
            if dedupe {
                self.mark_folded(tx, ty);
            }
            self.version += 1;
        }
    }

    /// Folds one horizontal source run directly into the overview. This lets
    /// extreme streamed decoders paint a live low-resolution image without
    /// assembling full-resolution tiles: up to 8 evenly spaced source pixels
    /// are sampled per touched overview pixel, so work stays bounded by the
    /// overview resolution. RGBA runs are composited over `bg`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_source_run(
        &mut self,
        job_id: u64,
        x: i64,
        y: i64,
        num_pixels: usize,
        channels: usize,
        src: &[u8],
        bg: [u8; 3],
    ) {
        if job_id == 0
            || job_id != self.stream_job
            || num_pixels == 0
            || y < 0
            || y >= self.img_h as i64
            || (channels != 3 && channels != 4)
        {
            return;
        }
        let Some(needed) = num_pixels.checked_mul(channels) else {
            return;
        };
        if src.len() < needed {
            return;
        }
        let run_start = x;
        let mut cx = x.max(0);
        let run_end =
            (x as i128 + num_pixels as i128).clamp(i64::MIN as i128, i64::MAX as i128) as i64;
        let cx_end = run_end.min(self.img_w as i64);
        if cx >= cx_end {
            return;
        }
        let iw = self.img_w as u64;
        let ow = self.width as u64;
        let oy = ((y as u64 * self.height as u64) / self.img_h as u64).min(self.height as u64 - 1)
            as usize;
        let mut touched = false;
        while cx < cx_end {
            let ox = (((cx as u64) * ow) / iw).min(ow - 1);
            // First source x that maps to overview pixel ox + 1.
            let next_x = ((ox + 1) * iw).div_ceil(ow).max((cx + 1) as u64) as i64;
            let seg_end = cx_end.min(next_x);
            let seg_len = (seg_end - cx) as usize;
            let src_first = (cx - run_start) as usize;
            let samples = seg_len.min(8);
            let mut sr = 0u64;
            let mut sg = 0u64;
            let mut sb = 0u64;
            for i in 0..samples {
                let rel = if samples == 1 {
                    0
                } else {
                    (i * (seg_len - 1)) / (samples - 1)
                };
                let off = (src_first + rel) * channels;
                let (r, g, b) = if channels == 3 {
                    (src[off], src[off + 1], src[off + 2])
                } else {
                    let a = src[off + 3] as u32;
                    if a == 255 {
                        (src[off], src[off + 1], src[off + 2])
                    } else if a == 0 {
                        (bg[0], bg[1], bg[2])
                    } else {
                        let inv = 255 - a;
                        (
                            ((src[off] as u32 * a + bg[0] as u32 * inv + 127) / 255) as u8,
                            ((src[off + 1] as u32 * a + bg[1] as u32 * inv + 127) / 255) as u8,
                            ((src[off + 2] as u32 * a + bg[2] as u32 * inv + 127) / 255) as u8,
                        )
                    }
                };
                sr += r as u64;
                sg += g as u64;
                sb += b as u64;
            }
            let idx = oy * self.width as usize + ox as usize;
            // Weight by the number of source pixels this segment covers so
            // arbitrarily split callback runs (e.g. parallel JXL chunks) keep
            // the same relative contribution as full rows.
            let weight = |samples_sum: u64| -> u64 {
                ((samples_sum as u128 * seg_len as u128 + (samples / 2) as u128) / samples as u128)
                    as u64
            };
            self.sum_r[idx] = self.sum_r[idx].saturating_add(weight(sr));
            self.sum_g[idx] = self.sum_g[idx].saturating_add(weight(sg));
            self.sum_b[idx] = self.sum_b[idx].saturating_add(weight(sb));
            self.count[idx] = self.count[idx].saturating_add(seg_len as u64);
            let cnt = self.count[idx];
            let doff = idx * 4;
            self.pixels[doff] = ((self.sum_r[idx] + cnt / 2) / cnt) as u8;
            self.pixels[doff + 1] = ((self.sum_g[idx] + cnt / 2) / cnt) as u8;
            self.pixels[doff + 2] = ((self.sum_b[idx] + cnt / 2) / cnt) as u8;
            self.pixels[doff + 3] = 255;
            touched = true;
            cx = seg_end;
        }
        if touched {
            self.version += 1;
        }
    }
}

fn is_tile_aligned(x: u32, y: u32) -> bool {
    x.is_multiple_of(TILE) && y.is_multiple_of(TILE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overview_folds_tiles_and_ignores_duplicates() {
        let mut ov = Overview::new(4096, 1024);
        assert_eq!((ov.width, ov.height), (1024, 256));
        assert_eq!(ov.version(), 1);
        let tile = vec![200u8; 256 * 256 * 3];
        ov.add_fullres_tile(0, 0, 256, 256, &tile);
        let touched = ov
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[3] == 255)
            .count();
        assert!(touched > 100);
        assert_eq!(ov.pixels[0], 200);
        assert_eq!(ov.pixels[4], 200);
        assert_eq!(ov.version(), 2);
        let before = ov.copy_pixels();
        // Re-delivering the same full-res tile must not re-weight the mean.
        ov.add_fullres_tile(0, 0, 256, 256, &vec![0u8; 256 * 256 * 3]);
        assert_eq!(ov.version(), 2);
        assert_eq!(ov.copy_pixels(), before);
    }

    #[test]
    fn overview_ignores_short_and_out_of_bounds_tiles() {
        let mut ov = Overview::new(512, 512);
        ov.add_fullres_tile(0, 0, 256, 256, &[0u8; 16]);
        ov.add_fullres_tile(600, 0, 10, 10, &[1u8; 300]);
        assert_eq!(ov.version(), 1);
        assert!(ov.pixels.iter().all(|&b| b == 0));
    }

    #[test]
    fn source_runs_fold_directly_into_overview() {
        let mut ov = Overview::new(4096, 1024);
        assert_eq!((ov.width, ov.height), (1024, 256));
        ov.begin_stream_job(1);
        let row = vec![180u8; 4096 * 3];
        ov.add_source_run(1, 0, 0, 4096, 3, &row, [11, 12, 15]);
        assert_eq!(ov.version(), 2);
        assert_eq!(&ov.pixels[0..4], &[180, 180, 180, 255]);

        // RGBA is composited over the supplied background.
        let mut ov2 = Overview::new(4, 1);
        ov2.begin_stream_job(1);
        let px = [255, 0, 0, 255, 0, 0, 0, 0, 10, 20, 30, 128, 100, 50, 25, 64];
        ov2.add_source_run(1, -2, 0, 4, 4, &px, [11, 12, 15]);
        // Only the last two pixels fall inside x in [0, 4).
        assert_eq!(ov2.pixels[0], 10);
        assert_eq!(ov2.pixels[1], 16);
        assert_eq!(ov2.pixels[2], 23);
        // Out-of-bounds rows/runs are ignored.
        let v = ov2.version();
        ov2.add_source_run(1, 0, 5, 4, 3, &[1u8; 12], [0, 0, 0]);
        ov2.add_source_run(1, 100, 0, 4, 3, &[1u8; 12], [0, 0, 0]);
        assert_eq!(ov2.version(), v);
    }

    #[test]
    fn preview_installs_whole_image_and_resets_accumulators() {
        let mut ov = Overview::new(4096, 1024);
        ov.begin_stream_job(1);
        let row = vec![50u8; 4096 * 3];
        ov.add_source_run(1, 0, 0, 4096, 3, &row, [11, 12, 15]);
        let version = ov.version();
        // 4x2 preview: half red, half blue.
        let mut preview = Vec::with_capacity(4 * 2 * 3);
        for _ in 0..2 {
            for x in 0..4 {
                if x < 2 {
                    preview.extend_from_slice(&[200, 10, 20]);
                } else {
                    preview.extend_from_slice(&[10, 20, 220]);
                }
            }
        }
        assert!(ov.set_preview(4, 2, &preview));
        assert_eq!(ov.version(), version + 1);
        assert_eq!(&ov.pixels[0..4], &[200, 10, 20, 255]);
        let last = ((ov.height as usize - 1) * ov.width as usize + ov.width as usize - 1) * 4;
        assert_eq!(&ov.pixels[last..last + 4], &[10, 20, 220, 255]);
        // Reject malformed previews without touching the current image.
        let before = ov.copy_pixels();
        assert!(!ov.set_preview(0, 2, &preview));
        assert!(!ov.set_preview(4, 2, &preview[..3]));
        assert_eq!(ov.copy_pixels(), before);
        // A later full-res run refines only the pixels it covers.
        let green = vec![0u8; 4096 * 3];
        ov.add_source_run(1, 0, 0, 4096, 3, &green, [11, 12, 15]);
        assert_eq!(&ov.pixels[0..3], &[0, 0, 0]);
    }

    #[test]
    fn stream_jobs_do_not_double_weight_restarted_rows() {
        // 4x4 source -> 4x4 overview; two source rows map per... use 4x4 where
        // overview is 4x4 (1:1), so a restarted job replacing rows must not
        // average old and new deliveries together.
        let mut ov = Overview::new(4, 4);
        let row_a = [10u8, 10, 10].repeat(4);
        let row_b = [200u8, 200, 200].repeat(4);
        ov.begin_stream_job(1);
        ov.add_source_run(1, 0, 0, 4, 3, &row_a, [0, 0, 0]);
        ov.add_source_run(1, 0, 1, 4, 3, &row_a, [0, 0, 0]);
        assert_eq!(ov.pixels[0], 10);
        // Job 2 restarts from row 0 with a new value; old job's late runs are
        // ignored after job 2 becomes current.
        ov.begin_stream_job(2);
        ov.add_source_run(2, 0, 0, 4, 3, &row_b, [0, 0, 0]);
        ov.add_source_run(1, 0, 0, 4, 3, &row_a, [0, 0, 0]);
        // Row 0 is now 200, not an average of 10 and 200. Row 1 keeps its
        // previous display value until job 2 reaches it.
        assert_eq!(&ov.pixels[0..3], &[200, 200, 200]);
        // Row 1 starts at pixel index 4 -> byte offset 16.
        assert_eq!(&ov.pixels[16..19], &[10, 10, 10]);
        ov.add_source_run(2, 0, 1, 4, 3, &row_b, [0, 0, 0]);
        assert_eq!(&ov.pixels[16..19], &[200, 200, 200]);

        // Splitting a run into uneven chunks must preserve weighting for a
        // constant color.
        let mut split = Overview::new(100, 1);
        let white = vec![255u8; 100 * 3];
        split.begin_stream_job(1);
        split.add_source_run(1, 0, 0, 10, 3, &white[0..30], [0, 0, 0]);
        split.add_source_run(1, 10, 0, 90, 3, &white[30..], [0, 0, 0]);
        assert_eq!(&split.pixels[0..4], &[255, 255, 255, 255]);
        // Single whole run gives the same result.
        let mut whole = Overview::new(100, 1);
        whole.begin_stream_job(1);
        whole.add_source_run(1, 0, 0, 100, 3, &white, [0, 0, 0]);
        assert_eq!(split.pixels, whole.pixels);
    }
}
