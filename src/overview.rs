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
    /// from overlapping jobs never double-weight the running averages.
    folded: Vec<u64>,
    sum_r: Vec<u32>,
    sum_g: Vec<u32>,
    sum_b: Vec<u32>,
    count: Vec<u32>,
    /// Straight RGBA pixels (alpha always 255; transparent areas were already
    /// composited over the viewer background).
    pixels: Vec<u8>,
    version: u64,
}

impl Overview {
    pub fn new(img_w: u32, img_h: u32) -> Self {
        let scale = (OVERVIEW_MAX_SIDE as f64 / img_w.max(img_h).max(1) as f64).min(1.0);
        let width = ((img_w as f64 * scale).round() as u32).clamp(1, OVERVIEW_MAX_SIDE);
        let height = ((img_h as f64 * scale).round() as u32).clamp(1, OVERVIEW_MAX_SIDE);
        let n = width as usize * height as usize;
        let tiles_x = img_w.max(1).div_ceil(TILE);
        let tiles_y = img_h.max(1).div_ceil(TILE);
        let folded_words = (tiles_x as usize * tiles_y as usize).div_ceil(64);
        Self {
            width,
            height,
            img_w,
            img_h,
            tiles_x,
            tiles_y,
            folded: vec![0; folded_words],
            sum_r: vec![0; n],
            sum_g: vec![0; n],
            sum_b: vec![0; n],
            count: vec![0; n],
            pixels: vec![0; n * 4],
            version: 1,
        }
    }

    fn is_folded(&self, tx: u32, ty: u32) -> bool {
        if tx >= self.tiles_x || ty >= self.tiles_y {
            return true;
        }
        let idx = ty as usize * self.tiles_x as usize + tx as usize;
        (self.folded[idx / 64] & (1u64 << (idx % 64))) != 0
    }

    fn mark_folded(&mut self, tx: u32, ty: u32) {
        if tx < self.tiles_x && ty < self.tiles_y {
            let idx = ty as usize * self.tiles_x as usize + tx as usize;
            self.folded[idx / 64] |= 1u64 << (idx % 64);
        }
    }

    /// Version 1 means "empty"; every fold that touches pixels increments it.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Copies the RGBA overview pixels for GPU upload.
    pub fn copy_pixels(&self) -> Vec<u8> {
        self.pixels.clone()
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
                let idx = oy as usize * self.width as usize + ox as usize;
                self.sum_r[idx] += r;
                self.sum_g[idx] += g;
                self.sum_b[idx] += b;
                self.count[idx] += n;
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
}
