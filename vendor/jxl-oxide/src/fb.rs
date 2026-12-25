use jxl_grid::AlignedGrid;
use jxl_image::BitDepth;
use jxl_render::{ImageBuffer, Region};
use private::Sealed;

/// Frame buffer representing a decoded image.
#[derive(Debug, Clone)]
pub struct FrameBuffer {
    width: usize,
    height: usize,
    channels: usize,
    buf: Vec<f32>,
}

impl FrameBuffer {
    /// Creates a new framebuffer with given dimension.
    ///
    /// Note that framebuffer allocations are not tracked.
    pub fn new(width: usize, height: usize, channels: usize) -> Self {
        let len = Self::buffer_len(width, height, channels);
        Self {
            width,
            height,
            channels,
            buf: vec![0.0f32; len],
        }
    }

    #[inline]
    fn buffer_len(width: usize, height: usize, channels: usize) -> usize {
        width
            .checked_mul(height)
            .and_then(|len| len.checked_mul(channels))
            .expect("framebuffer dimensions overflow")
    }

    /// For internal use only.
    #[doc(hidden)]
    pub fn from_grids(
        grids: &[&ImageBuffer],
        bit_depth: &[BitDepth],
        grid_regions: &[Region],
        copy_region: Region,
        orientation: u32,
    ) -> Self {
        let channels = grids.len();
        if channels == 0 {
            panic!("framebuffer should have channels");
        }
        if !(1..=8).contains(&orientation) {
            panic!("Invalid orientation {orientation}");
        }

        let Region {
            left,
            top,
            width,
            height,
        } = copy_region;
        let width = width as usize;
        let height = height as usize;

        let (outw, outh) = match orientation {
            1..=4 => (width, height),
            5..=8 => (height, width),
            _ => unreachable!(),
        };
        let mut out = Self::new(outw, outh, channels);
        let buf = out.buf_mut();
        for y in 0..height {
            for x in 0..width {
                for (c, (g, region)) in grids.iter().zip(grid_regions).enumerate() {
                    let (outx, outy) = match orientation {
                        1 => (x, y),
                        2 => (width - x - 1, y),
                        3 => (width - x - 1, height - y - 1),
                        4 => (x, height - y - 1),
                        5 => (y, x),
                        6 => (height - y - 1, x),
                        7 => (height - y - 1, width - x - 1),
                        8 => (y, width - x - 1),
                        _ => unreachable!(),
                    };
                    let idx = c + (outx + outy * outw) * channels;

                    let base_x = (left - region.left) as isize;
                    let base_y = (top - region.top) as isize;
                    let Some(x) = x.checked_add_signed(base_x) else {
                        buf[idx] = 0.0;
                        continue;
                    };
                    let Some(y) = y.checked_add_signed(base_y) else {
                        buf[idx] = 0.0;
                        continue;
                    };
                    if x >= region.width as usize || y >= region.height as usize {
                        buf[idx] = 0.0;
                        continue;
                    }

                    buf[idx] = match g {
                        ImageBuffer::F32(g) => g.try_get_ref(x, y).copied().unwrap_or(0.0),
                        ImageBuffer::I32(g) => bit_depth[c]
                            .parse_integer_sample(g.try_get_ref(x, y).copied().unwrap_or(0)),
                        ImageBuffer::I16(g) => bit_depth[c]
                            .parse_integer_sample(g.try_get_ref(x, y).copied().unwrap_or(0) as i32),
                    };
                }
            }
        }

        out
    }

    /// Returns the width of the frame buffer.
    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Returns the height of the frame buffer.
    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Returns the number of channels of the frame buffer.
    #[inline]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Returns the contents of frame buffer.
    ///
    /// The buffer has length of `width * height * channels`, where `n * channels + c`-th sample
    /// belongs to the `c`-th channel.
    #[inline]
    pub fn buf(&self) -> &[f32] {
        &self.buf
    }

    /// Returns the mutable reference to frame buffer.
    ///
    /// The buffer has length of `width * height * channels`, where `n * channels + c`-th sample
    /// belongs to the `c`-th channel.
    #[inline]
    pub fn buf_mut(&mut self) -> &mut [f32] {
        &mut self.buf
    }

    /// Returns the contents of frame buffer, grouped by pixels.
    ///
    /// # Panics
    /// Panics if `N != self.channels()`.
    #[inline]
    pub fn buf_grouped<const N: usize>(&self) -> &[[f32; N]] {
        assert_eq!(self.channels, N);
        let grouped_len = self
            .width
            .checked_mul(self.height)
            .expect("framebuffer dimensions overflow");
        assert_eq!(self.buf.len(), Self::buffer_len(self.width, self.height, N));
        // SAFETY: Arrays have size of size_of::<T> * N, alignment of T.
        // Buffer length is checked above.
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr() as *const [f32; N], grouped_len) }
    }

    /// Returns the mutable reference to frame buffer, grouped by pixels.
    ///
    /// # Panics
    /// Panics if `N != self.channels()`.
    #[inline]
    pub fn buf_grouped_mut<const N: usize>(&mut self) -> &mut [[f32; N]] {
        assert_eq!(self.channels, N);
        let grouped_len = self
            .width
            .checked_mul(self.height)
            .expect("framebuffer dimensions overflow");
        assert_eq!(self.buf.len(), Self::buffer_len(self.width, self.height, N));
        // SAFETY: Arrays have size of size_of::<T> * N, alignment of T.
        // Buffer length is checked above.
        unsafe {
            std::slice::from_raw_parts_mut(self.buf.as_mut_ptr() as *mut [f32; N], grouped_len)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::FrameBuffer;

    #[test]
    #[should_panic(expected = "framebuffer dimensions overflow")]
    fn framebuffer_grouped_len_overflow_creates_oversized_slice() {
        // The allocation length must be computed with checked arithmetic. Previously this wrapped
        // to zero in release mode, and `buf_grouped::<2>` created an oversized slice reported as
        // UB by Miri under:
        // cargo +nightly miri test -p jxl-oxide --release framebuffer_grouped_len_overflow_creates_oversized_slice
        let fb = FrameBuffer::new(usize::MAX / 2 + 1, 1, 2);
        let _grouped = fb.buf_grouped::<2>();
    }

    #[test]
    #[should_panic(expected = "framebuffer dimensions overflow")]
    fn framebuffer_grouped_len_overflow_exposes_mutable_oversized_slice() {
        // Same overflow as above, but through the mutable safe API. This should now panic before
        // any raw slice is formed.
        //
        // cargo +nightly miri test -p jxl-oxide --release framebuffer_grouped_len_overflow_exposes_mutable_oversized_slice
        let mut fb = FrameBuffer::new(usize::MAX / 2 + 1, 1, 2);
        let grouped = fb.buf_grouped_mut::<2>();
        grouped[0] = [1.0, 2.0];
    }
}

/// Image stream that writes to borrowed buffer.
pub struct ImageStream<'r> {
    orientation: u32,
    width: u32,
    height: u32,
    grids: Vec<&'r ImageBuffer>,
    start_offset_xy: Vec<(i32, i32)>,
    bit_depth: Vec<BitDepth>,
    spot_colors: Vec<ImageStreamSpotColor<'r>>,
    y: u32,
    x: u32,
    c: u32,
}

impl<'r> ImageStream<'r> {
    pub(crate) fn from_render(render: &'r crate::Render, skip_alpha: bool) -> Self {
        use jxl_image::ExtraChannelType;

        let orientation = render.orientation;
        assert!((1..=8).contains(&orientation));
        let Region {
            left,
            top,
            mut width,
            mut height,
        } = render.target_frame_region;
        if orientation >= 5 {
            std::mem::swap(&mut width, &mut height);
        }

        let fb = render.image.buffer();
        let color_channels = render.image.color_channels();
        let regions_and_shifts = render.image.regions_and_shifts();

        let mut grids: Vec<_> = render.color_channels().iter().collect();
        let mut bit_depth = vec![render.color_bit_depth; grids.len()];

        let mut start_offset_xy = Vec::new();
        for (region, _) in &regions_and_shifts[..color_channels] {
            start_offset_xy.push((left - region.left, top - region.top));
        }

        // Find black
        if render.is_cmyk {
            for (ec_idx, (ec, (region, _))) in render
                .extra_channels
                .iter()
                .zip(&regions_and_shifts[color_channels..])
                .enumerate()
            {
                if ec.is_black() {
                    grids.push(&fb[color_channels + ec_idx]);
                    bit_depth.push(ec.bit_depth);
                    start_offset_xy.push((left - region.left, top - region.top));
                    break;
                }
            }
        }

        // Find alpha
        if !skip_alpha {
            for (ec_idx, (ec, (region, _))) in render
                .extra_channels
                .iter()
                .zip(&regions_and_shifts[color_channels..])
                .enumerate()
            {
                if ec.is_alpha() {
                    grids.push(&fb[color_channels + ec_idx]);
                    bit_depth.push(ec.bit_depth);
                    start_offset_xy.push((left - region.left, top - region.top));
                    break;
                }
            }
        }

        let mut spot_colors = Vec::new();
        if render.render_spot_color && color_channels == 3 {
            for (ec_idx, (ec, (region, _))) in render
                .extra_channels
                .iter()
                .zip(&regions_and_shifts[color_channels..])
                .enumerate()
            {
                if let ExtraChannelType::SpotColour {
                    red,
                    green,
                    blue,
                    solidity,
                } = ec.ty
                {
                    let grid = &fb[color_channels + ec_idx];
                    let xy = (left - region.left, top - region.top);
                    spot_colors.push(ImageStreamSpotColor {
                        grid,
                        start_offset_xy: xy,
                        bit_depth: ec.bit_depth,
                        rgb: (red, green, blue),
                        solidity,
                    });
                }
            }
        }

        ImageStream {
            orientation,
            width,
            height,
            grids,
            bit_depth,
            start_offset_xy,
            spot_colors,
            y: 0,
            x: 0,
            c: 0,
        }
    }
}

impl ImageStream<'_> {
    /// GigaViewer patch: writes the remaining stream as packed RGB8 (3 bytes
    /// per pixel), clipping/zero-filling outside the rendered grid. Optimized
    /// for orientation 1 with 1 (gray) or 3 (RGB) color grids, using row-wise
    /// slices and optional rayon parallelism. Falls back to the generic scalar
    /// conversion for other orientations/channel layouts.
    ///
    /// Returns the number of RGB bytes written (width * height * 3 for a fresh
    /// stream), or 0 if `out` is too small.
    pub fn write_rgb8(&mut self, out: &mut [u8]) -> usize {
        let width = self.width as usize;
        let height = self.height as usize;
        if width == 0 || height == 0 {
            return 0;
        }
        let total = width.saturating_mul(height).saturating_mul(3);
        if out.len() < total {
            return 0;
        }
        let channels = self.grids.len();
        let fast = self.x == 0
            && self.y == 0
            && self.c == 0
            && self.orientation == 1
            && self.spot_colors.is_empty()
            && (channels == 1 || channels == 3);
        if !fast {
            let sample_channels = channels.max(1);
            let mut tmp = vec![0u8; width * height * sample_channels];
            let mut written = 0usize;
            while written < tmp.len() {
                let n = self.write_to_buffer(&mut tmp[written..]);
                if n == 0 {
                    break;
                }
                written += n;
            }
            let row_px = width * sample_channels;
            for y in 0..height {
                let src_row = &tmp[y * row_px..(y + 1) * row_px];
                let dst_row = &mut out[y * width * 3..(y + 1) * width * 3];
                for x in 0..width {
                    let s = x * sample_channels;
                    let d = x * 3;
                    if sample_channels >= 3 {
                        dst_row[d..d + 3].copy_from_slice(&src_row[s..s + 3]);
                    } else {
                        let g = src_row[s];
                        dst_row[d..d + 3].copy_from_slice(&[g, g, g]);
                    }
                }
            }
            return total;
        }

        let grids = &self.grids;
        let offsets = &self.start_offset_xy;
        let bit_depths = &self.bit_depth;
        let out_rows = &mut out[..total];
        let threads = if width.saturating_mul(height) >= 1_500_000 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, 8)
                .min(height)
        } else {
            1
        };
        if threads <= 1 {
            for (y, row) in out_rows.chunks_mut(width * 3).enumerate() {
                write_rgb_row(grids, offsets, bit_depths, width, y, row);
            }
        } else {
            let rows_per = height.div_ceil(threads);
            std::thread::scope(|scope| {
                for (chunk_idx, chunk) in out_rows.chunks_mut(rows_per * width * 3).enumerate() {
                    let base_y = chunk_idx * rows_per;
                    scope.spawn(move || {
                        for (i, row) in chunk.chunks_mut(width * 3).enumerate() {
                            write_rgb_row(grids, offsets, bit_depths, width, base_y + i, row);
                        }
                    });
                }
            });
        }
        self.x = 0;
        self.y = self.height;
        self.c = 0;
        total
    }

    /// GigaViewer patch: writes the stream box-downsampled by `factor` into
    /// packed RGB8. Each output byte is the rounded average of the 8-bit-
    /// quantized source samples in its `factor x factor` block (partial edge
    /// blocks average only the source pixels that exist), matching the tile
    /// accumulator's arithmetic while avoiding a full-resolution RGB buffer
    /// and a second full-image pass for low-resolution on-demand views.
    ///
    /// Returns bytes written (`out_w * out_h * 3`), or 0 when `out` is too
    /// small. The stream is consumed on success.
    pub fn write_rgb8_scaled(&mut self, out: &mut [u8], factor: u32) -> usize {
        let factor = factor.max(1) as usize;
        let width = self.width as usize;
        let height = self.height as usize;
        if width == 0 || height == 0 {
            return 0;
        }
        let out_w = width.div_ceil(factor);
        let out_h = height.div_ceil(factor);
        let total = out_w.saturating_mul(out_h).saturating_mul(3);
        if out.len() < total {
            return 0;
        }
        if factor == 1 {
            let written = self.write_rgb8(out);
            return if written == width * height * 3 {
                total
            } else {
                written
            };
        }
        let fast = self.x == 0
            && self.y == 0
            && self.c == 0
            && self.orientation == 1
            && self.spot_colors.is_empty()
            && (self.grids.len() == 1 || self.grids.len() == 3)
            && factor <= 256;
        if fast && let Some(used) = self.try_write_rgb8_scaled_f32(out, out_w, out_h, factor) {
            return used;
        }

        // Generic fallback (non-F32 grids, non-trivial orientation/layout, or
        // very large factors): convert at full resolution, then box-average
        // the packed RGB8 result.
        let full_len = width.saturating_mul(height).saturating_mul(3);
        let mut full = vec![0u8; full_len];
        if self.write_rgb8(&mut full) != full_len {
            return 0;
        }
        downsample_rgb8_box(&full, width, height, &mut out[..total], factor);
        total
    }

    /// Fast path for orientation-1 F32 RGB/gray streams whose grids cover the
    /// entire requested region. Returns `None` to request the generic path.
    fn try_write_rgb8_scaled_f32(
        &mut self,
        out: &mut [u8],
        out_w: usize,
        out_h: usize,
        factor: usize,
    ) -> Option<usize> {
        let width = self.width as usize;
        let height = self.height as usize;
        let total = out_w * out_h * 3;
        let grids = &self.grids;
        let offsets = &self.start_offset_xy;
        let check = |c: usize| -> Option<(usize, usize)> {
            let sx = usize::try_from(offsets[c].0).ok()?;
            let sy = usize::try_from(offsets[c].1).ok()?;
            let g = grids[c].as_float()?;
            (sx.checked_add(width)? <= g.width() && sy.checked_add(height)? <= g.height())
                .then_some((sx, sy))
        };
        match grids[..] {
            [r, g, b] => {
                let start = [check(0)?, check(1)?, check(2)?];
                let (rg, gg, bg) = (r.as_float()?, g.as_float()?, b.as_float()?);
                let rows = &mut out[..total];
                let row_bytes = out_w * 3;
                let fill = |oy: usize, row: &mut [u8]| {
                    fill_scaled_row_3(rg, gg, bg, start, width, height, oy, factor, row);
                };
                dispatch_scaled_rows(rows, row_bytes, fill);
            }
            [g] => {
                let sx = check(0)?;
                let gg = g.as_float()?;
                let rows = &mut out[..total];
                let row_bytes = out_w * 3;
                let fill = |oy: usize, row: &mut [u8]| {
                    fill_scaled_row_gray(gg, sx, width, height, oy, factor, row);
                };
                dispatch_scaled_rows(rows, row_bytes, fill);
            }
            _ => return None,
        }
        self.x = 0;
        self.y = self.height;
        self.c = 0;
        Some(total)
    }

    /// Returns width of the image.
    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Returns height of the image.
    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Returns the number of channels of the image.
    #[inline]
    pub fn channels(&self) -> u32 {
        self.grids.len() as u32
    }

    /// Writes next samples to the buffer, returning how many samples are written.
    pub fn write_to_buffer<Sample: FrameBufferSample>(&mut self, buf: &mut [Sample]) -> usize {
        let channels = self.grids.len() as u32;
        let mut buf_it = buf.iter_mut();
        let mut count = 0usize;
        'outer: while self.y < self.height {
            while self.x < self.width {
                while self.c < channels {
                    let Some(v) = buf_it.next() else {
                        break 'outer;
                    };
                    let (start_x, start_y) = self.start_offset_xy[self.c as usize];
                    let (orig_x, orig_y) = self.to_original_coord(self.x, self.y);
                    let (Some(x), Some(y)) = (
                        orig_x.checked_add_signed(start_x),
                        orig_y.checked_add_signed(start_y),
                    ) else {
                        *v = Sample::default();
                        count += 1;
                        self.c += 1;
                        continue;
                    };
                    let x = x as usize;
                    let y = y as usize;
                    let grid = &self.grids[self.c as usize];
                    let bit_depth = self.bit_depth[self.c as usize];

                    if self.c >= 3 || self.spot_colors.is_empty() {
                        v.copy_from_grid(grid, x, y, bit_depth);
                    } else {
                        let mut tmp_sample = 0f32;
                        tmp_sample.copy_from_grid(grid, x, y, bit_depth);

                        for spot in &self.spot_colors {
                            let ImageStreamSpotColor {
                                grid,
                                start_offset_xy: (start_x, start_y),
                                bit_depth,
                                rgb: (r, g, b),
                                solidity,
                            } = *spot;
                            let color = [r, g, b][self.c as usize];
                            let xy = (
                                orig_x.checked_add_signed(start_x),
                                orig_y.checked_add_signed(start_y),
                            );
                            let mix = if let (Some(x), Some(y)) = xy {
                                let x = x as usize;
                                let y = y as usize;
                                let mut val = 0f32;
                                val.copy_from_grid(grid, x, y, bit_depth);
                                val * solidity
                            } else {
                                0.0
                            };

                            tmp_sample = color * mix + tmp_sample * (1.0 - mix);
                        }

                        v.copy_from_f32(tmp_sample);
                    }

                    count += 1;
                    self.c += 1;
                }
                self.c = 0;
                self.x += 1;
            }
            self.x = 0;
            self.y += 1;
        }
        count
    }

    #[inline]
    fn to_original_coord(&self, x: u32, y: u32) -> (u32, u32) {
        let width = self.width;
        let height = self.height;
        match self.orientation {
            1 => (x, y),
            2 => (width - x - 1, y),
            3 => (width - x - 1, height - y - 1),
            4 => (x, height - y - 1),
            5 => (y, x),
            6 => (y, width - x - 1),
            7 => (height - y - 1, width - x - 1),
            8 => (height - y - 1, x),
            _ => unreachable!(),
        }
    }
}

#[inline]
fn convert_f32_to_u8(v: f32) -> u8 {
    (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

#[inline]
fn grid_sample_u8(grid: &ImageBuffer, gx: i64, gy: i64, bit_depth: BitDepth) -> u8 {
    if gx < 0 || gy < 0 {
        return 0;
    }
    let x = gx as usize;
    let y = gy as usize;
    match grid {
        ImageBuffer::F32(g) => convert_f32_to_u8(g.try_get_ref(x, y).copied().unwrap_or(0.0)),
        ImageBuffer::I16(g) => {
            let v = g.try_get_ref(x, y).copied().unwrap_or(0) as i32;
            if matches!(bit_depth, BitDepth::IntegerSample { bits_per_sample: 8 }) {
                v.clamp(0, 255) as u8
            } else {
                convert_f32_to_u8(bit_depth.parse_integer_sample(v))
            }
        }
        ImageBuffer::I32(g) => {
            let v = g.try_get_ref(x, y).copied().unwrap_or(0);
            if matches!(bit_depth, BitDepth::IntegerSample { bits_per_sample: 8 }) {
                v.clamp(0, 255) as u8
            } else {
                convert_f32_to_u8(bit_depth.parse_integer_sample(v))
            }
        }
    }
}

fn write_rgb_row(
    grids: &[&ImageBuffer],
    offsets: &[(i32, i32)],
    bit_depths: &[BitDepth],
    width: usize,
    y: usize,
    row: &mut [u8],
) {
    match grids {
        [r, g, b] => {
            if let (ImageBuffer::F32(rg), ImageBuffer::F32(gg), ImageBuffer::F32(bg)) = (*r, *g, *b)
            {
                let sx = [
                    offsets[0].0 as i64,
                    offsets[1].0 as i64,
                    offsets[2].0 as i64,
                ];
                let sy = [
                    y as i64 + offsets[0].1 as i64,
                    y as i64 + offsets[1].1 as i64,
                    y as i64 + offsets[2].1 as i64,
                ];
                let row_r = if sy[0] >= 0 {
                    rg.try_get_row(sy[0] as usize)
                } else {
                    None
                };
                let row_g = if sy[1] >= 0 {
                    gg.try_get_row(sy[1] as usize)
                } else {
                    None
                };
                let row_b = if sy[2] >= 0 {
                    bg.try_get_row(sy[2] as usize)
                } else {
                    None
                };
                if let (Some(row_r), Some(row_g), Some(row_b)) = (row_r, row_g, row_b)
                    && sx
                        .iter()
                        .all(|&sx| sx >= 0 && sx + width as i64 <= row_r.len() as i64)
                    && sx[1] + width as i64 <= row_g.len() as i64
                    && sx[2] + width as i64 <= row_b.len() as i64
                {
                    let xs = sx.map(|sx| sx as usize);
                    let r_slice = &row_r[xs[0]..xs[0] + width];
                    let g_slice = &row_g[xs[1]..xs[1] + width];
                    let b_slice = &row_b[xs[2]..xs[2] + width];
                    for x in 0..width {
                        let d = x * 3;
                        row[d] = convert_f32_to_u8(r_slice[x]);
                        row[d + 1] = convert_f32_to_u8(g_slice[x]);
                        row[d + 2] = convert_f32_to_u8(b_slice[x]);
                    }
                    return;
                }
            }
            for x in 0..width {
                let d = x * 3;
                for c in 0..3 {
                    row[d + c] = grid_sample_u8(
                        grids[c],
                        x as i64 + offsets[c].0 as i64,
                        y as i64 + offsets[c].1 as i64,
                        bit_depths[c],
                    );
                }
            }
        }
        [g] => {
            if let ImageBuffer::F32(gg) = *g {
                let sx = offsets[0].0 as i64;
                let sy = y as i64 + offsets[0].1 as i64;
                if sx >= 0
                    && sy >= 0
                    && let Some(row_g) = gg.try_get_row(sy as usize)
                    && sx + width as i64 <= row_g.len() as i64
                {
                    let g_slice = &row_g[sx as usize..sx as usize + width];
                    for x in 0..width {
                        let v = convert_f32_to_u8(g_slice[x]);
                        let d = x * 3;
                        row[d] = v;
                        row[d + 1] = v;
                        row[d + 2] = v;
                    }
                    return;
                }
            }
            for x in 0..width {
                let v = grid_sample_u8(
                    g,
                    x as i64 + offsets[0].0 as i64,
                    y as i64 + offsets[0].1 as i64,
                    bit_depths[0],
                );
                let d = x * 3;
                row[d] = v;
                row[d + 1] = v;
                row[d + 2] = v;
            }
        }
        _ => row.fill(0),
    }
}

/// Runs `fill(output_row_index, row)` for every output row, in parallel when
/// the output is large enough to amortize work-stealing.
fn dispatch_scaled_rows<F>(rows: &mut [u8], row_bytes: usize, fill: F)
where
    F: Fn(usize, &mut [u8]) + Sync,
{
    #[cfg(feature = "rayon")]
    if row_bytes > 0 && rows.len() >= 8 * row_bytes && rows.len() >= 512 * 1024 {
        use rayon::prelude::*;
        rows.par_chunks_mut(row_bytes)
            .enumerate()
            .for_each(|(oy, row)| fill(oy, row));
        return;
    }
    if row_bytes == 0 {
        return;
    }
    for (oy, row) in rows.chunks_mut(row_bytes).enumerate() {
        fill(oy, row);
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_scaled_row_3(
    rg: &AlignedGrid<f32>,
    gg: &AlignedGrid<f32>,
    bg: &AlignedGrid<f32>,
    start: [(usize, usize); 3],
    width: usize,
    height: usize,
    oy: usize,
    factor: usize,
    row: &mut [u8],
) {
    match factor {
        2 => fill_scaled_row_3_const::<2>(rg, gg, bg, start, width, height, oy, factor, row),
        4 => fill_scaled_row_3_const::<4>(rg, gg, bg, start, width, height, oy, factor, row),
        8 => fill_scaled_row_3_const::<8>(rg, gg, bg, start, width, height, oy, factor, row),
        16 => fill_scaled_row_3_const::<16>(rg, gg, bg, start, width, height, oy, factor, row),
        32 => fill_scaled_row_3_const::<32>(rg, gg, bg, start, width, height, oy, factor, row),
        64 => fill_scaled_row_3_const::<64>(rg, gg, bg, start, width, height, oy, factor, row),
        128 => fill_scaled_row_3_const::<128>(rg, gg, bg, start, width, height, oy, factor, row),
        256 => fill_scaled_row_3_const::<256>(rg, gg, bg, start, width, height, oy, factor, row),
        _ => fill_scaled_row_3_const::<0>(rg, gg, bg, start, width, height, oy, factor, row),
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_scaled_row_3_const<const F: usize>(
    rg: &AlignedGrid<f32>,
    gg: &AlignedGrid<f32>,
    bg: &AlignedGrid<f32>,
    start: [(usize, usize); 3],
    width: usize,
    height: usize,
    oy: usize,
    dynamic_factor: usize,
    row: &mut [u8],
) {
    let f = if F == 0 { dynamic_factor } else { F };
    let y0 = oy * f;
    let y1 = (y0 + f).min(height);
    let out_w = row.len() / 3;
    let (sxr, syr) = start[0];
    let (sxg, syg) = start[1];
    let (sxb, syb) = start[2];
    // GigaViewer patch: interior full blocks with a compile-time-constant F
    // unroll and vectorize, with no per-pixel clamping of the block bounds.
    let full_blocks = if F != 0 && y0 + F <= height {
        width / F
    } else {
        0
    };
    if full_blocks > 0 {
        let half = (F * F / 2) as u32;
        let count = (F * F) as u32;
        for ox in 0..full_blocks {
            let x0 = ox * F;
            let mut sr = 0u32;
            let mut sg = 0u32;
            let mut sb = 0u32;
            for dy in 0..F {
                let y = syr + y0 + dy;
                let rr = &rg.get_row(y)[sxr + x0..sxr + x0 + F];
                let gr = &gg.get_row(syg + y0 + dy)[sxg + x0..sxg + x0 + F];
                let br = &bg.get_row(syb + y0 + dy)[sxb + x0..sxb + x0 + F];
                for dx in 0..F {
                    sr += convert_f32_to_u8(rr[dx]) as u32;
                    sg += convert_f32_to_u8(gr[dx]) as u32;
                    sb += convert_f32_to_u8(br[dx]) as u32;
                }
            }
            let d = ox * 3;
            row[d] = ((sr + half) / count) as u8;
            row[d + 1] = ((sg + half) / count) as u8;
            row[d + 2] = ((sb + half) / count) as u8;
        }
    }
    for ox in full_blocks..out_w {
        let x0 = ox * f;
        let x1 = (x0 + f).min(width);
        let mut sr = 0u32;
        let mut sg = 0u32;
        let mut sb = 0u32;
        for y in y0..y1 {
            let rr = &rg.get_row(syr + y)[sxr + x0..sxr + x1];
            let gr = &gg.get_row(syg + y)[sxg + x0..sxg + x1];
            let br = &bg.get_row(syb + y)[sxb + x0..sxb + x1];
            for i in 0..rr.len() {
                sr += convert_f32_to_u8(rr[i]) as u32;
                sg += convert_f32_to_u8(gr[i]) as u32;
                sb += convert_f32_to_u8(br[i]) as u32;
            }
        }
        let count = ((x1 - x0) * (y1 - y0)) as u32;
        let half = count / 2;
        let d = ox * 3;
        row[d] = ((sr + half) / count) as u8;
        row[d + 1] = ((sg + half) / count) as u8;
        row[d + 2] = ((sb + half) / count) as u8;
    }
}

fn fill_scaled_row_gray(
    g: &AlignedGrid<f32>,
    start: (usize, usize),
    width: usize,
    height: usize,
    oy: usize,
    factor: usize,
    row: &mut [u8],
) {
    match factor {
        2 => fill_scaled_row_gray_const::<2>(g, start, width, height, oy, factor, row),
        4 => fill_scaled_row_gray_const::<4>(g, start, width, height, oy, factor, row),
        8 => fill_scaled_row_gray_const::<8>(g, start, width, height, oy, factor, row),
        _ => fill_scaled_row_gray_const::<0>(g, start, width, height, oy, factor, row),
    }
}

fn fill_scaled_row_gray_const<const F: usize>(
    g: &AlignedGrid<f32>,
    (sx, sy): (usize, usize),
    width: usize,
    height: usize,
    oy: usize,
    dynamic_factor: usize,
    row: &mut [u8],
) {
    let f = if F == 0 { dynamic_factor } else { F };
    let y0 = oy * f;
    let y1 = (y0 + f).min(height);
    let out_w = row.len() / 3;
    for ox in 0..out_w {
        let x0 = ox * f;
        let x1 = (x0 + f).min(width);
        let mut sum = 0u32;
        for y in y0..y1 {
            let r = &g.get_row(sy + y)[sx + x0..sx + x1];
            for &v in r {
                sum += convert_f32_to_u8(v) as u32;
            }
        }
        let count = ((x1 - x0) * (y1 - y0)) as u32;
        let v = ((sum + count / 2) / count) as u8;
        let d = ox * 3;
        row[d] = v;
        row[d + 1] = v;
        row[d + 2] = v;
    }
}

/// Box-downsamples a packed RGB8 image by an integer factor.
fn downsample_rgb8_box(src: &[u8], width: usize, height: usize, dst: &mut [u8], factor: usize) {
    let out_w = width.div_ceil(factor);
    let row_bytes = out_w * 3;
    #[cfg(feature = "rayon")]
    if row_bytes > 0 && dst.len() >= 8 * row_bytes && dst.len() >= 512 * 1024 {
        use rayon::prelude::*;
        dst.par_chunks_mut(row_bytes)
            .enumerate()
            .for_each(|(oy, row)| {
                downsample_rgb8_box_row(src, width, height, oy, factor, row);
            });
        return;
    }
    for (oy, row) in dst.chunks_mut(row_bytes).enumerate() {
        downsample_rgb8_box_row(src, width, height, oy, factor, row);
    }
}

fn downsample_rgb8_box_row(
    src: &[u8],
    width: usize,
    height: usize,
    oy: usize,
    factor: usize,
    dst_row: &mut [u8],
) {
    let y0 = oy * factor;
    let y1 = (y0 + factor).min(height);
    let out_w = dst_row.len() / 3;
    for ox in 0..out_w {
        let x0 = ox * factor;
        let x1 = (x0 + factor).min(width);
        let mut sum = [0u64; 3];
        for y in y0..y1 {
            let row = &src[(y * width + x0) * 3..(y * width + x1) * 3];
            for px in row.chunks_exact(3) {
                sum[0] += px[0] as u64;
                sum[1] += px[1] as u64;
                sum[2] += px[2] as u64;
            }
        }
        let count = ((x1 - x0) * (y1 - y0)) as u64;
        let d = ox * 3;
        dst_row[d] = ((sum[0] + count / 2) / count) as u8;
        dst_row[d + 1] = ((sum[1] + count / 2) / count) as u8;
        dst_row[d + 2] = ((sum[2] + count / 2) / count) as u8;
    }
}

struct ImageStreamSpotColor<'r> {
    grid: &'r ImageBuffer,
    start_offset_xy: (i32, i32),
    bit_depth: BitDepth,
    rgb: (f32, f32, f32),
    solidity: f32,
}

/// Marker trait for supported output sample types.
pub trait FrameBufferSample: private::Sealed {}

/// Output as 32-bit float samples, with nominal range of `[0, 1]`.
impl FrameBufferSample for f32 {}

/// Output as 16-bit unsigned integer samples.
impl FrameBufferSample for u16 {}

/// Output as 8-bit unsigned integer samples.
impl FrameBufferSample for u8 {}

mod private {
    use jxl_image::BitDepth;
    use jxl_render::ImageBuffer;

    #[cfg(not(feature = "image"))]
    pub trait Sealed: Sized + Default {
        fn copy_from_grid(&mut self, grid: &ImageBuffer, x: usize, y: usize, bit_depth: BitDepth);
        fn copy_from_f32(&mut self, val: f32);
    }

    #[cfg(feature = "image")]
    pub trait Sealed: Sized + Default + bytemuck::NoUninit + bytemuck::AnyBitPattern {
        fn copy_from_grid(&mut self, grid: &ImageBuffer, x: usize, y: usize, bit_depth: BitDepth);
        fn copy_from_f32(&mut self, val: f32);
    }

    impl Sealed for f32 {
        #[inline]
        fn copy_from_grid(&mut self, grid: &ImageBuffer, x: usize, y: usize, bit_depth: BitDepth) {
            *self = match grid {
                ImageBuffer::F32(g) => g.try_get_ref(x, y).copied().unwrap_or(0.0),
                ImageBuffer::I32(g) => {
                    bit_depth.parse_integer_sample(g.try_get_ref(x, y).copied().unwrap_or(0))
                }
                ImageBuffer::I16(g) => {
                    bit_depth.parse_integer_sample(g.try_get_ref(x, y).copied().unwrap_or(0) as i32)
                }
            };
        }

        #[inline]
        fn copy_from_f32(&mut self, val: f32) {
            *self = val;
        }
    }

    impl Sealed for u16 {
        #[inline]
        fn copy_from_grid(&mut self, grid: &ImageBuffer, x: usize, y: usize, bit_depth: BitDepth) {
            if matches!(
                bit_depth,
                BitDepth::IntegerSample {
                    bits_per_sample: 16
                }
            ) {
                *self = match grid {
                    ImageBuffer::F32(g) => (g.try_get_ref(x, y).copied().unwrap_or(0.0) * 65535.0
                        + 0.5)
                        .clamp(0.0, 65535.0) as u16,
                    ImageBuffer::I32(g) => {
                        g.try_get_ref(x, y).copied().unwrap_or(0).clamp(0, 65535) as u16
                    }
                    ImageBuffer::I16(g) => g.try_get_ref(x, y).copied().unwrap_or(0).max(0) as u16,
                };
            } else {
                let flt = match grid {
                    ImageBuffer::F32(g) => g.try_get_ref(x, y).copied().unwrap_or(0.0),
                    ImageBuffer::I32(g) => {
                        bit_depth.parse_integer_sample(g.try_get_ref(x, y).copied().unwrap_or(0))
                    }
                    ImageBuffer::I16(g) => bit_depth
                        .parse_integer_sample(g.try_get_ref(x, y).copied().unwrap_or(0) as i32),
                };
                self.copy_from_f32(flt);
            }
        }

        #[inline]
        fn copy_from_f32(&mut self, val: f32) {
            *self = (val * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
        }
    }

    impl Sealed for u8 {
        #[inline]
        fn copy_from_grid(&mut self, grid: &ImageBuffer, x: usize, y: usize, bit_depth: BitDepth) {
            if matches!(bit_depth, BitDepth::IntegerSample { bits_per_sample: 8 }) {
                *self = match grid {
                    ImageBuffer::F32(g) => (g.try_get_ref(x, y).copied().unwrap_or(0.0) * 255.0
                        + 0.5)
                        .clamp(0.0, 255.0) as u8,
                    ImageBuffer::I32(g) => {
                        g.try_get_ref(x, y).copied().unwrap_or(0).clamp(0, 255) as u8
                    }
                    ImageBuffer::I16(g) => {
                        g.try_get_ref(x, y).copied().unwrap_or(0).clamp(0, 255) as u8
                    }
                };
            } else {
                let flt = match grid {
                    ImageBuffer::F32(g) => g.try_get_ref(x, y).copied().unwrap_or(0.0),
                    ImageBuffer::I32(g) => {
                        bit_depth.parse_integer_sample(g.try_get_ref(x, y).copied().unwrap_or(0))
                    }
                    ImageBuffer::I16(g) => bit_depth
                        .parse_integer_sample(g.try_get_ref(x, y).copied().unwrap_or(0) as i32),
                };
                self.copy_from_f32(flt);
            }
        }

        #[inline]
        fn copy_from_f32(&mut self, val: f32) {
            *self = (val * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
    }
}

#[cfg(test)]
mod scaled_tests {
    use super::*;

    fn make_grid(width: usize, height: usize, seed: f32, channel: f32) -> AlignedGrid<f32> {
        let mut grid = AlignedGrid::with_alloc_tracker(width, height, None).unwrap();
        for y in 0..height {
            let row = grid.get_row_mut(y);
            for (x, v) in row.iter_mut().enumerate() {
                let n = (x * 37 + y * 91) % 29;
                *v = (seed + n as f32 * 0.031 + channel * 0.11) / 1.1 - 0.04;
            }
        }
        grid
    }

    fn reference_box(
        grids: &[&AlignedGrid<f32>],
        width: usize,
        height: usize,
        factor: usize,
    ) -> Vec<u8> {
        let out_w = width.div_ceil(factor);
        let out_h = height.div_ceil(factor);
        let mut out = vec![0u8; out_w * out_h * 3];
        for oy in 0..out_h {
            for ox in 0..out_w {
                let x0 = ox * factor;
                let x1 = (x0 + factor).min(width);
                let y0 = oy * factor;
                let y1 = (y0 + factor).min(height);
                let count = ((x1 - x0) * (y1 - y0)) as u32;
                let mut sums = [0u32; 3];
                for y in y0..y1 {
                    for x in x0..x1 {
                        for c in 0..3 {
                            let g = grids[if grids.len() == 1 { 0 } else { c }];
                            sums[c] += convert_f32_to_u8(g.get(x, y)) as u32;
                        }
                    }
                }
                let d = (oy * out_w + ox) * 3;
                for c in 0..3 {
                    out[d + c] = ((sums[c] + count / 2) / count) as u8;
                }
            }
        }
        out
    }

    #[test]
    fn scaled_rgb8_matches_reference_for_odd_edges_and_factors() {
        for &(width, height) in &[(13usize, 11usize), (70, 67)] {
            for &factor in &[1u32, 2, 3, 4, 8, 16, 32, 64, 128, 256] {
                let images = [
                    ImageBuffer::F32(make_grid(width, height, 0.2, 0.0)),
                    ImageBuffer::F32(make_grid(width, height, 0.5, 1.0)),
                    ImageBuffer::F32(make_grid(width, height, 0.8, 2.0)),
                ];
                let ref_grids: Vec<&AlignedGrid<f32>> = images
                    .iter()
                    .map(|image| image.as_float().unwrap())
                    .collect();
                let expected = reference_box(&ref_grids, width, height, factor as usize);
                let depth = BitDepth::IntegerSample { bits_per_sample: 8 };
                let mut stream = ImageStream {
                    orientation: 1,
                    width: width as u32,
                    height: height as u32,
                    grids: images.iter().collect(),
                    start_offset_xy: vec![(0, 0); 3],
                    bit_depth: vec![depth; 3],
                    spot_colors: Vec::new(),
                    y: 0,
                    x: 0,
                    c: 0,
                };
                let mut out = vec![0u8; expected.len()];
                assert_eq!(
                    stream.write_rgb8_scaled(&mut out, factor),
                    expected.len(),
                    "factor {factor}"
                );
                assert_eq!(out, expected, "factor {factor} size {width}x{height}");
                assert_eq!(stream.width(), width as u32);
            }
        }
    }

    #[test]
    fn scaled_gray8_matches_reference_and_rejects_small_buffers() {
        let (width, height) = (9usize, 7usize);
        let image = ImageBuffer::F32(make_grid(width, height, 0.4, 2.0));
        let ref_grids = [image.as_float().unwrap()];
        let expected = reference_box(&ref_grids, width, height, 4);
        let depth = BitDepth::IntegerSample { bits_per_sample: 8 };
        let mut stream = ImageStream {
            orientation: 1,
            width: width as u32,
            height: height as u32,
            grids: vec![&image],
            start_offset_xy: vec![(0, 0)],
            bit_depth: vec![depth],
            spot_colors: Vec::new(),
            y: 0,
            x: 0,
            c: 0,
        };
        let mut small = vec![0u8; expected.len() - 1];
        assert_eq!(stream.write_rgb8_scaled(&mut small, 4), 0);
        let mut out = vec![0u8; expected.len()];
        assert_eq!(stream.write_rgb8_scaled(&mut out, 4), expected.len());
        assert_eq!(out, expected);
    }
}
