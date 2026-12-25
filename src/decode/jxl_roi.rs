//! On-demand region-of-interest decoding for JPEG XL.
//!
//! JPEG XL stores VarDCT images as independent 256x256 (or 512x512) groups
//! with a table of contents. Unlike libjxl's public streaming API, the
//! jxl-oxide decoder can skip groups outside a requested region; the vendored
//! crates in `vendor/` make it read only the TOC entries, frame globals and
//! groups that intersect that region.
//!
//! The returned pixels are always packed RGB8. Extra channels (alpha) are
//! skipped by the ROI decoder, so transparent JPEG XL content is treated as
//! opaque on the sparse path.

use std::fs::File;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use jxl_oxide::frame::{BlendMode, Encoding, FrameType};
use jxl_oxide::{CropInfo, ExtraChannelType, InitializeResult, JxlImage, PixelFormat};
use memmap2::Mmap;

use crate::assembler::JobControl;

/// Small chunks are used until the container/image header is parsed so the
/// initial region can be installed before any frame is finalized.
const INIT_CHUNK: usize = 64 << 10;
/// After initialization, feed the mapped file in chunks that stay below the
/// JxlImage container buffer copy threshold while still keeping per-call
/// overhead negligible. Skipped group bytes never fault their pages.
const FEED_CHUNK: usize = 1 << 20;

/// Upper bound on the full display-level RGB buffer produced by the LF/DC
/// preview. Larger coarse views fall back to sparse streaming instead of
/// transiently allocating hundreds of MiB outside the sparse cache budget.
pub const MAX_LF_PREVIEW_BYTES: u64 = 256 * 1024 * 1024;

/// Upper bound on the transient LF working set (two full 3x f32 LF grids
/// plus a possible full-LF RGB fallback buffer). Larger images skip the
/// preview and stream instead of risking a multi-gigabyte allocation.
pub const MAX_LF_PREVIEW_WORKING_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Conservative transient working bytes for the LF/DC preview.
pub fn lf_preview_working_bytes(full_w: u32, full_h: u32) -> Option<u64> {
    let lf_pixels = (full_w as u64)
        .div_ceil(8)
        .checked_mul((full_h as u64).div_ceil(8))?;
    // LF image (12 B/px) + preview canvas (12 B/px) + full-LF RGB fallback
    // (3 B/px) for factors beyond the fused conversion fast path.
    lf_pixels.checked_mul(27)
}

fn check_common_layout(image: &JxlImage, what: &str) -> Result<()> {
    let metadata = &image.image_header().metadata;
    if metadata.orientation != 1 {
        bail!("{what} requires an unrotated image");
    }
    if metadata.animation.is_some() {
        bail!("{what} does not support animated images");
    }
    if matches!(image.pixel_format(), PixelFormat::Cmyk | PixelFormat::Cmyka) {
        bail!("{what} does not support CMYK images");
    }
    // Extra channels are skipped by the ROI/LF renderer. Only unassociated
    // alpha with no extra-channel downsampling is safe to skip without
    // desynchronising per-group modular payloads; every other layout falls
    // back to the streaming decoder.
    let unsupported_extra = metadata.ec_info.iter().any(|ec| {
        !matches!(
            ec.ty,
            ExtraChannelType::Alpha {
                alpha_associated: false
            }
        ) || ec.dim_shift != 0
    });
    if unsupported_extra {
        bail!("{what} does not support this extra-channel layout");
    }
    Ok(())
}

struct FrameRect {
    index: usize,
    x0: i64,
    y0: i64,
    x1: i64,
    y1: i64,
}

/// Validates that the loaded still is a non-animated VarDCT image made of
/// non-overlapping, canvas-covering `Replace` layers with no patches, splines
/// or noise. Returns each clipped layer rectangle in canvas coordinates.
fn validate_roi_frames(image: &JxlImage) -> Result<Vec<FrameRect>> {
    let canvas_w = image.width() as i64;
    let canvas_h = image.height() as i64;
    let count = image.num_loaded_frames();
    if count == 0 || image.num_loaded_keyframes() != 1 {
        bail!("JPEG XL region decoding requires one completed still keyframe");
    }
    if count > 4096 {
        bail!("JPEG XL region decoding does not support more than 4096 layers");
    }
    let mut rects: Vec<FrameRect> = Vec::with_capacity(count);
    let mut covered_area = 0i128;
    for index in 0..count {
        let Some(frame) = image.frame(index) else {
            bail!("JPEG XL frame {index} is missing");
        };
        let header = frame.header();
        if header.frame_type != FrameType::RegularFrame
            || header.encoding != Encoding::VarDct
            || header.lf_level != 0
            || header.flags.use_lf_frame()
            || header.flags.noise()
            || header.flags.patches()
            || header.flags.splines()
            || header.upsampling != 1
            || header.do_ycbcr
            || header.jpeg_upsampling.into_iter().any(|x| x != 0)
            || header.ec_upsampling.iter().any(|&x| x != 1)
            || header.blending_info.mode != BlendMode::Replace
        {
            bail!("JPEG XL region decoding does not support this frame layout");
        }
        let x0 = (header.x0 as i64).clamp(0, canvas_w);
        let y0 = (header.y0 as i64).clamp(0, canvas_h);
        let x1 = (header.x0 as i64 + header.width as i64).clamp(0, canvas_w);
        let y1 = (header.y0 as i64 + header.height as i64).clamp(0, canvas_h);
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        for existing in &rects {
            if x0 < existing.x1 && existing.x0 < x1 && y0 < existing.y1 && existing.y0 < y1 {
                bail!("JPEG XL region decoding does not support overlapping layers");
            }
        }
        covered_area += (x1 - x0) as i128 * (y1 - y0) as i128;
        rects.push(FrameRect {
            index,
            x0,
            y0,
            x1,
            y1,
        });
    }
    if covered_area != canvas_w as i128 * canvas_h as i128 {
        bail!("JPEG XL region decoding requires layers covering the whole canvas");
    }
    Ok(rects)
}

fn downsample_roi_box(src: &[u8], width: usize, height: usize, factor: usize) -> Vec<u8> {
    let factor = factor.max(1);
    if factor == 1 {
        return src.to_vec();
    }
    let out_w = width.div_ceil(factor);
    let out_h = height.div_ceil(factor);
    let mut out = vec![0u8; out_w * out_h * 3];
    for oy in 0..out_h {
        let y0 = oy * factor;
        let y1 = (y0 + factor).min(height);
        for ox in 0..out_w {
            let x0 = ox * factor;
            let x1 = (x0 + factor).min(width);
            let mut sum = [0u64; 3];
            for y in y0..y1 {
                let row = &src[(y * width + x0) * 3..(y * width + x1) * 3];
                for px in row.as_chunks::<3>().0 {
                    sum[0] += px[0] as u64;
                    sum[1] += px[1] as u64;
                    sum[2] += px[2] as u64;
                }
            }
            let count = ((x1 - x0) * (y1 - y0)) as u64;
            let d = (oy * out_w + ox) * 3;
            out[d] = ((sum[0] + count / 2) / count) as u8;
            out[d + 1] = ((sum[1] + count / 2) / count) as u8;
            out[d + 2] = ((sum[2] + count / 2) / count) as u8;
        }
    }
    out
}

/// Per-image cache shared between ROI decode jobs. Parsed `HfGlobal` tables
/// (the large coefficient distributions that dominate cold ROI latency) are
/// reused across regions instead of being parsed again for every view.
#[derive(Clone, Default)]
pub struct RoiCache {
    hf: jxl_oxide::SharedHfCache,
    /// Created lazily on the first ROI decode so JPEG-only or streaming-only
    /// sessions never spawn the pure-Rust decoder's thread pool.
    pool: Arc<OnceLock<jxl_oxide::JxlThreadPool>>,
}

impl RoiCache {
    pub fn new() -> Self {
        Self::default()
    }

    fn pool(&self) -> jxl_oxide::JxlThreadPool {
        self.pool
            .get_or_init(crate::decode::jxl::roi_thread_pool)
            .clone()
    }
}

/// LF/DC-only preview downsampled to a coarse display level. Covers the whole
/// image; `width x height` matches the pyramid level when `factor_log2` maps
/// the 1/8-scale LF image to that level (display level >= 3).
pub struct LfPreview {
    pub width: u32,
    pub height: u32,
    /// Interleaved RGB8 at the requested display level.
    pub rgb: Vec<u8>,
}

fn cancel_check(control: &Arc<JobControl>) -> jxl_oxide::CancelCheck {
    let control = Arc::clone(control);
    Arc::new(move || control.should_stop())
}

/// Decodes only LF/DC groups and returns a rough whole-image preview at 1/8
/// resolution divided by `2^factor_log2`. Fails for layouts the LF-only
/// renderer does not support so the caller can fall back to normal decoding.
pub fn decode_lf_preview(
    path: &Path,
    factor_log2: u32,
    cache: &RoiCache,
    control: &Arc<JobControl>,
) -> Result<LfPreview> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    // Safety: sources are read-only in GigaViewer and the mapping lives for
    // the duration of this call.
    let map = unsafe { Mmap::map(&file).context("cannot memory-map JPEG XL file")? };
    let file_len = map.len();
    let mut pos = 0usize;
    let mut pending: Vec<u8> = Vec::new();
    let mut uninit = JxlImage::builder()
        .pool(cache.pool())
        .lf_preview(true)
        .cancel_check(cancel_check(control))
        .build_uninit();
    let mut image = loop {
        if control.should_stop() {
            bail!("canceled");
        }
        if pending.is_empty() {
            if pos >= file_len {
                bail!("unexpected end of JPEG XL file (truncated header)");
            }
            let end = (pos + INIT_CHUNK).min(file_len);
            let slice = &map[pos..end];
            let consumed = uninit
                .feed_bytes(slice)
                .map_err(|e| anyhow!("JPEG XL LF preview header: {e}"))?;
            if consumed == 0 {
                pending.extend_from_slice(slice);
                pos = end;
            } else {
                pos += consumed.min(slice.len());
            }
        } else {
            let consumed = uninit
                .feed_bytes(&pending)
                .map_err(|e| anyhow!("JPEG XL LF preview header: {e}"))?;
            if consumed > 0 {
                pending.drain(..consumed.min(pending.len()));
            } else if pos < file_len {
                let end = (pos + INIT_CHUNK).min(file_len);
                pending.extend_from_slice(&map[pos..end]);
                pos = end;
            } else {
                bail!("unexpected end of JPEG XL file (truncated header)");
            }
        }
        match uninit
            .try_init()
            .map_err(|e| anyhow!("JPEG XL LF preview header: {e}"))?
        {
            InitializeResult::NeedMoreData(next) => uninit = next,
            InitializeResult::Initialized(img) => break img,
        }
    };
    check_common_layout(&image, "JPEG XL LF preview")?;
    if !image.image_header().metadata.xyb_encoded {
        bail!("JPEG XL LF preview requires XYB VarDCT");
    }
    let full_w = image.width();
    let full_h = image.height();
    let working = lf_preview_working_bytes(full_w, full_h).unwrap_or(u64::MAX);
    if working > MAX_LF_PREVIEW_WORKING_BYTES {
        bail!(
            "JPEG XL LF preview working set {:.1} MiB exceeds the {:.1} MiB limit",
            working as f64 / (1024.0 * 1024.0),
            MAX_LF_PREVIEW_WORKING_BYTES as f64 / (1024.0 * 1024.0)
        );
    }

    loop {
        if image.is_loading_done() {
            break;
        }
        if control.should_stop() {
            bail!("canceled");
        }
        if pending.is_empty() {
            if pos >= file_len {
                break;
            }
            let end = (pos + FEED_CHUNK).min(file_len);
            let slice = &map[pos..end];
            let consumed = image
                .feed_bytes(slice)
                .map_err(|e| anyhow!("JPEG XL LF preview decode: {e}"))?;
            if consumed == 0 {
                pending.extend_from_slice(slice);
                pos = end;
            } else {
                pos += consumed.min(slice.len());
            }
        } else {
            let consumed = image
                .feed_bytes(&pending)
                .map_err(|e| anyhow!("JPEG XL LF preview decode: {e}"))?;
            if consumed > 0 {
                pending.drain(..consumed.min(pending.len()));
            } else if pos < file_len {
                let end = (pos + FEED_CHUNK).min(file_len);
                pending.extend_from_slice(&map[pos..end]);
                pos = end;
            } else {
                bail!("JPEG XL LF preview decoder made no progress");
            }
        }
    }
    if !image.is_loading_done() {
        bail!("unexpected end of JPEG XL file (truncated LF preview)");
    }
    image
        .finalize()
        .map_err(|e| anyhow!("JPEG XL LF preview: {e}"))?;
    if control.should_stop() {
        bail!("canceled");
    }
    let render = image
        .render_lf_preview()
        .map_err(|e| anyhow!("JPEG XL LF preview render: {e}"))?;
    if control.should_stop() {
        bail!("canceled");
    }
    let mut stream = render.stream();
    let lf_w = full_w.div_ceil(8);
    let lf_h = full_h.div_ceil(8);
    if stream.width() != lf_w || stream.height() != lf_h {
        bail!(
            "JPEG XL LF preview produced {}x{}, expected {lf_w}x{lf_h}",
            stream.width(),
            stream.height()
        );
    }
    let factor = 1u32
        .checked_shl(factor_log2)
        .filter(|&factor| factor > 0)
        .ok_or_else(|| anyhow!("JPEG XL LF preview scale factor 2^{factor_log2} is too large"))?;
    let out_w = lf_w.div_ceil(factor);
    let out_h = lf_h.div_ceil(factor);
    let rgb_len = (out_w as u64)
        .checked_mul(out_h as u64)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| anyhow!("JPEG XL LF preview output size overflow"))?;
    if rgb_len > MAX_LF_PREVIEW_BYTES {
        bail!(
            "JPEG XL LF preview would allocate {:.1} MiB (limit {:.1} MiB)",
            rgb_len as f64 / (1024.0 * 1024.0),
            MAX_LF_PREVIEW_BYTES as f64 / (1024.0 * 1024.0)
        );
    }
    let mut rgb = vec![0u8; rgb_len as usize];
    let written = stream.write_rgb8_scaled(&mut rgb, factor);
    if written != rgb.len() {
        bail!(
            "JPEG XL LF preview RGB conversion wrote {written} of {} bytes",
            rgb.len()
        );
    }
    Ok(LfPreview {
        width: out_w,
        height: out_h,
        rgb,
    })
}

/// A decoded region positioned at `(x0, y0)` in full-resolution image pixels.
pub struct RoiImage {
    pub x0: u32,
    pub y0: u32,
    /// Output dimensions after `scale`-factor box downsampling.
    pub width: u32,
    pub height: u32,
    /// Integer source-pixel box factor. Output pixel `(ox, oy)` averages the
    /// source block starting at `(x0 + ox * scale, y0 + oy * scale)`.
    pub scale: u32,
    /// Interleaved RGB8, `width * height * 3` bytes at the scaled resolution.
    pub rgb: Vec<u8>,
}

/// Decodes only the requested rectangular region of a JPEG XL file at full
/// resolution.
#[allow(dead_code)]
pub fn decode_region(
    path: &Path,
    x0: u32,
    y0: u32,
    width: u32,
    height: u32,
    cache: &RoiCache,
    control: &Arc<JobControl>,
) -> Result<RoiImage> {
    decode_region_scaled(path, x0, y0, width, height, 1, cache, control)
}

/// Decodes only the requested rectangular region and directly box-downsamples
/// the packed RGB8 result by `scale` (normally `1 << display_level`). `x0` and
/// `y0` must be aligned to `scale`; edge blocks are averaged over the source
/// pixels that exist inside the requested region.
#[allow(clippy::too_many_arguments)]
pub fn decode_region_scaled(
    path: &Path,
    x0: u32,
    y0: u32,
    width: u32,
    height: u32,
    scale: u32,
    cache: &RoiCache,
    control: &Arc<JobControl>,
) -> Result<RoiImage> {
    if width == 0 || height == 0 {
        bail!("empty JPEG XL region");
    }
    let scale = scale.max(1);
    if !x0.is_multiple_of(scale) || !y0.is_multiple_of(scale) {
        bail!("JPEG XL region origin ({x0},{y0}) is not aligned to scale {scale}");
    }
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    // Safety: sources are read-only in GigaViewer and the mapping lives for
    // the duration of this call.
    let map = unsafe { Mmap::map(&file).context("cannot memory-map JPEG XL file")? };
    let file_len = map.len();
    let mut pos = 0usize;
    // Only non-empty in the rare case the container parser consumes zero
    // bytes from a chunk; the normal path borrows mmap slices directly.
    let mut pending: Vec<u8> = Vec::new();

    // Feed just enough bytes to parse the container and image header, then
    // install the region before frames are finalized with an image region.
    let region = CropInfo {
        left: x0,
        top: y0,
        width,
        height,
    };
    let mut uninit = JxlImage::builder()
        .pool(cache.pool())
        .shared_hf_cache(cache.hf.clone())
        .image_region(region)
        .cancel_check(cancel_check(control))
        .build_uninit();
    let mut image = loop {
        if control.should_stop() {
            bail!("canceled");
        }
        if pending.is_empty() {
            if pos >= file_len {
                bail!("unexpected end of JPEG XL file (truncated header)");
            }
            let end = (pos + INIT_CHUNK).min(file_len);
            let slice = &map[pos..end];
            let consumed = uninit
                .feed_bytes(slice)
                .map_err(|e| anyhow!("JPEG XL header: {e}"))?;
            if consumed == 0 {
                pending.extend_from_slice(slice);
                pos = end;
            } else {
                pos += consumed.min(slice.len());
            }
        } else {
            let consumed = uninit
                .feed_bytes(&pending)
                .map_err(|e| anyhow!("JPEG XL header: {e}"))?;
            if consumed > 0 {
                pending.drain(..consumed.min(pending.len()));
            } else if pos < file_len {
                let end = (pos + INIT_CHUNK).min(file_len);
                pending.extend_from_slice(&map[pos..end]);
                pos = end;
            } else {
                bail!("unexpected end of JPEG XL file (truncated header)");
            }
        }
        match uninit
            .try_init()
            .map_err(|e| anyhow!("JPEG XL header: {e}"))?
        {
            InitializeResult::NeedMoreData(next) => {
                uninit = next;
            }
            InitializeResult::Initialized(img) => break img,
        }
    };

    check_common_layout(&image, "JPEG XL region decoding")?;
    if x0
        .checked_add(width)
        .is_none_or(|right| right > image.width())
        || y0
            .checked_add(height)
            .is_none_or(|bottom| bottom > image.height())
    {
        bail!(
            "JPEG XL region {}x{}+{}+{} is outside the {}x{} image",
            width,
            height,
            x0,
            y0,
            image.width(),
            image.height()
        );
    }
    image.set_image_region(region);

    loop {
        if image.is_loading_done() {
            break;
        }
        if control.should_stop() {
            bail!("canceled");
        }
        if pending.is_empty() {
            if pos >= file_len {
                break;
            }
            let end = (pos + FEED_CHUNK).min(file_len);
            let slice = &map[pos..end];
            let consumed = image
                .feed_bytes(slice)
                .map_err(|e| anyhow!("JPEG XL decode: {e}"))?;
            if consumed == 0 {
                pending.extend_from_slice(slice);
                pos = end;
            } else {
                pos += consumed.min(slice.len());
            }
        } else {
            let consumed = image
                .feed_bytes(&pending)
                .map_err(|e| anyhow!("JPEG XL decode: {e}"))?;
            if consumed > 0 {
                pending.drain(..consumed.min(pending.len()));
            } else if pos < file_len {
                let end = (pos + FEED_CHUNK).min(file_len);
                pending.extend_from_slice(&map[pos..end]);
                pos = end;
            } else {
                bail!("JPEG XL decoder made no progress");
            }
        }
    }
    if !image.is_loading_done() {
        bail!("unexpected end of JPEG XL file (truncated region)");
    }
    image
        .finalize()
        .map_err(|e| anyhow!("JPEG XL decode: {e}"))?;
    if control.should_stop() {
        bail!("canceled");
    }

    // Validate the frame composition before rendering: only non-overlapping,
    // canvas-covering Replace VarDCT layers without features whose decoder
    // would allocate or evaluate outside the requested region are eligible.
    let frames = validate_roi_frames(&image)?;
    let rx0 = x0 as i64;
    let ry0 = y0 as i64;
    let rx1 = rx0 + width as i64;
    let ry1 = ry0 + height as i64;
    let intersecting: Vec<&FrameRect> = frames
        .iter()
        .filter(|rect| rect.x0 < rx1 && rx0 < rect.x1 && rect.y0 < ry1 && ry0 < rect.y1)
        .collect();
    if intersecting.is_empty() {
        bail!("JPEG XL region does not intersect any frame layer");
    }
    let single_covers_region = intersecting.len() == 1
        && intersecting[0].x0 <= rx0
        && intersecting[0].y0 <= ry0
        && intersecting[0].x1 >= rx1
        && intersecting[0].y1 >= ry1;
    if single_covers_region {
        let frame = intersecting[0];
        let render = image
            .render_frame_at(frame.index)
            .map_err(|e| anyhow!("JPEG XL region render: {e}"))?;
        if control.should_stop() {
            bail!("canceled");
        }
        let mut stream = render.stream();
        let (src_w, src_h) = (stream.width(), stream.height());
        if src_w != width || src_h != height {
            bail!("JPEG XL region produced {src_w}x{src_h}, expected {width}x{height}");
        }
        let out_w = width.div_ceil(scale);
        let out_h = height.div_ceil(scale);
        let mut rgb = vec![0u8; out_w as usize * out_h as usize * 3];
        let written = stream.write_rgb8_scaled(&mut rgb, scale);
        if written != rgb.len() {
            bail!(
                "JPEG XL RGB conversion wrote {written} of {} bytes",
                rgb.len()
            );
        }
        return Ok(RoiImage {
            x0,
            y0,
            width: out_w,
            height: out_h,
            scale,
            rgb,
        });
    }

    // The region straddles layers (for example a seam between two panels):
    // compose each intersecting Replace layer at full region resolution, then
    // box-downsample the finished region together so seam blocks are exact.
    let width_usize = width as usize;
    let height_usize = height as usize;
    let full_len = width_usize
        .checked_mul(height_usize)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| anyhow!("JPEG XL region is too large to compose"))?;
    let mut composed = vec![0u8; full_len];
    let mut layer_buf = vec![0u8; full_len];
    for frame in intersecting {
        if control.should_stop() {
            bail!("canceled");
        }
        let render = image
            .render_frame_at(frame.index)
            .map_err(|e| anyhow!("JPEG XL region render: {e}"))?;
        let mut stream = render.stream();
        let (src_w, src_h) = (stream.width(), stream.height());
        if src_w != width || src_h != height {
            bail!("JPEG XL region produced {src_w}x{src_h}, expected {width}x{height}");
        }
        let written = stream.write_rgb8(&mut layer_buf);
        if written != full_len {
            bail!("JPEG XL layer conversion wrote {written} of {full_len} bytes");
        }
        let ix0 = (frame.x0.max(rx0) - rx0) as usize;
        let iy0 = (frame.y0.max(ry0) - ry0) as usize;
        let ix1 = (frame.x1.min(rx1) - rx0) as usize;
        let iy1 = (frame.y1.min(ry1) - ry0) as usize;
        for row in iy0..iy1 {
            let start = (row * width_usize + ix0) * 3;
            let end = (row * width_usize + ix1) * 3;
            composed[start..end].copy_from_slice(&layer_buf[start..end]);
        }
    }
    if control.should_stop() {
        bail!("canceled");
    }
    let out_w = width.div_ceil(scale);
    let out_h = height.div_ceil(scale);
    let rgb = downsample_roi_box(&composed, width_usize, height_usize, scale as usize);
    if rgb.len() != out_w as usize * out_h as usize * 3 {
        bail!("JPEG XL composed RGB conversion produced an unexpected size");
    }
    Ok(RoiImage {
        x0,
        y0,
        width: out_w,
        height: out_h,
        scale,
        rgb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn lf_preview_working_set_bound_scales_with_lf_area() {
        let seven_gp = lf_preview_working_bytes(218_985, 32_298).unwrap();
        assert!(seven_gp <= MAX_LF_PREVIEW_WORKING_BYTES);
        // 50 GP would need ~18 GiB of LF f32 work buffers and must be skipped.
        let fifty_gp = lf_preview_working_bytes(200_000, 250_000).unwrap();
        assert!(fifty_gp > MAX_LF_PREVIEW_WORKING_BYTES);
        let max_dims = lf_preview_working_bytes(u32::MAX, u32::MAX).unwrap_or(u64::MAX);
        assert!(max_dims > MAX_LF_PREVIEW_WORKING_BYTES);
    }

    /// Gated on GV_TEST_IMAGE and GV_TEST_CANCEL_ROI: a stop request during a
    /// large region render must abort promptly via render checkpoints.
    #[test]
    fn real_image_roi_cancellation_stops_render() {
        let Ok(path) = std::env::var("GV_TEST_IMAGE") else {
            return;
        };
        if std::env::var_os("GV_TEST_CANCEL_ROI").is_none() {
            return;
        }
        let path = PathBuf::from(path);
        let info = crate::decode::inspect(&path).unwrap();
        if !matches!(info.kind, crate::decode::SourceKind::Jxl { .. })
            || info.width < 4096
            || info.height < 2048
        {
            return;
        }
        let w = info.width.min(16384) / 512 * 512;
        let h = info.height.min(8192) / 512 * 512;
        let x = ((info.width - w) / 2) / 512 * 512;
        let y = ((info.height - h) / 2) / 512 * 512;
        let cache = RoiCache::new();
        let control = JobControl::standalone(1);
        let cancel = control.clone();
        let stopper = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(40));
            cancel.request_stop();
        });
        let started = std::time::Instant::now();
        let result = decode_region(&path, x, y, w, h, &cache, &control);
        let elapsed = started.elapsed();
        stopper.join().unwrap();
        let err = match result {
            Ok(_) => panic!("canceled ROI render should fail"),
            Err(err) => err,
        };
        assert!(
            err.to_string().to_lowercase().contains("cancel"),
            "unexpected error: {err:#}"
        );
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "ROI render cancellation took {elapsed:?}"
        );
        println!("canceled {w}x{h} ROI render in {elapsed:?}");
    }

    /// Gated on GV_TEST_IMAGE: LF/DC-only preview decodes the whole image at
    /// 1/8 resolution and downsamples to the requested factor.
    #[test]
    fn real_image_lf_preview_renders() {
        let Ok(path) = std::env::var("GV_TEST_IMAGE") else {
            return;
        };
        let path = PathBuf::from(path);
        let info = crate::decode::inspect(&path).unwrap();
        if !matches!(info.kind, crate::decode::SourceKind::Jxl { .. }) {
            return;
        }
        let factor_log2 = std::env::var("GV_PREVIEW_FACTOR_LOG2")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(4);
        let cache = RoiCache::new();
        let control = JobControl::standalone(1);
        let started = std::time::Instant::now();
        let preview = decode_lf_preview(&path, factor_log2, &cache, &control).expect("LF preview");
        let expected_w = info.width.div_ceil(8).div_ceil(1 << factor_log2);
        let expected_h = info.height.div_ceil(8).div_ceil(1 << factor_log2);
        assert_eq!((preview.width, preview.height), (expected_w, expected_h));
        assert_eq!(
            preview.rgb.len(),
            expected_w as usize * expected_h as usize * 3
        );
        let min = preview.rgb.iter().copied().min().unwrap_or(0);
        let max = preview.rgb.iter().copied().max().unwrap_or(0);
        assert!(max.saturating_sub(min) > 16, "preview looks blank");
        println!(
            "LF preview factor 2^{factor_log2} -> {}x{} in {:?}",
            preview.width,
            preview.height,
            started.elapsed()
        );
    }

    /// Compares the fused scaled ROI output against an independent box filter
    /// of the full-resolution ROI decode. Gated on GV_TEST_IMAGE.
    #[test]
    fn real_image_scaled_roi_matches_full_resolution_box_average() {
        let Ok(path) = std::env::var("GV_TEST_IMAGE") else {
            return;
        };
        let path = PathBuf::from(path);
        let info = crate::decode::inspect(&path).unwrap();
        if !matches!(info.kind, crate::decode::SourceKind::Jxl { .. }) {
            return;
        }
        if info.width < 2048 || info.height < 1280 {
            return;
        }
        let x = ((info.width / 2) / 512) * 512;
        let y = ((info.height / 2) / 512) * 512;
        let (w, h) = (2048u32, 1280u32);
        let cache = RoiCache::new();
        let control = JobControl::standalone(1);
        let full = decode_region(&path, x, y, w, h, &cache, &control).unwrap();
        assert_eq!(full.scale, 1);
        assert_eq!((full.width, full.height), (w, h));
        let src_w = w as usize;
        for factor in [2u32, 4, 8, 16] {
            let scaled = decode_region_scaled(&path, x, y, w, h, factor, &cache, &control).unwrap();
            let f = factor as usize;
            let out_w = (w as usize).div_ceil(f);
            let out_h = (h as usize).div_ceil(f);
            assert_eq!((scaled.width, scaled.height), (out_w as u32, out_h as u32));
            for oy in 0..out_h {
                for ox in 0..out_w {
                    let x0 = ox * f;
                    let x1 = (x0 + f).min(w as usize);
                    let y0 = oy * f;
                    let y1 = (y0 + f).min(h as usize);
                    let count = ((x1 - x0) * (y1 - y0)) as u32;
                    let mut sums = [0u32; 3];
                    for sy in y0..y1 {
                        for sx in x0..x1 {
                            let off = (sy * src_w + sx) * 3;
                            for c in 0..3 {
                                sums[c] += full.rgb[off + c] as u32;
                            }
                        }
                    }
                    let d = (oy * out_w + ox) * 3;
                    for c in 0..3 {
                        let expected = ((sums[c] + count / 2) / count) as u8;
                        assert_eq!(
                            scaled.rgb[d + c],
                            expected,
                            "factor {factor} pixel ({ox},{oy}) channel {c}"
                        );
                    }
                }
            }
        }
    }
}
