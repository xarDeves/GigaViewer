//! JPEG XL support through the native libjxl C API, loaded at runtime.
//!
//! Large JPEG XL images are decoded once with libjxl's multithreaded output
//! callback. Pixels are assembled into full-resolution tiles as callbacks
//! arrive, so the viewer can paint the picture while the decoder is still
//! running. Coalescing is disabled so composite-still layers stream straight
//! into the tile assembler without ever allocating a full-image pixel buffer.
//!
//! Supported composition: still images made of non-overlapping REPLACE layers
//! at arbitrary positions that together cover the canvas. Animations, other
//! blend modes, and overlapping layers are rejected.

mod ffi;
mod input;

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::thread;

use anyhow::{Context, Result, bail};
use memmap2::Mmap;

use crate::assembler::{JobControl, ThreadCursor};
use crate::decode::RunSink;

use self::ffi::{
    JXL_BLEND_MODE_REPLACE, JXL_DEC_BASIC_INFO, JXL_DEC_ERROR, JXL_DEC_FRAME, JXL_DEC_FULL_IMAGE,
    JXL_DEC_NEED_IMAGE_OUT_BUFFER, JXL_DEC_NEED_MORE_INPUT, JXL_DEC_SUCCESS, JxlBasicInfo,
    JxlFrameHeader, JxlLib, JxlPixelFormat, lib,
};
use self::input::InputFeeder;

const EVENTS: i32 = JXL_DEC_BASIC_INFO | JXL_DEC_FRAME | JXL_DEC_FULL_IMAGE;
/// Cursors are over-provisioned relative to the maximum number of runner
/// threads so that thread ids passed by libjxl always fit.
const MAX_CALLBACK_THREADS: usize = 128;
const MAX_RUNNER_THREADS: usize = 120;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JxlMeta {
    pub width: u32,
    pub height: u32,
    pub has_alpha: bool,
}

struct DecoderGuard<'a> {
    lib: &'a JxlLib,
    ptr: *mut c_void,
}

impl Drop for DecoderGuard<'_> {
    fn drop(&mut self) {
        // Safety: `ptr` came from `decoder_create` and is destroyed once here.
        unsafe { (self.lib.api.decoder_destroy)(self.ptr) };
    }
}

struct RunnerGuard<'a> {
    lib: &'a JxlLib,
    ptr: *mut c_void,
}

impl Drop for RunnerGuard<'_> {
    fn drop(&mut self) {
        // Safety: `ptr` came from `runner_create` and is destroyed once here.
        unsafe { (self.lib.threads.runner_destroy)(self.ptr) };
    }
}

fn create_decoder(lib: &JxlLib) -> Result<DecoderGuard<'_>> {
    // Safety: null accepts the default allocator/memory manager.
    let ptr = unsafe { (lib.api.decoder_create)(std::ptr::null()) };
    if ptr.is_null() {
        bail!("JxlDecoderCreate failed");
    }
    Ok(DecoderGuard { lib, ptr })
}

fn create_runner(lib: &JxlLib) -> Result<RunnerGuard<'_>> {
    // Safety: null accepts the default memory manager.
    let ptr = unsafe { (lib.threads.runner_create)(std::ptr::null()) };
    if ptr.is_null() {
        bail!("JxlResizableParallelRunnerCreate failed");
    }
    Ok(RunnerGuard { lib, ptr })
}

fn meta_from_basic_info(info: &JxlBasicInfo) -> Result<JxlMeta> {
    if info.xsize == 0 || info.ysize == 0 {
        bail!("JPEG XL image has zero dimensions");
    }
    if info.have_animation != 0 {
        bail!("JPEG XL animations are not supported");
    }
    Ok(JxlMeta {
        width: info.xsize,
        height: info.ysize,
        has_alpha: info.alpha_bits > 0,
    })
}

/// Reads JPEG XL basic info without decoding pixels.
pub fn probe(path: &Path) -> Result<JxlMeta> {
    let lib = lib()?;
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut feeder = InputFeeder::file(file, 1 << 16);
    // Declared after the feeder so the decoder is destroyed first, before the
    // input storage it borrows.
    let dec = create_decoder(&lib)?;
    // Safety: `dec.ptr` is a live decoder; event mask values match libjxl 0.13.
    unsafe {
        if (lib.api.subscribe_events)(dec.ptr, JXL_DEC_BASIC_INFO) != JXL_DEC_SUCCESS {
            bail!("JxlDecoderSubscribeEvents failed");
        }
    }
    loop {
        feeder.prepare(&lib.api, dec.ptr)?;
        // Safety: `dec.ptr` is live and exclusively driven by this thread.
        let status = unsafe { (lib.api.process_input)(dec.ptr) };
        match status {
            JXL_DEC_BASIC_INFO => {
                let mut info = JxlBasicInfo::default();
                // Safety: `info` is a valid out-pointer for JxlBasicInfo.
                let status = unsafe { (lib.api.get_basic_info)(dec.ptr, &mut info) };
                if status != JXL_DEC_SUCCESS {
                    bail!("JxlDecoderGetBasicInfo failed ({status})");
                }
                return meta_from_basic_info(&info);
            }
            JXL_DEC_NEED_MORE_INPUT => feeder.on_need_more(&lib.api, dec.ptr)?,
            JXL_DEC_SUCCESS => bail!("JPEG XL file has no image header"),
            JXL_DEC_ERROR => {
                if feeder.reached_eof() {
                    bail!("unexpected end of JPEG XL file (truncated header)");
                }
                bail!("libjxl could not parse the JPEG XL header");
            }
            other => bail!("unexpected libjxl header status {other}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Streaming decode
// ---------------------------------------------------------------------------

struct CallbackCtx {
    assembler: Arc<dyn RunSink>,
    control: Arc<JobControl>,
    channels: u8,
    /// One cursor per libjxl callback thread. libjxl guarantees that a given
    /// `thread_id` is only used by one worker at a time, so each UnsafeCell is
    /// accessed by at most one thread concurrently.
    cursors: Vec<UnsafeCell<ThreadCursor>>,
    origin_x: AtomicI32,
    origin_y: AtomicI32,
}

// Safety: `cursors` are partitioned by callback thread id; the origin fields
// are atomics and all other fields are Sync.
unsafe impl Sync for CallbackCtx {}

unsafe extern "C" fn out_init(
    opaque: *mut c_void,
    num_threads: usize,
    _num_pixels_per_thread: usize,
) -> *mut c_void {
    if opaque.is_null() {
        return std::ptr::null_mut();
    }
    // Safety: libjxl passes back the `CallbackCtx` pointer given to
    // SetMultithreadedImageOutCallback.
    let ctx = unsafe { &*(opaque as *const CallbackCtx) };
    if num_threads == 0 || num_threads > ctx.cursors.len() {
        return std::ptr::null_mut();
    }
    opaque
}

unsafe extern "C" fn out_run(
    run_opaque: *mut c_void,
    thread_id: usize,
    x: usize,
    y: usize,
    num_pixels: usize,
    pixels: *const c_void,
) {
    if run_opaque.is_null() || pixels.is_null() || num_pixels == 0 {
        return;
    }
    // Safety: `run_opaque` is the CallbackCtx pointer returned by out_init.
    let ctx = unsafe { &*(run_opaque as *const CallbackCtx) };
    if ctx.control.should_stop() || thread_id >= ctx.cursors.len() {
        return;
    }
    // Safety: each thread_id maps to its own cursor (see CallbackCtx).
    let cursor = unsafe { &mut *ctx.cursors[thread_id].get() };
    let channels = ctx.channels as usize;
    let Some(len) = num_pixels.checked_mul(channels) else {
        return;
    };
    let (Ok(x), Ok(y)) = (i64::try_from(x), i64::try_from(y)) else {
        return;
    };
    let ox = ctx.origin_x.load(Ordering::Acquire) as i64;
    let oy = ctx.origin_y.load(Ordering::Acquire) as i64;
    let (Some(px), Some(py)) = (ox.checked_add(x), oy.checked_add(y)) else {
        return;
    };
    // Safety: libjxl guarantees `pixels` points to `num_pixels * channels`
    // bytes for the duration of the callback.
    let src = unsafe { std::slice::from_raw_parts(pixels as *const u8, len) };
    ctx.assembler.write_run(cursor, px, py, num_pixels, src);
}

unsafe extern "C" fn out_destroy(_run_opaque: *mut c_void) {}

#[derive(Clone, Copy, Debug)]
struct RectI {
    x0: i64,
    y0: i64,
    x1: i64,
    y1: i64,
}

fn clip_rect(x0: i64, y0: i64, x1: i64, y1: i64, w: i64, h: i64) -> Option<RectI> {
    let rect = RectI {
        x0: x0.max(0),
        y0: y0.max(0),
        x1: x1.min(w),
        y1: y1.min(h),
    };
    (rect.x0 < rect.x1 && rect.y0 < rect.y1).then_some(rect)
}

fn rects_overlap(a: &RectI, b: &RectI) -> bool {
    a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1
}

/// Checks that the union of axis-aligned `rects` covers the whole `w x h`
/// canvas. Rectangles are swept along y-slabs; within each slab the merged
/// x-intervals must reach `w` without gaps.
fn rects_cover_canvas(w: i64, h: i64, rects: &[RectI]) -> bool {
    if w <= 0 || h <= 0 {
        return false;
    }
    let mut ys: Vec<i64> = vec![0, h];
    for rect in rects {
        ys.push(rect.y0.clamp(0, h));
        ys.push(rect.y1.clamp(0, h));
    }
    ys.sort_unstable();
    ys.dedup();
    for pair in ys.windows(2) {
        let (ya, yb) = (pair[0], pair[1]);
        if ya >= yb {
            continue;
        }
        let mut intervals: Vec<(i64, i64)> = rects
            .iter()
            .filter(|rect| rect.y0 <= ya && rect.y1 >= yb)
            .map(|rect| (rect.x0, rect.x1))
            .collect();
        intervals.sort_unstable();
        let mut reach = 0i64;
        for (start, end) in intervals {
            if start > reach {
                break;
            }
            reach = reach.max(end);
            if reach >= w {
                break;
            }
        }
        if reach < w {
            return false;
        }
    }
    true
}

/// User-configured thread count from the settings panel (0 = automatic).
/// `GIGAVIEWER_THREADS` still overrides this for power users and tests.
static CONFIGURED_THREADS: AtomicUsize = AtomicUsize::new(0);

pub fn set_configured_threads(threads: usize) {
    CONFIGURED_THREADS.store(threads.min(MAX_RUNNER_THREADS), Ordering::Relaxed);
}

fn auto_threads() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .saturating_mul(3)
        .div_ceil(4)
        .clamp(1, 64)
}

fn worker_threads() -> usize {
    if let Ok(value) = std::env::var("GIGAVIEWER_THREADS")
        && let Ok(n) = value.trim().parse::<usize>()
    {
        // An explicit env value overrides the settings panel; 0 means auto.
        return if n == 0 {
            auto_threads()
        } else {
            n.clamp(1, MAX_RUNNER_THREADS)
        };
    }
    let configured = CONFIGURED_THREADS.load(Ordering::Relaxed);
    if configured > 0 {
        return configured.clamp(1, MAX_RUNNER_THREADS);
    }
    auto_threads()
}

/// Thread pool for the pure-Rust JPEG XL region decoder. SMT siblings contend
/// on the memory-heavy VarDCT/filter stages, so automatic mode uses physical
/// cores (still overridable by the settings panel or `GIGAVIEWER_THREADS`).
pub fn roi_thread_pool() -> jxl_oxide::JxlThreadPool {
    let threads = match std::env::var("GIGAVIEWER_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
    {
        Some(0) => num_cpus::get_physical().clamp(1, 64),
        Some(n) => n.clamp(1, MAX_RUNNER_THREADS),
        None => {
            let configured = CONFIGURED_THREADS.load(Ordering::Relaxed);
            if configured > 0 {
                configured.clamp(1, MAX_RUNNER_THREADS)
            } else {
                num_cpus::get_physical().clamp(1, 64)
            }
        }
    };
    jxl_oxide::JxlThreadPool::rayon(Some(threads))
}

pub fn decode_streaming(
    path: &Path,
    has_alpha: bool,
    assembler: Arc<dyn RunSink>,
    control: Arc<JobControl>,
) -> Result<()> {
    let lib = lib()?;
    let channels: u32 = if has_alpha { 4 } else { 3 };
    if assembler.channels() as u32 != channels {
        bail!(
            "JPEG XL channel mismatch: source decodes to {channels} channels but sink expects {}",
            assembler.channels()
        );
    }
    // Declared before the decoder and runner so it is dropped after both have
    // been destroyed and can no longer invoke callbacks.
    let ctx = Box::new(CallbackCtx {
        assembler: assembler.clone(),
        control: control.clone(),
        channels: channels as u8,
        cursors: (0..MAX_CALLBACK_THREADS)
            .map(|_| UnsafeCell::new(ThreadCursor::default()))
            .collect(),
        origin_x: AtomicI32::new(0),
        origin_y: AtomicI32::new(0),
    });
    let ctx_addr = (&*ctx as *const CallbackCtx).cast_mut().cast::<c_void>();

    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let sparse_window = assembler
        .input_chunk_bytes()
        .map(|chunk| chunk.clamp(4096, 8 << 20));
    // The default path keeps a read-only mapping (source images are never
    // modified by GigaViewer) and hands libjxl the whole mapping as one
    // zero-copy borrow so all groups of a section parallelize. The sparse path
    // also maps the source but submits small windows, so cancellation is
    // noticed between windows without copying the file into a heap buffer.
    // Input owners are declared before the runner/decoder so the decoder is
    // destroyed first, before the buffers it may still reference.
    let mmap = unsafe { Mmap::map(&file).ok() };
    let mut feeder = match (&mmap, sparse_window) {
        (Some(mapped), None) => InputFeeder::mapped(mapped, mapped.len().max(1)),
        (Some(mapped), Some(window)) => InputFeeder::mapped(mapped, window),
        (None, window) => InputFeeder::file(file, window.unwrap_or(1 << 20)),
    };
    let runner = create_runner(&lib)?;
    let dec = create_decoder(&lib)?;

    // Safety: all pointers below are live for the duration of the call and the
    // symbol signatures match the pinned libjxl 0.13 C API.
    unsafe {
        if (lib.api.subscribe_events)(dec.ptr, EVENTS) != JXL_DEC_SUCCESS {
            bail!("JxlDecoderSubscribeEvents failed");
        }
        if (lib.api.set_parallel_runner)(dec.ptr, lib.threads.runner_fn, runner.ptr)
            != JXL_DEC_SUCCESS
        {
            bail!("JxlDecoderSetParallelRunner failed");
        }
        if (lib.api.set_coalescing)(dec.ptr, 0) != JXL_DEC_SUCCESS {
            bail!("JxlDecoderSetCoalescing(false) failed");
        }
        // Alpha is composited by GigaViewer as straight alpha, so ask libjxl
        // to unpremultiply associated-alpha pixels before they reach the
        // output callback.
        if (lib.api.set_unpremultiply_alpha)(dec.ptr, 1) != JXL_DEC_SUCCESS {
            bail!("JxlDecoderSetUnpremultiplyAlpha(true) failed");
        }
    }

    let mut img_w = 0u32;
    let mut img_h = 0u32;
    let mut covered: Vec<RectI> = Vec::new();
    let mut frames_seen = 0usize;
    let mut frames_done = 0usize;
    let mut saw_basic = false;

    loop {
        if control.should_stop() {
            return Ok(());
        }
        feeder.prepare(&lib.api, dec.ptr)?;
        // Safety: `dec.ptr` is live and only driven from this thread.
        let status = unsafe { (lib.api.process_input)(dec.ptr) };
        match status {
            JXL_DEC_SUCCESS => break,
            JXL_DEC_ERROR => {
                if feeder.reached_eof() {
                    bail!("unexpected end of JPEG XL file (truncated or corrupt)");
                }
                bail!("libjxl reported a decoding error");
            }
            JXL_DEC_NEED_MORE_INPUT => {
                // The sparse streaming sink can pause here once its current
                // viewport is complete and resume the same libjxl decoder if
                // the user pans to additional lower tile rows.
                if assembler.target_complete() && !assembler.wait_for_target(&control) {
                    return Ok(());
                }
                feeder.on_need_more(&lib.api, dec.ptr)?;
            }
            JXL_DEC_BASIC_INFO => {
                let mut info = JxlBasicInfo::default();
                // Safety: valid out-pointer for JxlBasicInfo.
                let status = unsafe { (lib.api.get_basic_info)(dec.ptr, &mut info) };
                if status != JXL_DEC_SUCCESS {
                    bail!("JxlDecoderGetBasicInfo failed ({status})");
                }
                let meta = meta_from_basic_info(&info)?;
                img_w = meta.width;
                img_h = meta.height;
                saw_basic = true;
                if meta.has_alpha != has_alpha {
                    bail!("JPEG XL alpha channel mismatch");
                }
                let (pw, ph) = assembler.dimensions();
                if img_w != pw || img_h != ph {
                    bail!(
                        "JPEG XL dimensions changed between probe and decode ({}x{} vs {pw}x{ph})",
                        img_w,
                        img_h
                    );
                }
                // Safety: `runner.ptr` is a live runner; only tuning thread count.
                let suggested =
                    unsafe { (lib.threads.runner_suggest)(img_w as u64, img_h as u64) as usize };
                let threads = suggested.clamp(1, worker_threads().min(MAX_RUNNER_THREADS));
                // Safety: `runner.ptr` is live and not concurrently executing.
                unsafe {
                    (lib.threads.runner_set_threads)(runner.ptr, threads);
                }
            }
            JXL_DEC_FRAME => {
                if !saw_basic {
                    bail!("JPEG XL frame before basic info");
                }
                let mut header = JxlFrameHeader::default();
                // Safety: valid out-pointer for JxlFrameHeader.
                let status = unsafe { (lib.api.get_frame_header)(dec.ptr, &mut header) };
                if status != JXL_DEC_SUCCESS {
                    bail!("JxlDecoderGetFrameHeader failed ({status})");
                }
                let layer = header.layer_info;
                if layer.blend_info.blendmode != JXL_BLEND_MODE_REPLACE {
                    bail!(
                        "unsupported JPEG XL layer blend mode {} (only non-overlapping REPLACE \
                         composite stills are supported)",
                        layer.blend_info.blendmode
                    );
                }
                let (fx, fy, fw, fh) = if layer.have_crop != 0 {
                    (
                        layer.crop_x0 as i64,
                        layer.crop_y0 as i64,
                        layer.xsize as i64,
                        layer.ysize as i64,
                    )
                } else {
                    (0i64, 0i64, img_w as i64, img_h as i64)
                };
                let Some(rect) = clip_rect(
                    fx,
                    fy,
                    fx.saturating_add(fw),
                    fy.saturating_add(fh),
                    img_w as i64,
                    img_h as i64,
                ) else {
                    bail!("JPEG XL layer is completely outside the canvas");
                };
                if covered
                    .iter()
                    .any(|existing| rects_overlap(existing, &rect))
                {
                    bail!("unsupported overlapping JPEG XL composite layers");
                }
                covered.push(rect);
                frames_seen += 1;
                let Ok(ox) = i32::try_from(fx) else {
                    bail!("JPEG XL layer origin out of range");
                };
                let Ok(oy) = i32::try_from(fy) else {
                    bail!("JPEG XL layer origin out of range");
                };
                ctx.origin_x.store(ox, Ordering::Release);
                ctx.origin_y.store(oy, Ordering::Release);
            }
            JXL_DEC_NEED_IMAGE_OUT_BUFFER => {
                let format = JxlPixelFormat::uint8(channels);
                // Safety: callback pointers are valid for the process lifetime
                // and `ctx_addr` stays valid until the decoder is destroyed.
                let status = unsafe {
                    (lib.api.set_mt_image_out_callback)(
                        dec.ptr,
                        &format,
                        out_init as *const c_void,
                        out_run as *const c_void,
                        out_destroy as *const c_void,
                        ctx_addr,
                    )
                };
                if status != JXL_DEC_SUCCESS {
                    bail!("JxlDecoderSetMultithreadedImageOutCallback failed ({status})");
                }
            }
            JXL_DEC_FULL_IMAGE => {
                frames_done += 1;
            }
            other => bail!("unexpected libjxl decoder status {other}"),
        }
    }

    if control.should_stop() {
        return Ok(());
    }
    if frames_seen == 0 || frames_done != frames_seen {
        bail!("JPEG XL decode ended with {frames_done}/{frames_seen} frames complete");
    }
    if !rects_cover_canvas(img_w as i64, img_h as i64, &covered) {
        bail!("JPEG XL layers do not cover the full canvas (unsupported composition)");
    }
    let active = assembler.active_tiles();
    if active != 0 {
        bail!("JPEG XL decode finished with {active} incomplete tile(s)");
    }
    // `ctx` was declared before the decoder and runner guards, so it is
    // dropped after both have been destroyed.
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rect_clipping_and_coverage() {
        assert_eq!(
            clip_rect(-10, -10, 5, 5, 100, 100).map(|r| (r.x0, r.y0, r.x1, r.y1)),
            Some((0, 0, 5, 5))
        );
        assert!(clip_rect(200, 0, 300, 10, 100, 100).is_none());

        let top = RectI {
            x0: 0,
            y0: 0,
            x1: 100,
            y1: 50,
        };
        let bottom_left = RectI {
            x0: 0,
            y0: 50,
            x1: 40,
            y1: 100,
        };
        let bottom_right = RectI {
            x0: 40,
            y0: 50,
            x1: 100,
            y1: 100,
        };
        assert!(rects_cover_canvas(
            100,
            100,
            &[top, bottom_left, bottom_right]
        ));

        let gap = RectI {
            x0: 41,
            y0: 50,
            x1: 100,
            y1: 100,
        };
        assert!(!rects_cover_canvas(100, 100, &[top, bottom_left, gap]));
        assert!(!rects_cover_canvas(100, 100, &[]));
        assert!(!rects_cover_canvas(100, 100, &[top]));
    }

    #[test]
    fn overlap_detection() {
        let a = RectI {
            x0: 0,
            y0: 0,
            x1: 10,
            y1: 10,
        };
        assert!(rects_overlap(
            &a,
            &RectI {
                x0: 5,
                y0: 5,
                x1: 20,
                y1: 20
            }
        ));
        assert!(!rects_overlap(
            &a,
            &RectI {
                x0: 10,
                y0: 0,
                x1: 20,
                y1: 10
            }
        ));
        assert!(!rects_overlap(
            &a,
            &RectI {
                x0: 0,
                y0: 10,
                x1: 10,
                y1: 20
            }
        ));
    }
}
