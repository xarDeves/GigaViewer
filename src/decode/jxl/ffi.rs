//! Minimal dynamic FFI bindings for the libjxl 0.13 C API.
//!
//! Only the decoder entry points GigaViewer uses are bound. ABI layouts are
//! pinned to libjxl 0.13 and checked by the layout tests at the bottom of this
//! file.

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, bail};
use libloading::Library;

pub const JXL_DEC_SUCCESS: i32 = 0;
pub const JXL_DEC_ERROR: i32 = 1;
pub const JXL_DEC_NEED_MORE_INPUT: i32 = 2;
pub const JXL_DEC_NEED_IMAGE_OUT_BUFFER: i32 = 5;
pub const JXL_DEC_BASIC_INFO: i32 = 0x40;
pub const JXL_DEC_FRAME: i32 = 0x400;
pub const JXL_DEC_FULL_IMAGE: i32 = 0x1000;

pub const JXL_BLEND_MODE_REPLACE: i32 = 0;
pub const JXL_TYPE_UINT8: i32 = 2;
pub const JXL_ENDIANNESS_NATIVE: i32 = 0;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct JxlPreviewHeader {
    pub xsize: u32,
    pub ysize: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct JxlAnimationHeader {
    pub tps_numerator: u32,
    pub tps_denominator: u32,
    pub num_loops: u32,
    pub have_timecodes: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct JxlBasicInfo {
    pub have_container: i32,
    pub xsize: u32,
    pub ysize: u32,
    pub bits_per_sample: u32,
    pub exponent_bits_per_sample: u32,
    pub intensity_target: f32,
    pub min_nits: f32,
    pub relative_to_max_display: i32,
    pub linear_below: f32,
    pub uses_original_profile: i32,
    pub have_preview: i32,
    pub have_animation: i32,
    pub orientation: i32,
    pub num_color_channels: u32,
    pub num_extra_channels: u32,
    pub alpha_bits: u32,
    pub alpha_exponent_bits: u32,
    pub alpha_premultiplied: i32,
    pub preview: JxlPreviewHeader,
    pub animation: JxlAnimationHeader,
    pub intrinsic_xsize: u32,
    pub intrinsic_ysize: u32,
    pub padding: [u8; 100],
}

impl Default for JxlBasicInfo {
    fn default() -> Self {
        // Safety: every field is a plain integer, float, or byte array, so the
        // all-zero bit pattern is a valid value.
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct JxlBlendInfo {
    pub blendmode: i32,
    pub source: u32,
    pub alpha: u32,
    pub clamp: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct JxlLayerInfo {
    pub have_crop: i32,
    pub crop_x0: i32,
    pub crop_y0: i32,
    pub xsize: u32,
    pub ysize: u32,
    pub blend_info: JxlBlendInfo,
    pub save_as_reference: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct JxlFrameHeader {
    pub duration: u32,
    pub timecode: u32,
    pub name_length: u32,
    pub is_last: i32,
    pub layer_info: JxlLayerInfo,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct JxlPixelFormat {
    pub num_channels: u32,
    pub data_type: i32,
    pub endianness: i32,
    pub align: usize,
}

impl JxlPixelFormat {
    pub fn uint8(num_channels: u32) -> Self {
        Self {
            num_channels,
            data_type: JXL_TYPE_UINT8,
            endianness: JXL_ENDIANNESS_NATIVE,
            align: 0,
        }
    }
}

/// C signature of `JxlParallelRunner`. The init/function callback arguments
/// are passed as opaque function pointers by libjxl; GigaViewer only passes
/// the built-in `JxlResizableParallelRunner` pointer through to the decoder.
pub type JxlParallelRunner =
    unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void, *const c_void, u32, u32) -> i32;

pub type FnDecoderVersion = unsafe extern "C" fn() -> u32;
pub type FnDecoderCreate = unsafe extern "C" fn(*const c_void) -> *mut c_void;
pub type FnDecoderDestroy = unsafe extern "C" fn(*mut c_void);
pub type FnSubscribeEvents = unsafe extern "C" fn(*mut c_void, i32) -> i32;
pub type FnSetRunner = unsafe extern "C" fn(*mut c_void, JxlParallelRunner, *mut c_void) -> i32;
pub type FnSetInt = unsafe extern "C" fn(*mut c_void, i32) -> i32;
pub type FnSetInput = unsafe extern "C" fn(*mut c_void, *const u8, usize) -> i32;
pub type FnReleaseInput = unsafe extern "C" fn(*mut c_void) -> usize;
pub type FnCloseInput = unsafe extern "C" fn(*mut c_void);
pub type FnProcessInput = unsafe extern "C" fn(*mut c_void) -> i32;
pub type FnGetBasicInfo = unsafe extern "C" fn(*mut c_void, *mut JxlBasicInfo) -> i32;
pub type FnGetFrameHeader = unsafe extern "C" fn(*mut c_void, *mut JxlFrameHeader) -> i32;
pub type FnSetMtImageOutCallback = unsafe extern "C" fn(
    *mut c_void,
    *const JxlPixelFormat,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
) -> i32;
pub type FnRunnerCreate = unsafe extern "C" fn(*const c_void) -> *mut c_void;
pub type FnRunnerDestroy = unsafe extern "C" fn(*mut c_void);
pub type FnRunnerSetThreads = unsafe extern "C" fn(*mut c_void, usize);
pub type FnRunnerSuggest = unsafe extern "C" fn(u64, u64) -> u32;

pub struct JxlApi {
    pub decoder_create: FnDecoderCreate,
    pub decoder_destroy: FnDecoderDestroy,
    pub subscribe_events: FnSubscribeEvents,
    pub set_parallel_runner: FnSetRunner,
    pub set_coalescing: FnSetInt,
    pub set_unpremultiply_alpha: FnSetInt,
    pub set_input: FnSetInput,
    pub release_input: FnReleaseInput,
    pub close_input: FnCloseInput,
    pub process_input: FnProcessInput,
    pub get_basic_info: FnGetBasicInfo,
    pub get_frame_header: FnGetFrameHeader,
    pub set_mt_image_out_callback: FnSetMtImageOutCallback,
}

pub struct JxlThreadsApi {
    pub runner_create: FnRunnerCreate,
    pub runner_destroy: FnRunnerDestroy,
    pub runner_set_threads: FnRunnerSetThreads,
    pub runner_suggest: FnRunnerSuggest,
    /// Function pointer to `JxlResizableParallelRunner` in `jxl_threads`.
    pub runner_fn: JxlParallelRunner,
}

/// Loaded libjxl libraries and resolved function pointers.
pub struct JxlLib {
    // Dropped after the function pointers have stopped being used.
    _jxl: Library,
    _threads: Library,
    pub api: JxlApi,
    pub threads: JxlThreadsApi,
}

static JXL_LIB: OnceLock<std::result::Result<Arc<JxlLib>, String>> = OnceLock::new();

pub fn lib() -> Result<Arc<JxlLib>> {
    let result = JXL_LIB.get_or_init(|| load_native().map(Arc::new).map_err(|e| format!("{e:#}")));
    match result {
        Ok(lib) => Ok(lib.clone()),
        Err(e) => bail!("{e}"),
    }
}

fn load_symbol<T: Copy>(lib: &Library, name: &[u8]) -> Result<T> {
    // Safety: the caller only loads symbols with signatures matching the
    // pinned libjxl 0.13 C API; the library handle outlives the copied pointer.
    unsafe {
        let symbol = lib
            .get::<T>(name)
            .with_context(|| format!("missing libjxl symbol {}", String::from_utf8_lossy(name)))?;
        Ok(*symbol)
    }
}

#[cfg(windows)]
fn candidate_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for var in ["GIGAVIEWER_LIBJXL_DIR", "LIBJXL_DLL_DIR"] {
        if let Ok(value) = std::env::var(var)
            && !value.trim().is_empty()
        {
            dirs.push(PathBuf::from(value));
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        dirs.push(dir.to_path_buf());
        dirs.push(dir.join("runtime").join("windows-x64"));
        dirs.push(dir.join("runtime").join("libjxl"));
        dirs.push(dir.join("lib").join("libjxl"));
        // Running straight from target/release in a source checkout.
        if let Some(root) = dir.parent().and_then(|p| p.parent()) {
            dirs.push(root.join("runtime").join("windows-x64"));
        }
    }
    dirs
}

#[cfg(windows)]
fn load_native() -> Result<JxlLib> {
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetDllDirectoryW(lp_path_name: *const u16) -> i32;
    }

    let mut chosen: Option<PathBuf> = None;
    for mut dir in candidate_dirs() {
        if dir.join("bin").join("jxl.dll").is_file() {
            dir = dir.join("bin");
        }
        if dir.join("jxl.dll").is_file() && dir.join("jxl_threads.dll").is_file() {
            chosen = Some(dir);
            break;
        }
    }
    let Some(dir) = chosen else {
        bail!(
            "libjxl not found (jxl.dll and jxl_threads.dll). Place the libjxl 0.13 DLLs next to \
             gigaviewer.exe or set GIGAVIEWER_LIBJXL_DIR"
        );
    };
    let wide: Vec<u16> = dir
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    // Safety: `wide` is NUL-terminated for the duration of the call. The
    // directory is restored to the default search order afterwards.
    unsafe {
        SetDllDirectoryW(wide.as_ptr());
    }
    let result = (|| -> Result<JxlLib> {
        let jxl = unsafe { Library::new(dir.join("jxl.dll")) }
            .with_context(|| format!("failed to load {}", dir.join("jxl.dll").display()))?;
        let threads = unsafe { Library::new(dir.join("jxl_threads.dll")) }
            .with_context(|| format!("failed to load {}", dir.join("jxl_threads.dll").display()))?;
        finish_load(jxl, threads)
    })();
    // Safety: passing null restores the default DLL search directory.
    unsafe {
        SetDllDirectoryW(std::ptr::null());
    }
    result
}

#[cfg(unix)]
fn load_native() -> Result<JxlLib> {
    const JXL_NAMES: [&str; 3] = ["libjxl.so.0.13", "libjxl.so.0", "libjxl.so"];
    const THREADS_NAMES: [&str; 3] = [
        "libjxl_threads.so.0.13",
        "libjxl_threads.so.0",
        "libjxl_threads.so",
    ];

    let mut jxl_candidates: Vec<String> = Vec::new();
    let mut custom_dir: Option<PathBuf> = None;
    if let Ok(path) = std::env::var("GIGAVIEWER_LIBJXL")
        && !path.trim().is_empty()
    {
        jxl_candidates.push(path.clone());
        custom_dir = PathBuf::from(path).parent().map(|p| p.to_path_buf());
    }
    jxl_candidates.extend(JXL_NAMES.iter().map(|s| (*s).to_string()));

    let mut jxl_lib = None;
    let mut last_err = String::new();
    for name in &jxl_candidates {
        match unsafe { Library::new(name) } {
            Ok(lib) => {
                jxl_lib = Some(lib);
                break;
            }
            Err(e) => last_err = e.to_string(),
        }
    }
    let jxl = jxl_lib.ok_or_else(|| {
        anyhow::anyhow!(
            "libjxl not found ({last_err}). Install libjxl 0.13.x runtime libraries or set \
             GIGAVIEWER_LIBJXL"
        )
    })?;

    let mut threads_candidates: Vec<String> = Vec::new();
    if let Some(dir) = custom_dir {
        threads_candidates.extend(
            THREADS_NAMES
                .iter()
                .map(|name| dir.join(name).to_string_lossy().into_owned()),
        );
    }
    threads_candidates.extend(THREADS_NAMES.iter().map(|s| (*s).to_string()));
    let mut threads_lib = None;
    for name in &threads_candidates {
        if let Ok(lib) = unsafe { Library::new(name) } {
            threads_lib = Some(lib);
            break;
        }
    }
    let threads = threads_lib.context(
        "libjxl_threads shared library not found (needed for multithreaded JPEG XL decoding)",
    )?;
    finish_load(jxl, threads)
}

#[cfg(not(any(unix, windows)))]
fn load_native() -> Result<JxlLib> {
    bail!("dynamic libjxl loading is only implemented for Windows and Unix")
}

fn finish_load(jxl: Library, threads: Library) -> Result<JxlLib> {
    // The FFI struct layouts below are pinned to libjxl 0.13.x. Reject other
    // versions up front instead of risking ABI mismatches in BasicInfo or
    // frame headers.
    let decoder_version: FnDecoderVersion = load_symbol(&jxl, b"JxlDecoderVersion\0")?;
    // Safety: JxlDecoderVersion takes no arguments and is resolved from the
    // loaded library for the lifetime of `jxl`.
    let version = unsafe { decoder_version() };
    let major = version / 1_000_000;
    let minor = (version / 1_000) % 1_000;
    let patch = version % 1_000;
    if major != 0 || minor != 13 {
        bail!(
            "unsupported libjxl version {major}.{minor}.{patch}; GigaViewer requires libjxl 0.13.x"
        );
    }
    let api = JxlApi {
        decoder_create: load_symbol(&jxl, b"JxlDecoderCreate\0")?,
        decoder_destroy: load_symbol(&jxl, b"JxlDecoderDestroy\0")?,
        subscribe_events: load_symbol(&jxl, b"JxlDecoderSubscribeEvents\0")?,
        set_parallel_runner: load_symbol(&jxl, b"JxlDecoderSetParallelRunner\0")?,
        set_coalescing: load_symbol(&jxl, b"JxlDecoderSetCoalescing\0")?,
        set_unpremultiply_alpha: load_symbol(&jxl, b"JxlDecoderSetUnpremultiplyAlpha\0")?,
        set_input: load_symbol(&jxl, b"JxlDecoderSetInput\0")?,
        release_input: load_symbol(&jxl, b"JxlDecoderReleaseInput\0")?,
        close_input: load_symbol(&jxl, b"JxlDecoderCloseInput\0")?,
        process_input: load_symbol(&jxl, b"JxlDecoderProcessInput\0")?,
        get_basic_info: load_symbol(&jxl, b"JxlDecoderGetBasicInfo\0")?,
        get_frame_header: load_symbol(&jxl, b"JxlDecoderGetFrameHeader\0")?,
        set_mt_image_out_callback: load_symbol(
            &jxl,
            b"JxlDecoderSetMultithreadedImageOutCallback\0",
        )?,
    };
    // Safety: the symbol has the `JxlParallelRunner` C signature in libjxl 0.13.
    let runner_fn = unsafe {
        let symbol = threads
            .get::<JxlParallelRunner>(b"JxlResizableParallelRunner\0")
            .context("missing libjxl symbol JxlResizableParallelRunner")?;
        *symbol
    };
    let threads_api = JxlThreadsApi {
        runner_create: load_symbol(&threads, b"JxlResizableParallelRunnerCreate\0")?,
        runner_destroy: load_symbol(&threads, b"JxlResizableParallelRunnerDestroy\0")?,
        runner_set_threads: load_symbol(&threads, b"JxlResizableParallelRunnerSetThreads\0")?,
        runner_suggest: load_symbol(&threads, b"JxlResizableParallelRunnerSuggestThreads\0")?,
        runner_fn,
    };
    Ok(JxlLib {
        _jxl: jxl,
        _threads: threads,
        api,
        threads: threads_api,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn ffi_layouts_match_libjxl_0_13() {
        assert_eq!(size_of::<JxlPreviewHeader>(), 8);
        assert_eq!(size_of::<JxlAnimationHeader>(), 16);
        assert_eq!(size_of::<JxlBasicInfo>(), 204);
        assert_eq!(offset_of!(JxlBasicInfo, xsize), 4);
        assert_eq!(offset_of!(JxlBasicInfo, orientation), 48);
        assert_eq!(offset_of!(JxlBasicInfo, alpha_bits), 60);
        assert_eq!(offset_of!(JxlBasicInfo, alpha_premultiplied), 68);
        assert_eq!(offset_of!(JxlBasicInfo, preview), 72);
        assert_eq!(offset_of!(JxlBasicInfo, animation), 80);
        assert_eq!(offset_of!(JxlBasicInfo, intrinsic_xsize), 96);
        assert_eq!(offset_of!(JxlBasicInfo, padding), 104);
        assert_eq!(size_of::<JxlBlendInfo>(), 16);
        assert_eq!(size_of::<JxlLayerInfo>(), 40);
        assert_eq!(offset_of!(JxlLayerInfo, blend_info), 20);
        assert_eq!(offset_of!(JxlLayerInfo, save_as_reference), 36);
        assert_eq!(size_of::<JxlFrameHeader>(), 56);
        assert_eq!(offset_of!(JxlFrameHeader, layer_info), 16);
        assert_eq!(
            size_of::<JxlPixelFormat>(),
            std::mem::size_of::<usize>() + 16
        );
    }
}
