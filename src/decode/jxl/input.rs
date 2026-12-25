//! Input feeding for libjxl's pull decoder API.
//!
//! The default path hands a whole read-only mapping to libjxl (zero-copy, one
//! borrow, best worker parallelism). The sparse path feeds bounded chunks
//! read sequentially from the source file so input memory stays bounded and no
//! whole-file mapping is needed.

use std::ffi::c_void;
use std::fs::File;
use std::io::{self, Read};

use anyhow::{Result, bail};

use super::ffi::{JXL_DEC_SUCCESS, JxlApi};

/// Input source adapter for libjxl.
pub(super) enum InputFeeder<'a> {
    Mapped(MappedFeeder<'a>),
    File(FileFeeder),
}

impl<'a> InputFeeder<'a> {
    pub fn mapped(data: &'a [u8], chunk_size: usize) -> Self {
        let chunk_size = chunk_size.max(1);
        Self::Mapped(MappedFeeder {
            data,
            next: 0,
            chunk_size,
            base_chunk_size: chunk_size,
            active: None,
            closed: false,
            submitted_any: false,
        })
    }

    pub fn file(file: File, chunk_size: usize) -> Self {
        let chunk_size = chunk_size.max(4096);
        Self::File(FileFeeder {
            file,
            buf: vec![0u8; chunk_size],
            start: 0,
            end: 0,
            eof: false,
            active: None,
            submitted_any: false,
            closed: false,
        })
    }

    pub fn reached_eof(&self) -> bool {
        match self {
            Self::Mapped(mapped) => mapped.closed || mapped.next >= mapped.data.len(),
            Self::File(file) => file.closed || (file.eof && file.start >= file.end),
        }
    }

    /// Makes input ready for the next `JxlDecoderProcessInput` call.
    pub fn prepare(&mut self, api: &JxlApi, decoder: *mut c_void) -> Result<()> {
        match self {
            Self::Mapped(mapped) => mapped.prepare(api, decoder),
            Self::File(file) => file.prepare(api, decoder),
        }
    }

    /// Handles `JXL_DEC_NEED_MORE_INPUT`.
    pub fn on_need_more(&mut self, api: &JxlApi, decoder: *mut c_void) -> Result<()> {
        match self {
            Self::Mapped(mapped) => mapped.on_need_more(api, decoder),
            Self::File(file) => file.on_need_more(api, decoder),
        }
    }
}

/// Upper bound for a window that had to grow because libjxl could not make
/// progress on a smaller one (for example a multi-megabyte frame TOC).
const MAX_MAPPED_WINDOW: usize = 8 << 20;

pub(super) struct MappedFeeder<'a> {
    data: &'a [u8],
    /// First byte that has not yet been consumed by libjxl.
    next: usize,
    chunk_size: usize,
    base_chunk_size: usize,
    /// Length of the slice currently borrowed by libjxl.
    active: Option<usize>,
    closed: bool,
    submitted_any: bool,
}

impl MappedFeeder<'_> {
    fn prepare(&mut self, api: &JxlApi, decoder: *mut c_void) -> Result<()> {
        if self.active.is_some() || self.closed {
            return Ok(());
        }
        if self.next >= self.data.len() {
            if !self.submitted_any {
                bail!("unexpected end of JPEG XL file (truncated or corrupt)");
            }
            // Safety: the decoder is live and input is exhausted; CloseInput
            // is called exactly once.
            unsafe { (api.close_input)(decoder) };
            self.closed = true;
            return Ok(());
        }
        let len = self.chunk_size.min(self.data.len() - self.next);
        // Safety: `self.data` is immutable for the feeder lifetime, and the
        // borrowed window is not touched until libjxl releases it.
        let status = unsafe { (api.set_input)(decoder, self.data.as_ptr().add(self.next), len) };
        if status != JXL_DEC_SUCCESS {
            bail!("JxlDecoderSetInput failed ({status})");
        }
        self.active = Some(len);
        self.submitted_any = true;
        if self.next + len >= self.data.len() {
            // Final window: tell libjxl immediately that no more input exists.
            // Any subsequent NEED_MORE_INPUT means the input was truncated.
            // Safety: CloseInput is called exactly once, after the last
            // SetInput and while the decoder is live.
            unsafe { (api.close_input)(decoder) };
            self.closed = true;
        }
        Ok(())
    }

    fn on_need_more(&mut self, api: &JxlApi, decoder: *mut c_void) -> Result<()> {
        let Some(len) = self.active.take() else {
            bail!("unexpected end of JPEG XL file (truncated or corrupt)");
        };
        // Safety: libjxl currently borrows the window registered in `prepare`.
        let remaining = unsafe { (api.release_input)(decoder) };
        if remaining > len {
            bail!("libjxl returned invalid unprocessed input count");
        }
        if self.closed {
            bail!("unexpected end of JPEG XL file (truncated or corrupt)");
        }
        if remaining == len && len > 0 {
            // A small cancellation-friendly window may not even contain a
            // complete frame header/TOC. Grow the next window instead of
            // treating that as a corrupt bitstream; give up once the whole
            // remaining mapping has been offered without progress.
            let left = self.data.len().saturating_sub(self.next);
            if len >= left || len >= MAX_MAPPED_WINDOW {
                bail!("JPEG XL decoder made no progress while consuming input");
            }
            self.chunk_size = self
                .chunk_size
                .saturating_mul(2)
                .clamp(len.saturating_add(1), MAX_MAPPED_WINDOW);
            return Ok(());
        }
        self.next += len - remaining;
        if remaining < len {
            self.chunk_size = self.base_chunk_size;
        }
        Ok(())
    }
}

pub(super) struct FileFeeder {
    file: File,
    /// Fixed-size read buffer. While `active` is set libjxl borrows
    /// `buf[start..end]`, so it is not modified until `on_need_more`.
    buf: Vec<u8>,
    start: usize,
    end: usize,
    eof: bool,
    active: Option<usize>,
    submitted_any: bool,
    closed: bool,
}

impl FileFeeder {
    fn compact(&mut self) {
        if self.start > 0 {
            self.buf.copy_within(self.start..self.end, 0);
            self.end -= self.start;
            self.start = 0;
        }
    }

    /// Reads until the buffer is full or EOF, preserving any unread prefix.
    fn refill(&mut self) -> Result<()> {
        self.compact();
        while !self.eof && self.end < self.buf.len() {
            match self.file.read(&mut self.buf[self.end..]) {
                Ok(0) => {
                    self.eof = true;
                    break;
                }
                Ok(n) => self.end += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }

    fn prepare(&mut self, api: &JxlApi, decoder: *mut c_void) -> Result<()> {
        if self.active.is_some() || self.closed {
            return Ok(());
        }
        // Refill happens here, after the decode loop's cancellation check and
        // before submitting the next window, never inside on_need_more.
        if !self.eof && (self.start > 0 || self.start >= self.end) {
            self.refill()?;
        }
        if self.start >= self.end {
            if !self.submitted_any {
                bail!("unexpected end of JPEG XL file (truncated or corrupt)");
            }
            // Safety: the decoder is live and input is exhausted; CloseInput
            // is called exactly once.
            unsafe { (api.close_input)(decoder) };
            self.closed = true;
            return Ok(());
        }
        let len = self.end - self.start;
        // Safety: `buf[start..end]` stays untouched and allocated until the
        // matching `release_input` in `on_need_more`.
        let status = unsafe { (api.set_input)(decoder, self.buf.as_ptr().add(self.start), len) };
        if status != JXL_DEC_SUCCESS {
            bail!("JxlDecoderSetInput failed ({status})");
        }
        self.active = Some(len);
        self.submitted_any = true;
        if self.eof {
            // All remaining file bytes are in this window.
            // Safety: CloseInput is called once after the last SetInput.
            unsafe { (api.close_input)(decoder) };
            self.closed = true;
        }
        Ok(())
    }

    fn on_need_more(&mut self, api: &JxlApi, decoder: *mut c_void) -> Result<()> {
        let Some(len) = self.active.take() else {
            bail!("unexpected end of JPEG XL file (truncated or corrupt)");
        };
        // Safety: libjxl currently borrows the chunk submitted in `prepare`.
        let remaining = unsafe { (api.release_input)(decoder) };
        if remaining > len {
            bail!("libjxl returned invalid unprocessed input count");
        }
        if self.closed {
            bail!("unexpected end of JPEG XL file (truncated or corrupt)");
        }
        if remaining == len && len > 0 {
            bail!("JPEG XL decoder made no progress while consuming input");
        }
        self.start += len - remaining;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::jxl::ffi::{
        JxlBasicInfo, JxlFrameHeader, JxlParallelRunner, JxlPixelFormat,
    };
    use std::ffi::c_void;
    use std::io::Write;

    struct FakeDecoder {
        ptr: *const u8,
        len: usize,
        active: bool,
        close_calls: usize,
        remaining: Option<usize>,
    }

    impl FakeDecoder {
        fn new() -> Self {
            Self {
                ptr: std::ptr::null(),
                len: 0,
                active: false,
                close_calls: 0,
                remaining: None,
            }
        }
    }

    unsafe extern "C" fn fake_set_input(dec: *mut c_void, ptr: *const u8, len: usize) -> i32 {
        let d = unsafe { &mut *(dec as *mut FakeDecoder) };
        assert!(!d.active, "SetInput while previous input still borrowed");
        d.ptr = ptr;
        d.len = len;
        d.active = true;
        0
    }

    unsafe extern "C" fn fake_release_input(dec: *mut c_void) -> usize {
        let d = unsafe { &mut *(dec as *mut FakeDecoder) };
        assert!(d.active, "ReleaseInput without active input");
        d.active = false;
        d.remaining.take().unwrap_or(0).min(d.len)
    }

    unsafe extern "C" fn fake_close_input(dec: *mut c_void) {
        let d = unsafe { &mut *(dec as *mut FakeDecoder) };
        d.close_calls += 1;
    }

    unsafe extern "C" fn dummy_decoder_create(_: *const c_void) -> *mut c_void {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn dummy_decoder_destroy(_: *mut c_void) {}
    unsafe extern "C" fn dummy_subscribe(_: *mut c_void, _: i32) -> i32 {
        0
    }
    unsafe extern "C" fn dummy_set_runner(
        _: *mut c_void,
        _: JxlParallelRunner,
        _: *mut c_void,
    ) -> i32 {
        0
    }
    unsafe extern "C" fn dummy_set_int(_: *mut c_void, _: i32) -> i32 {
        0
    }
    unsafe extern "C" fn dummy_process(_: *mut c_void) -> i32 {
        0
    }
    unsafe extern "C" fn dummy_basic(_: *mut c_void, _: *mut JxlBasicInfo) -> i32 {
        0
    }
    unsafe extern "C" fn dummy_frame(_: *mut c_void, _: *mut JxlFrameHeader) -> i32 {
        0
    }
    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn dummy_set_callback(
        _: *mut c_void,
        _: *const JxlPixelFormat,
        _: *const c_void,
        _: *const c_void,
        _: *const c_void,
        _: *mut c_void,
    ) -> i32 {
        0
    }

    fn fake_api() -> JxlApi {
        JxlApi {
            decoder_create: dummy_decoder_create,
            decoder_destroy: dummy_decoder_destroy,
            subscribe_events: dummy_subscribe,
            set_parallel_runner: dummy_set_runner,
            set_coalescing: dummy_set_int,
            set_unpremultiply_alpha: dummy_set_int,
            set_input: fake_set_input,
            release_input: fake_release_input,
            close_input: fake_close_input,
            process_input: dummy_process,
            get_basic_info: dummy_basic,
            get_frame_header: dummy_frame,
            set_mt_image_out_callback: dummy_set_callback,
        }
    }

    #[test]
    fn mapped_final_window_closes_once_and_truncation_does_not_loop() {
        let api = fake_api();
        let data = [1u8; 10];
        let mut feeder = InputFeeder::mapped(&data, 10);
        let mut fake = FakeDecoder::new();
        let ptr = (&mut fake as *mut FakeDecoder).cast::<c_void>();
        feeder.prepare(&api, ptr).unwrap();
        assert_eq!(fake.close_calls, 1);
        assert_eq!(fake.ptr, data.as_ptr());
        assert_eq!(fake.len, 10);
        fake.remaining = Some(5);
        let err = feeder.on_need_more(&api, ptr).unwrap_err().to_string();
        assert!(err.contains("truncated"), "{err}");
        assert_eq!(fake.close_calls, 1);

        // Chunked mapped input closes only when the final window is submitted.
        let mut feeder = InputFeeder::mapped(&data, 4);
        let mut fake = FakeDecoder::new();
        let ptr = (&mut fake as *mut FakeDecoder).cast::<c_void>();
        feeder.prepare(&api, ptr).unwrap();
        assert_eq!(fake.close_calls, 0);
        // Zero consumption on a small cancellable window grows the next
        // window instead of failing immediately.
        fake.remaining = Some(4);
        feeder.on_need_more(&api, ptr).unwrap();
        feeder.prepare(&api, ptr).unwrap();
        assert_eq!(fake.ptr, data.as_ptr());
        assert_eq!(fake.len, 8);
        assert_eq!(fake.close_calls, 0);
        fake.remaining = Some(8);
        feeder.on_need_more(&api, ptr).unwrap();
        feeder.prepare(&api, ptr).unwrap();
        assert_eq!(fake.len, 10);
        assert_eq!(fake.close_calls, 1);
        assert!(feeder.on_need_more(&api, ptr).is_err());

        let mut feeder = InputFeeder::mapped(&data, 4);
        let mut fake = FakeDecoder::new();
        let ptr = (&mut fake as *mut FakeDecoder).cast::<c_void>();
        feeder.prepare(&api, ptr).unwrap();
        fake.remaining = Some(2);
        feeder.on_need_more(&api, ptr).unwrap();
        feeder.prepare(&api, ptr).unwrap();
        assert_eq!(fake.ptr, unsafe { data.as_ptr().add(2) });
        assert_eq!(fake.len, 4);
        assert_eq!(fake.close_calls, 0);
        fake.remaining = Some(0);
        feeder.on_need_more(&api, ptr).unwrap();
        feeder.prepare(&api, ptr).unwrap();
        assert_eq!(fake.ptr, unsafe { data.as_ptr().add(6) });
        assert_eq!(fake.len, 4);
        assert_eq!(fake.close_calls, 1);
    }

    #[test]
    fn file_feeder_closes_final_window_and_handles_chunks() {
        let api = fake_api();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "gigaviewer-jxl-feeder-{}-{nonce}.bin",
            std::process::id()
        ));
        let data: Vec<u8> = (0..5000).map(|i| (i % 251) as u8).collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&data).unwrap();
        }
        let file = File::open(&path).unwrap();
        let mut feeder = InputFeeder::file(file, 4096);
        let mut fake = FakeDecoder::new();
        let ptr = (&mut fake as *mut FakeDecoder).cast::<c_void>();
        feeder.prepare(&api, ptr).unwrap();
        // Chunk size is clamped to at least 4096; 5000-byte file is not yet EOF.
        assert_eq!(fake.len, 4096);
        assert_eq!(fake.close_calls, 0);
        fake.remaining = Some(1000);
        feeder.on_need_more(&api, ptr).unwrap();
        feeder.prepare(&api, ptr).unwrap();
        // Remaining 1000 bytes + the next 904 bytes reach EOF and close input.
        assert_eq!(fake.len, 1904);
        assert_eq!(fake.close_calls, 1);
        fake.remaining = Some(10);
        let err = feeder.on_need_more(&api, ptr).unwrap_err().to_string();
        assert!(err.contains("truncated"), "{err}");
        assert_eq!(fake.close_calls, 1);
        drop(feeder);
        let _ = std::fs::remove_file(&path);
    }
}
