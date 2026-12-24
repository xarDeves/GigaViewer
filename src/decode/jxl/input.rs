//! Chunked input feeding for libjxl's pull decoder API.

use std::ffi::c_void;
use std::fs::File;
use std::io::Read;

use anyhow::{Result, bail};

use super::ffi::{JXL_DEC_SUCCESS, JxlApi};

/// Owns libjxl's input borrow: feeds a fixed-size buffer, releases consumed
/// bytes on `NEED_MORE_INPUT`, and signals end-of-file with `CloseInput`.
pub(super) struct InputFeeder {
    file: File,
    buf: Vec<u8>,
    filled: usize,
    eof: bool,
    active: bool,
    closed: bool,
    submitted_any: bool,
}

impl InputFeeder {
    pub fn new(file: File, chunk_size: usize) -> Self {
        Self {
            file,
            buf: vec![0u8; chunk_size],
            filled: 0,
            eof: false,
            active: false,
            closed: false,
            submitted_any: false,
        }
    }

    pub fn reached_eof(&self) -> bool {
        self.eof
    }

    /// Makes input ready for the next `JxlDecoderProcessInput` call: submits
    /// buffered bytes, or closes the input once the file is exhausted.
    pub fn prepare(&mut self, api: &JxlApi, decoder: *mut c_void) -> Result<()> {
        if !self.active && self.filled == 0 && !self.eof {
            let n = self.file.read(&mut self.buf)?;
            if n == 0 {
                self.eof = true;
            } else {
                self.filled = n;
            }
        }
        if !self.active && self.filled > 0 {
            // Safety: the buffer is not modified until libjxl releases it or
            // accepts a new SetInput call.
            let status = unsafe { (api.set_input)(decoder, self.buf.as_ptr(), self.filled) };
            if status != JXL_DEC_SUCCESS {
                bail!("JxlDecoderSetInput failed ({status})");
            }
            self.active = true;
            self.submitted_any = true;
        }
        if self.eof && !self.active && self.filled == 0 && !self.closed {
            if !self.submitted_any {
                bail!("unexpected end of JPEG XL file (truncated or corrupt)");
            }
            // Safety: the decoder is live and never saw EOF; CloseInput is
            // called exactly once after all input bytes have been consumed.
            unsafe { (api.close_input)(decoder) };
            self.closed = true;
        }
        Ok(())
    }

    /// Handles `JXL_DEC_NEED_MORE_INPUT`: releases consumed bytes and reads
    /// more data. Returns an error once EOF has already been signalled.
    pub fn on_need_more(&mut self, api: &JxlApi, decoder: *mut c_void) -> Result<()> {
        if self.active {
            // Safety: libjxl currently borrows the buffer via `set_input`.
            let remaining = unsafe { (api.release_input)(decoder) };
            self.active = false;
            if remaining > self.filled {
                bail!("libjxl returned invalid unprocessed input count");
            }
            if remaining > 0 {
                self.buf
                    .copy_within(self.filled - remaining..self.filled, 0);
            }
            self.filled = remaining;
        }
        if self.closed {
            bail!("unexpected end of JPEG XL file (truncated or corrupt)");
        }
        if !self.eof {
            if self.filled == self.buf.len() {
                bail!("JPEG XL input buffer full without progress");
            }
            let offset = self.filled;
            let n = self.file.read(&mut self.buf[offset..])?;
            if n == 0 {
                self.eof = true;
            } else {
                self.filled += n;
            }
        }
        Ok(())
    }
}
