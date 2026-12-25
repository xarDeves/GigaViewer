//! JPEG probing and streaming decode via zune-jpeg.
//!
//! Converted scanlines are pulled directly from the decoder's scanline session
//! (no full-frame pixel buffer is ever allocated) and fed into the run sink row
//! by row. The default path decodes from a read-only file mapping; the sparse
//! path asks for chunked input and decodes through a bounded custom buffered
//! file reader (`ChunkedReader`).

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};
use memmap2::Mmap;
use zune_jpeg::errors::DecodeErrors;
use zune_jpeg::zune_core::bytestream::{ZByteIoError, ZByteReaderTrait, ZCursor, ZSeekFrom};
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::{JpegDecoder, ScanlineReadStatus, ScanlineStatus};

use crate::assembler::{JobControl, ThreadCursor};
use crate::decode::RunSink;

fn be16(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0], b[1]])
}

/// Parses JPEG segments up to the first frame header, returning dimensions
/// and the SOF marker byte without decoding pixels.
fn parse_frame_header<R: Read>(reader: &mut R) -> Result<(u32, u32, u8)> {
    let mut soi = [0u8; 2];
    reader
        .read_exact(&mut soi)
        .context("truncated JPEG header")?;
    if soi != [0xFF, 0xD8] {
        bail!("not a JPEG file (missing SOI)");
    }
    loop {
        // Find the next marker prefix, skipping stray bytes.
        let mut prefix = [0u8; 1];
        loop {
            reader
                .read_exact(&mut prefix)
                .context("truncated JPEG header")?;
            if prefix[0] == 0xFF {
                break;
            }
        }
        let mut marker = [0u8; 1];
        loop {
            reader
                .read_exact(&mut marker)
                .context("truncated JPEG marker")?;
            if marker[0] != 0xFF {
                break;
            }
        }
        let marker = marker[0];
        // 0xFF 0x00 is byte stuffing / fill between segments.
        if marker == 0x00 {
            continue;
        }
        // Standalone markers without a payload.
        if marker == 0xD8 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if marker == 0xD9 || marker == 0xDA {
            bail!("JPEG has no frame header before scan data");
        }
        let mut len_bytes = [0u8; 2];
        reader
            .read_exact(&mut len_bytes)
            .context("truncated JPEG segment length")?;
        let len = be16(&len_bytes) as usize;
        if len < 2 {
            bail!("invalid JPEG segment length");
        }
        let supported_sof = matches!(marker, 0xC0..=0xC2);
        let other_sof = matches!(
            marker,
            0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
        );
        if supported_sof {
            // SOF payload: precision(1), height(2), width(2), components(1)
            // followed by 3 bytes per component. The length must match.
            if len < 8 + 3 {
                bail!("invalid JPEG SOF segment length");
            }
            let mut sof = [0u8; 6];
            reader
                .read_exact(&mut sof)
                .context("truncated JPEG SOF segment")?;
            let height = be16(&sof[1..3]) as u32;
            let width = be16(&sof[3..5]) as u32;
            let components = sof[5] as usize;
            if components == 0 || len != 8 + 3 * components {
                bail!("invalid JPEG SOF component table");
            }
            if width == 0 || height == 0 {
                bail!("JPEG has zero dimensions");
            }
            let remaining = len - 8;
            let skipped = std::io::copy(
                &mut reader.by_ref().take(remaining as u64),
                &mut std::io::sink(),
            )
            .context("truncated JPEG component table")?;
            if skipped != remaining as u64 {
                bail!("truncated JPEG component table");
            }
            return Ok((width, height, marker));
        }
        if other_sof {
            bail!(
                "unsupported JPEG frame type (only baseline, extended sequential and progressive JPEG are supported)"
            );
        }
        let skip = (len - 2) as u64;
        let skipped = std::io::copy(&mut reader.by_ref().take(skip), &mut std::io::sink())
            .context("truncated JPEG segment")?;
        if skipped != skip {
            bail!("truncated JPEG segment");
        }
    }
}

fn parse_dimensions<R: Read>(reader: &mut R) -> Result<(u32, u32)> {
    let (width, height, _) = parse_frame_header(reader)?;
    Ok((width, height))
}

/// Reads JPEG dimensions from a file without decoding pixels.
pub fn probe_dimensions(path: &Path) -> Result<(u32, u32)> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut reader = BufReader::new(file);
    parse_dimensions(&mut reader)
}

/// True for progressive DCT JPEGs (SOF2), which need full-image coefficient
/// buffers and therefore are rejected on the bounded sparse path.
pub fn probe_progressive(path: &Path) -> Result<bool> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let (_, _, marker) = parse_frame_header(&mut reader)?;
    Ok(marker == 0xC2)
}

fn check_dimensions(width: u32, height: u32, sink: &Arc<dyn RunSink>) -> Result<()> {
    let (expected_w, expected_h) = sink.dimensions();
    if width != expected_w || height != expected_h {
        bail!(
            "JPEG dimensions changed between probe and decode ({width}x{height} vs \
             {expected_w}x{expected_h})"
        );
    }
    Ok(())
}

/// Direct buffered file reader implementing zune's byte-reader trait with
/// inline buffer access (fast `read_byte_no_error`) and bounded chunk reads.
struct ChunkedReader {
    file: File,
    buf: Vec<u8>,
    pos: usize,
    len: usize,
    buf_start: u64,
    file_len: u64,
    eof: bool,
    pending_error: Option<io::Error>,
}

impl ChunkedReader {
    fn new(file: File, chunk_size: usize) -> io::Result<Self> {
        let file_len = file.metadata()?.len();
        let chunk_size = chunk_size.clamp(4096, 64 << 20);
        Ok(Self {
            file,
            buf: vec![0u8; chunk_size],
            pos: 0,
            len: 0,
            buf_start: 0,
            file_len,
            eof: false,
            pending_error: None,
        })
    }

    fn take_error(&mut self) -> Option<ZByteIoError> {
        self.pending_error.take().map(ZByteIoError::StdIoError)
    }

    fn refill(&mut self) -> Result<bool, io::Error> {
        if self.pos < self.len {
            return Ok(true);
        }
        if self.eof {
            return Ok(false);
        }
        self.buf_start = self
            .buf_start
            .checked_add(self.len as u64)
            .ok_or_else(|| io::Error::other("JPEG reader position overflow"))?;
        self.pos = 0;
        self.len = 0;
        loop {
            match self.file.read(&mut self.buf) {
                Ok(0) => {
                    self.eof = true;
                    return Ok(false);
                }
                Ok(n) => {
                    self.len = n;
                    return Ok(true);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    self.eof = true;
                    return Err(e);
                }
            }
        }
    }

    fn seek_abs(&mut self, target: u64) -> Result<u64, ZByteIoError> {
        let buf_end = self.buf_start.saturating_add(self.len as u64);
        if target >= self.buf_start && target <= buf_end {
            self.pos = (target - self.buf_start) as usize;
            self.pending_error = None;
            return Ok(target);
        }
        self.file
            .seek(SeekFrom::Start(target))
            .map_err(ZByteIoError::StdIoError)?;
        self.buf_start = target;
        self.pos = 0;
        self.len = 0;
        self.eof = target >= self.file_len;
        self.pending_error = None;
        Ok(target)
    }
}

impl ZByteReaderTrait for ChunkedReader {
    #[inline]
    fn read_byte_no_error(&mut self) -> u8 {
        if self.pos >= self.len {
            match self.refill() {
                Ok(true) => {}
                Ok(false) => return 0,
                Err(e) => {
                    self.pending_error = Some(e);
                    return 0;
                }
            }
        }
        let byte = self.buf[self.pos];
        self.pos += 1;
        byte
    }

    fn read_exact_bytes(&mut self, buf: &mut [u8]) -> Result<(), ZByteIoError> {
        if let Some(error) = self.take_error() {
            return Err(error);
        }
        let start = self.z_position()?;
        let mut filled = 0usize;
        while filled < buf.len() {
            match self.refill() {
                Ok(true) => {}
                Ok(false) => {
                    let _ = self.z_seek(ZSeekFrom::Start(start));
                    return Err(ZByteIoError::NotEnoughBytes(filled, buf.len()));
                }
                Err(e) => {
                    let _ = self.z_seek(ZSeekFrom::Start(start));
                    return Err(ZByteIoError::StdIoError(e));
                }
            }
            let available = self.len - self.pos;
            let n = available.min(buf.len() - filled);
            buf[filled..filled + n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
            self.pos += n;
            filled += n;
        }
        Ok(())
    }

    fn read_bytes(&mut self, buf: &mut [u8]) -> Result<usize, ZByteIoError> {
        if let Some(error) = self.take_error() {
            return Err(error);
        }
        let mut filled = 0usize;
        while filled < buf.len() {
            match self.refill() {
                Ok(true) => {}
                Ok(false) => break,
                Err(e) => return Err(ZByteIoError::StdIoError(e)),
            }
            let available = self.len - self.pos;
            let n = available.min(buf.len() - filled);
            buf[filled..filled + n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
            self.pos += n;
            filled += n;
        }
        Ok(filled)
    }

    fn peek_bytes(&mut self, buf: &mut [u8]) -> Result<usize, ZByteIoError> {
        let start = self.z_position()?;
        let read = self.read_bytes(buf)?;
        self.z_seek(ZSeekFrom::Start(start))?;
        Ok(read)
    }

    fn peek_exact_bytes(&mut self, buf: &mut [u8]) -> Result<(), ZByteIoError> {
        let start = self.z_position()?;
        let result = self.read_exact_bytes(buf);
        let seek_result = self.z_seek(ZSeekFrom::Start(start));
        match result {
            Err(error) => Err(error),
            Ok(()) => seek_result.map(|_| ()),
        }
    }

    fn z_seek(&mut self, from: ZSeekFrom) -> Result<u64, ZByteIoError> {
        let current = self.z_position()? as i128;
        let target = match from {
            ZSeekFrom::Start(pos) => pos as i128,
            ZSeekFrom::End(offset) => self.file_len as i128 + offset as i128,
            ZSeekFrom::Current(offset) => current + offset as i128,
        };
        if target < 0 || target > u64::MAX as i128 {
            return Err(ZByteIoError::SeekError("seek out of range"));
        }
        self.seek_abs(target as u64)
    }

    fn is_eof(&mut self) -> Result<bool, ZByteIoError> {
        if let Some(error) = self.take_error() {
            return Err(error);
        }
        match self.refill() {
            Ok(ready) => Ok(!ready),
            Err(e) => Err(ZByteIoError::StdIoError(e)),
        }
    }

    fn z_position(&mut self) -> Result<u64, ZByteIoError> {
        self.buf_start
            .checked_add(self.pos as u64)
            .ok_or(ZByteIoError::SeekError("reader position overflow"))
    }

    fn read_remaining(&mut self, sink: &mut Vec<u8>) -> Result<usize, ZByteIoError> {
        if let Some(error) = self.take_error() {
            return Err(error);
        }
        let mut added = 0usize;
        loop {
            match self.refill() {
                Ok(true) => {}
                Ok(false) => break,
                Err(e) => return Err(ZByteIoError::StdIoError(e)),
            }
            sink.extend_from_slice(&self.buf[self.pos..self.len]);
            added += self.len - self.pos;
            self.pos = self.len;
        }
        Ok(added)
    }
}

fn options_for(width: u32, height: u32) -> DecoderOptions {
    DecoderOptions::default()
        .set_max_width(width as usize)
        .set_max_height(height as usize)
        .jpeg_set_out_colorspace(ColorSpace::RGB)
}

/// Header information needed to start a baseline JPEG scan at a restart
/// marker instead of the top of the entropy stream.
struct RestartProbe {
    width: u32,
    height: u32,
    /// Absolute byte offset of the 2-byte SOF height field.
    height_offset: usize,
    sos_end: usize,
    restart_interval: u16,
    h_max: u32,
    v_max: u32,
    eligible: bool,
}

fn read_u8_tracked<R: Read>(reader: &mut R, pos: &mut usize) -> Result<u8> {
    let mut b = [0u8; 1];
    reader.read_exact(&mut b).context("truncated JPEG header")?;
    *pos += 1;
    Ok(b[0])
}

fn read_vec_tracked<R: Read>(reader: &mut R, pos: &mut usize, len: usize) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    reader
        .read_exact(&mut buf)
        .context("truncated JPEG segment")?;
    *pos += len;
    Ok(buf)
}

fn skip_tracked<R: Read>(reader: &mut R, pos: &mut usize, len: usize) -> Result<()> {
    let skipped = io::copy(&mut reader.by_ref().take(len as u64), &mut io::sink())
        .context("truncated JPEG segment")?;
    if skipped != len as u64 {
        bail!("truncated JPEG segment");
    }
    *pos += len;
    Ok(())
}

/// Walks JPEG segments up to the first SOS and reports whether the scan can
/// be entered at a restart interval boundary. Supports baseline/extended
/// sequential (`SOF0`/`SOF1`) single-scan images with DRI restart markers.
fn parse_restart_probe(file: &mut File) -> Result<RestartProbe> {
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut pos = 0usize;
    let soi = read_vec_tracked(&mut reader, &mut pos, 2)?;
    if soi != [0xFF, 0xD8] {
        bail!("not a JPEG file (missing SOI)");
    }
    let mut width = 0u32;
    let mut height = 0u32;
    let mut height_offset = 0usize;
    let mut restart_interval = 0u16;
    let mut h_max = 0u32;
    let mut v_max = 0u32;
    let mut components = 0usize;
    let mut saw_frame = false;
    let mut frame_ok = false;
    loop {
        let mut prefix = read_u8_tracked(&mut reader, &mut pos)?;
        while prefix != 0xFF {
            prefix = read_u8_tracked(&mut reader, &mut pos)?;
        }
        let mut marker = read_u8_tracked(&mut reader, &mut pos)?;
        while marker == 0xFF {
            marker = read_u8_tracked(&mut reader, &mut pos)?;
        }
        if marker == 0x00 || marker == 0xD8 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if marker == 0xD9 {
            bail!("JPEG has no scan header");
        }
        let len_bytes = read_vec_tracked(&mut reader, &mut pos, 2)?;
        let len = be16(&len_bytes) as usize;
        if len < 2 {
            bail!("invalid JPEG segment length");
        }
        let payload_len = len - 2;
        match marker {
            0xC0 | 0xC1 => {
                if payload_len < 6 {
                    bail!("invalid JPEG SOF segment length");
                }
                let payload = read_vec_tracked(&mut reader, &mut pos, payload_len)?;
                height_offset = pos - payload_len + 1;
                let precision = payload[0];
                height = be16(&payload[1..3]) as u32;
                width = be16(&payload[3..5]) as u32;
                components = payload[5] as usize;
                if width == 0
                    || height == 0
                    || precision != 8
                    || components == 0
                    || payload_len != 6 + 3 * components
                {
                    frame_ok = false;
                } else {
                    frame_ok = true;
                    h_max = 1;
                    v_max = 1;
                    for comp in payload[6..].as_chunks::<3>().0 {
                        let h = (comp[1] >> 4) as u32;
                        let v = (comp[1] & 0x0F) as u32;
                        if h == 0 || v == 0 || h > 4 || v > 4 {
                            frame_ok = false;
                            break;
                        }
                        h_max = h_max.max(h);
                        v_max = v_max.max(v);
                    }
                    // Baseline interleaved scans use one common MCU grid;
                    // single-component grayscale only fits when h=v=1. Keep
                    // unusual component counts on the normal decoder path.
                    if !(components == 1 || components == 3)
                        || (components == 1 && (h_max != 1 || v_max != 1))
                    {
                        frame_ok = false;
                    }
                }
                saw_frame = true;
            }
            0xC2 | 0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                skip_tracked(&mut reader, &mut pos, payload_len)?;
                saw_frame = true;
                frame_ok = false;
                components = 0;
            }
            0xDD => {
                if payload_len < 2 {
                    bail!("invalid JPEG DRI segment");
                }
                let payload = read_vec_tracked(&mut reader, &mut pos, payload_len)?;
                restart_interval = be16(&payload[0..2]);
            }
            0xDA => {
                if !saw_frame || components == 0 {
                    bail!("JPEG scan has no frame header");
                }
                let payload = read_vec_tracked(&mut reader, &mut pos, payload_len)?;
                if payload.is_empty() {
                    bail!("invalid JPEG SOS segment");
                }
                let ns = payload[0] as usize;
                let spectral = 1 + 2 * ns;
                if payload.len() < spectral + 3 {
                    bail!("invalid JPEG SOS segment length");
                }
                let ss = payload[spectral];
                let se = payload[spectral + 1];
                let ahal = payload[spectral + 2];
                let scan_ok = (ss == 0 && se == 63 && ahal == 0 && ns == components)
                    || (components == 1 && ns == 1 && ss == 0 && se == 63 && ahal == 0);
                return Ok(RestartProbe {
                    width,
                    height,
                    height_offset,
                    sos_end: pos,
                    restart_interval,
                    h_max,
                    v_max,
                    eligible: frame_ok && scan_ok && restart_interval > 0,
                });
            }
            _ => skip_tracked(&mut reader, &mut pos, payload_len)?,
        }
    }
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

/// A row-aligned restart-marker entry point for a JPEG region/band.
#[derive(Clone, Copy, Debug)]
pub struct RestartRoiPlan {
    pub width: u32,
    pub height: u32,
    /// Height presented to zune for this grafted scan. It is shortened to the
    /// ROI band only when the band reaches the real image bottom, so zune's
    /// last-MCU-row chroma flush matches a full decode at the bottom edge.
    pub virtual_height: u32,
    /// Absolute file offset of the SOF height field (for the virtual height).
    pub height_offset: usize,
    /// First real image row produced by the grafted decoder (an aligned MCU
    /// row boundary with at least one MCU row of guard above the viewport).
    pub base_row: u32,
    /// Exclusive real image row where decoding stops.
    pub target_end: u32,
    /// Byte offset of the SOS header end in the original file.
    pub sos_end: u64,
    /// Byte offset immediately after the chosen RST marker (or `sos_end`).
    pub graft_offset: u64,
}

/// Finds the byte offset immediately after the `skip`-th RST marker in the
/// entropy-coded data beginning at `sos_end`. Returns `None` when the scan
/// ends before that many restart markers exist.
fn nth_restart_offset(
    data: &[u8],
    sos_end: usize,
    skip: u64,
    cancel: impl Fn() -> bool,
) -> Option<usize> {
    if skip == 0 {
        return Some(sos_end);
    }
    let mut seen = 0u64;
    let mut i = sos_end;
    let mut saw_ff = false;
    while i < data.len() {
        if i & 0xFFFF == 0 && cancel() {
            return None;
        }
        let b = data[i];
        if saw_ff {
            match b {
                0x00 => saw_ff = false,
                0xFF => {}
                0xD0..=0xD7 => {
                    seen += 1;
                    saw_ff = false;
                    if seen == skip {
                        return Some(i + 1);
                    }
                }
                _ => return None,
            }
        } else if b == 0xFF {
            saw_ff = true;
        }
        i += 1;
    }
    None
}

/// Plans a restart-marker ROI band for the wanted tiles at `level`, or
/// returns `None` when the JPEG lacks usable restart markers or the viewport
/// cannot skip any full MCU row.
#[cfg(test)]
pub fn plan_restart_roi(
    path: &Path,
    pyramid: &crate::pyramid::Pyramid,
    level: u32,
    wanted: impl IntoIterator<Item = crate::pyramid::TileKey>,
) -> Result<Option<RestartRoiPlan>> {
    plan_restart_roi_cancellable(path, pyramid, level, wanted, || false)
}

/// Cancellable variant used by sparse jobs so scanning a huge entropy stream
/// for a distant restart marker can be interrupted promptly.
pub fn plan_restart_roi_cancellable(
    path: &Path,
    pyramid: &crate::pyramid::Pyramid,
    level: u32,
    wanted: impl IntoIterator<Item = crate::pyramid::TileKey>,
    cancel: impl Fn() -> bool,
) -> Result<Option<RestartRoiPlan>> {
    let mut min_y0 = u32::MAX;
    let mut max_y1 = 0u32;
    for key in wanted {
        if key.level != level || !pyramid.contains(key) {
            continue;
        }
        let (_, y0, _, y1) = pyramid.canvas_rect(key);
        min_y0 = min_y0.min(y0);
        max_y1 = max_y1.max(y1);
    }
    if min_y0 == u32::MAX || max_y1 == 0 || cancel() {
        return Ok(None);
    }
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut probe_file = file.try_clone()?;
    let probe = match parse_restart_probe(&mut probe_file) {
        Ok(probe) => probe,
        Err(_) => return Ok(None),
    };
    if !probe.eligible || probe.restart_interval == 0 {
        return Ok(None);
    }
    let mcu_w = 8 * probe.h_max;
    let mcu_h = 8 * probe.v_max;
    let mcu_cols = probe.width.div_ceil(mcu_w);
    if mcu_cols == 0 {
        return Ok(None);
    }
    let r = probe.restart_interval as u32;
    let step = (r / gcd_u32(r, mcu_cols)).max(1);
    let first_mcu_row = min_y0 / mcu_h;
    // Start at least one aligned MCU row above the first visible row so
    // chroma upsampling at the ROI top sees real previous chroma samples.
    let guard_row = first_mcu_row.saturating_sub(1);
    let r0 = (guard_row / step) * step;
    if r0 == 0 {
        return Ok(None);
    }
    let base_row = r0.saturating_mul(mcu_h);
    if base_row >= min_y0 || base_row >= probe.height || max_y1 <= base_row {
        return Ok(None);
    }
    let k0 = (r0 as u64 * mcu_cols as u64) / r as u64;
    let sos_end = probe.sos_end;
    let graft_offset = if k0 == 0 {
        sos_end
    } else {
        if cancel() {
            return Ok(None);
        }
        let map = unsafe { Mmap::map(&file).context("cannot memory-map JPEG")? };
        match nth_restart_offset(&map, sos_end, k0, &cancel) {
            Some(offset) => offset,
            None => return Ok(None),
        }
    };
    let target_end = max_y1.min(probe.height);
    let virtual_height = if target_end == probe.height {
        probe.height - base_row
    } else {
        probe.height
    };
    Ok(Some(RestartRoiPlan {
        width: probe.width,
        height: probe.height,
        virtual_height,
        height_offset: probe.height_offset,
        base_row,
        target_end,
        sos_end: sos_end as u64,
        graft_offset: graft_offset as u64,
    }))
}

/// Reader exposing a JPEG header followed by entropy data starting at a
/// chosen restart boundary. Logical position `sos_end` maps to `graft_offset`,
/// so zune's scan decoder starts exactly after the selected RST marker.
struct GraftedReader<'a> {
    data: &'a [u8],
    /// Copy of the header bytes [0..sos_end), optionally with a patched SOF
    /// height so a band reaching the real bottom uses the correct last-row
    /// upsampling flush.
    header: Vec<u8>,
    pos: u64,
    sos_end: u64,
    graft_offset: u64,
    logical_len: u64,
}

impl<'a> GraftedReader<'a> {
    fn new(
        data: &'a [u8],
        sos_end: u64,
        graft_offset: u64,
        virtual_height: u32,
        height_offset: usize,
    ) -> Result<Self> {
        if height_offset
            .checked_add(2)
            .is_none_or(|end| end > sos_end as usize)
            || sos_end > graft_offset
            || graft_offset > data.len() as u64
            || virtual_height == 0
            || virtual_height > u16::MAX as u32
        {
            bail!("JPEG changed or was truncated before restart-marker decoding");
        }
        let mut header = data[..sos_end as usize].to_vec();
        let original_height =
            u16::from_be_bytes([header[height_offset], header[height_offset + 1]]);
        if virtual_height as u16 != original_height {
            header[height_offset..height_offset + 2]
                .copy_from_slice(&(virtual_height as u16).to_be_bytes());
        }
        let tail = data.len() - graft_offset as usize;
        Ok(Self {
            data,
            header,
            pos: 0,
            sos_end,
            graft_offset,
            logical_len: sos_end + tail as u64,
        })
    }

    fn read_into(&mut self, out: &mut [u8]) -> usize {
        let mut filled = 0usize;
        while filled < out.len() && self.pos < self.logical_len {
            let (take, from_header, start) = if self.pos < self.sos_end {
                let end = self.sos_end.min(self.logical_len);
                let take = ((end - self.pos) as usize).min(out.len() - filled);
                (take, true, self.pos as usize)
            } else {
                let take = ((self.logical_len - self.pos) as usize).min(out.len() - filled);
                let start = (self.graft_offset + (self.pos - self.sos_end)) as usize;
                (take, false, start)
            };
            let src = if from_header {
                &self.header[start..start + take]
            } else {
                &self.data[start..start + take]
            };
            out[filled..filled + take].copy_from_slice(src);
            filled += take;
            self.pos += take as u64;
        }
        filled
    }
}

impl ZByteReaderTrait for GraftedReader<'_> {
    #[inline]
    fn read_byte_no_error(&mut self) -> u8 {
        if self.pos >= self.logical_len {
            return 0;
        }
        let pos = self.pos;
        self.pos += 1;
        if pos < self.sos_end {
            self.header[pos as usize]
        } else {
            self.data[(self.graft_offset + (pos - self.sos_end)) as usize]
        }
    }

    fn read_exact_bytes(&mut self, buf: &mut [u8]) -> Result<(), ZByteIoError> {
        let start = self.pos;
        let filled = self.read_into(buf);
        if filled == buf.len() {
            Ok(())
        } else {
            self.pos = start;
            Err(ZByteIoError::NotEnoughBytes(filled, buf.len()))
        }
    }

    fn read_bytes(&mut self, buf: &mut [u8]) -> Result<usize, ZByteIoError> {
        Ok(self.read_into(buf))
    }

    fn peek_bytes(&mut self, buf: &mut [u8]) -> Result<usize, ZByteIoError> {
        let start = self.pos;
        let filled = self.read_into(buf);
        self.pos = start;
        Ok(filled)
    }

    fn peek_exact_bytes(&mut self, buf: &mut [u8]) -> Result<(), ZByteIoError> {
        let start = self.pos;
        let result = self.read_exact_bytes(buf);
        self.pos = start;
        result
    }

    fn z_seek(&mut self, from: ZSeekFrom) -> Result<u64, ZByteIoError> {
        let target = match from {
            ZSeekFrom::Start(p) => p as i128,
            ZSeekFrom::End(off) => self.logical_len as i128 + off as i128,
            ZSeekFrom::Current(off) => self.pos as i128 + off as i128,
        };
        if target < 0 || target > u64::MAX as i128 {
            return Err(ZByteIoError::SeekError("seek out of range"));
        }
        self.pos = target as u64;
        Ok(self.pos)
    }

    fn is_eof(&mut self) -> Result<bool, ZByteIoError> {
        Ok(self.pos >= self.logical_len)
    }

    fn z_position(&mut self) -> Result<u64, ZByteIoError> {
        Ok(self.pos)
    }

    fn read_remaining(&mut self, sink: &mut Vec<u8>) -> Result<usize, ZByteIoError> {
        let mut total = 0usize;
        let mut buf = [0u8; 8192];
        loop {
            let n = self.read_into(&mut buf);
            if n == 0 {
                break;
            }
            sink.extend_from_slice(&buf[..n]);
            total += n;
        }
        Ok(total)
    }
}

/// Decodes only the restart-marker ROI band planned by [`plan_restart_roi`],
/// writing full-width RGB rows at their real canvas coordinates to `sink`.
pub fn decode_restart_roi(
    path: &Path,
    plan: &RestartRoiPlan,
    sink: Arc<dyn RunSink>,
    control: Arc<JobControl>,
) -> Result<()> {
    if plan.target_end <= plan.base_row {
        return Ok(());
    }
    let (expected_w, expected_h) = sink.dimensions();
    if expected_w != plan.width || expected_h != plan.height {
        bail!(
            "JPEG dimensions changed between probe and decode ({}x{} vs {expected_w}x{expected_h})",
            plan.width,
            plan.height
        );
    }
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    // Safety: sources are read-only in GigaViewer and the mapping lives for
    // the duration of this decode.
    let map = unsafe { Mmap::map(&file).context("cannot memory-map JPEG")? };
    let reader = GraftedReader::new(
        &map,
        plan.sos_end,
        plan.graft_offset,
        plan.virtual_height,
        plan.height_offset,
    )?;
    let mut decoder = JpegDecoder::new_with_options(reader, options_for(plan.width, plan.height));
    let cancel = control.clone();
    decoder.set_cancel(move || cancel.should_stop());
    decoder.set_cancel_interval(16);
    let mut scan = decoder.scanline_output();
    match scan
        .start()
        .map_err(|e| anyhow!("JPEG restart ROI header error: {e:?}"))?
    {
        ScanlineStatus::Ready => {}
        _ => bail!("JPEG restart ROI could not enter scan"),
    }
    let row_bytes = scan
        .output_row_bytes()
        .ok_or_else(|| anyhow!("JPEG output geometry unavailable"))?;
    if sink.channels() != 3 || row_bytes != plan.width as usize * 3 {
        bail!("JPEG restart ROI has unsupported output layout");
    }
    if scan.output_height() != Some(plan.virtual_height as usize) {
        bail!("JPEG restart ROI height mismatch");
    }
    let virtual_rows = (plan.target_end - plan.base_row) as usize;
    let rows_per_read = ((4usize << 20) / row_bytes).clamp(1, 64);
    let mut buffer = vec![0u8; row_bytes * rows_per_read];
    let mut cursor = ThreadCursor::default();
    let mut y = 0usize;
    while y < virtual_rows {
        if control.should_stop() {
            return Ok(());
        }
        let rows_this_read = rows_per_read.min(virtual_rows - y);
        let status = match scan.read_scanlines(&mut buffer[..row_bytes * rows_this_read], row_bytes)
        {
            Ok(status) => status,
            Err(DecodeErrors::Cancelled) => return Ok(()),
            Err(e) => bail!("JPEG restart ROI decode error at row {y}: {e:?}"),
        };
        match status {
            ScanlineReadStatus::RowsProcessed { rows } => {
                if rows == 0 {
                    bail!("JPEG restart ROI made no progress at row {y}");
                }
                let usable = rows.min(virtual_rows - y);
                for r in 0..usable {
                    let row = &buffer[r * row_bytes..(r + 1) * row_bytes];
                    let real_y = (plan.base_row as usize + y + r) as i64;
                    sink.write_run(&mut cursor, 0, real_y, plan.width as usize, row);
                }
                y += usable;
            }
            ScanlineReadStatus::NeedMoreInput => {
                bail!("JPEG restart ROI truncated at row {y}");
            }
            ScanlineReadStatus::Complete => break,
            _ => bail!("unexpected JPEG restart ROI status at row {y}"),
        }
    }
    if y < virtual_rows {
        bail!("JPEG restart ROI ended early after {y} of {virtual_rows} rows");
    }
    if sink.active_tiles() != 0 {
        bail!(
            "JPEG restart ROI finished with {} incomplete tiles",
            sink.active_tiles()
        );
    }
    Ok(())
}

pub fn decode_streaming(
    path: &Path,
    sink: Arc<dyn RunSink>,
    control: Arc<JobControl>,
) -> Result<()> {
    if let Some(chunk) = sink.input_chunk_bytes().filter(|&chunk| chunk > 0) {
        // Sparse path: bounded chunked file reads instead of a whole-file map.
        // zune's blanket BufReader impl performs one-byte std Read calls in its
        // hot path, so use a direct buffered reader with inline byte access.
        let mut file =
            File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let (width, height) = {
            let mut probe = BufReader::with_capacity(64 * 1024, &file);
            parse_dimensions(&mut probe)?
        };
        check_dimensions(width, height, &sink)?;
        if probe_progressive(path)? {
            bail!(
                "progressive JPEG is not supported on the bounded sparse path; \
                 use Whole image mode or re-encode the file as baseline JPEG"
            );
        }
        file.seek(SeekFrom::Start(0))
            .with_context(|| format!("cannot rewind {}", path.display()))?;
        let reader = ChunkedReader::new(file, chunk)
            .with_context(|| format!("cannot read {}", path.display()))?;
        let decoder = JpegDecoder::new_with_options(reader, options_for(width, height));
        return decode_scanlines(decoder, width, height, sink, control);
    }

    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    // Safety: the read-only mapping is valid while the file is not truncated or
    // modified by another process for the duration of the decode. GigaViewer
    // never writes to source images.
    let mmap = unsafe { Mmap::map(&file).context("cannot memory-map JPEG")? };
    let data: &[u8] = &mmap;
    let (width, height) = parse_dimensions(&mut &data[..])?;
    check_dimensions(width, height, &sink)?;
    let decoder = JpegDecoder::new_with_options(ZCursor::new(data), options_for(width, height));
    decode_scanlines(decoder, width, height, sink, control)
}

fn decode_scanlines<R: ZByteReaderTrait>(
    mut decoder: JpegDecoder<R>,
    width: u32,
    height: u32,
    sink: Arc<dyn RunSink>,
    control: Arc<JobControl>,
) -> Result<()> {
    let cancel = control.clone();
    decoder.set_cancel(move || cancel.should_stop());
    decoder.set_cancel_interval(16);
    let mut scan = decoder.scanline_output();
    match scan
        .start()
        .map_err(|e| anyhow!("JPEG header error: {e:?}"))?
    {
        ScanlineStatus::Ready => {}
        ScanlineStatus::Complete => bail!("JPEG has no scan data"),
        ScanlineStatus::NeedMoreInput => bail!("JPEG truncated in header"),
        _ => bail!("unexpected JPEG session state"),
    }
    let row_bytes = scan
        .output_row_bytes()
        .ok_or_else(|| anyhow!("JPEG output geometry unavailable"))?;
    if sink.channels() != 3 {
        bail!(
            "JPEG scanline decode requires a 3-channel RGB sink, got {} channels",
            sink.channels()
        );
    }
    if row_bytes != width as usize * 3 {
        bail!(
            "JPEG decodes to {row_bytes} bytes/row, expected RGB ({}) - unsupported component layout",
            width as usize * 3
        );
    }
    if scan.output_height() != Some(height as usize) {
        bail!(
            "JPEG decoder height changed between probe and decode ({} vs {})",
            scan.output_height().unwrap_or(0),
            height
        );
    }

    let expected_rows = height as usize;
    // Keep the scanline working set around 4 MiB and never ask for more rows
    // than the current target row limit still needs.
    let rows_per_read = ((4usize << 20) / row_bytes).clamp(1, 64);
    let mut buffer = vec![0u8; row_bytes * rows_per_read];
    let mut cursor = ThreadCursor::default();
    let mut y = 0usize;
    loop {
        if control.should_stop() {
            return Ok(());
        }
        let target_rows = sink
            .decode_row_limit()
            .unwrap_or(expected_rows)
            .min(expected_rows);
        if target_rows == 0 || y >= target_rows {
            if y >= expected_rows {
                break;
            }
            // The current target is complete: pause the same decoder so a
            // lower pan can extend the row limit without restarting at row 0.
            if sink.wait_for_target(&control) {
                continue;
            }
            return Ok(());
        }
        let rows_this_read = rows_per_read.min(target_rows - y);
        let status = match scan.read_scanlines(&mut buffer[..row_bytes * rows_this_read], row_bytes)
        {
            Ok(status) => status,
            Err(DecodeErrors::Cancelled) => return Ok(()),
            Err(e) => bail!("JPEG decode error at row {y}: {e:?}"),
        };
        match status {
            ScanlineReadStatus::RowsProcessed { rows } => {
                if rows == 0 {
                    bail!("JPEG decoder made no progress at row {y}");
                }
                let remaining = target_rows.saturating_sub(y);
                let usable = rows.min(remaining);
                for r in 0..usable {
                    let row = &buffer[r * row_bytes..(r + 1) * row_bytes];
                    sink.write_run(&mut cursor, 0, (y + r) as i64, width as usize, row);
                }
                y += usable;
            }
            ScanlineReadStatus::NeedMoreInput => {
                bail!("JPEG truncated: decoder requested more input at row {y}");
            }
            ScanlineReadStatus::Complete => break,
            _ => bail!("unexpected JPEG scanline status at row {y}"),
        }
    }
    // Do not call `scan.finish()` on early stop: it drains the remaining
    // scanlines to the bottom of the image. A full decode still validates the
    // trailing stream/EOI state.
    if y < expected_rows {
        bail!("JPEG ended early after {y} of {expected_rows} rows");
    }
    if control.should_stop() {
        return Ok(());
    }
    match scan.finish() {
        Ok(ScanlineStatus::Complete) => {}
        Ok(other) => bail!("JPEG stream incomplete after full decode: {other:?}"),
        Err(e) => bail!("JPEG trailing data error: {e:?}"),
    }
    if sink.active_tiles() != 0 {
        bail!(
            "JPEG decode finished with {} incomplete tiles",
            sink.active_tiles()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dimensions_from_segments() {
        // SOI, APP0 (len 6, 4 payload bytes), SOF0 (len 17 = 8 + 3*3,
        // h=0x0123, w=0x0456, 3 components with 9 table bytes).
        let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x06, 1, 2, 3, 4];
        jpeg.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x11, 8, 0x01, 0x23, 0x04, 0x56, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11,
            1,
        ]);
        assert_eq!(parse_dimensions(&mut &jpeg[..]).unwrap(), (0x0456, 0x0123));
    }

    #[test]
    fn rejects_unsupported_and_malformed_frame_headers() {
        // SOF3 (lossless) is not supported by the scanline decoder.
        let lossless = [
            0xFF, 0xD8, 0xFF, 0xC3, 0x00, 0x0B, 8, 0, 16, 0, 16, 1, 1, 0x11, 0,
        ];
        let err = parse_dimensions(&mut &lossless[..])
            .unwrap_err()
            .to_string();
        assert!(err.contains("unsupported"));
        // SOF0 length that does not match the component table.
        let bad_len = [
            0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0C, 8, 0, 16, 0, 16, 3, 1, 0x22, 0, 2, 0x11, 1, 3,
        ];
        assert!(parse_dimensions(&mut &bad_len[..]).is_err());
        // SOF0 with zero components.
        let zero_comp = [0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x08, 8, 0, 16, 0, 16, 0];
        assert!(parse_dimensions(&mut &zero_comp[..]).is_err());
        // FF00 fill bytes before the SOF are tolerated.
        let mut fill = vec![0xFF, 0xD8, 0xFF, 0x00];
        fill.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 8, 0, 16, 0, 16, 1, 1, 0x11, 0]);
        assert_eq!(parse_dimensions(&mut &fill[..]).unwrap(), (16, 16));
    }

    #[test]
    fn rejects_non_jpeg_and_truncated_headers() {
        assert!(parse_dimensions(&mut &b"not a jpeg"[..]).is_err());
        let truncated = [0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x20, 1, 2];
        assert!(parse_dimensions(&mut &truncated[..]).is_err());
        let zero_dims = [
            0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 8, 0, 0, 0, 0, 1, 1, 0x11, 0,
        ];
        assert!(parse_dimensions(&mut &zero_dims[..]).is_err());
    }

    struct TestSink {
        width: u32,
        height: u32,
        rgb: std::sync::Mutex<Vec<u8>>,
    }

    impl TestSink {
        fn new(width: u32, height: u32) -> Arc<Self> {
            Arc::new(Self {
                width,
                height,
                rgb: std::sync::Mutex::new(vec![0u8; width as usize * height as usize * 3]),
            })
        }
    }

    impl RunSink for TestSink {
        fn dimensions(&self) -> (u32, u32) {
            (self.width, self.height)
        }
        fn channels(&self) -> u8 {
            3
        }
        fn write_run(
            &self,
            _cursor: &mut ThreadCursor,
            x: i64,
            y: i64,
            num_pixels: usize,
            src: &[u8],
        ) {
            if y < 0 || y >= self.height as i64 {
                return;
            }
            let mut rgb = self.rgb.lock().unwrap();
            for i in 0..num_pixels {
                let px = x + i as i64;
                if px < 0 || px >= self.width as i64 {
                    continue;
                }
                let d = ((y as usize) * self.width as usize + px as usize) * 3;
                rgb[d..d + 3].copy_from_slice(&src[i * 3..i * 3 + 3]);
            }
        }
    }

    fn test_jpeg_bytes(
        width: u16,
        height: u16,
        sampling: jpeg_encoder::SamplingFactor,
        restart_interval: u16,
    ) -> Vec<u8> {
        let mut img = Vec::with_capacity(width as usize * height as usize * 3);
        for y in 0..height as usize {
            for x in 0..width as usize {
                let r = ((x * 5 + y * 3) % 256) as u8;
                let g = ((x * 2 + y * 7 + (x ^ y) * 3) % 256) as u8;
                let b = ((x * 11 + y * 13 + ((x * y) % 17)) % 256) as u8;
                img.extend_from_slice(&[r, g, b]);
            }
        }
        let mut out = Vec::new();
        let mut enc = jpeg_encoder::Encoder::new(&mut out, 86);
        enc.set_sampling_factor(sampling);
        enc.set_chroma_subsampling_method(jpeg_encoder::ChromaSubsamplingMethod::Average);
        enc.set_restart_interval(restart_interval);
        enc.encode(&img, width, height, jpeg_encoder::ColorType::Rgb)
            .unwrap();
        out
    }

    fn temp_jpeg_path(tag: &str) -> std::path::PathBuf {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "gigaviewer-jpeg-roi-{}-{nonce}-{tag}.jpg",
            std::process::id()
        ))
    }

    #[test]
    fn restart_roi_matches_full_decode_for_sampling_and_bottom_rows() {
        use jpeg_encoder::SamplingFactor as S;
        let (w, h) = (260u16, 520u16);
        for (si, sampling) in [S::F_1_1, S::F_2_2, S::F_2_1, S::F_1_2]
            .into_iter()
            .enumerate()
        {
            for ri in [1u16, 2, 3, 4, 6, 8] {
                let bytes = test_jpeg_bytes(w, h, sampling, ri);
                let path = temp_jpeg_path(&format!("{si}-{ri}"));
                std::fs::write(&path, &bytes).unwrap();
                let reference = TestSink::new(w as u32, h as u32);
                let control = JobControl::standalone(1);
                decode_streaming(&path, reference.clone(), control).unwrap();
                let reference = reference.rgb.lock().unwrap().clone();
                let pyramid = crate::pyramid::Pyramid::new(w as u32, h as u32, 93).unwrap();
                // Middle tile row (source rows 256..512), plus the final
                // partial tile row (512..520) that exercises the image bottom.
                for ty in [1u32, 2] {
                    let key = crate::pyramid::TileKey::new(0, 0, ty);
                    let plan = plan_restart_roi(&path, &pyramid, 0, [key])
                        .unwrap()
                        .unwrap_or_else(|| {
                            panic!("no restart ROI plan for sampling {sampling:?} ri {ri} ty {ty}")
                        });
                    assert_eq!(plan.width, w as u32);
                    assert_eq!(plan.height, h as u32);
                    assert!(plan.base_row > 0);
                    let sink = TestSink::new(w as u32, h as u32);
                    let control = JobControl::standalone(2);
                    decode_restart_roi(&path, &plan, sink.clone(), control).unwrap();
                    let roi = sink.rgb.lock().unwrap().clone();
                    let (_, y0, _, y1) = pyramid.canvas_rect(key);
                    let compare_start = y0 as usize;
                    let compare_end = y1.min(plan.target_end) as usize;
                    assert!(compare_end > compare_start);
                    for y in compare_start..compare_end {
                        let a = y * w as usize * 3;
                        let b = a + w as usize * 3;
                        assert_eq!(
                            &roi[a..b],
                            &reference[a..b],
                            "pixel rows mismatch sampling {sampling:?} ri {ri} ty {ty} row {y} \
                             (base_row={} target_end={})",
                            plan.base_row,
                            plan.target_end
                        );
                    }
                }
                let _ = std::fs::remove_file(&path);
            }
        }
    }

    #[test]
    fn restart_probe_rejects_no_dri_and_progressive() {
        use jpeg_encoder::SamplingFactor as S;
        let (w, h) = (128u16, 300u16);
        let no_dri = test_jpeg_bytes(w, h, S::F_2_2, 0);
        let p1 = temp_jpeg_path("nodri");
        std::fs::write(&p1, &no_dri).unwrap();
        let pyramid = crate::pyramid::Pyramid::new(w as u32, h as u32, 93).unwrap();
        let key = crate::pyramid::TileKey::new(0, 0, 1);
        assert!(
            plan_restart_roi(&p1, &pyramid, 0, [key]).unwrap().is_none(),
            "JPEG without DRI cannot use restart ROI"
        );
        let _ = std::fs::remove_file(&p1);

        let mut img = vec![128u8; w as usize * h as usize * 3];
        for (i, px) in img.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            px[0] = (i % 251) as u8;
            px[1] = ((i * 3) % 253) as u8;
            px[2] = ((i * 7) % 255) as u8;
        }
        let mut prog = Vec::new();
        let mut enc = jpeg_encoder::Encoder::new(&mut prog, 85);
        enc.set_progressive(true);
        enc.set_restart_interval(2);
        enc.encode(&img, w, h, jpeg_encoder::ColorType::Rgb)
            .unwrap();
        let p2 = temp_jpeg_path("prog");
        std::fs::write(&p2, &prog).unwrap();
        assert!(
            plan_restart_roi(&p2, &pyramid, 0, [key]).unwrap().is_none(),
            "progressive JPEG must fall back to streaming"
        );
        let _ = std::fs::remove_file(&p2);
    }

    #[test]
    fn chunked_reader_handles_boundaries_seeks_and_peeks() {
        use std::io::Write;
        use std::time::{SystemTime, UNIX_EPOCH};
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "gigaviewer-chunk-reader-{}-{nonce}.bin",
            std::process::id()
        ));
        let data: Vec<u8> = (0..(4096 * 3 + 517)).map(|i| (i % 251) as u8).collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&data).unwrap();
        }
        let file = File::open(&path).unwrap();
        let mut reader = ChunkedReader::new(file, 4096).unwrap();
        assert_eq!(reader.z_position().unwrap(), 0);
        assert_eq!(reader.read_byte_no_error(), data[0]);
        assert_eq!(reader.read_byte_no_error(), data[1]);
        // Read across the first chunk boundary.
        let mut buf = vec![0u8; 4100];
        reader.read_exact_bytes(&mut buf).unwrap();
        assert_eq!(&buf[..], &data[2..4102]);
        assert_eq!(reader.z_position().unwrap(), 4102);
        // Peek across another boundary does not advance the cursor.
        let mut peek = vec![0u8; 4200];
        let n = reader.peek_bytes(&mut peek).unwrap();
        assert_eq!(n, 4200);
        assert_eq!(&peek[..], &data[4102..8302]);
        assert_eq!(reader.z_position().unwrap(), 4102);
        // Backward seek inside the buffer and to the start.
        reader.z_seek(ZSeekFrom::Start(100)).unwrap();
        assert_eq!(reader.read_byte_no_error(), data[100]);
        reader.z_seek(ZSeekFrom::Current(-50)).unwrap();
        assert_eq!(reader.z_position().unwrap(), 51);
        reader.z_seek(ZSeekFrom::End(-10)).unwrap();
        let mut tail = Vec::new();
        reader.read_remaining(&mut tail).unwrap();
        assert_eq!(&tail[..], &data[data.len() - 10..]);
        assert!(reader.is_eof().unwrap());
        assert_eq!(reader.read_bytes(&mut buf).unwrap(), 0);
        let mut small = [0u8; 4];
        assert!(matches!(
            reader.read_exact_bytes(&mut small),
            Err(ZByteIoError::NotEnoughBytes(0, 4))
        ));
        assert_eq!(reader.z_position().unwrap(), data.len() as u64);
        assert!(
            reader
                .z_seek(ZSeekFrom::End(-(data.len() as i64) - 1))
                .is_err()
        );
        drop(reader);
        let _ = std::fs::remove_file(&path);
    }
}
