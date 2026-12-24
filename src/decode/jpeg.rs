//! JPEG probing and streaming decode via zune-jpeg.
//!
//! Converted scanlines are pulled directly from the decoder's scanline session
//! (no full-frame pixel buffer is ever allocated) and fed into the tile
//! assembler row by row.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};
use memmap2::Mmap;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::{JpegDecoder, ScanlineReadStatus, ScanlineStatus};

use crate::assembler::{AssemblerShared, JobControl, ThreadCursor};

fn be16(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0], b[1]])
}

/// Parses JPEG segments up to the first frame header to read the dimensions
/// without decoding pixels.
fn parse_dimensions<R: Read>(reader: &mut R) -> Result<(u32, u32)> {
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
        let is_sof = matches!(
            marker,
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
        );
        if is_sof {
            let mut sof = [0u8; 6];
            reader
                .read_exact(&mut sof)
                .context("truncated JPEG SOF segment")?;
            let height = be16(&sof[1..3]) as u32;
            let width = be16(&sof[3..5]) as u32;
            if width == 0 || height == 0 {
                bail!("JPEG has zero dimensions");
            }
            return Ok((width, height));
        }
        let skip = (len - 2) as u64;
        let skipped = std::io::copy(&mut reader.by_ref().take(skip), &mut std::io::sink())
            .context("truncated JPEG segment")?;
        if skipped != skip {
            bail!("truncated JPEG segment");
        }
    }
}

/// Reads JPEG dimensions from a file without decoding pixels.
pub fn probe_dimensions(path: &Path) -> Result<(u32, u32)> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut reader = BufReader::new(file);
    parse_dimensions(&mut reader)
}

pub fn decode_streaming(
    path: &Path,
    assembler: Arc<AssemblerShared>,
    control: Arc<JobControl>,
) -> Result<()> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    // Safety: the read-only mapping is valid while the file is not truncated or
    // modified by another process for the duration of the decode. GigaViewer
    // never writes to source images.
    let mmap = unsafe { Mmap::map(&file).context("cannot memory-map JPEG")? };
    let data: &[u8] = &mmap;
    let (width, height) = parse_dimensions(&mut &data[..])?;
    let (expected_w, expected_h) = assembler.dimensions();
    if width != expected_w || height != expected_h {
        bail!(
            "JPEG dimensions changed between probe and decode ({width}x{height} vs \
             {expected_w}x{expected_h})"
        );
    }

    let options = DecoderOptions::default()
        .set_max_width(width as usize)
        .set_max_height(height as usize)
        .jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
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
    if row_bytes != width as usize * 3 {
        bail!(
            "JPEG decodes to {row_bytes} bytes/row, expected RGB ({}) - unsupported component layout",
            width as usize * 3
        );
    }

    // Keep the scanline working set around 4 MiB.
    let rows_per_read = ((4usize << 20) / row_bytes).clamp(1, 64);
    let mut buffer = vec![0u8; row_bytes * rows_per_read];
    let mut cursor = ThreadCursor::default();
    let mut y = 0usize;
    let expected_rows = height as usize;
    loop {
        if control.should_stop() {
            return Ok(());
        }
        let status = scan
            .read_scanlines(&mut buffer, row_bytes)
            .map_err(|e| anyhow!("JPEG decode error at row {y}: {e:?}"))?;
        match status {
            ScanlineReadStatus::RowsProcessed { rows } => {
                if rows == 0 {
                    bail!("JPEG decoder made no progress at row {y}");
                }
                let remaining = expected_rows.saturating_sub(y);
                let usable = rows.min(remaining);
                for r in 0..usable {
                    let row = &buffer[r * row_bytes..(r + 1) * row_bytes];
                    assembler.write_run(&mut cursor, 0, (y + r) as i64, width as usize, row);
                }
                y += usable;
                if y >= expected_rows {
                    break;
                }
            }
            ScanlineReadStatus::NeedMoreInput => {
                bail!("JPEG truncated: decoder requested more input at row {y}");
            }
            ScanlineReadStatus::Complete => break,
            _ => bail!("unexpected JPEG scanline status at row {y}"),
        }
    }
    let _ = scan.finish();
    if y < expected_rows {
        bail!("JPEG ended early after {y} of {expected_rows} rows");
    }
    if control.should_stop() {
        return Ok(());
    }
    if assembler.active_tiles() != 0 {
        bail!(
            "JPEG decode finished with {} incomplete tiles",
            assembler.active_tiles()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dimensions_from_segments() {
        // SOI, APP0 (len 6, 4 payload bytes), SOF0 (8+3*3, h=0x0123, w=0x0456).
        let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x06, 1, 2, 3, 4];
        jpeg.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 8, 0x01, 0x23, 0x04, 0x56, 3]);
        jpeg.extend_from_slice(&[1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        assert_eq!(parse_dimensions(&mut &jpeg[..]).unwrap(), (0x0456, 0x0123));
    }

    #[test]
    fn rejects_non_jpeg_and_truncated_headers() {
        assert!(parse_dimensions(&mut &b"not a jpeg"[..]).is_err());
        let truncated = [0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x20, 1, 2];
        assert!(parse_dimensions(&mut &truncated[..]).is_err());
        let zero_dims = [0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 8, 0, 0, 0, 0, 3];
        assert!(parse_dimensions(&mut &zero_dims[..]).is_err());
    }
}
