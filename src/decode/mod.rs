//! Source format detection and decoding entry points.
//!
//! Only JPEG and JPEG XL are supported. Format detection uses magic bytes, not
//! file extensions.

pub mod jpeg;
pub mod jxl;
pub mod jxl_roi;

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};

use crate::assembler::{JobControl, ThreadCursor};

/// Destination for decoded full-resolution pixel runs.
///
/// The default pipeline assembles 256x256 tiles (`AssemblerShared`); the
/// on-demand sparse path streams runs directly into display-level LOD
/// accumulators and the overview instead.
pub trait RunSink: Send + Sync {
    fn dimensions(&self) -> (u32, u32);
    fn channels(&self) -> u8;
    fn write_run(&self, cursor: &mut ThreadCursor, x: i64, y: i64, num_pixels: usize, src: &[u8]);
    /// Optional exclusive row limit for sequential decoders (JPEG).
    fn decode_row_limit(&self) -> Option<usize> {
        None
    }
    /// True when every required tile of the current streaming target is
    /// complete. Decoders without a row limit poll this at input boundaries.
    fn target_complete(&self) -> bool {
        false
    }
    /// Called when the decoder has no more work for the current target.
    /// Returns true when a retargeted pass (normally additional lower tile
    /// rows) is available and decoding should continue with the same scan.
    fn wait_for_target(&self, _control: &JobControl) -> bool {
        false
    }
    fn active_tiles(&self) -> i32 {
        0
    }
    /// When set, decoders feed input in bounded chunks of roughly this size
    /// instead of using a whole-file mapping / whole-file libjxl borrow.
    fn input_chunk_bytes(&self) -> Option<usize> {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    Jpeg,
    Jxl { has_alpha: bool },
}

impl SourceKind {
    pub fn format_name(self) -> &'static str {
        match self {
            SourceKind::Jpeg => "JPEG",
            SourceKind::Jxl { .. } => "JPEG XL",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceInfo {
    pub kind: SourceKind,
    pub width: u32,
    pub height: u32,
}

enum FormatHint {
    Jpeg,
    Jxl,
    Tiff,
    Unknown,
}

fn read_head(path: &Path) -> Result<([u8; 16], usize)> {
    let mut file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut head = [0u8; 16];
    let mut filled = 0;
    while filled < head.len() {
        match file.read(&mut head[filled..])? {
            0 => break,
            n => filled += n,
        }
    }
    Ok((head, filled))
}

fn classify(head: &[u8]) -> FormatHint {
    // JPEG: SOI followed by the first marker prefix.
    if head.len() >= 3 && head[0] == 0xFF && head[1] == 0xD8 && head[2] == 0xFF {
        return FormatHint::Jpeg;
    }
    // JPEG XL naked codestream signature.
    if head.len() >= 2 && head[0] == 0xFF && head[1] == 0x0A {
        return FormatHint::Jxl;
    }
    // JPEG XL container signature box.
    const JXL_CONTAINER: [u8; 12] = [
        0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
    ];
    if head.len() >= 12 && head[..12] == JXL_CONTAINER {
        return FormatHint::Jxl;
    }
    if head.len() >= 4
        && ((head[0] == b'I' && head[1] == b'I' && (head[2] == 42 || head[2] == 43))
            || (head[0] == b'M' && head[1] == b'M' && head[3] == 42))
    {
        return FormatHint::Tiff;
    }
    FormatHint::Unknown
}

/// Detects the format from content and reads the dimensions / channel layout.
pub fn inspect(path: &Path) -> Result<SourceInfo> {
    let (head, filled) = read_head(path)?;
    match classify(&head[..filled]) {
        FormatHint::Jpeg => {
            let (width, height) = jpeg::probe_dimensions(path)?;
            Ok(SourceInfo {
                kind: SourceKind::Jpeg,
                width,
                height,
            })
        }
        FormatHint::Jxl => {
            let meta = jxl::probe(path)?;
            Ok(SourceInfo {
                kind: SourceKind::Jxl {
                    has_alpha: meta.has_alpha,
                },
                width: meta.width,
                height: meta.height,
            })
        }
        FormatHint::Tiff => {
            bail!("TIFF files are not supported (GigaViewer supports JPEG and JPEG XL only)")
        }
        FormatHint::Unknown => {
            bail!("unsupported file format (GigaViewer supports JPEG and JPEG XL only)")
        }
    }
}

/// Decodes the source once, feeding full-resolution runs to `sink`.
pub fn decode_source(
    path: &Path,
    kind: SourceKind,
    sink: Arc<dyn RunSink>,
    control: Arc<JobControl>,
) -> Result<()> {
    match kind {
        SourceKind::Jpeg => jpeg::decode_streaming(path, sink, control),
        SourceKind::Jxl { has_alpha } => jxl::decode_streaming(path, has_alpha, sink, control),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_file(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "gigaviewer-format-{}-{nonce}-{name}",
            std::process::id()
        ));
        let mut file = File::create(&path).unwrap();
        file.write_all(bytes).unwrap();
        path
    }

    #[test]
    fn classifies_magic_headers() {
        assert!(matches!(
            classify(&[0xFF, 0xD8, 0xFF, 0xE0]),
            FormatHint::Jpeg
        ));
        assert!(matches!(classify(&[0xFF, 0x0A, 0x00]), FormatHint::Jxl));
        assert!(matches!(
            classify(&[0, 0, 0, 12, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A]),
            FormatHint::Jxl
        ));
        assert!(matches!(classify(&[b'I', b'I', 42, 0]), FormatHint::Tiff));
        assert!(matches!(classify(&[]), FormatHint::Unknown));
    }

    #[test]
    fn inspect_rejects_tiff_and_unknown() {
        let tiff = temp_file("t.tif", &[b'I', b'I', 42, 0, 8, 0, 0, 0]);
        let err = inspect(&tiff).unwrap_err().to_string();
        assert!(err.contains("TIFF"));
        let junk = temp_file("junk.bin", b"hello world");
        let err = inspect(&junk).unwrap_err().to_string();
        assert!(err.contains("unsupported"));
        let _ = std::fs::remove_file(tiff);
        let _ = std::fs::remove_file(junk);
    }
}
