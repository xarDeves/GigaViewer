# Contributing

Issues and pull requests are welcome. GigaViewer intentionally supports only
JPEG and JPEG XL still images in the current release; TIFF and
chunked/directory-based image sets are out of scope for now and are listed as
future work in the README.

## Development checks

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --release
```

On Windows, build GigaViewer with the GNU Rust toolchain, for example:

```powershell
rustup toolchain install stable-x86_64-pc-windows-gnu
cargo +stable-x86_64-pc-windows-gnu build --release --locked
cargo +stable-x86_64-pc-windows-gnu test --locked --release
```

MinGW-w64 GCC must be on `PATH`. Linux builds need `pkg-config`, Wayland
client and X11/Wayland development packages, plus libjxl 0.13.x at runtime
(the ABI is pinned to and checked against 0.13.x).

## Real-image tests

Unit tests do not require external images. To exercise the full streaming
pipeline on a real image (disk-cache build, completion, reopen and cache reuse):

```powershell
$env:GV_TEST_IMAGE = "D:\path\to\image.jxl"
$env:GIGAVIEWER_LIBJXL_DIR = "$PWD\runtime\windows-x64"   # Windows only
cargo +stable-x86_64-pc-windows-gnu test --locked --release real_image_pipeline_builds_and_reuses_cache -- --nocapture
```

The default RAM-only full build (the GUI's one-pass cache, several GB of RAM
for a gigapixel source) has its own gated test. Run it separately from the
other real-image tests because each test decodes the whole image:

```powershell
$env:GV_TEST_MEMORY_IMAGE = "D:\path\to\image.jxl"
$env:GIGAVIEWER_LIBJXL_DIR = "$PWD\runtime\windows-x64"   # Windows only
cargo +stable-x86_64-pc-windows-gnu test --locked --release real_image_pipeline_memory -- --nocapture
```

The on-demand sparse/chunked path has its own gated test (chunked file input,
direct LOD reduction, folded coarse fallbacks and bounded sparse cache). For
JPEG XL deep zooms it exercises the vendored `jxl-oxide` region decoder, which
reads only groups intersecting the requested region:

```powershell
$env:GV_TEST_IMAGE = "D:\path\to\image.jxl"
$env:GIGAVIEWER_LIBJXL_DIR = "$PWD\runtime\windows-x64"   # Windows only
# Optional: level and target tile tx,ty (default: center tile at level 0)
$env:GV_EXTREME_LEVEL = "4"
$env:GV_EXTREME_TILE = "3,1"
cargo +stable-x86_64-pc-windows-gnu test --locked --release real_image_extreme -- --nocapture
```

An additional JPEG XL viewport-region timing test requests an 8x5 tile view
(or `GV_EXTREME_COLS` x `GV_EXTREME_ROWS`) and can assert that the region path
was used and measure a second (warm `HfGlobal` cache) view:

```powershell
$env:GV_TEST_EXPECT_ROI = "1"
$env:GV_TEST_ROI_SECOND = "1"
cargo +stable-x86_64-pc-windows-gnu test --locked --release real_image_extreme_jxl_roi_viewport -- --nocapture
```

More gated real-image checks on JPEG XL files (keep `GV_TEST_IMAGE` and, on
Windows, `GIGAVIEWER_LIBJXL_DIR` set as above):

```powershell
# LF/DC-only preview + provisional tiles + refinement + rendered overview
$env:GV_TEST_FIT_PREVIEW = "1"
cargo +stable-x86_64-pc-windows-gnu test --locked --release real_image_extreme_jxl_fit_preview_refines -- --nocapture
# Retarget a coarse fallback streaming scan downward without restarting
$env:GV_TEST_JXL_RETARGET = "1"
$env:GV_EXTREME_LEVEL = "6"
cargo +stable-x86_64-pc-windows-gnu test --locked --release real_image_extreme_jxl_stream_retargets_coarse_rows -- --nocapture
# Cancellation checkpoint inside a large ROI render
$env:GV_TEST_CANCEL_ROI = "1"
cargo +stable-x86_64-pc-windows-gnu test --locked --release real_image_roi_cancellation_stops_render -- --nocapture
# LF/DC preview timing/dimensions (factor 2^GV_PREVIEW_FACTOR_LOG2)
$env:GV_PREVIEW_FACTOR_LOG2 = "4"
cargo +stable-x86_64-pc-windows-gnu test --locked --release real_image_lf_preview_renders -- --nocapture
# ROI tiles vs the libjxl streaming decoder (center viewport crosses layer seams)
$env:GV_TEST_ROI_PARITY = "1"
cargo +stable-x86_64-pc-windows-gnu test --locked --release real_image_roi_tiles_match_streaming -- --nocapture
```

The ROI parity test compares every requested tile byte-for-byte against the
libjxl streaming decoder; it asserts exact equality for images without alpha,
while for unassociated-alpha files it reports the small pixel differences
caused by skipping alpha in ROI mode.

On a baseline JPEG (with or without DRI restart markers), `GV_TEST_RETARGET=1`
tests extending a running scan (`real_image_extreme_stream_retargets_downward`),
and `GV_TEST_RETARGET_WAKE=1` tests waking a paused scan. Restart-marker JPEG ROI
is covered by generated fixtures in `decode::jpeg::tests` and
`extreme::tests::restart_jpeg_extreme_uses_roi_and_matches_streaming`; no
external JPEG is needed for those.

The vendored JPEG XL crates live in `vendor/`: `jxl-oxide` (pre-init ROI
builder, fused scaled RGB8 conversion, shared `HfGlobal` cache API, LF-preview
mode, cancellation predicate and opaque-RGB extra-channel skip), `jxl-frame`
(precomputed bitstream-order group filter, LF-only preview filter/`HfMetadata`
skip, O(1) tail/frame skipping, skipped-group errors), `jxl-render` (region
filter, `HfGlobal` cache, LF/DC-only renderer, cancellation checkpoints,
missing-extra-channel blending, reusable DCT lane scratch) and `jxl-coding`
(O(n log n) TOC permutation decoding). Keep local patches marked with
`GigaViewer patch` comments if updating them.

`real_image_scaled_roi_matches_full_resolution_box_average` (gated on
`GV_TEST_IMAGE`) independently verifies the fused scaled RGB conversion
against a full-resolution ROI decode for factors 2, 4, 8 and 16. Unit tests
also cover owned sparse-cache publishing/job tokens, provisional preview tile
refinement, overview preview installation and loader low-queue purging.

On Linux, use `cargo test --locked --release <filter> -- --nocapture` without the
`+stable-...` toolchain argument; no libjxl env var is needed when the runtime
library is installed normally. Where a test reads `GV_TEST_TIMEOUT` (seconds),
the default is 180 for most tests, 30 for the paused-scan wake test and 120
for the JXL coarse-retarget test; tests without that variable use their own
bounded deadlines. Gated tests return early (and appear as passed) when their
environment variables are unset, so check the captured output to confirm a
test actually ran. You can also run the headless full-cache builder directly:

```powershell
cargo +stable-x86_64-pc-windows-gnu run --locked --release -- --build-cache "D:\path\to\image.jxl"
```

Unit tests cover settings defaults, normalization and round-trips, in-memory
chunked cache storage, sparse LRU bounds/eviction and active-view protection,
cache quarantine/cleanup safety, atomic lock-free tile assembly (including
late-writer registration races), tile-loader priority/generation semantics,
direct LOD downsampling/accumulation (including edge tiles, u16/u32/u64 sum
tiers, multiple levels and folded coarse fallbacks), sparse request coverage
and visible-tile progress, JPEG XL region group filtering and viewport source
rectangles, streaming overview weighting/job isolation, chunked JPEG reader
boundaries and seeks, JXL input feeder EOF/truncation handling, session-only
disk cache purge on drop, and the persistent disk cache reopen path.

Do not commit test photographs, cache directories, downloaded DLLs, or build
output. By contributing you agree that your changes are licensed under
MIT OR Apache-2.0, except changes to `scripts/associate-windows.ps1`, which is
licensed under MPL-2.0 (see `LICENSE-MPL-2.0`).
