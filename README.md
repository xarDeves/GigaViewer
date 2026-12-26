# GigaViewer

A lightweight, GPU-composited Rust viewer for gigapixel **JPEG** and **JPEG XL**
images. By default it decodes each source once in a single pass into a full
tile cache held in RAM for the current image session, shows a live
low-resolution overview while decoding, and reads cached tiles directly for
instant navigation. Settings offer two loading paths: whole-image one-pass
pre-cache (default), and an on-demand sparse path for truly huge images with a
bounded RAM cache. On the sparse path JPEG XL deep zooms use region decoding
(only the groups intersecting the viewport are read and decoded), coarse JPEG XL
views appear quickly from an LF/DC-only preview while the full pass refines
them, JPEGs with restart markers can enter the scan at the nearest aligned
restart row, and streaming scans extend to newly exposed lower rows without
restarting. Disk caching is opt-in and retained after closing by default.

- **Formats:** JPEG (`.jpg`, `.jpeg`) and JPEG XL (`.jxl`, `.jpegxl`) stills only.
  TIFF and every other format are intentionally unsupported.
- **Platforms:** Windows x64 (GNU toolchain, no MSVC) and Linux x64.
- **Rendering:** `wgpu` via `eframe`/`egui`; CPU decoding uses `zune-jpeg`,
  dynamically loaded `libjxl` 0.13, and a vendored `jxl-oxide` fork for
  on-demand JPEG XL region decoding.
- **Clean-slate launch:** start with no arguments to get an empty window that
  accepts dragged and dropped images.

## Features

- **Whole-image pre-cache (default path).** The source is decoded once in a
  single pass on open and every tile is cached up front for the lowest-cost
  browsing. A live overview streams while decoding continues, and once the
  build finishes every zoom level loads straight from RAM. Missing visible
  tiles, their ancestors and folded intermediates jump ahead of background
  encoding as soon as the view changes.
- **On-demand sparse path for truly huge images.** When the view settles, the
  missing visible display-level LOD tiles are loaded into a bounded LRU sparse
  RAM cache (default 256 MB) first; same-row guard neighbors beside the
  viewport are accumulated from the same source scan but are published to the
  cache and folded only after every visible tile is complete (best-effort, with
  no protected cache budget). For
  **JPEG XL deep zooms**, the viewer memory-maps the file, parses the TOC and
  decodes **only the frame groups intersecting the requested region** with the
  vendored pure-Rust `jxl-oxide` decoder (no full-width row scan, no decoding
  rows outside the viewport). Multiple frames are composited only where they
  intersect the region; frames entirely outside the region have their bytes
  skipped without being parsed or copied. The packed-RGB conversion is fused
  with the box downsample for the display level, so a zoomed-out view never
  materialises a full-resolution RGB buffer or runs a second accumulation pass.
  Parsed per-frame `HfGlobal` tables are cached for the session so panning to
  another region skips the expensive global parse. Whole-frame/coarse JPEG XL
  requests (above the region size budget) first decode **only LF/DC groups**:
  pass groups, `HfGlobal`, full-resolution transforms and filters are skipped,
  and the 1/8-scale image is downsampled directly to the display level. On a
  7-gigapixel JPEG XL image the fit view appears in roughly 2 s as provisional
  tiles on a 16-core desktop (timings vary by machine; about 1/12 of the
  streaming wait), while the normal full pass keeps refining those tiles
  underneath and the UI re-uploads each refined tile automatically.
  Completed tiles are published in one batch per slab, fold into coarse
  fallback ancestors, and are then uploaded straight from the shared sparse
  cache on the next repaint. A running pass is kept if it already covers the
  current visible tiles. **Persistent streaming scans** for JPEG and fallback
  JPEG XL are retargeted in place: a downward pan that reaches rows not yet
  consumed (or a brief pause within 2 s before those rows were passed) extends
  the same decoder to additional lower tile rows instead of canceling and
  restarting from the source top, and the same job id stays active.
  **JPEGs containing DRI restart markers** can also enter the entropy stream at
  the nearest row-aligned restart boundary above the viewport and decode only
  the requested lower band; files without restart markers still stream
  top-to-bottom. A view change cancels an active pass when the display level
  changes, the new level cannot extend the scan, or the view overlaps it
  little; a high-overlap same-level pan lets the pass finish through the settle
  window so most tiles land in cache. Discrete jumps wait only ~45 ms before
  starting the next pass, continuous gestures coalesce for ~110 ms, and the
  coordinator joins any winding-down decoder before starting the replacement.
  It never builds a full-resolution tile pyramid or dense per-tile index; in
  addition to the sparse tile budget the session holds the small fixed overview
  (at most 1024 px on a side), transient accumulator buffers for visible tiles
  and their same-row guard neighbors (completed guard pixels wait in a small
  bounded queue until visible tiles finish), folded coarse fallback tiles and
  the parsed JPEG XL frame globals. On JPEG XL region-decoded views only
  visible tiles are decoded; neighbor tiles are never prefetched outside the
  viewport. Region and LF-preview decoding use transient working buffers
  proportional to the requested region. This path always ignores the disk cache
  toggle, and image dimensions are limited by the decoder and addressable tile
  math rather than full-image cache size. Streaming passes that still need rows
  from the source top show the scan percentage in the HUD; region-decoded jobs
  show `region decode` instead. On the sparse path, LF preview and ROI decoding
  may skip a plain unassociated alpha channel (`dim_shift=0`, no extra-channel
  upsampling) and draw that color as opaque RGB; the streaming fallback
  composites alpha over the background instead. Files with other extra-channel
  layouts (associated or downsampled alpha, CMYK black, spot colours, depth,
  etc.) fall back to streaming decoding. Use Whole image when alpha matters.
- **Instant navigation (cached tiles).** Once tiles are cached (the default
  whole-image path after its one-pass build, or previously visited tiles on the
  sparse path), pan and zoom load them straight from RAM without touching the
  source decoder. Tile loads already in flight always finish and are kept even
  if the view moves on. Coarse pyramid levels stay pinned in GPU memory, and
  when zooming out already-loaded finer-level tiles remain on screen underneath
  until the coarser exact tiles arrive, so visited places never drop back to
  the blurry overview. A low-priority guard band prefetches neighbors, ordered
  leading-side first in the recent pan direction.
- **Screen-matched detail.** The display LOD is rounded to the nearest pyramid
  level, so tiles are neither oversampled far beyond what the viewport can show
  nor heavily magnified; coarse ancestors cover zoom-ins immediately.
- **Progressive feedback.** The live overview covers unrendered areas; cached
  coarse ancestors fill in next, and exact tiles replace them as they arrive.
- **RAM-only cache by default.** The full tile cache lives in fixed-size
  in-memory chunks for the image session and is freed when the image closes; no
  cache files are written to disk. Enable **Use disk cache** in Settings to
  store tiles on disk instead (whole-image path).
- **Optional persistent disk cache.** Fine levels use 4:4:4 JPEG (quality 93 by
  default), coarse levels (≤ 24 MP) use raw RGB. Writes are batched through a
  writable index mapping. The default 8 GB budget is a cross-image LRU limit:
  old unlocked caches are pruned at open, while the image currently open keeps
  its cache until it closes and may temporarily exceed the budget. When disk
  caching is enabled, **Retain disk cache after closing** is on by default so a
  complete cache is reused on the next open; turn it off to make an image's
  disk cache session-only and purge it on close. Interrupted retained builds
  reuse already-cached tiles.
- **Settings panel and bottom HUD.** Press `S` (or click the bottom-bar hint) to
  configure the loading path, cache backend, disk budget/retention, sparse
  cache budget, JPEG cache quality, guard-band prefetching and JPEG XL worker
  threads. Windowed mode shows file facts, build progress, cache stats and zoom
  in one bottom bar; `F11` gives a clean fullscreen view.

## Controls

| Input | Action |
| --- | --- |
| Drag & drop an image | Open it, or replace the current image |
| Drag / arrow keys | Pan |
| Wheel / pinch | Zoom at pointer |
| Double-click | Toggle fit / 1:1 at pointer |
| `F` or `Home` | Fit to window |
| `1` or `0` | 100% (physical pixels) |
| `+` / `-` | Zoom steps |
| `F11` | Toggle clean fullscreen (no HUD, idle cursor hides) |
| `S` | Toggle the Settings panel (empty window or image open) |
| Click the bottom-right hint | Toggle Settings (windowed mode with an image open) |
| `H` or `?` | Toggle help / diagnostics (with an image open; from fullscreen: exit and open help) |
| `Esc` | Close Settings / help, exit fullscreen, or close the error window |

## Settings

Press `S` or click the bottom-right hint in windowed mode. Settings are saved in
`%LOCALAPPDATA%\gigaviewer\settings.conf` on Windows and
`$XDG_CONFIG_HOME/gigaviewer/settings.conf` (or
`~/.config/gigaviewer/settings.conf`) on Linux.

Defaults:

| Setting | Default | Notes |
| --- | --- | --- |
| Loading path | Whole image | **Whole image**: one-pass decode of the full source into a complete tile pyramid (fastest browsing). **On-demand sparse**: per-view JPEG XL region decoding (only intersecting groups), LF/DC preview + refinement for coarse JPEG XL, restart-marker band decoding for DRI JPEGs, and retargetable bounded streaming for fallback views. Visible display-level LOD tiles are protected, published and folded first; same-row guard neighbors are accumulated from the same scan and published best-effort only after every visible tile is complete. Includes the overview, folded coarse fallbacks and a bounded sparse RAM cache; no full-image cache or dense index, disk options ignored |
| Sparse cache budget (on-demand path) | 256 MB | Bounded LRU RAM tile cache for the sparse path (64-65536 MB); overview, active display-level accumulators and folded fallback tiles are separate working memory |
| Use disk cache | Off | RAM-only cache for the whole-image path; held in memory for the image session and freed on close, with no cache files written |
| Retain disk cache after closing | On | Applies when disk caching is enabled: image caches persist for reuse; off makes each image's disk cache session-only and deletes it on close |
| Disk cache budget | 8192 MB | `0` = unlimited; prunes unlocked older caches at open (the active image's cache is kept until it closes and can exceed this budget) |
| Cache JPEG quality | 93 | 4:4:4 fine tiles; a changed quality uses a separate cache directory |
| Prefetch guard band | On | Low-priority prefetch of nearby cached tiles |
| JPEG XL worker threads | 0 (auto) | Auto uses 75% of logical cores (max 64) for libjxl streaming and physical cores (max 64) for the pure-Rust region decoder; `GIGAVIEWER_THREADS` overrides both |

Changing loading path, storage mode, sparse budget or quality affects the next
open image; the panel offers **Reopen image now** to apply them to the current
image. **Clear unused disk caches** removes unlocked cache directories (an
active disk cache is kept until its image closes).

## Quick start

### Windows x64 (GNU toolchain)

Prerequisites: Rust 1.95+ for `x86_64-pc-windows-gnu` and MinGW-w64 GCC.

```powershell
rustup toolchain install stable-x86_64-pc-windows-gnu
# Install WinLibs MinGW-w64, add its bin folder to PATH, or set:
$env:GIGAVIEWER_MINGW_BIN = "C:\path\to\mingw64\bin"

scripts\run.cmd "D:\path\to\image.jxl"   # build, fetch libjxl if needed, launch
scripts\run.cmd                          # empty window ready for drag & drop
```

`scripts\setup-windows.ps1` downloads the official libjxl 0.13.0 DLLs into
`runtime\windows-x64` (SHA-256 verified); `run.ps1` copies the DLLs and their
license files next to `target\release\gigaviewer.exe`.

Optional file associations for `.jxl` and `.jpegxl`:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\associate-windows.ps1
```

This installs a per-user copy in `%LOCALAPPDATA%\Programs\GigaViewer` and
registers GigaViewer under "Open with" and the per-user extension class. If an
existing `UserChoice` default must be replaced (for example another viewer
already owns `.jxl`), add `-SetDefault`:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\associate-windows.ps1 -SetDefault
```

`-SetDefault` rewrites Explorer's undocumented per-user `UserChoice` hash so
GigaViewer becomes the explicit default. Windows updates may reset that; pick
GigaViewer once under Settings → Default apps if needed. `-Remove` removes the
registry associations (including GigaViewer's `UserChoice`) and leaves the
installed files in place.

### Linux x64

Install Rust 1.95+, a C linker, `pkg-config`, the Wayland/X11 development
packages needed by `winit` (`libx11-dev libxcb1-dev libxcb-render0-dev
libxcb-shape0-dev libxcb-xfixes0-dev libxkbcommon-dev libxkbcommon-x11-dev
libwayland-dev libxrandr-dev libxi-dev libxcursor-dev` on Debian/Ubuntu), plus
libjxl **0.13.x** runtime libraries (`libjxl.so.0`, `libjxl_threads.so.0`).
The FFI layout is pinned to and verified against libjxl 0.13.x; other versions
are rejected with a clear error. If your distribution does not package 0.13.x,
build libjxl from its v0.13.x source and point `GIGAVIEWER_LIBJXL` at it. Then:

```sh
./scripts/run-linux.sh /path/to/image.jxl
```

If libjxl is outside the loader path, set `GIGAVIEWER_LIBJXL=/path/to/libjxl.so.0.13`.

Optional file association for JPEG XL (`.jxl` and `.jpegxl`):

```sh
./scripts/associate-linux.sh
```

This installs a per-user `gigaviewer.desktop` entry and makes GigaViewer the
default handler for `image/jxl` with `xdg-mime` (or `gio`). It uses
`gigaviewer` from `PATH` if present, otherwise `target/release/gigaviewer`; set
`GIGAVIEWER_BIN=/path/to/gigaviewer` to override. `--remove` removes the entry
and default again.

## CLI

```text
gigaviewer [OPTIONS] [IMAGE]
```

| Option | Meaning |
| --- | --- |
| `--cache-dir <DIR>` | Cache root (also `--cache-dir=DIR`); used when disk caching is enabled and by `--build-cache` |
| `--cache-mb <MB>` | Override the disk cache pruning budget; default from Settings (`8192`), `0` = unlimited |
| `--rebuild` | Discard and rebuild the initial image's persistent disk cache (requires disk caching enabled; use `--build-cache` to rebuild headlessly) |
| `--info` | Print format and dimensions, then exit |
| `--build-cache` | Headlessly build a complete persistent disk cache, then exit |
| `-h`, `--help` / `-V`, `--version` | Help / version |

Environment variables:

- `GIGAVIEWER_CACHE_DIR`: override the disk cache root.
- `GIGAVIEWER_SETTINGS_FILE`: override the settings file path.
- `GIGAVIEWER_THREADS`: override JPEG XL worker threads for both libjxl streaming and the pure-Rust region decoder (0 = automatic, explicit values up to 120).
- `GIGAVIEWER_LIBJXL_DIR` or `LIBJXL_DLL_DIR` (Windows): directory containing libjxl DLLs.
- `GIGAVIEWER_LIBJXL` (Linux): explicit path to `libjxl.so`.

Default cache root: `%LOCALAPPDATA%\gigaviewer\cache` on Windows,
`$XDG_CACHE_HOME/gigaviewer` or `~/.cache/gigaviewer` on Linux.

## How it works

- **Pyramid:** 256 px tiles at every level down to 1×1. The display level
  rounds `-log2(zoom × pixels_per_point)` to the nearest level, so tile texels
  map to roughly 0.71–1.41 physical screen pixels.
- **Pipeline (whole-image path, default):** the decoder assembles
  full-resolution tiles in one pass. A coordinator folds the live overview and
  feeds a parallel coarse-pyramid folder whose raw levels are persisted
  immediately, while JPEG workers encode fine levels with viewport tiles moved
  to the front of the queue. Reusable payload buffers feed a batching cache
  writer; background workers run at below-normal priority so decoding and live
  preview keep the CPU.
- **On-demand sparse path (JPEG / large JPEG XL):** the source is decoded
  through bounded 4 MiB input windows and each pixel run is reduced directly
  into the display-level LOD accumulators for the visible viewport rows plus
  same-row guard neighbors beside the viewport, and into the live overview.
  Visible tiles come first: only they are protected in the cache budget,
  published as they finish, and folded first. Completed guard neighbors are
  held in a small bounded pending queue until every visible tile is done, then
  published and folded best-effort (a cache budget that is already full of
  visible tiles simply drops them). For JPEG and streaming LOD accumulation,
  levels 1–4 unweighted sums use `u16`, levels 5–12 use `u32`, and coarser
  levels use `u64`, with exact final box averaging; level 0 copies RGB rows
  directly into tile buffers. Completed visible tiles are moved into the
  bounded LRU sparse RAM cache without an extra payload copy (indexed heap
  eviction, no dense slot array, no disk) and are folded into coarser fallback
  tiles where sibling groups are complete. Progress counts only visible tiles,
  and is reported before best-effort ancestor folding runs. A streaming pass
  pauses once the visible tiles are complete, keeps the decoder alive briefly
  (2 s linger), and **retargets the
  same scan** to additional lower tile rows when a downward pan or nearby view
  requests them; tiles whose source rows were already delivered cannot be added
  this way, so such jumps fall back to a fresh job. A view change cancels an
  active pass when the level changes, retargeting is not possible, and overlap
  is low; discrete jumps wait ~45 ms before starting the next pass and
  continuous gestures use ~110 ms coalescing. The coordinator joins a
  winding-down decoder before starting a replacement, so two decodes never
  contend.
- **JPEG XL region decoding (sparse path):** for requests whose visible source
  area is within 512 MP and does not cover most of the image, the sparse
  builder computes the bounding source rectangle of the missing visible tiles
  (guard tiles are deliberately excluded) and calls the pure-Rust `jxl-oxide`
  decoder for that region whenever its predicted cost (visible source pixels
  plus per-region setup) beats a full-width libjxl scan down to the viewport
  bottom. The ROI path accepts non-animated, non-subsampled VarDCT stills made
  of non-overlapping canvas-covering `REPLACE` layers with no noise, patches or
  splines (modular frames, other blend modes and other layouts fall back to
  streaming). Each intersecting layer is rendered in its own rectangle; when a
  region crosses a layer seam the intersecting layers are composed at full
  region resolution before box downsampling. Viewports larger than 48 MP are split into tile-aligned regions
  (full-width row bands when possible, otherwise a 2D row/column grid) so
  transient decoder memory stays bounded and finished regions publish their
  tiles while the next region decodes. The ROI filter is installed before the
  image header is finalized, so TOC and group
  bytes outside the region are never allocated or copied even when they arrive
  with the header. The vendored crates (`vendor/jxl-oxide`,
  `vendor/jxl-frame`, `vendor/jxl-render`, `vendor/jxl-coding`) were patched to:
  - pre-filter frame groups before feeding (a TOC keep mask in bitstream order,
    O(1) tail skipping once the last kept group arrived, and whole-frame
    skipping for frames outside the region),
  - decode only LF groups and pass groups intersecting the padded/aligned
    region (with the standard Gabor/EPF/adaptive-LF halo), and fail loudly
    instead of silently treating a deliberately skipped group as partial data,
  - skip a plain unassociated alpha channel (`dim_shift=0`, unit extra-channel
    upsampling) so color decoding does not allocate full-frame modular alpha
    grids (see Limitations); all other extra-channel layouts fall back before
    rendering,
  - fuse the packed-RGB8 conversion with box downsampling to the display level
    (no full-resolution RGB buffer or second accumulation pass), parallelised
    on the shared Rayon pool, with compile-time block specialisation for common
    power-of-two factors and reused per-thread SIMD DCT scratch buffers,
  - poll a cooperative cancellation predicate inside LF/pass-group loading,
    per-pass-group decode, per-group dequant/transform, Gabor/EPF rows and
    colour conversion, so a superseded large region aborts promptly instead of
    finishing its current region,
  - support an **LF/DC-only preview mode** that keeps only LF groups, skips
    `HfGlobal`, pass groups and `HfMetadata`, and renders the 1/8-scale image
    directly without full-resolution transforms or filters,
  - use an O(n log n) TOC permutation decoder, cache parsed `HfGlobal` tables
    per frame across jobs, and run the decoder on a physical-core thread pool
    so SMT contention does not slow the memory-heavy filter and transform
    stages.
  Coarse/whole-image JPEG XL requests first publish provisional tiles from the
  LF/DC-only preview (roughly 2 s for the fit view of a 7 GP image on a
  16-core desktop) and then start the normal libjxl streaming pass; final tiles
  replace provisional payloads in place and the UI re-uploads refined GPU
  textures automatically, including after a cancelled or evicted preview.
  Unsupported layouts (animations, modular frames, noise/patches/splines,
  non-`REPLACE` blends, other extra-channel layouts), previews that would
  exceed the 256 MiB output or 4 GiB working-set limits, and very large images
  skip the preview and use streaming. Any streaming fallback remains
  retargetable as above. A region job never
  scans rows outside the requested viewport/guard rectangle; its tiles are
  published when the region render finishes, and the HUD shows `region decode`
  instead of a row-scan percentage. Scaled tiles are extracted and published in
  one owned batch, and the UI uploads sparse cache hits directly (up to 64
  nearest tiles per frame) instead of waiting on the loader worker queue.
- **JPEG restart-marker ROI (sparse path):** when a JPEG has DRI/RST restart
  markers and a suitable single baseline scan, the sparse builder locates the
  nearest aligned restart interval at least one MCU row above the viewport and
  feeds zune-jpeg a grafted stream that joins the original headers to the
  entropy bytes after that RST marker. Only the full-width rows from that
  boundary to the viewport bottom are decoded; earlier rows are skipped without
  Huffman decoding. When the band reaches the image bottom the SOF virtual
  height is shortened to the band so zune's last-row chroma flush matches a
  full decode; generated fixtures verify exact pixel equality with the full
  scan across 4:4:4, 4:2:2, 4:4:0 and 4:2:0 samplings, multiple restart
  intervals and bottom-edge tiles. JPEGs without DRI markers, progressive or
  multi-scan files fall back to ordinary streaming.
- **JPEG XL whole-image path:** decoded in one streaming pass into a read-only
  file mapping (no input copying and no chunked input feeding) with pixels
  assembled directly into tiles by libjxl's multithreaded output callback.
  Supported composition is still images made of non-overlapping `REPLACE`
  layers that cover the canvas.
- **Cache:** the default in-memory backend stores encoded/raw payloads in
  fixed-size chunks with the same 16-byte index slots as disk, and creates no
  directories or files. The sparse backend is an LRU map with no dense
  index at all. The optional disk backend uses a writable memory-mapped
  `index.bin` plus an append-only `tiles.dat` and an OS lock file. Session-only
  disk caches live in `~session-...` directories and are deleted when the image
  closes; retained caches are reused and interrupted builds are resumed by
  filling only missing slots. A second viewer process on the same image uses a
  private session directory instead of racing on shared files.

## Limitations

- JPEG XL animations, overlapping layers, and non-`REPLACE` blend modes are rejected.
- Alpha is composited over the viewer background (`#0b0c0f`); cache tiles are RGB.
  On the sparse path JPEG XL region decoding skips unassociated alpha, so
  transparent JPEG XL content is drawn as opaque RGB; use Whole image when
  alpha matters (the whole-image path composites alpha correctly). Files with
  associated alpha, CMYK black, spot colour, depth or other extra-channel
  layouts automatically fall back from ROI decoding to the streaming decoder.
- JPEG decoding is single-threaded SIMD; GPU decoding is not used. On the sparse
  path JPEGs **without** restart markers (such as a 240 MP baseline JPEG) still
  stream from row 0, so the first jump to a distant lower viewport waits for
  the scan to reach those rows; subsequent downward pans extend the same scan
  instead of restarting. JPEGs with DRI markers skip earlier MCU rows as
  described above. Progressive JPEGs require full-image coefficient buffers in
  the decoder and are therefore rejected on the sparse path with a clear error;
  use Whole image mode for progressive JPEGs.
- JPEG XL region decoding is limited to visible viewports up to 512 MP of
  source pixels (48 MP per region, to bound transient decoder memory) whose
  predicted region decode is faster than a streaming scan. Whole-image/very
  coarse views (for example a 7 GP image at fit zoom) show an LF/DC-only
  preview first (1/8 resolution, no HF detail) while the exact pass streams and
  refines underneath; the pure-Rust region decoder is much slower per source
  pixel than libjxl, so using it for the whole image would take far longer than
  the streaming pass. The LF preview is only used for simple unrotated XYB
  VarDCT `REPLACE` stills without patches/splines/noise and within the 256 MiB
  output / 4 GiB transient working-set limits; other layouts skip straight to
  streaming. Region (ROI) decoding additionally rejects non-covering or
  overlapping layers, modular frames, and non-`REPLACE` blends. A viewport
  crossing a seam between composite layers is composed correctly.
- Unassociated alpha (`dim_shift=0`) is skipped by LF preview/ROI and shown
  opaque there; streaming final tiles composite alpha over the background.
- Source images are memory-mapped read-only during decoding. Do not truncate or
  overwrite an image file while it is being decoded; on Windows, whole-image
  JXL decodes also keep the mapping alive briefly after closing/replacing the
  view while libjxl finishes its in-flight decode.
- The UI uses egui's bundled fonts (Latin, Greek, Cyrillic and emoji
  coverage); filenames in other scripts may show missing glyphs even though
  those files still open and decode normally.
## Future work

- TIFF and chunked/directory-based image sets are out of scope for the current
  release and are the main candidates for future format and input support.

## Development

```sh
cargo fmt --all -- --check
cargo test --locked --release
cargo clippy --locked --all-targets -- -D warnings            # Linux
cargo +stable-x86_64-pc-windows-gnu clippy --locked --all-targets -- -D warnings  # Windows GNU
```

On Windows, direct Cargo commands must target GNU Rust, for example
`cargo +stable-x86_64-pc-windows-gnu build --release --locked`.
Unit tests need no external images or libjxl runtime. The real-image tests are
env-gated and report as passed without exercising decoding when their
`GV_TEST_*` variables are unset; see [CONTRIBUTING.md](CONTRIBUTING.md) for how
to run them.
CI runs formatting, Clippy and unit tests on Linux, a Rust 1.95.0 compile check
(`cargo +1.95.0 check`), and Clippy plus tests on the Windows GNU target.

## License

GigaViewer is licensed under either of [MIT](LICENSE-MIT) or
[Apache-2.0](LICENSE-APACHE), at your option. Complete third-party Rust
dependency notices are in
[`licenses/THIRD_PARTY_NOTICES.txt`](licenses/THIRD_PARTY_NOTICES.txt). The
Windows association script
`scripts/associate-windows.ps1` is a separate MPL-2.0-licensed file (see
[LICENSE-MPL-2.0](LICENSE-MPL-2.0)) because its embedded `UserChoice` helper is
derived from Mozilla's `WindowsUserChoice.cpp`. Third-party components and
bundled libjxl runtime notices are described in
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
