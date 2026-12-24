# GigaViewer

A lightweight, GPU-composited Rust viewer for gigapixel **JPEG** and **JPEG XL**
images. It decodes only the resolution the window can show, renders visible
tiles first, and prefetches a guard band around the view.

- **Formats:** JPEG (`.jpg`, `.jpeg`) and JPEG XL (`.jxl`, `.jpegxl`) stills only.
  TIFF and every other format are intentionally unsupported.
- **Platforms:** Windows x64 (GNU toolchain, no MSVC) and Linux x64.
- **Rendering:** `wgpu` via `eframe`/`egui`; CPU decoding uses `zune-jpeg` and
  dynamically loaded `libjxl` 0.13.
- **Clean-slate launch:** start with no arguments to get an empty window that
  accepts dragged and dropped images.

## Features

- **Demand-driven tiles.** After the view settles, only missing tiles at the
  current display LOD are built. Changing the view cancels the running job.
- **Visible first, neighbors later.** A lower-priority job prefetches a 2D guard
  band around the viewport, ordered leading-side first in the recent pan direction.
- **Progressive feedback.** A live overview folded from incoming pixels covers
  unrendered areas; exact tiles replace it as they arrive, and zooming falls back
  to cached coarse ancestors.
- **Sparse persistent cache.** Only requested tiles and coarse pyramid levels are
  stored. Fine tiles use 4:4:4 JPEG at quality 93; coarse levels (≤ 24 MP) use raw
  RGB. An 8 GB LRU budget applies by default.
- **Bounded memory and a bottom HUD.** Windowed mode shows file facts, progress,
  cache stats and zoom in one bottom bar. `F11` gives a clean fullscreen view.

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
| `H` or `?` | Toggle help / diagnostics (with an image open; from fullscreen: exit and open help) |
| `Esc` | Close help, exit fullscreen, or close the error window |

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

Install Rust 1.95+, a C linker, `pkg-config`, Wayland client development files
and the X11/Wayland development packages needed by `winit` (for example
`libwayland-dev`, `libxkbcommon-dev`, `libxkbcommon-x11-dev`, `libx11-dev`,
`libxcb1-dev`), plus libjxl 0.13+ runtime libraries (`libjxl.so.0`,
`libjxl_threads.so.0`). Then:

```sh
./scripts/run-linux.sh /path/to/image.jxl
```

If libjxl is outside the loader path, set `GIGAVIEWER_LIBJXL=/path/to/libjxl.so.0`.

## CLI

```text
gigaviewer [OPTIONS] [IMAGE]
```

| Option | Meaning |
| --- | --- |
| `--cache-dir <DIR>` | Persistent cache directory (also `--cache-dir=DIR`) |
| `--cache-mb <MB>` | Cache budget; default `8192`, `0` = unlimited |
| `--rebuild` | Discard and rebuild the cache for this image |
| `--info` | Print format and dimensions, then exit |
| `--build-cache` | Headlessly build a complete cache, then exit |
| `-h`, `--help` / `-V`, `--version` | Help / version |

Environment variables:

- `GIGAVIEWER_CACHE_DIR`: override the cache root.
- `GIGAVIEWER_THREADS`: cap libjxl worker threads (default up to 64, explicit values up to 120).
- `GIGAVIEWER_LIBJXL_DIR` or `LIBJXL_DLL_DIR` (Windows): directory containing libjxl DLLs.
- `GIGAVIEWER_LIBJXL` (Linux): explicit path to `libjxl.so`.

Default cache root: `%LOCALAPPDATA%\gigaviewer\cache` on Windows,
`$XDG_CACHE_HOME/gigaviewer` or `~/.cache/gigaviewer` on Linux.

## How it works

- **Pyramid:** 256 px tiles at every level down to 1×1. The display level is
  `floor(-log2(zoom × pixels_per_point))`, so tile texels map to roughly 0.5–1
  physical screen pixels.
- **Demand jobs:** a viewport request becomes a batch of missing target tiles plus
  a full-resolution tile mask. Masked-out pixels are skipped before assembly,
  overview folding, encoding, or disk writes.
- **JPEG XL:** no ROI decode exists in libjxl, so a job scans from the top, skips
  pixels outside the mask in the multithreaded output callback, and stops once its
  targets are complete. Supported composition is still images made of
  non-overlapping `REPLACE` layers that cover the canvas.
- **Cache:** `index.bin` (fixed 16-byte slots) + append-only `tiles.dat` + an OS
  lock file. A second viewer process on the same image uses a private session
  directory instead of racing on shared files. Crashed or interrupted builds are
  detected from the index and resumed.

## Limitations

- JPEG XL animations, overlapping layers, and non-`REPLACE` blend modes are rejected.
- Alpha is composited over the viewer background (`#0b0c0f`); cache tiles are RGB.
- JPEG decoding is single-threaded SIMD; GPU decoding is not used.
- TIFF and chunked/directory-based image sets are out of scope.

## Development

```sh
cargo fmt --all -- --check
cargo test --locked --release
# On Linux:
cargo clippy --locked --all-targets -- -D warnings
```

On Windows, direct Cargo commands must target GNU Rust, for example
`cargo +stable-x86_64-pc-windows-gnu build --release --locked`.
Unit tests need no external images. See [CONTRIBUTING.md](CONTRIBUTING.md) for
the env-gated real-image demand-builder test. CI runs formatting, Clippy and
tests on Linux, a compile check on Rust 1.95, and Clippy plus tests natively on
the Windows GNU target.

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at
your option. Third-party components, bundled libjxl runtime notices, and the
MPL-2.0-derived `UserChoice` helper in `scripts/associate-windows.ps1` are
described in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
