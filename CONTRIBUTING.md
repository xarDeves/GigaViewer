# Contributing

Issues and pull requests are welcome. GigaViewer intentionally supports only
JPEG and JPEG XL still images; TIFF and other formats are out of scope.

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
client and X11/Wayland development packages, plus libjxl 0.13+ at runtime.

## Real-image builder test

Unit tests do not require external images. To exercise the demand builder on a
real image:

```powershell
$env:GV_TEST_IMAGE = "D:\images\pano.jxl"
# optional: level,tx0,ty0,tx1,ty1 (otherwise the coarsest 1-2 tile level)
$env:GV_TEST_TILES = "2,100,0,101,0"
# On Windows, point libjxl at the downloaded runtime when running the test binary:
$env:GIGAVIEWER_LIBJXL_DIR = "$PWD\runtime\windows-x64"
cargo test --release demand_job_creates_requested_tiles -- --nocapture
```

Do not commit test photographs, cache directories, downloaded DLLs, or build
output. By contributing you agree that your changes are licensed under
MIT OR Apache-2.0.
