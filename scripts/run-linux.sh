#!/bin/sh
# Builds GigaViewer on Linux and runs it.
# Requirements: Rust 1.95+, a C linker (gcc/clang), pkg-config, Wayland client
# development files (for example libwayland-dev) and X11/Wayland development
# packages needed by winit, plus libjxl 0.13.x runtime libraries
# (libjxl.so.0 + libjxl_threads.so.0). Set GIGAVIEWER_LIBJXL=/path/to/libjxl.so
# if libjxl is not in the dynamic linker search path.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
(cd "$root" && cargo build --release --locked)
exec "$root/target/release/gigaviewer" "$@"
