# Vendored JPEG XL crates

These are locally modified copies of four crates from the
[jxl-oxide](https://github.com/tirr-c/jxl-oxide) project, taken from their
crates.io packages and licensed under MIT OR Apache-2.0. Each crate keeps its
upstream `LICENSE-MIT`, `LICENSE-APACHE`, `README.md`, and package files
(`Cargo.toml.orig`; nested `Cargo.lock` files are upstream artifacts and are
ignored—the repository root `Cargo.lock` is authoritative).

| Directory | Upstream version | Main GigaViewer changes |
| --- | --- | --- |
| `jxl-oxide` | 0.12.6 | Pre-init ROI builder, LF-preview mode, cooperative cancellation predicate, shared `HfGlobal` cache plumbing, fused packed-RGB8 scaled conversion with power-of-two specializations, opaque-RGB extra-channel skip, optional direct `rayon` dependency for scaled RGB parallelism. |
| `jxl-frame` | 0.13.3 | Precomputed bitstream-order group keep mask, O(1) tail skipping and whole-frame skipping, skipped-group errors, LF-only preview group filter and `HfMetadata` skip, extra-channel skip for ROI decoding. |
| `jxl-render` | 0.12.4 | Region group filter, shared `HfGlobal` cache, LF/DC-only preview renderer, cancellation checks in modular/VarDCT/LF/pass/transform/Gabor/EPF paths, in-place postprocess reuse, missing-extra-channel blending guards, thread-local x86_64 DCT lane scratch. |
| `jxl-coding` | 1.0.1 | O(n log n) TOC permutation decoding with a Fenwick tree. |

Local changes are marked with `GigaViewer patch` comments in the source files.
The unmodified transitive `jxl-*` crates (`jxl-bitstream`, `jxl-color`,
`jxl-grid`, `jxl-image`, `jxl-jbr`, `jxl-modular`, `jxl-oxide-common`,
`jxl-threadpool`, `jxl-vardct`) resolve from crates.io as recorded in the root
`Cargo.lock`.
