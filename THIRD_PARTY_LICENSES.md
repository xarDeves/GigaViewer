# Third-party notices

GigaViewer is licensed under MIT OR Apache-2.0 (see `LICENSE-MIT` and
`LICENSE-APACHE`). It depends on the following open-source projects.

## Rust dependencies

Versions are pinned in `Cargo.lock`. A complete generated notice bundle for
the Cargo.lock-resolved crates.io dependency graph is included at
[`licenses/THIRD_PARTY_NOTICES.txt`](licenses/THIRD_PARTY_NOTICES.txt): it
lists all 423 registry packages with their license expressions and authors,
reproduces every license file shipped in those packages (deduplicated by
content), and supplies standard license texts for the 64 packages whose
published archives do not bundle a license file. The Windows install script
copies this bundle and `licenses/third_party/` next to the executable. Direct
dependencies:

| Crate | License |
| --- | --- |
| `anyhow` | MIT OR Apache-2.0 |
| `crossbeam-channel` | MIT OR Apache-2.0 |
| `eframe` / `egui` / `epaint` / `wgpu` and their crates | MIT OR Apache-2.0 |
| `jpeg-encoder` | (MIT OR Apache-2.0) AND IJG |
| `jxl-oxide` (vendored fork of 0.12.6) | MIT OR Apache-2.0 |
| `libloading` | ISC |
| `memmap2` | MIT OR Apache-2.0 |
| `num_cpus` | MIT OR Apache-2.0 |
| `rayon` | MIT OR Apache-2.0 |
| `zune-jpeg` | MIT OR Apache-2.0 OR Zlib |

Transitive dependencies use permissive licenses including MIT, Apache-2.0,
BSD-2-Clause, BSD-3-Clause, ISC, Zlib, BSL-1.0, Unicode-3.0, 0BSD, Unlicense,
and Apache-2.0 WITH LLVM-exception. A few crates offer a permissive option
alongside GPL/LGPL (`r-efi`, `self_cell`); GigaViewer relies on the
MIT/Apache-2.0 options. The default egui fonts (`epaint_default_fonts`) include
fonts under the SIL Open Font License 1.1, Ubuntu Font License 1.0, Apache-2.0
and MIT; their texts are bundled in `licenses/third_party/` along with the IJG
license used by `jpeg-encoder`.

## Vendored JPEG XL region-decoding crates

To decode only the JPEG XL groups intersecting a requested viewport, GigaViewer
vendors locally modified copies of four MIT OR Apache-2.0 crates (originally
by Wonwoo Choi and the jxl-oxide contributors):

- `vendor/jxl-oxide` 0.12.6 (pre-init ROI builder, fused packed-RGB8 scaled
  conversion, shared `HfGlobal` cache plumbing, region-decoded extra-channel
  skip)
- `vendor/jxl-frame` 0.13.3 (precomputed bitstream-order group mask, O(1)
  tail/whole-frame skipping, skipped-group errors, extra-channel skip for
  region decoding)
- `vendor/jxl-render` 0.12.4 (region filter setup/refresh, shared `HfGlobal`
  cache, missing-extra-channel blending guards)
- `vendor/jxl-coding` 1.0.1 (O(n log n) TOC permutation decoding)

Each vendored crate keeps its original `LICENSE-MIT`, `LICENSE-APACHE` and
copyright notices. The unmodified transitive crates (`jxl-bitstream`,
`jxl-color`, `jxl-grid`, `jxl-image`, `jxl-jbr`, `jxl-modular`,
`jxl-oxide-common`, `jxl-threadpool`, `jxl-vardct`) are MIT OR Apache-2.0 as
well and are resolved from crates.io as recorded in `Cargo.lock`.

## libjxl

On Windows, `scripts/setup-windows.ps1` downloads the official libjxl 0.13.0
release (`jxl-x64-windows.7z`, SHA-256 verified) and places these shared
libraries in `runtime/windows-x64`:

`jxl.dll`, `jxl_threads.dll`, `jxl_cms.dll`, `brotlienc.dll`, `brotlidec.dll`,
`brotlicommon.dll`

The release archive also contains brotli, giflib, highway, libjpeg-turbo,
libpng, libwebp, sjpeg, skcms and zlib components. Their license notices are
copied alongside the DLLs in `runtime/windows-x64/licenses/` and are bundled
next to the executable by the run and install scripts. On Linux, libjxl is
loaded from the system's runtime packages (`libjxl` 0.13.x).

libjxl is distributed under the BSD 3-Clause License:

```text
Copyright (c) the JPEG XL Project Authors. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Windows UserChoice helper

The `UserChoice` hash routine embedded in `scripts/associate-windows.ps1` is a
C# implementation derived from Mozilla's `WindowsUserChoice.cpp`
(https://github.com/mozilla-firefox/firefox/blob/main/browser/components/shell/WindowsUserChoice.cpp,
Copyright Mozilla Foundation and contributors, MPL-2.0) and community
documentation of the undocumented Windows per-user file association format.
The entire `scripts/associate-windows.ps1` file is licensed under MPL-2.0; the
full license text is included in [`LICENSE-MPL-2.0`](LICENSE-MPL-2.0). The rest
of GigaViewer remains MIT OR Apache-2.0.
