# Third-party notices

GigaViewer is licensed under MIT OR Apache-2.0 (see `LICENSE-MIT` and
`LICENSE-APACHE`). It depends on the following open-source projects.

## Rust dependencies

Versions are pinned in `Cargo.lock`; the full license text of each crate is
included in its crate package. Direct dependencies:

| Crate | License |
| --- | --- |
| `anyhow` | MIT OR Apache-2.0 |
| `crossbeam-channel` | MIT OR Apache-2.0 |
| `eframe` / `egui` / `epaint` / `wgpu` and their crates | MIT OR Apache-2.0 |
| `jpeg-encoder` | (MIT OR Apache-2.0) AND IJG |
| `libloading` | ISC |
| `memmap2` | MIT OR Apache-2.0 |
| `zune-jpeg` | MIT OR Apache-2.0 OR Zlib |

Transitive dependencies use permissive licenses including MIT, Apache-2.0,
BSD-2-Clause, BSD-3-Clause, ISC, Zlib, BSL-1.0, Unicode-3.0, and 0BSD. The
default egui fonts (`epaint_default_fonts`) also include fonts under the SIL
Open Font License 1.1 and the Ubuntu Font License 1.0.

## libjxl

On Windows, `scripts/setup-windows.ps1` downloads the official libjxl 0.13.0
release (`jxl-x64-windows.7z`, SHA-256 verified) and places these shared
libraries in `runtime/windows-x64`:

`jxl.dll`, `jxl_threads.dll`, `jxl_cms.dll`, `brotlienc.dll`, `brotlidec.dll`,
`brotlicommon.dll`

The release's license notices are copied alongside them in
`runtime/windows-x64/licenses/` and are bundled next to the executable by the
run and install scripts. On Linux, libjxl is loaded from the system's runtime
packages.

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

The `UserChoice` hash routine in `scripts/associate-windows.ps1` is a C#
implementation derived from Mozilla's `WindowsUserChoice.cpp` (MPL-2.0,
https://mozilla.org/MPL/2.0/) and community documentation of the undocumented
Windows per-user file association format. The script file itself is available
under MPL-2.0; the rest of GigaViewer remains MIT OR Apache-2.0.
