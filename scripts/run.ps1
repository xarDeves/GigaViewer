# Builds GigaViewer (release) with the Windows GNU Rust toolchain and launches it.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run.ps1 [IMAGE] [OPTIONS]
#
# Extra arguments are passed straight to gigaviewer (for example --rebuild,
# --cache-dir DIR). With no IMAGE an empty drag-and-drop window opens.
# Relative IMAGE / --cache-dir paths are resolved from your current directory.
#
# Requires Rust 1.95+ for x86_64-pc-windows-gnu and MinGW-w64 GCC on PATH. If
# GCC lives elsewhere, set GIGAVIEWER_MINGW_BIN to its bin directory.

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "windows-runtime.ps1")
$root = Split-Path -Parent $PSScriptRoot
$callerDir = (Get-Location).ProviderPath

function Add-PathEntry([string]$Dir) {
    if (-not $Dir -or -not (Test-Path -LiteralPath $Dir -PathType Container)) { return }
    $parts = $env:PATH -split [IO.Path]::PathSeparator
    if ($parts -notcontains $Dir) {
        $env:PATH = $Dir + [IO.Path]::PathSeparator + $env:PATH
    }
}

if ($env:CARGO_HOME) {
    Add-PathEntry (Join-Path $env:CARGO_HOME "bin")
} else {
    Add-PathEntry (Join-Path $env:USERPROFILE ".cargo\bin")
}
if ($env:GIGAVIEWER_MINGW_BIN) {
    $mingw = $env:GIGAVIEWER_MINGW_BIN
    if (-not [IO.Path]::IsPathRooted($mingw)) {
        $mingw = [IO.Path]::GetFullPath((Join-Path $callerDir $mingw))
    }
    if (-not (Test-Path -LiteralPath $mingw -PathType Container)) {
        throw "GIGAVIEWER_MINGW_BIN does not exist: $mingw"
    }
    Add-PathEntry $mingw
}

if (-not (Get-Command "cargo" -ErrorAction SilentlyContinue)) {
    throw "cargo was not found. Install Rust from https://rustup.rs and reopen your terminal."
}
if (-not (Get-Command "gcc" -ErrorAction SilentlyContinue)) {
    throw "MinGW-w64 GCC was not found on PATH. Install it (for example WinLibs) and add its bin directory to PATH, or set GIGAVIEWER_MINGW_BIN."
}

& (Join-Path $PSScriptRoot "setup-windows.ps1")
$exe = $null
Push-Location $root
try {
    # Probe from the repo directory so rust-toolchain.toml applies. Prefer the
    # active toolchain if it already targets windows-gnu; otherwise select the
    # GNU toolchain explicitly.
    $cargoPrefix = @()
    $hostLine = (& rustc -vV 2>$null | Select-String -Pattern "^host:").Line
    if ($hostLine -notmatch "windows-gnu") {
        $gnuToolchain = "stable-x86_64-pc-windows-gnu"
        if (-not (Get-Command "rustup" -ErrorAction SilentlyContinue)) {
            throw "Rust is not targeting windows-gnu and rustup was not found. Install Rust from https://rustup.rs, then run: rustup toolchain install stable-x86_64-pc-windows-gnu"
        }
        & rustup run $gnuToolchain rustc -vV *> $null
        if ($LASTEXITCODE -ne 0) {
            throw "The x86_64-pc-windows-gnu Rust toolchain is not installed. Run: rustup toolchain install stable-x86_64-pc-windows-gnu"
        }
        $cargoPrefix = @("+$gnuToolchain")
    }

    & cargo @cargoPrefix build --release --locked
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $runtimeDir = Join-Path $root "runtime\windows-x64"
    $outDir = Join-Path $root "target\release"
    Copy-GigaViewerRuntime -SourceDir $runtimeDir -DestinationDir $outDir
    $exe = Join-Path $outDir "gigaviewer.exe"
    if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
        throw "Build finished but $exe was not produced."
    }
} finally {
    Pop-Location
}

& $exe @args
exit $LASTEXITCODE
