# Shared helpers for Windows launcher / association scripts.
# Dot-source this file; do not run it directly.

$script:GigaViewerRuntimeDlls = @(
    "jxl.dll",
    "jxl_threads.dll",
    "jxl_cms.dll",
    "brotlienc.dll",
    "brotlidec.dll",
    "brotlicommon.dll"
)

# SHA-256 of each DLL from the pinned official libjxl 0.13.0 archive.
$script:GigaViewerRuntimeSha256 = @{
    "jxl.dll" = "ABCC2145CB3838E753EFD9748174868773E6102AE010AE8A408C9DB101BD7C6A"
    "jxl_threads.dll" = "9D82803B23EC66415677E08EE86E915F4557777ED20DFFD11C348376F8D94E3C"
    "jxl_cms.dll" = "11320FB72D524A40D26A9612012175F0B846759CB071ED1B0EC5C44A48D328A1"
    "brotlienc.dll" = "D393E6756488E0D1A71DE8E66E6885C08515C7FF1E92B2014B847AE260AB14BF"
    "brotlidec.dll" = "E690802F3F9B25626B0460AB0629702E7FE26920413D00399D290D4A13DD6919"
    "brotlicommon.dll" = "2F302085531B2B35695CE265D2809E1E5C3864C629F0D88FE7A01F1CB35EBE09"
}

# Returns true if $Dir contains the complete expected libjxl 0.13.0 runtime.
function Test-GigaViewerRuntime {
    param([Parameter(Mandatory = $true)][string]$Dir)

    foreach ($name in $script:GigaViewerRuntimeDlls) {
        $path = Join-Path $Dir $name
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return $false }
        if ((Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash -ne $script:GigaViewerRuntimeSha256[$name]) {
            return $false
        }
    }
    return (Test-Path -LiteralPath (Join-Path $Dir "licenses\LICENSE.libjxl") -PathType Leaf)
}

# Copies the libjxl runtime DLLs and their license notices next to an exe.
function Copy-GigaViewerRuntime {
    param(
        [Parameter(Mandatory = $true)][string]$SourceDir,
        [Parameter(Mandatory = $true)][string]$DestinationDir,
        [string]$LicenseDir = ""
    )

    if (-not $LicenseDir) { $LicenseDir = Join-Path $SourceDir "licenses" }
    foreach ($name in $script:GigaViewerRuntimeDlls) {
        $src = Join-Path $SourceDir $name
        if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
            throw "Missing libjxl runtime file: $src. Run scripts\setup-windows.ps1 first."
        }
        if ((Get-FileHash -Algorithm SHA256 -LiteralPath $src).Hash -ne $script:GigaViewerRuntimeSha256[$name]) {
            throw "Unexpected checksum for $src. Re-run scripts\setup-windows.ps1 -Force to repair the libjxl 0.13.0 runtime."
        }
    }
    if (-not (Test-Path -LiteralPath $LicenseDir -PathType Container)) {
        throw "Missing libjxl license directory: $LicenseDir. Re-run scripts\setup-windows.ps1."
    }

    New-Item -ItemType Directory -Force -Path $DestinationDir | Out-Null
    foreach ($name in $script:GigaViewerRuntimeDlls) {
        Copy-Item -LiteralPath (Join-Path $SourceDir $name) -Destination (Join-Path $DestinationDir $name) -Force
    }
    $destLicenses = Join-Path $DestinationDir "licenses"
    New-Item -ItemType Directory -Force -Path $destLicenses | Out-Null
    Copy-Item -Path (Join-Path $LicenseDir "*") -Destination $destLicenses -Recurse -Force
}
