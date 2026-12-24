# Downloads the official libjxl 0.13.0 Windows x64 shared libraries into
# runtime\windows-x64\ so GigaViewer can decode JPEG XL images on Windows.
# Every downloaded file is SHA-256 verified before it is used.
#
# Usage:  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\setup-windows.ps1 [-Force]

param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "windows-runtime.ps1")

$root = Split-Path -Parent $PSScriptRoot
$dest = Join-Path $root "runtime\windows-x64"
$cache = Join-Path $root ".cache\libjxl"

$version = "0.13.0"
$archiveName = "jxl-x64-windows.7z"
$archiveUrl = "https://github.com/libjxl/libjxl/releases/download/v$version/$archiveName"
$archiveSha256 = "E5BE5A7C4E187C1C6F7E3CA656DD79CA6895658B159C45565F00AE0465DE1126"
$sevenZiprUrl = "https://github.com/ip7z/7zip/releases/download/26.06/7zr.exe"
$sevenZiprSha256 = "E80DB2DAD715A6C5ADABE292D31ED54E11F4E9B99CA349827B50573B175891BC"

function Test-RuntimeInstalled {
    return (Test-GigaViewerRuntime -Dir $dest)
}

if (-not $Force -and (Test-RuntimeInstalled)) {
    Write-Host "libjxl $version runtime already present in $dest (use -Force to replace)"
    return
}

function Get-Sha256([string]$Path) {
    return (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash
}

function Get-VerifiedFile {
    param(
        [Parameter(Mandatory = $true)][string]$Uri,
        [Parameter(Mandatory = $true)][string]$OutFile,
        [Parameter(Mandatory = $true)][string]$Sha256,
        [Parameter(Mandatory = $true)][string]$Label
    )

    if (Test-Path -LiteralPath $OutFile -PathType Leaf) {
        if ((Get-Sha256 $OutFile) -eq $Sha256) {
            return
        }
        Write-Host "Discarding cached $Label with an unexpected checksum"
        Remove-Item -LiteralPath $OutFile -Force
    }

    $partial = "$OutFile.download"
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        try {
            Write-Host "Downloading $Label from $Uri"
            if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial -Force }
            Invoke-WebRequest -Uri $Uri -OutFile $partial -UseBasicParsing -TimeoutSec 300
            $actual = Get-Sha256 $partial
            if ($actual -ne $Sha256) {
                throw "SHA-256 mismatch for $Label`n  expected $Sha256`n  actual   $actual"
            }
            Move-Item -LiteralPath $partial -Destination $OutFile -Force
            return
        } catch {
            if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue }
            if ($attempt -eq 3) { throw }
            Start-Sleep -Seconds 2
        }
    }
}

function Find-SevenZip {
    $cmd = Get-Command "7z.exe" -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($candidate in @(
            "C:\Program Files\7-Zip\7z.exe",
            "C:\Program Files (x86)\7-Zip\7z.exe",
            (Join-Path $env:LOCALAPPDATA "Programs\7-Zip\7z.exe")
        )) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
    }
    return $null
}

New-Item -ItemType Directory -Force -Path $cache | Out-Null
$archive = Join-Path $cache $archiveName
Get-VerifiedFile -Uri $archiveUrl -OutFile $archive -Sha256 $archiveSha256 -Label "$archiveName (libjxl $version)"

$sevenZip = Find-SevenZip
if (-not $sevenZip) {
    $sevenZip = Join-Path $cache "7zr.exe"
    Get-VerifiedFile -Uri $sevenZiprUrl -OutFile $sevenZip -Sha256 $sevenZiprSha256 -Label "7zr.exe"
}

$extract = Join-Path $cache ("extract-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $extract | Out-Null
try {
    & $sevenZip x "-o$extract" -y $archive | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "7-Zip extraction failed (exit $LASTEXITCODE)" }

    $src = Join-Path $extract "x64-windows\bin"
    foreach ($name in $script:GigaViewerRuntimeDlls) {
        if (-not (Test-Path -LiteralPath (Join-Path $src $name) -PathType Leaf)) {
            throw "Unexpected libjxl archive layout: x64-windows\bin\$name is missing"
        }
    }
    $licenseSrc = Join-Path $extract "x64-windows\licenses"
    if (-not (Test-Path -LiteralPath (Join-Path $licenseSrc "LICENSE.libjxl") -PathType Leaf)) {
        throw "Unexpected libjxl archive layout: x64-windows\licenses\LICENSE.libjxl is missing"
    }

    if (Test-Path -LiteralPath $dest) { Remove-Item -LiteralPath $dest -Recurse -Force }
    Copy-GigaViewerRuntime -SourceDir $src -DestinationDir $dest -LicenseDir $licenseSrc
    Write-Host "Installed libjxl $version runtime into $dest"
} finally {
    if (Test-Path -LiteralPath $extract) { Remove-Item -LiteralPath $extract -Recurse -Force -ErrorAction SilentlyContinue }
}

if (-not $Force) {
    # The archive is only cached between retries / with -Force; don't leave
    # downloaded tools in the source tree after a normal setup run.
    Remove-Item -LiteralPath $archive -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath (Join-Path $cache "7zr.exe") -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $cache -Recurse -Force -ErrorAction SilentlyContinue
}
