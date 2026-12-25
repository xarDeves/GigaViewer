# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# The embedded C# UserChoice helper below is derived from Mozilla's
# WindowsUserChoice.cpp:
# https://github.com/mozilla-firefox/firefox/blob/main/browser/components/shell/WindowsUserChoice.cpp
# Copyright Mozilla Foundation and contributors, licensed under MPL-2.0.
#
# Installs a per-user copy of GigaViewer and associates JPEG XL files
# (.jxl and .jpegxl) with it in the current user's Windows profile.
# No administrator rights are required.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\associate-windows.ps1
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\associate-windows.ps1 -SetDefault
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\associate-windows.ps1 -Remove
#
# Without -SetDefault the script installs GigaViewer, registers the ProgID and
# "Open with" entries, and writes the per-user extension class defaults. Any
# existing Explorer "UserChoice" for the extensions is left untouched.
#
# With -SetDefault the script also rewrites the per-user Explorer "UserChoice"
# key so GigaViewer becomes the explicit default even if another app already
# claimed the extension. That hash-based override is an unsupported Windows
# implementation detail; pick GigaViewer once in Windows Settings if an update
# resets it.
#
# -Remove removes the registry associations (including GigaViewer's UserChoice)
# but leaves the installed files in %LOCALAPPDATA%\Programs\GigaViewer.
#
# The whole script file is available under MPL-2.0 (see LICENSE-MPL-2.0 at the
# repository root); the rest of GigaViewer remains MIT OR Apache-2.0.

param(
    [switch]$Remove,
    [switch]$SetDefault
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "windows-runtime.ps1")

$root = Split-Path -Parent $PSScriptRoot
$installDir = Join-Path $env:LOCALAPPDATA "Programs\GigaViewer"
$installedExe = Join-Path $installDir "gigaviewer.exe"
$progId = "GigaViewer.JXL"
$appKeyName = "gigaviewer.exe"
$extensions = @(".jxl", ".jpegxl")

function Send-ShellChangeNotify {
    if (-not ("GigaViewerShellNotify" -as [type])) {
        Add-Type -Namespace Win32 -Name GigaViewerShellNotify -MemberDefinition @"
[System.Runtime.InteropServices.DllImport("shell32.dll")]
public static extern void SHChangeNotify(uint wEventId, uint uFlags, System.IntPtr dwItem1, System.IntPtr dwItem2);
"@
    }
    [Win32.GigaViewerShellNotify]::SHChangeNotify(0x08000000, 0, [IntPtr]::Zero, [IntPtr]::Zero)
}

if (-not ("GigaViewerUserChoice" -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Security.Principal;
using System.Text;
using Microsoft.Win32;

// Computes and writes the Windows 10/11 per-user UserChoice hash. The hash
// construction follows Mozilla's WindowsUserChoice.cpp (MPL-2.0) and the
// community documentation of the undocumented UserChoice algorithm.
public static class GigaViewerUserChoice
{
    [DllImport("advapi32.dll", CharSet = CharSet.Unicode)]
    static extern int RegOpenKeyEx(IntPtr hKey, string subKey, int ulOptions, int samDesired, out IntPtr hkResult);
    [DllImport("advapi32.dll", CharSet = CharSet.Unicode)]
    static extern int RegQueryInfoKey(IntPtr hKey, StringBuilder lpClass, ref int lpcchClass, IntPtr lpReserved,
        out int lpcSubKeys, out int lpcbMaxSubKeyLen, out int lpcbMaxClassLen, out int lpcValues,
        out int lpcbMaxValueNameLen, out int lpcbMaxValueLen, out int lpcbSecurityDescriptor, out long lpftLastWriteTime);
    [DllImport("advapi32.dll")]
    static extern int RegCloseKey(IntPtr hKey);

    const string Experience = "User Choice set via Windows User Experience {D18B6DD5-6124-4341-9318-804003BAFA0B}";

    static uint WordSwap(uint value)
    {
        return (value >> 16) | (value << 16);
    }

    static string ComputeHash(string ext, string sid, string progId, DateTime minuteUtc)
    {
        long fileTime = minuteUtc.ToFileTimeUtc();
        uint high = (uint)(fileTime >> 32);
        uint low = (uint)(fileTime & 0xffffffffL);
        string input = (ext + sid + progId + high.ToString("x8") + low.ToString("x8") + Experience).ToLowerInvariant();
        byte[] bytes = Encoding.Unicode.GetBytes(input + "\0");
        int blockCount = bytes.Length / 8;
        byte[] md5;
        using (MD5 md = MD5.Create())
        {
            md5 = md.ComputeHash(bytes);
        }
        uint m0 = BitConverter.ToUInt32(md5, 0) | 1u;
        uint m1 = BitConverter.ToUInt32(md5, 4) | 1u;
        uint[] c0a = { m0, 0xCF98B111u, 0x87085B9Fu, 0x12CEB96Du, 0x257E1D83u };
        uint[] c0b = { m1, 0xA27416F5u, 0xD38396FFu, 0x7C932B89u, 0xBFA49F69u };
        uint[] c1a = { m0, 0xEF0569FBu, 0x689B6B9Fu, 0x79F8A395u, 0xC3EFEA97u };
        uint[] c1b = { m1, 0xC31713DBu, 0xDDCD1F0Fu, 0x59C3AF2Du, 0x35BD1EC9u };
        uint h0 = 0, h1 = 0, h0Acc = 0, h1Acc = 0;

        unchecked
        {
            for (int i = 0; i < blockCount; i++)
            {
                for (int j = 0; j < 2; j++)
                {
                    uint word = BitConverter.ToUInt32(bytes, (i * 2 + j) * 4);
                    uint[] a0 = j == 0 ? c0a : c0b;
                    uint[] a1 = j == 0 ? c1a : c1b;

                    h0 += word;
                    h0 *= a0[0];
                    h0 = WordSwap(h0) * a0[1];
                    h0 = WordSwap(h0) * a0[2];
                    h0 = WordSwap(h0) * a0[3];
                    h0 = WordSwap(h0) * a0[4];
                    h0Acc += h0;

                    h1 += word;
                    h1 = WordSwap(h1) * a1[1] + h1 * a1[0];
                    h1 = (h1 >> 16) * a1[2] + h1 * a1[3];
                    h1 = WordSwap(h1) * a1[4] + h1;
                    h1Acc += h1;
                }
            }
            byte[] result = new byte[8];
            Buffer.BlockCopy(BitConverter.GetBytes(h0 ^ h1), 0, result, 0, 4);
            Buffer.BlockCopy(BitConverter.GetBytes(h0Acc ^ h1Acc), 0, result, 4, 4);
            return Convert.ToBase64String(result);
        }
    }

    static DateTime GetKeyMinuteUtc(string ext)
    {
        string subKey = "Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\FileExts\\" + ext + "\\UserChoice";
        IntPtr handle;
        if (RegOpenKeyEx(new IntPtr(0x80000001), subKey, 0, 0x20019, out handle) != 0)
        {
            return DateTime.MinValue;
        }
        try
        {
            int a, b, c, d, e, f, g;
            long fileTime;
            StringBuilder className = new StringBuilder(1);
            int classNameLength = 1;
            if (RegQueryInfoKey(handle, className, ref classNameLength, IntPtr.Zero,
                    out a, out b, out c, out d, out e, out f, out g, out fileTime) != 0)
            {
                return DateTime.MinValue;
            }
            DateTime time = DateTime.FromFileTimeUtc(fileTime);
            return new DateTime(time.Ticks - (time.Ticks % TimeSpan.TicksPerMinute), DateTimeKind.Utc);
        }
        finally
        {
            RegCloseKey(handle);
        }
    }

    public static string SetAndVerify(string ext, string progId)
    {
        string subKey = "Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\FileExts\\" + ext + "\\UserChoice";
        for (int attempt = 0; attempt < 5; attempt++)
        {
            DateTime now = DateTime.UtcNow;
            DateTime minute = new DateTime(now.Ticks - (now.Ticks % TimeSpan.TicksPerMinute), DateTimeKind.Utc);
            string hash = ComputeHash(ext, WindowsIdentity.GetCurrent().User.Value, progId, minute);
            using (RegistryKey key = Registry.CurrentUser.OpenSubKey(subKey, true))
            {
                if (key == null)
                {
                    return null;
                }
                key.SetValue("ProgId", progId, RegistryValueKind.String);
                key.SetValue("Hash", hash, RegistryValueKind.String);
            }
            if (GetKeyMinuteUtc(ext) == minute)
            {
                return hash;
            }
            System.Threading.Thread.Sleep(100);
        }
        return null;
    }
}
'@
}

function Unprotect-UserChoice([string]$Ext) {
    $subKey = "Software\Microsoft\Windows\CurrentVersion\Explorer\FileExts\$Ext\UserChoice"
    $fullKey = "HKCU:\$subKey"
    if (-not (Test-Path -LiteralPath $fullKey)) {
        return $null
    }
    $reg = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey(
        $subKey,
        [Microsoft.Win32.RegistryKeyPermissionCheck]::ReadWriteSubTree,
        [System.Security.AccessControl.RegistryRights]::ChangePermissions -bor [System.Security.AccessControl.RegistryRights]::ReadPermissions)
    if ($null -eq $reg) { return $null }
    try {
        $acl = $reg.GetAccessControl()
        $originalSddl = $acl.GetSecurityDescriptorSddlForm(
            [System.Security.AccessControl.AccessControlSections]::Access)
        $rules = @($acl.Access | Where-Object {
            $_.AccessControlType -eq [System.Security.AccessControl.AccessControlType]::Deny -and
            (($_.RegistryRights -band [System.Security.AccessControl.RegistryRights]::SetValue) -ne 0)
        })
        foreach ($rule in $rules) { [void]$acl.RemoveAccessRule($rule) }
        $reg.SetAccessControl($acl)
        return $originalSddl
    } finally {
        $reg.Close()
    }
}

function Restore-UserChoiceAcl([string]$Ext, [string]$OriginalSddl) {
    if ([string]::IsNullOrEmpty($OriginalSddl)) { return }
    $subKey = "Software\Microsoft\Windows\CurrentVersion\Explorer\FileExts\$Ext\UserChoice"
    if (-not (Test-Path -LiteralPath "HKCU:\$subKey")) { return }
    try {
        $reg = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey(
            $subKey,
            [Microsoft.Win32.RegistryKeyPermissionCheck]::ReadWriteSubTree,
            [System.Security.AccessControl.RegistryRights]::ChangePermissions -bor [System.Security.AccessControl.RegistryRights]::ReadPermissions)
        if ($null -eq $reg) { return }
        try {
            $acl = $reg.GetAccessControl()
            $acl.SetSecurityDescriptorSddlForm(
                $OriginalSddl,
                [System.Security.AccessControl.AccessControlSections]::Access)
            $reg.SetAccessControl($acl)
        } finally {
            $reg.Close()
        }
    } catch {
        Write-Warning "Could not restore UserChoice ACL for $Ext`: $($_.Exception.Message)"
    }
}

function Get-UserChoiceProgId([string]$Ext) {
    $key = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Explorer\FileExts\$Ext\UserChoice"
    if (-not (Test-Path -LiteralPath $key)) { return $null }
    return (Get-ItemProperty -LiteralPath $key -Name "ProgId" -ErrorAction SilentlyContinue).ProgId
}

if ($Remove) {
    foreach ($ext in $extensions) {
        $extKey = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey("Software\Classes\$ext", $true)
        if ($null -ne $extKey) {
            try {
                if ($extKey.GetValue("") -eq $progId) {
                    $extKey.DeleteValue("", $false)
                }
            } finally {
                $extKey.Close()
            }
        }
        $openWith = "HKCU:\Software\Classes\$ext\OpenWithProgids"
        if (Test-Path -LiteralPath $openWith) {
            Remove-ItemProperty -LiteralPath $openWith -Name $progId -ErrorAction SilentlyContinue
        }
        if ((Get-UserChoiceProgId $ext) -eq $progId) {
            $originalAcl = Unprotect-UserChoice $ext
            $userChoice = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Explorer\FileExts\$ext\UserChoice"
            try {
                Remove-Item -LiteralPath $userChoice -Recurse -Force -ErrorAction Stop
            } catch {
                Remove-ItemProperty -LiteralPath $userChoice -Name "ProgId", "Hash" -ErrorAction SilentlyContinue
                Write-Warning "Could not remove $userChoice completely. Pick another default app in Windows Settings."
            } finally {
                Restore-UserChoiceAcl $ext $originalAcl
            }
        }
    }
    Remove-Item -LiteralPath "HKCU:\Software\Classes\$progId" -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath "HKCU:\Software\Classes\Applications\$appKeyName" -Recurse -Force -ErrorAction SilentlyContinue
    Send-ShellChangeNotify
    Write-Host "Removed GigaViewer JPEG XL associations (installed files in $installDir were left untouched)."
    Write-Host "If Windows still opens another app for .jxl/.jpegxl, pick a new default under Settings > Default apps."
    exit 0
}

$sourceExe = Join-Path $root "target\release\gigaviewer.exe"
if (-not (Test-Path -LiteralPath $sourceExe -PathType Leaf)) {
    throw "Build GigaViewer first with the GNU toolchain, for example scripts\run.cmd or cargo +stable-x86_64-pc-windows-gnu build --release --locked (missing $sourceExe)"
}
$runtimeDir = Join-Path $root "runtime\windows-x64"
if (-not (Test-Path -LiteralPath (Join-Path $runtimeDir "jxl.dll") -PathType Leaf)) {
    throw "Missing libjxl DLLs. Run scripts\setup-windows.ps1 first (expected $runtimeDir\jxl.dll)"
}

New-Item -ItemType Directory -Force -Path $installDir | Out-Null
Copy-Item -LiteralPath $sourceExe -Destination $installedExe -Force
Copy-GigaViewerRuntime -SourceDir $runtimeDir -DestinationDir $installDir
foreach ($notice in @("LICENSE-MIT", "LICENSE-APACHE", "LICENSE-MPL-2.0", "THIRD_PARTY_LICENSES.md")) {
    $src = Join-Path $root $notice
    if (Test-Path -LiteralPath $src -PathType Leaf) {
        Copy-Item -LiteralPath $src -Destination (Join-Path $installDir $notice) -Force
    }
}
$vendorLicDir = Join-Path $installDir "licenses\vendor"
foreach ($crate in @("jxl-oxide", "jxl-frame", "jxl-render", "jxl-coding")) {
    $srcCrate = Join-Path $root "vendor\$crate"
    if (-not (Test-Path -LiteralPath $srcCrate -PathType Container)) { continue }
    $dstCrate = Join-Path $vendorLicDir $crate
    New-Item -ItemType Directory -Force -Path $dstCrate | Out-Null
    foreach ($file in @("LICENSE-MIT", "LICENSE-APACHE")) {
        $srcFile = Join-Path $srcCrate $file
        if (Test-Path -LiteralPath $srcFile -PathType Leaf) {
            Copy-Item -LiteralPath $srcFile -Destination (Join-Path $dstCrate $file) -Force
        }
    }
}
$licensesSrc = Join-Path $root "licenses"
if (Test-Path -LiteralPath $licensesSrc -PathType Container) {
    $licensesDst = Join-Path $installDir "licenses"
    New-Item -ItemType Directory -Force -Path $licensesDst | Out-Null
    Copy-Item -Path (Join-Path $licensesSrc "*") -Destination $licensesDst -Recurse -Force
}
Write-Host "Installed app copy: $installedExe"

# ProgID for JPEG XL images.
$progKey = "HKCU:\Software\Classes\$progId"
New-Item -Force -Path $progKey | Out-Null
Set-Item -Path $progKey -Value "JPEG XL image"
New-Item -Force -Path "$progKey\DefaultIcon" | Out-Null
Set-Item -Path "$progKey\DefaultIcon" -Value "`"$installedExe`",0"
New-Item -Force -Path "$progKey\shell\open\command" | Out-Null
Set-Item -Path "$progKey\shell\open\command" -Value "`"$installedExe`" `"%1`""

# Application registration (for "Open with" and Default apps).
$appKey = "HKCU:\Software\Classes\Applications\$appKeyName"
New-Item -Force -Path $appKey | Out-Null
Set-Item -Path $appKey -Value "GigaViewer"
Set-ItemProperty -Path $appKey -Name "FriendlyAppName" -Value "GigaViewer"
New-Item -Force -Path "$appKey\shell\open\command" | Out-Null
Set-Item -Path "$appKey\shell\open\command" -Value "`"$installedExe`" `"%1`""
New-Item -Force -Path "$appKey\SupportedTypes" | Out-Null
foreach ($ext in $extensions) {
    New-ItemProperty -Path "$appKey\SupportedTypes" -Name $ext -Value "" -PropertyType String -Force | Out-Null
}

# Associate both common JPEG XL extensions with the ProgID (per-user).
foreach ($ext in $extensions) {
    $extKey = "HKCU:\Software\Classes\$ext"
    New-Item -Force -Path $extKey | Out-Null
    Set-Item -Path $extKey -Value $progId
    $openWith = "HKCU:\Software\Classes\$ext\OpenWithProgids"
    New-Item -Force -Path $openWith | Out-Null
    New-ItemProperty -Path $openWith -Name $progId -Value "" -PropertyType String -Force | Out-Null
    Write-Host "Registered $ext -> $progId"
}

if ($SetDefault) {
    foreach ($ext in $extensions) {
        # UserChoice does not exist until an app or the user creates it; create
        # it when missing so the hash can be written and verified below.
        $userChoice = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Explorer\FileExts\$ext\UserChoice"
        if (-not (Test-Path -LiteralPath $userChoice)) {
            New-Item -Force -Path $userChoice | Out-Null
        }
        $originalAcl = Unprotect-UserChoice $ext
        $hash = $null
        try {
            $hash = [GigaViewerUserChoice]::SetAndVerify($ext, $progId)
        } catch {
            Write-Warning "Could not write UserChoice for ${ext}: $($_.Exception.Message)"
        } finally {
            Restore-UserChoiceAcl $ext $originalAcl
        }
        if ($hash) {
            Write-Host "Set default UserChoice for ${ext}: ProgId=$progId  Hash=$hash"
        } else {
            Write-Warning "Could not set UserChoice for $ext automatically. Pick GigaViewer under Open with / Default apps."
        }
    }
}

Send-ShellChangeNotify
Write-Host "File associations updated for: $($extensions -join ', ')  ->  $progId"
if ($SetDefault) {
    Write-Host "Explorer refreshes asynchronously; if double-click still opens another app, pick GigaViewer once under Open with / Default apps."
} else {
    Write-Host "Existing UserChoice defaults were left untouched. Re-run with -SetDefault to make GigaViewer the explicit default, or pick it under Default apps."
}
