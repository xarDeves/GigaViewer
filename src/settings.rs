//! User settings persisted in a small key=value file.
//!
//! Defaults favour zero disk side effects: the tile cache lives in RAM for the
//! image session only and the source is decoded once into the complete cache
//! on open. Disk caching is opt-in; when it is enabled, caches are retained
//! after closing unless the user turns that off.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::cache::{MAX_SPARSE_CACHE_MB, MIN_SPARSE_CACHE_MB};
use crate::cli::DEFAULT_CACHE_MB;
use crate::pyramid::CACHE_JPEG_QUALITY;

/// How an image is decoded and cached.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoadPath {
    /// Decode the whole source once in one pass and cache the full pyramid.
    #[default]
    Full,
    /// On-demand sparse path: JPEG XL region decoding (only groups intersecting
    /// the requested viewport) or bounded chunked streaming for large/coarse/JPEG
    /// views, straight into the requested viewport's display-level tiles plus
    /// overview, with a bounded sparse RAM cache and folded coarse fallbacks.
    Extreme,
}

impl LoadPath {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Extreme => "sparse",
        }
    }

    pub fn from_str(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "full" | "whole" | "whole_image" => Some(Self::Full),
            // Older settings files may still say on_demand; that path was
            // merged into the bounded sparse on-demand path.
            "on_demand" | "ondemand" | "demand" | "extreme" | "sparse" => Some(Self::Extreme),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    /// Store the tile cache on disk instead of only in RAM.
    pub disk_cache: bool,
    /// When disk caching is on, keep the image's cache after closing it.
    /// When off, the disk cache is session-only and deleted on close.
    pub retain_disk_cache: bool,
    /// Decoding/caching strategy. Defaults to whole-image one-pass pre-cache.
    pub load_path: LoadPath,
    /// Bounded sparse RAM tile budget for the on-demand sparse path.
    pub extreme_cache_mb: u64,
    /// Disk cache budget in MB (0 = unlimited).
    pub cache_budget_mb: u64,
    /// JPEG quality for cached fine tiles.
    pub jpeg_quality: u8,
    /// Low-priority guard-band prefetch of nearby cached tiles.
    pub prefetch_guard: bool,
    /// JPEG XL worker threads (0 = automatic).
    pub jxl_threads: usize,
}

/// Cache policy choices that are fixed when an image session opens. Fields
/// that do not apply to the selected loading path are normalized so changing
/// an irrelevant control does not trigger a spurious reopen prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheConfig {
    pub load_path: LoadPath,
    pub disk_cache: bool,
    pub retain_disk_cache: bool,
    pub cache_budget_mb: u64,
    pub extreme_cache_mb: u64,
    pub jpeg_quality: u8,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            disk_cache: false,
            retain_disk_cache: true,
            load_path: LoadPath::Full,
            extreme_cache_mb: 256,
            cache_budget_mb: DEFAULT_CACHE_MB,
            jpeg_quality: CACHE_JPEG_QUALITY,
            prefetch_guard: true,
            jxl_threads: 0,
        }
    }
}

impl Settings {
    pub fn cache_config(&self) -> CacheConfig {
        let extreme = self.load_path == LoadPath::Extreme;
        let disk = !extreme && self.disk_cache;
        CacheConfig {
            load_path: self.load_path,
            disk_cache: disk,
            retain_disk_cache: disk && self.retain_disk_cache,
            cache_budget_mb: if disk { self.cache_budget_mb } else { 0 },
            extreme_cache_mb: if extreme {
                self.extreme_cache_mb
                    .clamp(MIN_SPARSE_CACHE_MB, MAX_SPARSE_CACHE_MB)
            } else {
                0
            },
            jpeg_quality: if extreme {
                0
            } else {
                self.jpeg_quality.clamp(MIN_JPEG_QUALITY, MAX_JPEG_QUALITY)
            },
        }
    }

    pub fn sanitize(&mut self) {
        self.jpeg_quality = self.jpeg_quality.clamp(MIN_JPEG_QUALITY, MAX_JPEG_QUALITY);
        self.extreme_cache_mb = self
            .extreme_cache_mb
            .clamp(MIN_SPARSE_CACHE_MB, MAX_SPARSE_CACHE_MB);
        self.cache_budget_mb = self.cache_budget_mb.min(MAX_CACHE_BUDGET_MB);
        self.jxl_threads = self.jxl_threads.min(MAX_JXL_THREADS);
    }

    pub fn load() -> Self {
        Self::load_from(&default_settings_path()).unwrap_or_default()
    }

    pub fn load_from(path: &Path) -> Option<Self> {
        let text = fs::read_to_string(path).ok()?;
        // Notepad/PowerShell 5 often write a UTF-8 BOM; strip it so the first
        // key is not silently ignored.
        let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
        let mut settings = Self::default();
        let mut legacy_precache = None;
        let mut load_path_seen = false;
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            let key = key.trim();
            let value = value.trim();
            match key {
                "disk_cache" => {
                    settings.disk_cache = parse_bool(value).unwrap_or(settings.disk_cache)
                }
                "retain_disk_cache" => {
                    settings.retain_disk_cache =
                        parse_bool(value).unwrap_or(settings.retain_disk_cache)
                }
                "load_path" => {
                    if let Some(path) = LoadPath::from_str(value) {
                        settings.load_path = path;
                        load_path_seen = true;
                    }
                }
                "extreme_cache_mb" => {
                    if let Ok(v) = value.parse::<u64>() {
                        settings.extreme_cache_mb = v;
                    }
                }
                // Compatibility with files written before load_path existed.
                "precache_whole_image" => {
                    legacy_precache = parse_bool(value);
                }
                "cache_budget_mb" => {
                    if let Ok(v) = value.parse::<u64>() {
                        settings.cache_budget_mb = v;
                    }
                }
                "jpeg_quality" => {
                    if let Ok(v) = value.parse::<u32>() {
                        settings.jpeg_quality = v.min(u8::MAX as u32) as u8;
                    }
                }
                "prefetch_guard" => {
                    settings.prefetch_guard = parse_bool(value).unwrap_or(settings.prefetch_guard)
                }
                "jxl_threads" => {
                    if let Ok(v) = value.parse::<usize>() {
                        settings.jxl_threads = v;
                    }
                }
                _ => {}
            }
        }
        if !load_path_seen && legacy_precache == Some(false) {
            settings.load_path = LoadPath::Extreme;
        }
        settings.sanitize();
        Some(settings)
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).with_context(|| {
                format!("cannot create settings directory {}", parent.display())
            })?;
        }
        let mut normalized = self.clone();
        normalized.sanitize();
        let text = format!(
            "# GigaViewer settings\n\
             disk_cache={}\n\
             retain_disk_cache={}\n\
             load_path={}\n\
             extreme_cache_mb={}\n\
             cache_budget_mb={}\n\
             jpeg_quality={}\n\
             prefetch_guard={}\n\
             jxl_threads={}\n",
            normalized.disk_cache,
            normalized.retain_disk_cache,
            normalized.load_path.as_str(),
            normalized.extreme_cache_mb,
            normalized.cache_budget_mb,
            normalized.jpeg_quality,
            normalized.prefetch_guard,
            normalized.jxl_threads,
        );
        // Write atomically via a sibling temporary file so a crash mid-write
        // cannot leave a truncated settings file that silently resets defaults.
        let pid = std::process::id();
        let mut tmp_name = path.as_os_str().to_os_string();
        tmp_name.push(format!(".{pid}.tmp"));
        let tmp = PathBuf::from(tmp_name);
        if let Err(e) = fs::write(&tmp, &text) {
            let _ = fs::remove_file(&tmp);
            return Err(e).with_context(|| format!("cannot write {}", tmp.display()));
        }
        if let Err(rename_err) = fs::rename(&tmp, path) {
            // Some platforms/filesystems refuse replacing an existing file;
            // fall back to a direct write, then always clean up the temp file.
            let result = fs::write(path, &text).with_context(|| {
                format!(
                    "cannot replace {} after rename failed ({rename_err})",
                    path.display()
                )
            });
            let _ = fs::remove_file(&tmp);
            result?;
        }
        Ok(())
    }
}

pub const MIN_JPEG_QUALITY: u8 = 60;
pub const MAX_JPEG_QUALITY: u8 = 100;
pub const MAX_JXL_THREADS: usize = 120;
pub const MAX_CACHE_BUDGET_MB: u64 = 1_000_000;

fn parse_bool(value: &str) -> Option<bool> {
    match value.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

impl std::fmt::Display for Settings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "disk_cache={} retain_disk_cache={} load_path={} extreme_cache_mb={} cache_budget_mb={} jpeg_quality={} prefetch_guard={} jxl_threads={}",
            self.disk_cache,
            self.retain_disk_cache,
            self.load_path.as_str(),
            self.extreme_cache_mb,
            self.cache_budget_mb,
            self.jpeg_quality,
            self.prefetch_guard,
            self.jxl_threads
        )
    }
}

/// Default location of `settings.conf`. Kept next to the cache root under the
/// user's local app data / config directory.
pub fn default_settings_path() -> PathBuf {
    if let Ok(path) = std::env::var("GIGAVIEWER_SETTINGS_FILE")
        && !path.trim().is_empty()
    {
        return PathBuf::from(path.trim());
    }
    default_config_dir().join("settings.conf")
}

pub fn default_config_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA")
            && !local.trim().is_empty()
        {
            return PathBuf::from(local.trim()).join("gigaviewer");
        }
        if let Ok(profile) = std::env::var("USERPROFILE")
            && !profile.trim().is_empty()
        {
            return PathBuf::from(profile.trim())
                .join("AppData")
                .join("Local")
                .join("gigaviewer");
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
            && !xdg.trim().is_empty()
        {
            return PathBuf::from(xdg.trim()).join("gigaviewer");
        }
        if let Ok(home) = std::env::var("HOME")
            && !home.trim().is_empty()
        {
            return PathBuf::from(home.trim())
                .join(".config")
                .join("gigaviewer");
        }
    }
    std::env::temp_dir().join("gigaviewer-config")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn cache_config_normalizes_irrelevant_fields() {
        let disk = Settings {
            load_path: LoadPath::Full,
            disk_cache: true,
            retain_disk_cache: true,
            cache_budget_mb: 4096,
            extreme_cache_mb: 512,
            jpeg_quality: 95,
            ..Settings::default()
        };
        let a = disk.cache_config();
        assert!(a.disk_cache);
        assert!(a.retain_disk_cache);
        assert_eq!(a.cache_budget_mb, 4096);
        assert_eq!(a.extreme_cache_mb, 0);
        assert_eq!(a.jpeg_quality, 95);
        let mut changed_irrelevant = disk.clone();
        changed_irrelevant.extreme_cache_mb = 1024;
        assert_eq!(changed_irrelevant.cache_config(), a);
        let mut changed_budget = disk.clone();
        changed_budget.cache_budget_mb = 8192;
        assert_ne!(changed_budget.cache_config(), a);

        let extreme = Settings {
            load_path: LoadPath::Extreme,
            disk_cache: true,
            retain_disk_cache: false,
            cache_budget_mb: 123,
            extreme_cache_mb: 300,
            jpeg_quality: 80,
            ..Settings::default()
        };
        let b = extreme.cache_config();
        assert!(!b.disk_cache);
        assert!(!b.retain_disk_cache);
        assert_eq!(b.cache_budget_mb, 0);
        assert_eq!(b.extreme_cache_mb, 300);
        assert_eq!(b.jpeg_quality, 0);
        let mut changed_ignored = extreme.clone();
        changed_ignored.disk_cache = false;
        changed_ignored.cache_budget_mb = 999;
        changed_ignored.jpeg_quality = 100;
        assert_eq!(changed_ignored.cache_config(), b);
    }

    fn temp_file(tag: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "gigaviewer-settings-{tag}-{}-{nonce}.conf",
            std::process::id()
        ))
    }

    #[test]
    fn defaults_are_ram_only_whole_image_and_retain_disk() {
        let s = Settings::default();
        assert!(!s.disk_cache, "default must not write a disk cache");
        assert!(
            s.retain_disk_cache,
            "disk caches retained when disk mode is on"
        );
        assert_eq!(s.load_path, LoadPath::Full);
        assert_eq!(s.extreme_cache_mb, 256);
        assert!(s.prefetch_guard);
        assert_eq!(s.cache_budget_mb, DEFAULT_CACHE_MB);
        assert_eq!(s.jpeg_quality, CACHE_JPEG_QUALITY);
        assert_eq!(s.jxl_threads, 0);
    }

    #[test]
    fn saves_and_loads_roundtrip() {
        let path = temp_file("roundtrip");
        let s = Settings {
            disk_cache: true,
            retain_disk_cache: false,
            load_path: LoadPath::Extreme,
            extreme_cache_mb: 512,
            cache_budget_mb: 2048,
            jpeg_quality: 97,
            prefetch_guard: false,
            jxl_threads: 12,
        };
        s.save_to(&path).unwrap();
        assert_eq!(Settings::load_from(&path), Some(s.clone()));

        // Out-of-range values are sanitized on load.
        fs::write(
            &path,
            "jpeg_quality=999\njxl_threads=999\ndisk_cache=yes\nextreme_cache_mb=1\nload_path=sparse\n",
        )
        .unwrap();
        let loaded = Settings::load_from(&path).unwrap();
        assert_eq!(loaded.jpeg_quality, MAX_JPEG_QUALITY);
        assert_eq!(loaded.jxl_threads, MAX_JXL_THREADS);
        assert_eq!(loaded.extreme_cache_mb, MIN_SPARSE_CACHE_MB);
        assert_eq!(loaded.load_path, LoadPath::Extreme);
        assert!(loaded.disk_cache);
        assert!(loaded.retain_disk_cache, "missing keys keep defaults");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn legacy_on_demand_and_precache_settings_map_to_sparse() {
        let path = temp_file("legacy");
        fs::write(&path, "precache_whole_image=false\n").unwrap();
        let loaded = Settings::load_from(&path).unwrap();
        assert_eq!(loaded.load_path, LoadPath::Extreme);
        fs::write(&path, "load_path=on_demand\n").unwrap();
        let loaded = Settings::load_from(&path).unwrap();
        assert_eq!(loaded.load_path, LoadPath::Extreme);
        fs::write(&path, "load_path=sparse\nprecache_whole_image=false\n").unwrap();
        let loaded = Settings::load_from(&path).unwrap();
        assert_eq!(loaded.load_path, LoadPath::Extreme);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn utf8_bom_and_out_of_range_budget_are_handled() {
        let path = temp_file("bom");
        fs::write(
            &path,
            "\u{feff}load_path=sparse\ncache_budget_mb=18446744073709551615\njpeg_quality=999\n",
        )
        .unwrap();
        let loaded = Settings::load_from(&path).unwrap();
        assert_eq!(loaded.load_path, LoadPath::Extreme);
        assert_eq!(loaded.cache_budget_mb, MAX_CACHE_BUDGET_MB);
        assert_eq!(loaded.jpeg_quality, MAX_JPEG_QUALITY);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn missing_or_garbage_settings_fall_back_to_defaults() {
        let path = temp_file("missing");
        assert!(Settings::load_from(&path).is_none());
        fs::write(&path, "not a setting\nunknown=1\ndisk_cache=maybe\n").unwrap();
        let loaded = Settings::load_from(&path).unwrap();
        assert_eq!(loaded, Settings::default());
        let _ = fs::remove_file(&path);
    }
}
