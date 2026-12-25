#![forbid(unsafe_op_in_unsafe_fn)]
//! GigaViewer: a GPU-composited viewer for gigapixel JPEG and JPEG XL images
//! with streaming progressive caching.

mod app;
mod assembler;
mod cache;
mod cli;
mod decode;
mod extreme;
mod fold;
mod overview;
mod pipeline;
mod pyramid;
mod settings;
mod tiles;

use std::path::Path;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Result, bail};

use app::{AppOptions, GigaViewerApp};
use cli::{Cli, Parsed};
use settings::Settings;

fn cache_root(cli: &Cli) -> std::path::PathBuf {
    cli.cache_dir
        .clone()
        .unwrap_or_else(cache::default_cache_root)
}

fn headless_build(cli: &Cli, path: &Path) -> Result<()> {
    let mut settings = Settings::load();
    settings.sanitize();
    decode::jxl::set_configured_threads(settings.jxl_threads);
    let info = decode::inspect(path)?;
    crate::pyramid::Pyramid::new(info.width, info.height, settings.jpeg_quality)?
        .validate_full_cache_size()?;
    let cache_dir = cache_root(cli);
    let budget_mb = cli.cache_mb_override().unwrap_or(settings.cache_budget_mb);
    let t0 = Instant::now();
    let (pipeline, cache) = pipeline::build_pipeline_with_quality(
        path,
        &cache_dir,
        budget_mb,
        cli.rebuild,
        settings.jpeg_quality,
        Box::new(|| {}),
    )?;
    let shared = pipeline
        .full()
        .ok_or_else(|| anyhow::anyhow!("headless build must use the full pipeline"))?
        .shared()
        .clone();
    println!(
        "cache: {} ({} levels, {} tiles)",
        cache.dir.display(),
        cache.pyramid.levels.len(),
        cache.pyramid.total_tiles
    );
    if shared.was_already_complete() {
        println!(
            "already complete: {} tiles, {:.1} MB cached",
            cache.pyramid.total_tiles,
            cache.data_bytes() as f64 / (1024.0 * 1024.0)
        );
        return Ok(());
    }
    let level0 = shared.pyramid.level(0);
    println!(
        "building {}x{} ({}): {:.1} MP, {} base tiles",
        shared.pyramid.width,
        shared.pyramid.height,
        info.kind.format_name(),
        shared.pyramid.width as f64 * shared.pyramid.height as f64 / 1e6,
        level0.tiles_x as u64 * level0.tiles_y as u64
    );

    let mut last_report = Instant::now();
    let mut next_report = 2.0f64;
    let mut reported_complete = false;
    loop {
        if let Some(error) = shared.error() {
            bail!(
                "build failed after {:.2}s: {error}",
                t0.elapsed().as_secs_f64()
            );
        }
        if shared.is_complete() {
            break;
        }
        thread::sleep(Duration::from_millis(50));
        let elapsed = t0.elapsed().as_secs_f64();
        if last_report.elapsed() >= Duration::from_millis(500) {
            last_report = Instant::now();
            let fraction = shared.progress_fraction();
            let first_complete_report = fraction >= 1.0 && !reported_complete;
            if elapsed >= next_report || first_complete_report {
                next_report = elapsed + 2.0;
                reported_complete |= fraction >= 1.0;
                let (base_done, base_total) = shared.base_progress();
                println!(
                    "  {:5.1}%  base {:>6}/{:<6}  tiles {:>6}/{:<6}  {:>7.1} MB  {:>5.1}s",
                    fraction * 100.0,
                    base_done,
                    base_total,
                    shared.saved_tiles.load(Ordering::Relaxed),
                    shared.total_tiles,
                    shared.bytes_written.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0),
                    elapsed
                );
            }
        }
    }
    println!(
        "done in {:.2}s: {} tiles, {:.1} MB cached (cache dir {:.1} MB)",
        t0.elapsed().as_secs_f64(),
        shared.total_tiles,
        cache.data_bytes() as f64 / (1024.0 * 1024.0),
        cache.dir_size_bytes() as f64 / (1024.0 * 1024.0)
    );
    drop(shared);
    drop(pipeline);
    Ok(())
}

#[cfg(windows)]
mod win_console {
    use std::ffi::c_void;

    type Handle = *mut c_void;

    unsafe extern "system" {
        fn GetConsoleProcessList(process_list: *mut u32, process_count: u32) -> u32;
        fn GetConsoleWindow() -> Handle;
        fn ShowWindow(hwnd: Handle, command: i32) -> i32;
    }

    unsafe extern "system" {
        fn MessageBoxW(hwnd: Handle, text: *const u16, caption: *const u16, kind: u32) -> i32;
    }

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(std::iter::once(0)).collect()
    }

    /// Hide the console when this process is the only one attached (for
    /// example Explorer or a double-click launched it). When launched from
    /// cmd/PowerShell the shell is also attached, so the console stays visible
    /// and CLI output/wait semantics work normally. Returns true when a
    /// visible console remains.
    pub fn hide_exclusive_console() -> bool {
        let mut pids = [0u32; 2];
        // Safety: the pointer is valid for two u32 entries and the handle is
        // a process-lifetime console window handle.
        unsafe {
            let count = GetConsoleProcessList(pids.as_mut_ptr(), pids.len() as u32);
            if count >= 2 {
                // The shell + our process (and possibly a launcher) share a
                // console the user is intentionally using.
                true
            } else {
                // count == 1: Explorer/double-click created a private console.
                // count == 0: no console was ever attached.
                if count == 1 {
                    let hwnd = GetConsoleWindow();
                    if !hwnd.is_null() {
                        // SW_HIDE
                        ShowWindow(hwnd, 0);
                    }
                }
                false
            }
        }
    }

    /// Show a fatal GUI startup error even when the console is hidden.
    pub fn fatal_dialog(message: &str) {
        let text = wide(message);
        let caption = wide("GigaViewer");
        // Safety: both strings are NUL-terminated and live for the call.
        unsafe {
            MessageBoxW(std::ptr::null_mut(), text.as_ptr(), caption.as_ptr(), 0x10);
        }
    }
}

fn main() {
    // Windows builds stay console-subsystem so cmd/PowerShell wait for CLI
    // commands and capture output normally. When Explorer or a double-click
    // launches us as the only console client, hide that console immediately.
    #[cfg(windows)]
    let console_visible = win_console::hide_exclusive_console();
    let parsed = match cli::parse_args(cli::env_args()) {
        Ok(parsed) => parsed,
        Err(message) => {
            eprintln!("error: {message}\n\nFor more information, try --help.");
            std::process::exit(2);
        }
    };
    match parsed {
        Parsed::Help => println!("{}", cli::HELP),
        Parsed::Version => println!("gigaviewer {}", env!("CARGO_PKG_VERSION")),
        Parsed::Run(cli) => {
            if let Err(error) = run(cli) {
                eprintln!("error: {error:#}");
                #[cfg(windows)]
                if !console_visible {
                    win_console::fatal_dialog(&format!("{error:#}"));
                }
                std::process::exit(1);
            }
        }
    }
}

fn run(cli: Cli) -> Result<()> {
    if cli.info && cli.build_cache {
        anyhow::bail!("--info and --build-cache cannot be combined");
    }
    if cli.info && cli.rebuild {
        anyhow::bail!("--info and --rebuild cannot be combined");
    }
    let Some(path) = cli.path.as_deref() else {
        if cli.info || cli.build_cache {
            anyhow::bail!("--info and --build-cache require an image file");
        }
        if cli.rebuild {
            anyhow::bail!("--rebuild requires an image file");
        }
        return run_gui(&cli, None);
    };
    if cli.info {
        let info = decode::inspect(path)?;
        println!(
            "{}: {}x{} ({:.2} MP), {}",
            path.display(),
            info.width,
            info.height,
            info.width as f64 * info.height as f64 / 1e6,
            info.kind.format_name()
        );
        return Ok(());
    }
    if cli.build_cache {
        return headless_build(&cli, path);
    }
    run_gui(&cli, Some(path))
}

fn run_gui(cli: &Cli, path: Option<&Path>) -> Result<()> {
    let title = match path {
        Some(path) => format!(
            "GigaViewer — {}",
            path.file_name()
                .map(|s| s.to_string_lossy())
                .unwrap_or_else(|| "image".into())
        ),
        None => "GigaViewer".to_string(),
    };
    let mut settings = Settings::load();
    settings.sanitize();
    let rebuild_cache = settings.cache_config();
    if cli.rebuild
        && cli.path.is_some()
        && (rebuild_cache.load_path != settings::LoadPath::Full
            || !rebuild_cache.disk_cache
            || !rebuild_cache.retain_disk_cache)
    {
        eprintln!(
            "warning: --rebuild only applies to a retained persistent disk cache on the \
             Whole image path; the current settings open this image without one"
        );
    }
    let options = AppOptions {
        cache_root: cache_root(cli),
        cache_mb_override: cli.cache_mb_override(),
        rebuild: cli.rebuild,
        settings,
        settings_path: settings::default_settings_path(),
    };
    let path = path.map(Path::to_path_buf);
    let native_options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1360.0, 860.0])
            .with_min_inner_size([720.0, 480.0])
            .with_title(title)
            .with_app_id("gigaviewer")
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    let res = eframe::run_native(
        "GigaViewer",
        native_options,
        Box::new(move |cc| Ok(Box::new(GigaViewerApp::new(cc, path, options)))),
    );
    res.map_err(|e| anyhow::anyhow!("failed to start GPU window: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_mb_default_matches_constant() {
        assert_eq!(cli::DEFAULT_CACHE_MB, 8192);
        assert_eq!(Cli::default().cache_mb(), 8192);
    }
}
