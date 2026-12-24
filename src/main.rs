#![forbid(unsafe_op_in_unsafe_fn)]
//! GigaViewer: a demand-driven, GPU-composited viewer for gigapixel JPEG and
//! JPEG XL images.

mod app;
mod assembler;
mod builder;
mod cache;
mod cli;
mod decode;
mod fold;
mod overview;
mod pipeline;
mod pyramid;
mod tiles;

use std::path::Path;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Result, bail};

use app::{AppOptions, GigaViewerApp};
use cli::{Cli, Parsed};

fn cache_root(cli: &Cli) -> std::path::PathBuf {
    cli.cache_dir
        .clone()
        .unwrap_or_else(cache::default_cache_root)
}

fn headless_build(cli: &Cli, path: &Path) -> Result<()> {
    let info = decode::inspect(path)?;
    let cache_dir = cache_root(cli);
    let budget_mb = cli.cache_mb();
    let t0 = Instant::now();
    let (shared, cache) =
        pipeline::build_pipeline(path, &cache_dir, budget_mb, cli.rebuild, Box::new(|| {}))?;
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
    Ok(())
}

fn main() {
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
                std::process::exit(1);
            }
        }
    }
}

fn run(cli: Cli) -> Result<()> {
    if cli.info && cli.build_cache {
        anyhow::bail!("--info and --build-cache cannot be combined");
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
    let options = AppOptions {
        cache_root: cache_root(cli),
        cache_mb: cli.cache_mb(),
        rebuild: cli.rebuild,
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
