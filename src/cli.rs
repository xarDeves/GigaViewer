//! Command-line argument parsing.

use std::ffi::OsString;
use std::path::PathBuf;

pub const DEFAULT_CACHE_MB: u64 = 8192;

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Cli {
    pub path: Option<PathBuf>,
    pub info: bool,
    pub build_cache: bool,
    pub rebuild: bool,
    pub cache_dir: Option<PathBuf>,
    pub cache_mb: Option<u64>,
}

impl Cli {
    #[cfg(test)]
    pub fn cache_mb(&self) -> u64 {
        self.cache_mb.unwrap_or(DEFAULT_CACHE_MB)
    }

    pub fn cache_mb_override(&self) -> Option<u64> {
        self.cache_mb
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Parsed {
    Help,
    Version,
    Run(Cli),
}

pub const HELP: &str = "\
GigaViewer - progressive viewer for huge JPEG and JPEG XL images

USAGE:
  gigaviewer [OPTIONS] [IMAGE]

With no IMAGE, an empty window opens. Drag and drop a JPEG or JPEG XL file
into it to view it; dropping another image replaces the current one.

OPTIONS:
  --cache-dir <DIR>   Disk cache root, also used by --build-cache
  --cache-mb <MB>     Override disk cache pruning budget (default from settings:
                      8192, 0 = unlimited; prunes older unlocked caches at open,
                      the active image's cache is kept until it closes)
  --rebuild           Discard and rebuild the initial image's persistent disk
                      cache (requires disk caching enabled; see --build-cache)
  --info              Print format and dimensions, then exit
  --build-cache       Headlessly build a complete persistent disk cache, then exit
  -h, --help          Show this help
  -V, --version       Show the version

By default the full tile cache is kept in RAM for the image session only and
the whole image is decoded once on open. Press S in the GUI (or click the
bottom-right hint) for settings: whole-image / on-demand sparse loading paths,
disk caching and retention, sparse cache budget, cache quality, prefetching and
threads. The on-demand sparse path decodes only the frame groups intersecting
the requested region for JPEG XL deep zooms, and streams bounded input chunks
for large/coarse/JPEG views, into the visible viewport LOD tiles, same-row
guard tiles and overview after the view settles; it folds coarse fallbacks and
keeps only a bounded sparse RAM cache (plus per-frame JPEG XL globals).

CONTROLS:
  Drag pan  |  Wheel / pinch zoom  |  Double-click fit / 1:1
  F / Home fit  |  1 / 0 100%  |  + / - zoom  |  Arrows pan
  F11 clean fullscreen  |  S settings  |  H / ? help (image open)
  Esc close settings / help / exit fullscreen / close error window";

/// Parses arguments (excluding argv[0]).
pub fn parse_args<I>(args: I) -> Result<Parsed, String>
where
    I: IntoIterator<Item = OsString>,
{
    let mut cli = Cli::default();
    let mut positional_only = false;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        if !positional_only {
            if arg == "--" {
                positional_only = true;
                continue;
            }
            if let Some(text) = arg.to_str() {
                match text {
                    "-h" | "--help" => return Ok(Parsed::Help),
                    "-V" | "--version" => return Ok(Parsed::Version),
                    "--info" => {
                        cli.info = true;
                        continue;
                    }
                    "--build-cache" => {
                        cli.build_cache = true;
                        continue;
                    }
                    "--rebuild" => {
                        cli.rebuild = true;
                        continue;
                    }
                    "--cache-dir" => {
                        let value = args
                            .next()
                            .ok_or_else(|| "--cache-dir requires a directory".to_string())?;
                        if value.is_empty() {
                            return Err("--cache-dir requires a non-empty directory".into());
                        }
                        cli.cache_dir = Some(PathBuf::from(value));
                        continue;
                    }
                    "--cache-mb" => {
                        let value = args
                            .next()
                            .ok_or_else(|| "--cache-mb requires a number".to_string())?;
                        let value = value
                            .to_str()
                            .ok_or_else(|| "invalid --cache-mb value".to_string())?;
                        cli.cache_mb = Some(parse_cache_mb(value)?);
                        continue;
                    }
                    _ => {
                        if let Some(value) = text.strip_prefix("--cache-dir=") {
                            if value.is_empty() {
                                return Err("--cache-dir requires a non-empty directory".into());
                            }
                            cli.cache_dir = Some(PathBuf::from(value));
                            continue;
                        }
                        if let Some(value) = text.strip_prefix("--cache-mb=") {
                            cli.cache_mb = Some(parse_cache_mb(value)?);
                            continue;
                        }
                        if text.starts_with('-') && text != "-" {
                            return Err(format!("unknown option: {text}"));
                        }
                    }
                }
            }
        }
        if cli.path.is_some() {
            return Err("only one image file can be opened at a time".into());
        }
        cli.path = Some(PathBuf::from(arg));
    }
    Ok(Parsed::Run(cli))
}

fn parse_cache_mb(value: &str) -> Result<u64, String> {
    value
        .parse::<u64>()
        .map_err(|_| format!("invalid --cache-mb value: {value}"))
}

pub fn env_args() -> impl Iterator<Item = OsString> {
    std::env::args_os().skip(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Parsed, String> {
        parse_args(args.iter().map(OsString::from))
    }

    #[test]
    fn parses_paths_and_options() {
        let Parsed::Run(cli) = parse(&[
            "--cache-dir",
            "D:/cache",
            "--cache-mb=64",
            "--rebuild",
            "photo.jxl",
        ])
        .unwrap() else {
            panic!("expected run");
        };
        assert_eq!(cli.path, Some(PathBuf::from("photo.jxl")));
        assert_eq!(cli.cache_dir, Some(PathBuf::from("D:/cache")));
        assert_eq!(cli.cache_mb(), 64);
        assert!(cli.rebuild);
        assert!(!cli.info && !cli.build_cache);
    }

    #[test]
    fn empty_invocation_opens_empty_window() {
        let Parsed::Run(cli) = parse(&[]).unwrap() else {
            panic!("expected run");
        };
        assert_eq!(cli.path, None);
        assert_eq!(cli.cache_mb(), DEFAULT_CACHE_MB);
    }

    #[test]
    fn supports_double_dash_and_dash_filenames() {
        let Parsed::Run(cli) = parse(&["--", "--weird-name.jpg"]).unwrap() else {
            panic!("expected run");
        };
        assert_eq!(cli.path, Some(PathBuf::from("--weird-name.jpg")));
        let Parsed::Run(cli) = parse(&["-"]).unwrap() else {
            panic!("expected run");
        };
        assert_eq!(cli.path, Some(PathBuf::from("-")));
    }

    #[test]
    fn help_and_version_short_circuit() {
        assert_eq!(parse(&["--help", "ignored"]).unwrap(), Parsed::Help);
        assert_eq!(parse(&["-V"]).unwrap(), Parsed::Version);
    }

    #[test]
    fn rejects_invalid_usage() {
        assert!(parse(&["--nope"]).is_err());
        assert!(parse(&["--cache-dir"]).is_err());
        assert!(parse(&["--cache-mb", "lots"]).is_err());
        assert!(parse(&["a.jpg", "b.jpg"]).is_err());
        assert_eq!(
            parse(&["--cache-mb=", "x"]).unwrap_err(),
            "invalid --cache-mb value: "
        );
    }
}
