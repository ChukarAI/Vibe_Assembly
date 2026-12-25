//! Vibe Assembly desktop - a native Zed-style workbench.
//!
//! The workbench reads the real `.ai/` workspace, the RepoMap, the immutable
//! session DAG, compiler diagnostics, and the harness surfaces. It uses
//! GPUI directly: no web view, no npm runtime, no Electron shell.

// Release builds are a GUI application: on Windows they link the GUI
// subsystem, so no console window opens beside the workbench. Debug builds
// keep the console subsystem so logs, panics, and the `--help` / `--version`
// early exits stay visible while developing.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod assistant_panel;
mod bottom_drawer;
mod branding;
mod command_palette;
mod design;
mod editor_pane;
mod graph_view;
mod left_dock;
mod overlay;
mod spell;
mod state;
mod theme;
mod ui_kit;
mod widgets;

use std::path::PathBuf;

use gpui::prelude::*;
use gpui::{
    px, size, App, Application, TitlebarOptions, WindowBackgroundAppearance, WindowBounds,
    WindowOptions,
};
use va_core::modes::{ExecutionMode, LanguageLens};
use va_core::state::Workspace;

use crate::state::{Workbench, WorkbenchState};

// ADR-228: --help/--version and the early-exit diagnostics
// print fail-closed, as in the CLI binaries (ADR-227);
// std's macros panicked on /dev/full and swallowed a
// read-only descriptor. The workbench itself is untouched.
use va_core::{va_eprintln as eprintln, va_println as println};

#[derive(Debug, Default, PartialEq, Eq)]
struct DesktopArgs {
    start: Option<PathBuf>,
    sample: Option<Sample>,
    workbench: bool,
    overlay_demo: bool,
    mode: Option<ExecutionMode>,
    lang: Option<LanguageLens>,
    model: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
enum DesktopAction {
    Launch(DesktopArgs),
    Version,
    Help,
}

const DESKTOP_HELP: &str = "Vibe Assembly desktop

Usage:
  vibe-assembly-desktop [OPTIONS] [ROOT]

Options:
      --design-preview             Open the Obsidian design preview
      --design-preview-friendly    Open the Paper & Ink preview
      --design-preview-midnight    Open the Midnight preview
      --design-preview-studio      Open the Studio preview
      --design-preview-glass       Open the Liquid Glass preview
      --workbench                  Open the workspace editor workbench
      --overlay-demo               Play the non-mutating yellow cursor overlay demo
      --root <PATH>                Workspace root (discovered upward)
      --mode <MODE>                Initial mode: code, web, chat, debug
      --lang <LANG>                Initial language: auto, rust, c, python, ts, go
      --model <MODEL>              Initial router model or combo
  -h, --help                       Print this help and exit
  -V, --version                    Print version and exit

Value options also accept --option=value. Use -- before a root path
that starts with a dash. One surface flag at a time: design previews,
--workbench, and --overlay-demo do not combine, and each option may
be given once. A design preview (and the bare launch, which opens
the shipped preview) takes --mode only: a root, --lang, or --model
beside it refuses; add a root or --workbench for the workspace.";

fn option_value(
    args: &mut (impl Iterator<Item = std::ffi::OsString> + ?Sized),
    option: &str,
) -> Result<std::ffi::OsString, String> {
    let Some(value) = args.next() else {
        return Err(format!("{option} requires a value"));
    };
    // A following flag is a missing value, not a value: `--mode
    // --help` must not launch in a mode named "--help". Dash-leading
    // values stay available through the --option=value form.
    if value.is_empty() || value.to_str().is_some_and(|v| v.starts_with('-')) {
        return Err(format!("{option} requires a value"));
    }
    Ok(value)
}

fn text_value(value: std::ffi::OsString, option: &str) -> Result<String, String> {
    let text = value
        .into_string()
        .map_err(|_| format!("{option} value is not valid UTF-8"))?;
    if text.trim().is_empty() {
        return Err(format!("{option} requires a value"));
    }
    Ok(text)
}

fn set_once<T>(slot: &mut Option<T>, value: T, option: &str) -> Result<(), String> {
    if slot.is_some() {
        return Err(format!("{option} given more than once"));
    }
    *slot = Some(value);
    Ok(())
}

/// A model id from flag or environment (ADR-208): trimmed,
/// then the one shared usable-token rule (ADR-386: no
/// whitespace, control, or invisible/direction characters,
/// bounded). A spaced or spoof-bearing value used to ride
/// into VIBE_MODEL and the catalogue as a model that
/// cannot exist.
fn validate_model_id(value: &str, source: &str) -> Result<String, String> {
    let trimmed = value.trim();
    if !va_core::allocator::usable_model_id(trimmed) {
        return Err(format!(
            "{source}: model id must be one token of at most 512 chars"
        ));
    }
    Ok(trimmed.to_string())
}

/// Environment selector (ADR-208): absent/blank is unset; a
/// non-UTF8 value is an error naming the variable, never a
/// silent default (the ADR-185 rule for invalid values,
/// extended to undecodable ones).
fn env_selector_value(
    name: &str,
    value: Option<&std::ffi::OsStr>,
) -> Result<Option<String>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(text) = value.to_str() else {
        return Err(format!("{name} is set to a non-UTF8 value"));
    };
    if text.trim().is_empty() {
        return Ok(None);
    }
    Ok(Some(text.to_string()))
}

/// Parse desktop arguments fail-closed (ADR-185). The old parser
/// silently defaulted an invalid `--mode`/`--lang` to Code/Auto,
/// let a second root or repeated option overwrite the first, let
/// conflicting surface flags shadow each other by position in
/// `main`, and panicked on a non-UTF-8 argument via `env::args`.
/// Every one of those now refuses with the fix named; root paths
/// stay `OsString` so a non-UTF-8 workspace path still launches.
fn parse_desktop_args(
    args: impl IntoIterator<Item = std::ffi::OsString>,
) -> Result<DesktopAction, String> {
    let mut parsed = DesktopArgs::default();
    let mut args = args.into_iter();
    let mut positional_only = false;
    while let Some(arg) = args.next() {
        if positional_only {
            set_once(&mut parsed.start, PathBuf::from(arg), "root")?;
            continue;
        }
        let Some(text) = arg.to_str() else {
            // A non-UTF-8 argument can only be a root path.
            set_once(&mut parsed.start, PathBuf::from(arg), "root")?;
            continue;
        };
        // --option=value form for the four value options.
        let (flag, inline_value) = match text.split_once('=') {
            Some((flag, value)) if matches!(flag, "--root" | "--mode" | "--lang" | "--model") => {
                (flag, Some(std::ffi::OsString::from(value)))
            }
            _ => (text, None),
        };
        let take_value =
            |args: &mut dyn Iterator<Item = std::ffi::OsString>| match inline_value.clone() {
                Some(value) if !value.is_empty() => Ok(value),
                Some(_) => Err(format!("{flag} requires a value")),
                None => option_value(args, flag),
            };
        match flag {
            // ADR-455: a stated argument after a display flag
            // refuses instead of dropping behind the display,
            // as in the CLI and agent binaries.
            "-V" | "--version" | "-h" | "--help" => {
                if let Some(trailing) = args.next() {
                    return Err(format!(
                        "stated argument {trailing:?} after `{flag}` would be dropped: {flag} displays and exits, so drop the trailing argument(s), or state {flag} last; nothing was executed"
                    ));
                }
                return Ok(if matches!(flag, "-V" | "--version") {
                    DesktopAction::Version
                } else {
                    DesktopAction::Help
                });
            }
            "--" => positional_only = true,
            "--design-preview"
            | "--design-preview-friendly"
            | "--design-preview-midnight"
            | "--design-preview-studio"
            | "--design-preview-glass" => {
                let sample = match flag {
                    "--design-preview" => Sample::Obsidian,
                    "--design-preview-friendly" => Sample::Paper,
                    "--design-preview-midnight" => Sample::Midnight,
                    "--design-preview-studio" => Sample::Studio,
                    _ => Sample::Glass,
                };
                set_once(&mut parsed.sample, sample, "design preview")?;
            }
            "--workbench" => {
                if parsed.workbench {
                    return Err("--workbench given more than once".to_string());
                }
                parsed.workbench = true;
            }
            "--overlay-demo" => {
                if parsed.overlay_demo {
                    return Err("--overlay-demo given more than once".to_string());
                }
                parsed.overlay_demo = true;
            }
            "--root" => {
                let value = take_value(&mut args)?;
                set_once(&mut parsed.start, PathBuf::from(value), "--root")?;
            }
            "--mode" => {
                let value = text_value(take_value(&mut args)?, "--mode")?;
                let mode = value
                    .parse::<ExecutionMode>()
                    .map_err(|e| format!("--mode: {e}"))?;
                set_once(&mut parsed.mode, mode, "--mode")?;
            }
            "--lang" => {
                let value = text_value(take_value(&mut args)?, "--lang")?;
                let lang = value
                    .parse::<LanguageLens>()
                    .map_err(|e| format!("--lang: {e}"))?;
                set_once(&mut parsed.lang, lang, "--lang")?;
            }
            "--model" => {
                let value = text_value(take_value(&mut args)?, "--model")?;
                let value = validate_model_id(&value, "--model")?;
                set_once(&mut parsed.model, value, "--model")?;
            }
            other if other.starts_with('-') && other != "-" => {
                return Err(format!("unknown option '{other}'"))
            }
            other => {
                if other.is_empty() {
                    return Err("root path must not be empty".to_string());
                }
                set_once(&mut parsed.start, PathBuf::from(other), "root")?;
            }
        }
    }
    // One surface at a time: main() used to pick by branch order and
    // silently ignore the rest of the command line.
    let surfaces = usize::from(parsed.sample.is_some())
        + usize::from(parsed.workbench)
        + usize::from(parsed.overlay_demo);
    if surfaces > 1 {
        return Err(
            "choose one surface: a design preview, --workbench, or --overlay-demo".to_string(),
        );
    }
    if parsed.overlay_demo
        && (parsed.start.is_some()
            || parsed.mode.is_some()
            || parsed.lang.is_some()
            || parsed.model.is_some())
    {
        return Err("--overlay-demo takes no root, --mode, --lang, or --model".to_string());
    }
    // ADR-355: a design preview receives the mode only, so
    // a stated root, --lang, or --model beside it dropped
    // silently (the glass preview showed the launch
    // checkout, never the stated root); the bare launch
    // opens the shipped preview, so --lang and --model
    // dropped there too. Refuse naming the workspace
    // surface where the selector binds, as the overlay
    // demo already refuses its unbindable selectors.
    if parsed.sample.is_some() {
        if parsed.start.is_some() {
            return Err(
                "a design preview takes no root and would ignore it; drop the root, or use --workbench <root> for the workspace surface"
                    .to_string(),
            );
        }
        if parsed.lang.is_some() {
            return Err(
                "--lang would be ignored beside a design preview (the preview takes --mode only); drop --lang, or use --workbench for the workspace surface"
                    .to_string(),
            );
        }
        if parsed.model.is_some() {
            return Err(
                "--model would be ignored beside a design preview (the preview takes --mode only); drop --model, or use --workbench for the workspace surface"
                    .to_string(),
            );
        }
    } else if !parsed.workbench && parsed.start.is_none() {
        if parsed.lang.is_some() {
            return Err(
                "--lang would be ignored on the bare launch, which opens the design preview surface; add a root or --workbench to open the workspace, or drop --lang"
                    .to_string(),
            );
        }
        if parsed.model.is_some() {
            return Err(
                "--model would be ignored on the bare launch, which opens the design preview surface; add a root or --workbench to open the workspace, or drop --model"
                    .to_string(),
            );
        }
    }
    Ok(DesktopAction::Launch(parsed))
}

fn main() {
    // ADR-229: panic messages take the same terminal-safe
    // path as the CLI binaries' prints.
    va_core::process::install_terminal_safe_panic_hook();
    let args = parse_desktop_args(std::env::args_os().skip(1)).unwrap_or_else(|error| {
        eprintln!("vibe-assembly-desktop: {error}\nTry '--help' for usage.");
        std::process::exit(2);
    });
    let args = match args {
        DesktopAction::Version => {
            println!("vibe-assembly-desktop {}", env!("CARGO_PKG_VERSION"));
            return;
        }
        DesktopAction::Help => {
            println!("{DESKTOP_HELP}");
            return;
        }
        DesktopAction::Launch(args) => args,
    };

    if args.overlay_demo {
        if let Err(error) = crate::overlay::run_overlay_demo() {
            eprintln!("vibe-assembly-desktop: {error}");
            std::process::exit(1);
        }
        return;
    }

    // Flag values were validated by the parser; the environment
    // fallbacks get the same treatment (ADR-185): a set-but-invalid
    // VIBE_MODE/VIBE_LANG is an error naming the variable, never a
    // silent default to Code/Auto. Empty counts as unset.
    let env_selector = |name: &str| -> Option<String> {
        match env_selector_value(name, std::env::var_os(name).as_deref()) {
            Ok(value) => value,
            Err(error) => {
                eprintln!("vibe-assembly-desktop: {error}\nTry '--help' for usage.");
                std::process::exit(2);
            }
        }
    };
    let mode = match args.mode {
        Some(mode) => mode,
        None => match env_selector("VIBE_MODE") {
            Some(value) => value.parse::<ExecutionMode>().unwrap_or_else(|e| {
                eprintln!("vibe-assembly-desktop: VIBE_MODE: {e}\nTry '--help' for usage.");
                std::process::exit(2);
            }),
            None => ExecutionMode::Code,
        },
    };
    let language = match args.lang {
        Some(lang) => lang,
        None => match env_selector("VIBE_LANG") {
            Some(value) => value.parse::<LanguageLens>().unwrap_or_else(|e| {
                eprintln!("vibe-assembly-desktop: VIBE_LANG: {e}\nTry '--help' for usage.");
                std::process::exit(2);
            }),
            None => LanguageLens::Auto,
        },
    };
    if let Some(model) = &args.model {
        std::env::set_var("VIBE_MODEL", model);
    }
    std::env::set_var("VIBE_MODE", mode.as_str());
    std::env::set_var("VIBE_LANG", language.as_str());

    if let Some(sample) = args.sample {
        run_preview(mode, sample);
        return;
    }

    // A bare launch opens the Liquid Glass surface; the workspace workbench
    // needs an explicit `--workbench` or a root path because it requires a repo.
    if !args.workbench && args.start.is_none() {
        run_preview_shipped(mode);
        return;
    }

    let model = match args.model.clone() {
        Some(model) => model,
        None => match env_selector("VIBE_MODEL") {
            Some(value) => validate_model_id(&value, "VIBE_MODEL").unwrap_or_else(|error| {
                eprintln!("vibe-assembly-desktop: {error}\nTry '--help' for usage.");
                std::process::exit(2);
            }),
            None => "auto-combo".to_string(),
        },
    };

    let start = args
        .start
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

    match Workspace::discover(&start) {
        Some(root) => run(Workspace::load(&root), None, mode, language, model),
        None => {
            let shown = start.display().to_string();
            run(
                Workspace::load(&start),
                Some(format!("Searched upward from: {shown}")),
                mode,
                language,
                model,
            );
        }
    }
}

/// ADR-463: a window that cannot open (no display on a
/// headless first launch, a refused window server) names
/// the failure and exits 1, like the overlay demo and the
/// argument parser, instead of panicking at 101 through
/// expect with a thread message a stranger cannot act on.
fn open_window_or_exit<T>(opened: Result<T, impl std::fmt::Display>, what: &str) -> T {
    match opened {
        Ok(window) => window,
        Err(error) => {
            eprintln!("vibe-assembly-desktop: failed to open {what}: {error}");
            std::process::exit(1);
        }
    }
}

fn run(
    workspace: Workspace,
    error: Option<String>,
    mode: ExecutionMode,
    language: LanguageLens,
    model: String,
) {
    Application::new()
        .with_assets(branding::BrandAssets)
        .run(move |cx: &mut App| {
            theme::init_fonts(cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::centered(size(px(1440.0), px(900.0)), cx)),
                titlebar: Some(TitlebarOptions {
                    title: Some("Vibe Assembly".into()),
                    appears_transparent: true,
                    traffic_light_position: None,
                }),
                window_min_size: Some(size(px(1120.0), px(720.0))),
                window_background: WindowBackgroundAppearance::Opaque,
                app_id: Some("vibe-assembly".to_string()),
                ..Default::default()
            };

            let _window = open_window_or_exit(
                cx.open_window(options, move |window, cx| {
                    let state = WorkbenchState::new(workspace, error, mode, language, model);
                    let view = cx.new(|cx| Workbench::new(state, cx));
                    let focus = view.read(cx).composer_focus.clone();
                    focus.focus(window);
                    view
                }),
                "the Vibe Assembly workbench window",
            );

            cx.activate(true);
        });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sample {
    Obsidian,
    Paper,
    Midnight,
    Studio,
    Glass,
}

fn run_preview_shipped(mode: ExecutionMode) {
    run_preview_window(mode, Sample::Glass, "Vibe Assembly");
}

fn run_preview(mode: ExecutionMode, sample: Sample) {
    let title = match sample {
        Sample::Obsidian => "Vibe Assembly - Design Preview",
        Sample::Paper => "Vibe Assembly - Paper & Ink",
        Sample::Midnight => "Vibe Assembly - Midnight Paper",
        Sample::Studio => "Vibe Assembly - Studio",
        Sample::Glass => "Vibe Assembly - Liquid Glass",
    };
    run_preview_window(mode, sample, title);
}

fn run_preview_window(mode: ExecutionMode, sample: Sample, title: &'static str) {
    Application::new()
        .with_assets(branding::BrandAssets)
        .run(move |cx: &mut App| {
            theme::init_fonts(cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::centered(size(px(1440.0), px(900.0)), cx)),
                titlebar: Some(TitlebarOptions {
                    title: Some(title.into()),
                    appears_transparent: true,
                    traffic_light_position: None,
                }),
                window_min_size: Some(size(px(1120.0), px(720.0))),
                window_background: WindowBackgroundAppearance::Opaque,
                app_id: Some("vibe-assembly".to_string()),
                ..Default::default()
            };

            match sample {
                Sample::Obsidian => {
                    open_window_or_exit(
                        cx.open_window(options, move |_window, cx| {
                            cx.new(|_| design::preview::DesignPreview::new(mode))
                        }),
                        "the design preview window",
                    );
                }
                Sample::Paper => {
                    open_window_or_exit(
                        cx.open_window(options, move |_window, cx| {
                            cx.new(|_| design::friendly::FriendlyPreview::new(mode))
                        }),
                        "the design preview window",
                    );
                }
                Sample::Midnight => {
                    open_window_or_exit(
                        cx.open_window(options, move |_window, cx| {
                            cx.new(|_| design::midnight::MidnightPreview::new(mode))
                        }),
                        "the design preview window",
                    );
                }
                Sample::Studio => {
                    open_window_or_exit(
                        cx.open_window(options, move |_window, cx| {
                            cx.new(|_| design::studio::StudioPreview::new(mode))
                        }),
                        "the design preview window",
                    );
                }
                Sample::Glass => {
                    open_window_or_exit(
                        cx.open_window(options, move |_window, cx| {
                            cx.new(|cx| design::glass::GlassPreview::new(mode, cx))
                        }),
                        "the design preview window",
                    );
                }
            }

            cx.activate(true);
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn args(values: &[&str]) -> Vec<std::ffi::OsString> {
        values.iter().map(std::ffi::OsString::from).collect()
    }

    #[test]
    fn desktop_env_selector_and_model_id_fail_closed() {
        use std::ffi::OsStr;
        assert_eq!(env_selector_value("VIBE_MODE", None).unwrap(), None);
        assert_eq!(
            env_selector_value("VIBE_MODE", Some(OsStr::new(" "))).unwrap(),
            None
        );
        assert_eq!(
            env_selector_value("VIBE_MODE", Some(OsStr::new("chat"))).unwrap(),
            Some("chat".to_string())
        );
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let err =
                env_selector_value("VIBE_MODE", Some(OsStr::from_bytes(&[0xff]))).unwrap_err();
            assert!(err.contains("VIBE_MODE"), "{err}");
        }
        assert_eq!(
            validate_model_id(" qwen/qwen4-35b-a3b ", "VIBE_MODEL").unwrap(),
            "qwen/qwen4-35b-a3b"
        );
        for bad in ["", "a b", "a\nb", "a\u{1b}b"] {
            assert!(validate_model_id(bad, "--model").is_err(), "{bad:?}");
        }
        assert!(parse_desktop_args(args(&["--model", "a b"])).is_err());
    }

    #[test]
    fn desktop_version_flags_exit_before_launch() {
        for flag in ["--version", "-V"] {
            assert!(matches!(
                parse_desktop_args(args(&[flag])),
                Ok(DesktopAction::Version)
            ));
            // ADR-455: a stated argument after the display
            // flag refuses instead of dropping behind it.
            let err = parse_desktop_args(args(&[flag, "--mode", "bogus"])).unwrap_err();
            assert!(err.contains("would be dropped"), "{err}");
        }
    }

    #[test]
    fn desktop_help_flags_exit_before_launch() {
        for flag in ["--help", "-h"] {
            assert!(matches!(
                parse_desktop_args(args(&[flag])),
                Ok(DesktopAction::Help)
            ));
            // ADR-455: a stated argument after the display
            // flag refuses instead of dropping behind it.
            let err = parse_desktop_args(args(&[flag, "bogus"])).unwrap_err();
            assert!(err.contains("would be dropped"), "{err}");
        }
        for option in [
            "--design-preview",
            "--design-preview-friendly",
            "--design-preview-midnight",
            "--design-preview-studio",
            "--design-preview-glass",
            "--workbench",
            "--overlay-demo",
            "--root",
            "--mode",
            "--lang",
            "--model",
        ] {
            assert!(DESKTOP_HELP.contains(option), "missing help for {option}");
        }
    }

    #[test]
    fn desktop_workbench_root_and_positional_root_parse() {
        let Ok(DesktopAction::Launch(parsed)) =
            parse_desktop_args(args(&["--workbench", "--root", "."]))
        else {
            panic!("workbench must launch");
        };
        assert!(parsed.workbench);
        assert_eq!(parsed.start.as_deref(), Some(Path::new(".")));

        let Ok(DesktopAction::Launch(parsed)) = parse_desktop_args(args(&["workspace"])) else {
            panic!("positional root must launch");
        };
        assert_eq!(parsed.start.as_deref(), Some(Path::new("workspace")));
        assert!(!parsed.workbench);

        // ADR-355: selectors bind on the workspace surface;
        // beside the bare preview launch --lang/--model now
        // refuse instead of dropping (see
        // desktop_preview_selectors_bind_or_refuse).
        let Ok(DesktopAction::Launch(parsed)) = parse_desktop_args(args(&[
            "--workbench",
            "--mode",
            "debug",
            "--lang",
            "rust",
            "--model",
            "daily-free",
        ])) else {
            panic!("selectors must launch");
        };
        assert_eq!(parsed.mode, Some(ExecutionMode::Debug));
        assert_eq!(parsed.lang, Some(LanguageLens::Rust));
        assert_eq!(parsed.model.as_deref(), Some("daily-free"));
    }

    #[test]
    fn desktop_overlay_demo_parses_without_launching_gpui() {
        let Ok(DesktopAction::Launch(parsed)) = parse_desktop_args(args(&["--overlay-demo"]))
        else {
            panic!("overlay demo must launch");
        };
        assert!(parsed.overlay_demo);
        assert!(!parsed.workbench);
        assert!(parsed.start.is_none());
    }

    #[test]
    fn desktop_preview_selectors_bind_or_refuse() {
        // ADR-355: a design preview receives the mode only;
        // a stated root, --lang, or --model beside it (or
        // beside the bare launch, which opens the shipped
        // preview) used to drop silently, and the glass
        // preview showed the launch checkout instead of the
        // stated root. The overlay demo already refused its
        // unbindable selectors; the previews now match.
        for bad in [
            vec!["--design-preview", "--root", "ws"],
            vec!["--design-preview-glass", "ws"],
            vec!["--design-preview-friendly", "--lang", "ts"],
            vec!["--design-preview-studio", "--model", "daily-free"],
            vec!["--lang", "ts"],
            vec!["--model", "daily-free"],
            vec!["--mode", "chat", "--lang=ts"],
        ] {
            let err = match parse_desktop_args(args(&bad)) {
                Err(err) => err,
                Ok(action) => panic!("{bad:?} must refuse, got {action:?}"),
            };
            assert!(
                err.contains("preview"),
                "{bad:?} refusal must name the preview surface: {err}"
            );
        }
        // Survivors: the mode binds on every preview, and
        // root/lang/model bind on the workspace surfaces.
        for good in [
            vec!["--design-preview-glass", "--mode", "chat"],
            vec!["--mode", "chat"],
            vec!["--workbench", "--lang", "ts", "--model", "daily-free"],
            vec!["ws", "--lang", "ts", "--model", "daily-free"],
            vec![],
        ] {
            assert!(
                matches!(
                    parse_desktop_args(args(&good)),
                    Ok(DesktopAction::Launch(_))
                ),
                "{good:?} must launch"
            );
        }
    }

    #[test]
    fn desktop_rejects_unknown_flags_and_missing_values() {
        assert_eq!(
            parse_desktop_args(args(&["--unknown"])),
            Err("unknown option '--unknown'".to_string())
        );
        for flag in ["--root", "--mode", "--lang", "--model"] {
            assert_eq!(
                parse_desktop_args(args(&[flag])),
                Err(format!("{flag} requires a value"))
            );
        }
    }

    #[test]
    fn desktop_rejects_invalid_selectors_duplicates_and_conflicting_surfaces() {
        // ADR-185: invalid selectors refuse instead of silently
        // defaulting to Code/Auto.
        for bad in [
            vec!["--mode", "bogus"],
            vec!["--lang", "cobol"],
            vec!["--mode="],
            vec!["--model", "  "],
            vec![""],
            // Duplicates used to overwrite silently.
            vec!["one", "two"],
            vec!["--root", "one", "two"],
            vec!["two", "--root", "one"],
            vec!["--mode", "code", "--mode", "chat"],
            vec!["--workbench", "--workbench"],
            // Conflicting surfaces used to shadow by branch order.
            vec!["--workbench", "--overlay-demo"],
            vec!["--design-preview", "--design-preview-glass"],
            vec!["--design-preview-glass", "--workbench"],
            vec!["--overlay-demo", "--mode", "code"],
            vec!["--overlay-demo", "some-root"],
            vec!["--mode", "--help"],
        ] {
            assert!(
                parse_desktop_args(args(&bad)).is_err(),
                "{bad:?} must refuse"
            );
        }
        // --option=value and -- separator forms launch.
        let Ok(DesktopAction::Launch(parsed)) = parse_desktop_args(args(&[
            "--workbench",
            "--mode=chat",
            "--lang=ts",
            "--model=daily-free",
        ])) else {
            panic!("equals form must launch");
        };
        assert_eq!(parsed.mode, Some(ExecutionMode::Chat));
        assert_eq!(parsed.lang, Some(LanguageLens::TypeScript));
        let Ok(DesktopAction::Launch(parsed)) = parse_desktop_args(args(&["--", "-dash-root"]))
        else {
            panic!("dash root after -- must launch");
        };
        assert_eq!(parsed.start.as_deref(), Some(Path::new("-dash-root")));
    }
}
