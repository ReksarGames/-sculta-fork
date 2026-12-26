//! schnapps: Unix-composable headless 3D modeling CLI for AI agents.

use schnapps_core::render::{render_view_bytes, PreviewFormat};
use schnapps_core::{LintOptions, LintProfile, MeshInvariants, Scene, Unit};
use schnapps_lang::{
    eval_script_typed, spec_topic, Dialect, SPEC_COMPACT, SPEC_PIPE, SPEC_PIPE_GBNF,
};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process;

/// Text of the script at `path`. A model file (.glb, .gltf, .stl, .obj) reads as the script that
/// loads it, so `look`, `check`, `render` and `lint` take a finished model as they take a script.
pub(crate) fn read_script(path: &str) -> Result<String, String> {
    let p = Path::new(path);
    let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let name = p.file_name().and_then(|n| n.to_str()).filter(|n| !n.contains(['"', '\\', '\n']));
    match (ext.as_str(), name) {
        ("glb", Some(name)) if p.exists() => Ok(format!("load(\"{name}\", parts=true)\n")),
        ("gltf" | "stl" | "obj", Some(name)) if p.exists() => Ok(format!("model = load(\"{name}\")\n")),
        _ => std::fs::read_to_string(path).map_err(|e| format!("cannot read '{path}': {e}")),
    }
}

mod camera;
mod check;
mod look;
mod convert_cmd;
mod ledger;

const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Write one line to stdout, returning `false` cleanly when a downstream pipe (`head`, `grep -q`, etc.) closes early.
pub(crate) fn write_stdout_line(line: &str) -> bool {
    let mut out = io::stdout().lock();
    match writeln!(out, "{line}").and_then(|()| out.flush()) {
        Ok(()) => true,
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => false,
        Err(e) => {
            eprintln!("ERR: stdout write failed: {e}");
            process::exit(1);
        }
    }
}

const SCRIPT_OPTIONS: &str = "[--dialect|-d pipe|compact] [--unit|-u UNIT] [--chord-tol LEN] [--strict|--no-strict] [--no-fs] [--allow-import-dir|--fs-root DIR] [--json] [--critique] [--profile general|mechanical|print] [--raw-box] [--contact-tolerance LEN] [--seat-tolerance LEN] [--report-disjoint] [--budget] [--scene] [--pivot origin|center|base] [--smooth DEG]";
/// `schnapps render` flags that take a value (passed to `RenderOptions::set`, or `--sheet`).
const LOOK_VALUE_FLAGS: &[&str] = &[
    "--az",
    "--el",
    "--target",
    "--focus",
    "--highlight",
    "--title",
    "--sheet",
    "--hide",
    "--cols",
    "--bg",
];
/// `schnapps render` switches: flag, option key, value.
const LOOK_BOOL_FLAGS: &[(&str, &str, &str)] = &[
    ("--ortho", "ortho", "true"),
    ("--persp", "ortho", "false"),
    ("--wire", "wire", "true"),
    ("--wireframe", "wire", "true"),
    ("--labels", "labels", "true"),
    ("--colliders", "colliders", "true"),
    ("--grid", "grid", "true"),
    ("--no-outline", "outline", "false"),
    ("--no-ao", "ao", "false"),
    ("--no-tex", "textures", "false"),
    ("--no-ref", "refs", "false"),
    ("--no-scale", "scale_bar", "false"),
    ("--no-info", "info", "false"),
];

/// `schnapps render` / `eval --render` through the look renderer: whole scene (or only `only`)
/// with textures and overlays; the default `quad` view becomes a front/right/top/3-4 sheet and
/// `--view sheet` the reference-sheet views. `size` is per tile for `render` and the total
/// width for `eval` (`size_is_total`, its old 512 px quad).
#[allow(clippy::too_many_arguments)]
fn render_look(
    scene: &Scene,
    base: &schnapps_core::render::look::RenderOptions,
    sheet: Option<&str>,
    view: &str,
    explicit_angle: bool,
    part: Option<&str>,
    zoom: f64,
    size: Option<usize>,
    size_is_total: bool,
    only: Option<&str>,
    out: &Path,
) -> Result<(), schnapps_core::SceneError> {
    use schnapps_core::render::look::{sheet_tiles, DEFAULT_SHEET};
    let err = schnapps_core::SceneError::OpFailed;
    let mut o = base.clone();
    let quad = view.eq_ignore_ascii_case("quad") || view.eq_ignore_ascii_case("all");
    let named_sheet = view.eq_ignore_ascii_case("sheet");
    if !quad && !named_sheet {
        o.set_view(view).map_err(err)?;
    } else if part.is_some() && !explicit_angle {
        o.set_view("34").map_err(err)?;
    }
    if let Some(p) = part {
        o.focus = vec![p.to_string()];
    }
    if zoom != 1.0 {
        o.zoom = zoom;
    }
    let tiles = sheet
        .or(named_sheet.then_some(DEFAULT_SHEET))
        .or((quad && part.is_none() && !explicit_angle).then_some("front;right;top;34"));
    let mut px = size.unwrap_or(if tiles.is_some() { 512 } else { 768 });
    if let (true, Some(t)) = (size_is_total, tiles) {
        px /= o.sheet_cols(sheet_tiles(t).len());
    }
    let px = px.clamp(16, 4096);
    (o.width, o.height) = (px, px);
    let img = scene.look_with(&o, tiles, only)?;
    for n in &img.notes {
        eprintln!("NOTE: {n}");
    }
    std::fs::write(out, img.to_png()).map_err(|e| err(format!("write {}: {e}", out.display())))
}

const LOOK_OPTIONS: &str = "[--az DEG --el DEG] [--ortho|--persp] [--target X,Y,Z] [--focus A,B] [--highlight A,B] [--sheet \"34,left,front,top,back\"] [--cols N] [--bg white|grey|black|RRGGBB] [--hide \"A,B*\"] [--colliders] [--wire] [--labels] [--grid] [--no-outline] [--no-ao] [--no-tex] [--no-ref] [--no-scale] [--no-info] [--title TEXT]";
const PREVIEW_OPTIONS: &str =
    "[--size PX] [--view quad|sheet|front|back|right|left|top|iso|34|AZ,EL] [--part NAME [--zoom F]] [--mode shaded|section|wire|scale] [--aa]";
const DRAW_OPTIONS: &str = "[--callouts] [--fit SPEC]";

const IMAGE: &str = if PreviewFormat::JPEG_ENABLED {
    "PNG|JPG|JPEG"
} else {
    "PNG"
};

fn command_usage(cmd: &str) -> Option<String> {
    let options = match cmd {
        "eval" | "lint" => format!(
            "{SCRIPT_OPTIONS} [--out|-o FILE] [--render {IMAGE}] [--draw SVG] {DRAW_OPTIONS} {PREVIEW_OPTIONS} {LOOK_OPTIONS} [file|-]"
        ),
        "render" => format!(
            "{SCRIPT_OPTIONS} (--out|-o|--render) {IMAGE} [--draw SVG] {DRAW_OPTIONS} [{PREVIEW_OPTIONS} {LOOK_OPTIONS} | --camera FILE] [file|-]"
        ),
        "draw" => format!(
            "{SCRIPT_OPTIONS} (--out|-o|--draw) SVG {DRAW_OPTIONS} [--render {IMAGE}] {PREVIEW_OPTIONS} [file|-]"
        ),
        "inspect" => "[--unit|-u m|cm|mm|um|in|ft] [--yup|--no-yup] [--json] <file.(glb|gltf|obj|stl|3mf|ply|off|usda|usdz|dae|amf|x3d|wrl|fbx|vox|dxf|svg)>".into(),
        "convert" => "[--from FMT] [--to FMT] [--dialect|-d pipe|compact] [--from-unit UNIT] [--to-unit|--unit|-u UNIT] [--from-up auto|y|z] [--to-up auto|y|z] [--merge] [--repair] [--ascii|--binary] [--extrude DEPTH] [--section Z] [--voxel-res N] [--pivot origin|center|base] [--smooth DEG] [--size PX] [--view quad|front|back|right|left|top|iso] [--json] [--out|-o FILE]... <input> [output]".into(),
        "ledger" => "[--json] [--schema-tokens N] [--skill-file FILE]... [--transcript FILE]... [--vision-tokens-per-image N] [session.jsonl|-]".into(),
        "spec" => "[--dialect|-d pipe|compact] [--topic|-t TOPIC | TOPIC] [--gbnf]".into(),
        "look" => look::USAGE.into(),
        "check" => check::USAGE.into(),
        "doctor" => "[--json]".into(),
        "version" => return Some("schnapps version | schnapps --version | schnapps -V".into()),
        _ => return None,
    };
    Some(format!("schnapps {cmd} {options}"))
}

fn print_help() {
    let general_gap = LintOptions::for_profile(LintProfile::General).grazing_ratio;
    let mechanical_gap = LintOptions::for_profile(LintProfile::Mechanical).grazing_ratio;
    let usage = [
        "eval", "lint", "render", "draw", "look", "check", "inspect", "convert", "ledger", "spec", "doctor",
        "version",
    ]
    .iter()
    .filter_map(|cmd| command_usage(cmd))
    .collect::<Vec<_>>()
    .join("\n  ");
    write_stdout_line(&format!(
        "schnapps {VERSION} — pure-Rust headless 3D polyhedral modeling engine for AI agents\n\n\
         USAGE:\n  {usage}\n  schnapps help [subcommand]\n  schnapps --help\n\n\
         KEY OPTIONS:\n\
           --scene               Export/render/draw ALL named parts together\n\
                                 (default without --scene exports ONLY the last-modified part)\n\
           --out, -o FILE        Write a mesh or {IMAGE}. Repeat or separate paths with commas for eval and lint.\n\
           --render {IMAGE}          Render preview with the look renderer (textures, outlines; takes the\n\
                                 `schnapps render` flags below; --scene for the full assembly)\n\
           --view VIEW           Preview angle: quad|sheet|front|back|right|left|top|iso|34|AZ,EL\n\
                                 (default: quad; 34 = front-left 3/4 as on reference sheets, iso = front-right)\n\
           --mode MODE           Preview mode: shaded|section|wire|scale (default: shaded = look renderer)\n\
           --aa                  Enable 2x supersampled antialiasing on PNG previews\n\
           --size PX             Preview PNG size in pixels (default: 512)\n\
           --part NAME           Close-up of one part in its scene: perspective, lit; --view az,el (deg,\n\
                                 az 0 = front, 90 = right) or a named view; --zoom F (default 1 = fit)\n\
           schnapps render         Whole scene, textured (PNG), sRGB/linear as glTF; any camera: --view NAME|AZ,EL\n\
                                 (also --view=-125,18, --az -125 --el 18), --ortho|--persp, --zoom F,\n\
                                 --target X,Y,Z, --focus A,B (frame parts); overlays --wire --labels --grid,\n\
                                 --highlight A,B (others greyed, hidden parts show orange), --no-outline\n\
                                 --no-ao --no-tex --no-ref (refimage planes) --no-scale --no-info;\n\
                                 --sheet \"34,left,front,top,back\" = labelled tiles (--size = tile px;\n\
                                 tiles AZ:EL, or ';'-separated AZ,EL); default view = front/right/top/3-4 sheet\n\
           --camera FILE         Render one JSON camera frame (eye, target, up, width, height,\n\
                                 and ortho_height or fov_y_degrees)\n\
           --draw SVG            Emit 3-view orthographic blueprint SVG (combine with --scene for full assembly)\n\
           --callouts            Opt-in Ø bore and bolt-circle callouts on SVG blueprints\n\
           --fit SPEC            Attach designer-supplied fit designation (e.g. H7 or 20=H7; repeatable, implies --callouts)\n\
           --unit, -u UNIT       Model unit: m|cm|mm|um|in|ft (default: m)\n\
          --chord-tol LEN       Max radial chord error for circular features in model units (#880)\n\
           --strict/--no-strict  Enforce watertight manifold geometry and reject perturbed Boolean results (default: --strict)\n\
           --critique            Run deterministic craftsmanship lint & assembly contact checks\n\
           --contact-tolerance L Absolute NEAR_GAP window in model units\n\
                                 (default: {general_gap:e} * each pair's bounding-box diagonal, {mechanical_gap:e} with --profile mechanical|print)\n\
           --seat-tolerance L    Overlap depth (model units) reported as INFO SEATED, not PART_INTERSECTION\n\
                                 (default: 3 mm in the model unit; 0 disables)\n\
           --report-disjoint     Also list DISJOINT pairs in the contact graph\n\
           --budget              Print triangle counts: top 25 assignments (parts and _locals) and\n\
                                 every exported part as a GLB reader counts them (index_count/3);\n\
                                 booleans with input/tool/result triangles (WARN over 20000)\n\
           --json                Emit machine-readable JSON observation to stdout\n\
           --pivot MODE          glTF node origin for every part: origin|center|base (default: origin)\n\
           --smooth DEG          Default auto-smooth angle for parts that never call smooth()/flat() (0 = flat)\n\
         \n\
         EXAMPLES:\n\
           schnapps eval --scene --out scene.glb --render preview.png scene.schnapps\n\
           schnapps check m.schnapps -o m.glb --target-tris 13000-15000 --budget \"Head=3000\" --ref sheet.png --ref-crop 822,38,126,401 --view left --hide Guide\n\
           schnapps convert part.3mf part.glb\n\
           schnapps convert --from-unit in --to-unit mm --from-up y model.obj -o model.stl,preview.png\n\
           schnapps spec --topic deform     # also: curves, uv, remesh, scene, organic, anim, stdlib, limits\n\
         \n\
         EXIT CODES:\n\
           0  Success\n\
           1  Script, I/O, or export error\n\
           2  Invalid CLI usage or flag\n\
           3  Strict manifold/invariant check failed"
    ));
}

// A following flag cannot be an option value. Leave negative numbers and "-" alone.
pub(crate) fn option_value(args: &[String], i: usize) -> Option<&str> {
    let value = args.get(i + 1)?;
    if value.starts_with("--") || matches!(value.as_bytes(), [b'-', c] if c.is_ascii_alphabetic()) {
        return None;
    }
    Some(value)
}

fn set_input_file(input: &mut Option<String>, arg: &str) {
    if input.is_some() {
        eprintln!("ERR: unexpected extra input file '{arg}' (only one script file is accepted)");
        process::exit(2);
    }
    *input = Some(arg.to_string());
}

fn is_help(arg: &str) -> bool {
    matches!(arg, "--help" | "-h")
}

fn unknown_command(cmd: &str) -> ! {
    if cmd == "docs" {
        eprintln!("ERR: unknown subcommand 'docs'. Run `schnapps spec` for the language reference or `schnapps --help` for usage.");
    } else {
        eprintln!("ERR: unknown subcommand '{cmd}'. Run `schnapps --help`.");
    }
    process::exit(2);
}

fn main() {
    schnapps_core::import::apply_env_import_limits();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_help();
        return;
    };
    if is_help(cmd)
        || (cmd == "help" && args.get(1).is_none_or(|arg| is_help(arg) || arg == "help"))
    {
        print_help();
        return;
    }
    let help_flag = args[1..]
        .iter()
        .take_while(|arg| arg.as_str() != "--")
        .any(|arg| is_help(arg));
    if cmd == "help" || (!matches!(cmd, "--version" | "-V") && help_flag) {
        let topic = if cmd == "help" { &args[1] } else { cmd };
        let usage = command_usage(topic).unwrap_or_else(|| unknown_command(topic));
        write_stdout_line(&format!(
            "USAGE:\n  {usage}\n\n  -h, --help  Print this help"
        ));
        return;
    }

    match cmd {
        "version" | "--version" | "-V" => {
            write_stdout_line(&format!("schnapps {VERSION}"));
            return;
        }
        "doctor" => {
            let mut as_json = false;
            for arg in args.iter().skip(1) {
                match arg.as_str() {
                    "--json" => as_json = true,
                    other => {
                        eprintln!(
                            "ERR: unknown argument '{other}' for `schnapps doctor`. Usage: schnapps doctor [--json]"
                        );
                        process::exit(2);
                    }
                }
            }
            let exe_path = std::env::current_exe().ok();
            let probe_tool = |bin: &str| -> Option<String> {
                std::process::Command::new(bin)
                    .arg("--version")
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                    .filter(|s| !s.is_empty())
            };
            let node_ver = probe_tool("node");
            let npm_ver = probe_tool("npm");

            let mut wasm_path: Option<PathBuf> = None;
            let mut candidates = Vec::new();
            if let Ok(cwd) = std::env::current_dir() {
                candidates.push(cwd.join("wasm").join("schnapps.wasm"));
            }
            if let Some(ref exe) = exe_path {
                for anc in exe.ancestors().take(4) {
                    candidates.push(anc.join("wasm").join("schnapps.wasm"));
                }
            }
            for cand in candidates {
                if cand.is_file() {
                    wasm_path = Some(cand);
                    break;
                }
            }
            let wasm_size = wasm_path
                .as_ref()
                .and_then(|p| std::fs::metadata(p).ok())
                .map(|m| m.len());

            let env_root = std::env::var("SCHNAPPS_MCP_ROOT");
            let (mcp_root_ok, mcp_root_status, mcp_roots, mcp_root_err) = match env_root {
                Err(std::env::VarError::NotPresent) => {
                    (true, "unrestricted", Vec::<String>::new(), None)
                }
                Err(std::env::VarError::NotUnicode(_)) => (
                    false,
                    "error",
                    Vec::new(),
                    Some("SCHNAPPS_MCP_ROOT is not valid UTF-8".into()),
                ),
                Ok(ref raw) if raw.is_empty() => (true, "unrestricted", Vec::<String>::new(), None),
                Ok(raw) => match schnapps_core::fs_roots::parse_roots_from(
                    std::iter::empty::<&str>(),
                    Some(raw),
                ) {
                    Ok(roots) => (
                        true,
                        "ok",
                        roots.into_iter().map(|p| p.display().to_string()).collect(),
                        None,
                    ),
                    Err(e) => (false, "error", Vec::new(), Some(e)),
                },
            };

            let ok = mcp_root_ok;
            if as_json {
                let payload = serde_json::json!({
                    "ok": ok,
                    "cli": {
                        "version": VERSION,
                        "os": std::env::consts::OS,
                        "arch": std::env::consts::ARCH,
                        "exe": exe_path.as_ref().map(|p| p.display().to_string()),
                    },
                    "wasm": {
                        "present": wasm_path.is_some(),
                        "path": wasm_path.as_ref().map(|p| p.display().to_string()),
                        "size_bytes": wasm_size,
                    },
                    "node": {
                        "present": node_ver.is_some(),
                        "version": node_ver,
                    },
                    "npm": {
                        "present": npm_ver.is_some(),
                        "version": npm_ver,
                    },
                    "mcp_root": {
                        "status": mcp_root_status,
                        "roots": mcp_roots,
                        "error": mcp_root_err,
                    }
                });
                write_stdout_line(&payload.to_string());
            } else {
                write_stdout_line(&format!(
                    "schnapps doctor ({VERSION} {}-{})",
                    std::env::consts::OS,
                    std::env::consts::ARCH
                ));
                if let (Some(p), Some(sz)) = (&wasm_path, wasm_size) {
                    write_stdout_line(&format!(
                        "  wasm:     present ({} bytes at {})",
                        sz,
                        p.display()
                    ));
                } else {
                    write_stdout_line("  wasm:     not found (optional)");
                }
                write_stdout_line(&format!(
                    "  node:     {}",
                    node_ver.as_deref().unwrap_or("not found (optional)")
                ));
                write_stdout_line(&format!(
                    "  npm:      {}",
                    npm_ver.as_deref().unwrap_or("not found (optional)")
                ));
                if let Some(ref err) = mcp_root_err {
                    write_stdout_line(&format!("  mcp_root: ERROR ({err})"));
                } else if mcp_roots.is_empty() {
                    write_stdout_line("  mcp_root: unrestricted (SCHNAPPS_MCP_ROOT unset)");
                } else {
                    write_stdout_line(&format!("  mcp_root: ok ({})", mcp_roots.join(", ")));
                }
                write_stdout_line(if ok { "OK" } else { "ERR: doctor check failed" });
            }
            if !ok {
                process::exit(1);
            }
            return;
        }
        "spec" => {
            let mut dialect = Dialect::Pipe;
            let mut gbnf = false;
            let mut topic: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--dialect" | "-d" => {
                        if option_value(&args, i).is_none() {
                            eprintln!("ERR: --dialect requires value (pipe|compact)");
                            process::exit(2);
                        }
                        dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                            eprintln!("ERR: {e}");
                            process::exit(2);
                        });
                        i += 2;
                    }
                    "--topic" | "-t" => {
                        if option_value(&args, i).is_none() {
                            eprintln!("ERR: --topic requires value (deform|curves|uv|remesh|scene|organic|anim|stdlib|limits)");
                            process::exit(2);
                        }
                        topic = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--gbnf" => {
                        gbnf = true;
                        i += 1;
                    }
                    arg if arg.starts_with('-') => {
                        eprintln!(
                            "ERR: unknown flag '{arg}' for `schnapps spec`. Run `schnapps --help`."
                        );
                        process::exit(2);
                    }
                    arg if topic.is_none() => {
                        topic = Some(arg.to_string());
                        i += 1;
                    }
                    arg => {
                        eprintln!("ERR: unexpected argument '{arg}' for `schnapps spec`. Run `schnapps --help`.");
                        process::exit(2);
                    }
                }
            }
            if let Some(t) = topic {
                match spec_topic(&t) {
                    Ok(s) => {
                        write_stdout_line(s);
                    }
                    Err(e) => {
                        eprintln!("ERR: {e}");
                        process::exit(2);
                    }
                }
            } else if gbnf {
                write_stdout_line(SPEC_PIPE_GBNF);
            } else {
                write_stdout_line(match dialect {
                    Dialect::Pipe => SPEC_PIPE,
                    Dialect::Compact => SPEC_COMPACT,
                });
            }
            return;
        }
        "convert" => {
            convert_cmd::run(&args);
            return;
        }
        "ledger" => {
            let mut as_json = false;
            let mut opts = ledger::LedgerOptions::default();
            let mut in_file: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    "--schema-tokens" => {
                        let Some(val) = option_value(&args, i) else {
                            eprintln!("ERR: --schema-tokens requires a non-negative integer");
                            process::exit(2);
                        };
                        opts.schema_tokens = val.parse::<usize>().unwrap_or_else(|_| {
                            eprintln!(
                                "ERR: invalid --schema-tokens '{val}' (expected integer >= 0)"
                            );
                            process::exit(2);
                        });
                        i += 2;
                    }
                    "--skill-file" => {
                        let Some(val) = option_value(&args, i) else {
                            eprintln!("ERR: --skill-file requires a file path");
                            process::exit(2);
                        };
                        opts.skill_files.push(PathBuf::from(val));
                        i += 2;
                    }
                    "--transcript" => {
                        let Some(val) = option_value(&args, i) else {
                            eprintln!(
                                "ERR: --transcript requires a host agent JSONL transcript path"
                            );
                            process::exit(2);
                        };
                        opts.transcript_files.push(PathBuf::from(val));
                        i += 2;
                    }
                    "--vision-tokens-per-image" => {
                        let Some(val) = option_value(&args, i) else {
                            eprintln!(
                                "ERR: --vision-tokens-per-image requires a non-negative integer"
                            );
                            process::exit(2);
                        };
                        let n = val.parse::<usize>().unwrap_or_else(|_| {
                            eprintln!("ERR: invalid --vision-tokens-per-image '{val}' (expected integer >= 0)");
                            process::exit(2);
                        });
                        opts.vision_tokens_override = Some(n);
                        i += 2;
                    }
                    arg if arg.starts_with('-') && arg != "-" => {
                        eprintln!("ERR: unknown flag '{arg}' for `schnapps ledger`. Run `schnapps help ledger`.");
                        process::exit(2);
                    }
                    arg => {
                        set_input_file(&mut in_file, arg);
                        i += 1;
                    }
                }
            }
            let raw = match in_file.as_deref() {
                None | Some("-") => {
                    let mut buf = String::new();
                    if let Err(e) = io::stdin().read_to_string(&mut buf) {
                        eprintln!("ERR: stdin read failed: {e}");
                        process::exit(1);
                    }
                    buf
                }
                Some(path) => match std::fs::read_to_string(path) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("ERR: cannot read '{path}': {e}");
                        process::exit(1);
                    }
                },
            };
            match ledger::analyze_jsonl(&raw, &opts) {
                Ok(report) => {
                    if as_json {
                        write_stdout_line(&report.to_json_value().to_string());
                    } else {
                        write_stdout_line(&report.format_text());
                    }
                }
                Err(e) => {
                    if as_json {
                        write_stdout_line(
                            &serde_json::json!({ "ok": false, "error": e }).to_string(),
                        );
                    } else {
                        eprintln!("ERR: {e}");
                    }
                    process::exit(1);
                }
            }
            return;
        }
        "inspect" => {
            let mut unit = Unit::default();
            let mut as_json = false;
            let mut yup: Option<bool> = None;
            let mut mesh_file: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--unit" | "-u" => {
                        if option_value(&args, i).is_none() {
                            eprintln!("ERR: --unit requires value (m|cm|mm|um|in|ft)");
                            process::exit(2);
                        }
                        unit = Unit::parse(&args[i + 1]).unwrap_or_else(|e| {
                            eprintln!("ERR: {e}");
                            process::exit(2);
                        });
                        i += 2;
                    }
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    "--yup" => {
                        yup = Some(true);
                        i += 1;
                    }
                    "--no-yup" => {
                        yup = Some(false);
                        i += 1;
                    }
                    arg if arg.starts_with('-') => {
                        eprintln!(
                            "ERR: unknown flag '{arg}' for `schnapps inspect`. Run `schnapps --help`."
                        );
                        process::exit(2);
                    }
                    arg if mesh_file.is_none() => {
                        mesh_file = Some(arg.to_string());
                        i += 1;
                    }
                    arg => {
                        eprintln!("ERR: unexpected extra argument '{arg}' for `schnapps inspect`");
                        process::exit(2);
                    }
                }
            }
            let Some(path_str) = mesh_file else {
                eprintln!("ERR: `schnapps inspect` requires a mesh or 2D file (.glb, .gltf, .obj, .stl, .3mf, .ply, .off, .usda, .usdz, .dae, .amf, .x3d, .wrl, .fbx, .vox, .dxf, or .svg)");
                process::exit(2);
            };
            let path = PathBuf::from(&path_str);
            let t0 = std::time::Instant::now();
            let mut scene = Scene::new();
            scene.unit = unit;
            // Multi-part GLB/glTF/3MF/OBJ files are welded per part so touching parts keep
            // separate vertices and each part is reported individually.
            let ext_lower = path
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase)
                .unwrap_or_default();
            let collect_parts = |parts: Vec<(String, schnapps_core::PolyMesh)>| {
                let mut iter = parts.into_iter();
                let (name, mut mesh) = iter
                    .next()
                    .expect("successful multi-part import has a mesh");
                let mut invs = Vec::new();
                if !iter.as_slice().is_empty() {
                    invs.push((name, MeshInvariants::compute(&mesh)));
                    for (name, part) in iter {
                        invs.push((name, MeshInvariants::compute(&part)));
                        mesh.append_mesh(&part);
                    }
                }
                (mesh, invs)
            };
            let scale_parts = |src_unit: Unit, parts: Vec<(String, schnapps_core::PolyMesh)>| {
                let scale = src_unit.meters_per_unit() / unit.meters_per_unit();
                let scaled = parts
                    .into_iter()
                    .map(|(n, mut m)| {
                        if (scale - 1.0).abs() > 1e-12 {
                            m.scale(schnapps_core::math::Vec3::new(scale, scale, scale));
                        }
                        (n, m)
                    })
                    .collect();
                collect_parts(scaled)
            };
            let loaded = match ext_lower.as_str() {
                "glb" => match scene.load_glb_parts(&path_str, yup) {
                    Ok(parts) => Ok(collect_parts(parts)),
                    // Helper-only GLBs have no visual nodes. Keep the original mesh import for them.
                    Err(_) => scene
                        .load_asset_mesh_with_opts(&path_str, yup)
                        .map(|mesh| (mesh, Vec::new())),
                },
                "gltf" => match schnapps_core::import::read_gltf_parts_with_groups_file(&path, yup)
                {
                    Ok(parts) => Ok(scale_parts(
                        Unit::Meter,
                        parts.into_iter().map(|(n, _, m)| (n, m)).collect(),
                    )),
                    Err(_) => scene
                        .load_asset_mesh_with_opts(&path_str, yup)
                        .map(|mesh| (mesh, Vec::new())),
                },
                "3mf" => std::fs::read(&path)
                    .map_err(|e| format!("read {}: {e}", path.display()))
                    .and_then(|bytes| schnapps_core::import::read_3mf_parts(&bytes))
                    .map(|(src_unit, parts)| scale_parts(src_unit, parts)),
                "usda" => std::fs::read(&path)
                    .map_err(|e| format!("read {}: {e}", path.display()))
                    .and_then(|bytes| schnapps_core::import::read_usda_parts(&bytes))
                    .map(|(src_unit, _, parts)| scale_parts(src_unit, parts)),
                "usdz" => std::fs::read(&path)
                    .map_err(|e| format!("read {}: {e}", path.display()))
                    .and_then(|bytes| schnapps_core::import::read_usdz_parts(&bytes))
                    .map(|(src_unit, _, parts)| scale_parts(src_unit, parts)),
                "dae" => std::fs::read(&path)
                    .map_err(|e| format!("read {}: {e}", path.display()))
                    .and_then(|bytes| schnapps_core::import::read_dae_parts(&bytes))
                    .map(|(src_unit, _, parts)| scale_parts(src_unit, parts)),
                "amf" => std::fs::read(&path)
                    .map_err(|e| format!("read {}: {e}", path.display()))
                    .and_then(|bytes| schnapps_core::import::read_amf_parts(&bytes))
                    .map(|(src_unit, parts)| scale_parts(src_unit, parts)),
                "x3d" => std::fs::read(&path)
                    .map_err(|e| format!("read {}: {e}", path.display()))
                    .and_then(|bytes| {
                        schnapps_core::import::read_x3d_parts(&bytes, yup.unwrap_or(true))
                    })
                    .map(collect_parts),
                "wrl" | "vrml" => std::fs::read(&path)
                    .map_err(|e| format!("read {}: {e}", path.display()))
                    .and_then(|bytes| {
                        schnapps_core::import::read_wrl_parts(&bytes, yup.unwrap_or(true))
                    })
                    .map(collect_parts),
                "fbx" => std::fs::read(&path)
                    .map_err(|e| format!("read {}: {e}", path.display()))
                    .and_then(|bytes| schnapps_core::import::read_fbx_parts(&bytes))
                    .map(|(src_unit, _, parts)| scale_parts(src_unit, parts)),
                "vox" => std::fs::read(&path)
                    .map_err(|e| format!("read {}: {e}", path.display()))
                    .and_then(|bytes| schnapps_core::import::read_vox_parts(&bytes))
                    .map(collect_parts),
                "obj" => std::fs::read(&path)
                    .map_err(|e| format!("read {}: {e}", path.display()))
                    .and_then(|bytes| schnapps_core::import::read_obj_parts_with_opts(&bytes, yup))
                    .map(collect_parts),
                _ => scene
                    .load_asset_mesh_with_opts(&path_str, yup)
                    .map(|mesh| (mesh, Vec::new())),
            };
            match loaded {
                Ok((mesh, part_invs)) => {
                    let inv = MeshInvariants::compute(&mesh);
                    let feats = schnapps_core::features::extract_features(&mesh);
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("mesh");
                    // One line per node; the tags line is left out, it only repeats `imported`.
                    let part_lines: String = part_invs
                        .iter()
                        .filter_map(|(n, i)| {
                            Some(format!("\n  {}", i.summary_line(n).lines().next()?))
                        })
                        .collect();
                    let text = format!(
                        "OK [{ms:.2}ms]\n{}{part_lines}\n{}",
                        inv.summary_line(name),
                        feats.summary(name, unit)
                    );
                    if as_json {
                        let mut report = serde_json::json!({
                            "ok": true,
                            "elapsed_ms": ms,
                            "part": name,
                            "unit": unit.symbol(),
                            "invariants": inv,
                            "features": feats,
                            "text": text,
                        });
                        if !part_invs.is_empty() {
                            report["parts"] = part_invs
                                .iter()
                                .map(|(n, i)| serde_json::json!({ "name": n, "invariants": i }))
                                .collect();
                        }
                        write_stdout_line(&report.to_string());
                    } else {
                        write_stdout_line(&text);
                    }
                }
                Err(e) => {
                    if as_json {
                        write_stdout_line(
                            &serde_json::json!({ "ok": false, "error": e }).to_string(),
                        );
                    } else {
                        eprintln!("ERR: {e}");
                    }
                    process::exit(1);
                }
            }
            return;
        }
        "look" => match look::run(&args[1..]) {
            Ok(text) => {
                write_stdout_line(&text);
                return;
            }
            Err(e) => {
                eprintln!("ERR: {e}");
                process::exit(1);
            }
        },
        // One compact text report per iteration: eval, export re-check, tris/budget, lint, bbox, IoU.
        "check" => match check::run(&args[1..]) {
            Ok(text) => {
                write_stdout_line(&text);
                return;
            }
            Err(e) => {
                eprintln!("ERR: {e}");
                process::exit(1);
            }
        },
        "eval" | "lint" | "render" | "draw" => {}
        other => unknown_command(other),
    }

    let is_lint_cmd = args[0] == "lint";
    let is_render_cmd = args[0] == "render";
    let is_eval_cmd = args[0] == "eval";
    let is_draw_cmd = args[0] == "draw";
    let mut dialect = Dialect::Pipe;
    let mut unit: Option<Unit> = None;
    let mut chord_tol: Option<f64> = None;
    let mut export_settings = schnapps_core::ExportSettings::default();
    let mut strict = true;
    let mut allow_fs_import = true;
    let mut fs_import_root: Option<PathBuf> = None;
    let mut critique = is_lint_cmd;
    let mut lint_profile = LintProfile::General;
    let mut include_raw_box = false;
    let mut contact_tolerance: Option<f64> = None;
    let mut seat_tolerance: Option<f64> = None;
    let mut report_disjoint = false;
    let mut budget = false;
    let mut as_json = false;
    let mut export_scene = false;
    let mut out_paths: Vec<PathBuf> = Vec::new();
    let mut render_paths: Vec<PathBuf> = Vec::new();
    let mut draw_paths: Vec<PathBuf> = Vec::new();
    let mut blueprint_opts = schnapps_core::BlueprintOptions::default();
    let mut render_size: usize = 512;
    let mut render_view: String = "quad".into();
    let mut render_mode = schnapps_core::RenderMode::Shaded;
    let mut render_aa = false;
    let mut camera_path = None;
    let mut focus_part: Option<String> = None;
    let mut focus_zoom: f64 = 1.0;
    let mut turntable_frames: Option<usize> = None;
    let mut preset_option = false;
    let mut in_file: Option<String> = None;
    let mut options_ended = false;
    // `schnapps render` look renderer options (textures, any camera, overlays, sheets).
    let mut look = schnapps_core::render::look::RenderOptions::default();
    let mut sheet: Option<String> = None;
    let mut size_given = false;
    let mut angle_given = false;
    // `--view=-125,18` style: split `--key=value` for value-taking flags so a negative value
    // is never mistaken for a flag.
    let args: Vec<String> = args
        .iter()
        .flat_map(|a| match a.split_once('=') {
            Some((k, v))
                if LOOK_VALUE_FLAGS.contains(&k)
                    || matches!(k, "--view" | "--size" | "--zoom" | "--part" | "--out") =>
            {
                vec![k.to_string(), v.to_string()]
            }
            _ => vec![a.clone()],
        })
        .collect();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--" if !options_ended => {
                options_ended = true;
                i += 1;
            }
            arg if options_ended => {
                set_input_file(&mut in_file, arg);
                i += 1;
            }
            "--dialect" | "-d" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --dialect requires value (pipe|compact)");
                    process::exit(2);
                }
                dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--unit" | "-u" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --unit requires value (m|cm|mm|um|in|ft)");
                    process::exit(2);
                }
                unit = Some(Unit::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                }));
                i += 2;
            }
            "--chord-tol" => {
                let Some(val) = option_value(&args, i) else {
                    eprintln!("ERR: --chord-tol requires a positive finite number");
                    process::exit(2);
                };
                let tol = val.parse::<f64>().unwrap_or(f64::NAN);
                if !tol.is_finite() || tol <= 0.0 {
                    eprintln!("ERR: --chord-tol must be positive and finite (got '{val}')");
                    process::exit(2);
                }
                chord_tol = Some(tol);
                i += 2;
            }
            "--out" | "-o" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --out requires path");
                    process::exit(2);
                }
                if is_render_cmd {
                    render_paths.push(PathBuf::from(&args[i + 1]));
                } else if is_draw_cmd {
                    draw_paths.push(PathBuf::from(&args[i + 1]));
                } else {
                    for part in args[i + 1].split(',') {
                        let p = part.trim();
                        if p.is_empty() {
                            eprintln!("ERR: --out list contains an empty path ('{}')", args[i + 1]);
                            process::exit(2);
                        }
                        out_paths.push(PathBuf::from(p));
                    }
                }
                i += 2;
            }
            "--render" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --render requires {IMAGE} path");
                    process::exit(2);
                }
                render_paths.push(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--draw" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --draw requires SVG path");
                    process::exit(2);
                }
                draw_paths.push(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--callouts" => {
                blueprint_opts.feature_callouts = true;
                i += 1;
            }
            "--fit" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --fit requires a fit designation (e.g. H7 or 20=H7)");
                    process::exit(2);
                }
                let spec = schnapps_core::FitCalloutSpec::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                blueprint_opts.feature_callouts = true;
                blueprint_opts.fit_callouts.push(spec);
                i += 2;
            }
            "--camera" if is_render_cmd => {
                camera_path = Some(PathBuf::from(option_value(&args, i).unwrap_or_else(|| {
                    eprintln!("ERR: --camera requires a JSON file");
                    process::exit(2)
                })));
                i += 2;
            }
            "--turntable" if is_render_cmd => {
                let raw = option_value(&args, i).unwrap_or_else(|| {
                    eprintln!(
                        "ERR: --turntable requires a positive frame count (e.g. --turntable 36)"
                    );
                    process::exit(2)
                });
                match raw.parse::<usize>() {
                    Ok(n) if (1..=3600).contains(&n) => turntable_frames = Some(n),
                    _ => {
                        eprintln!("ERR: --turntable must be an integer in 1..=3600 (got '{raw}')");
                        process::exit(2);
                    }
                }
                i += 2;
            }
            "--size" => {
                preset_option = true;
                size_given = true;
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --size requires pixel integer");
                    process::exit(2);
                }
                render_size = args[i + 1].parse::<u32>().unwrap_or_else(|_| {
                    eprintln!(
                        "ERR: invalid --size '{}': expected positive integer up to 4294967295",
                        args[i + 1]
                    );
                    process::exit(2);
                }) as usize;
                if render_size == 0 {
                    eprintln!("ERR: invalid --size '0': expected positive integer");
                    process::exit(2);
                }
                if !(128..=2048).contains(&render_size) {
                    eprintln!(
                        "WARN: --size {render_size} clamped to {} (supported range 128..=2048)",
                        render_size.clamp(128, 2048)
                    );
                }
                i += 2;
            }
            "--view" => {
                preset_option = true;
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --view requires value (quad|front|back|right|left|top|iso)");
                    process::exit(2);
                }
                render_view = args[i + 1].clone();
                i += 2;
            }
            "--part" => {
                preset_option = true;
                focus_part = Some(
                    option_value(&args, i)
                        .unwrap_or_else(|| {
                            eprintln!("ERR: --part requires a part name");
                            process::exit(2)
                        })
                        .to_string(),
                );
                i += 2;
            }
            "--zoom" => {
                preset_option = true;
                focus_zoom = option_value(&args, i)
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|z| z.is_finite() && *z > 0.0)
                    .unwrap_or_else(|| {
                        eprintln!("ERR: --zoom requires a positive number");
                        process::exit(2)
                    });
                i += 2;
            }
            "--mode" => {
                preset_option = true;
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --mode requires value (shaded|section|wire|scale)");
                    process::exit(2);
                }
                render_mode = schnapps_core::RenderMode::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--aa" => {
                preset_option = true;
                render_aa = true;
                i += 1;
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            "--no-strict" => {
                strict = false;
                i += 1;
            }
            "--no-fs" => {
                allow_fs_import = false;
                i += 1;
            }
            "--allow-import-dir" | "--fs-root" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: {} requires a directory path", args[i]);
                    process::exit(2);
                }
                fs_import_root = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--max-faces" => {
                let Some(raw) = option_value(&args, i) else {
                    eprintln!("ERR: --max-faces requires a positive integer");
                    process::exit(2);
                };
                match raw.parse::<usize>() {
                    Ok(n) if n > 0 => schnapps_core::import::set_import_limits(None, Some(n)),
                    _ => {
                        eprintln!("ERR: --max-faces must be a positive integer (got '{raw}')");
                        process::exit(2);
                    }
                }
                i += 2;
            }
            "--max-import-bytes" => {
                let Some(raw) = option_value(&args, i) else {
                    eprintln!("ERR: --max-import-bytes requires a positive integer");
                    process::exit(2);
                };
                match raw.parse::<usize>() {
                    Ok(n) if n > 0 => schnapps_core::import::set_import_limits(Some(n), None),
                    _ => {
                        eprintln!(
                            "ERR: --max-import-bytes must be a positive integer (got '{raw}')"
                        );
                        process::exit(2);
                    }
                }
                i += 2;
            }
            "--critique" => {
                critique = true;
                i += 1;
            }
            flag if (is_render_cmd || is_eval_cmd) && LOOK_VALUE_FLAGS.contains(&flag) => {
                preset_option = true;
                // `--az -125` is a value: option_value only refuses `--x` and `-x`.
                let Some(v) = option_value(&args, i).map(str::to_string) else {
                    eprintln!("ERR: {flag} requires a value");
                    process::exit(2);
                };
                angle_given |= matches!(flag, "--az" | "--el");
                if flag == "--sheet" {
                    sheet = Some(v);
                } else if let Err(e) = look.set(flag, &v) {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                }
                i += 2;
            }
            flag if (is_render_cmd || is_eval_cmd)
                && LOOK_BOOL_FLAGS.iter().any(|(f, _, _)| *f == flag) =>
            {
                preset_option = true;
                let (_, key, val) = LOOK_BOOL_FLAGS.iter().find(|(f, _, _)| *f == flag).unwrap();
                look.set(key, val).expect("known look flag");
                i += 1;
            }
            "--profile" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --profile requires value (general|mechanical|print)");
                    process::exit(2);
                }
                lint_profile = LintProfile::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                critique = true;
                i += 2;
            }
            "--raw-box" => {
                include_raw_box = true;
                i += 1;
            }
            "--contact-tolerance" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --contact-tolerance requires a length in model units");
                    process::exit(2);
                }
                match args[i + 1].parse::<f64>() {
                    Ok(t) if t.is_finite() && t > 0.0 => contact_tolerance = Some(t),
                    _ => {
                        eprintln!(
                            "ERR: --contact-tolerance must be a positive finite length (got '{}')",
                            args[i + 1]
                        );
                        process::exit(2);
                    }
                }
                i += 2;
            }
            "--seat-tolerance" => {
                match option_value(&args, i).map(str::parse::<f64>) {
                    Some(Ok(t)) if t.is_finite() && t >= 0.0 => seat_tolerance = Some(t),
                    _ => {
                        eprintln!(
                            "ERR: --seat-tolerance requires a non-negative length in model units"
                        );
                        process::exit(2);
                    }
                }
                i += 2;
            }
            "--budget" => {
                budget = true;
                i += 1;
            }
            "--report-disjoint" => {
                report_disjoint = true;
                i += 1;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            "--scene" => {
                export_scene = true;
                i += 1;
            }
            "--pivot" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --pivot requires value (origin|center|base)");
                    process::exit(2);
                }
                export_settings.pivot =
                    schnapps_core::Pivot::parse(&args[i + 1]).unwrap_or_else(|e| {
                        eprintln!("ERR: {e}");
                        process::exit(2);
                    });
                i += 2;
            }
            "--smooth" => {
                let deg = args
                    .get(i + 1)
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|d| d.is_finite() && *d >= 0.0);
                let Some(deg) = deg else {
                    eprintln!("ERR: --smooth requires an angle in degrees (e.g. 35; 0 = flat)");
                    process::exit(2);
                };
                export_settings.smooth_deg = Some(deg.min(180.0));
                i += 2;
            }
            arg if arg.starts_with('-') && arg != "-" => {
                eprintln!("ERR: unknown flag '{arg}'. Run `schnapps --help`.");
                process::exit(2);
            }
            arg => {
                set_input_file(&mut in_file, arg);
                i += 1;
            }
        }
    }

    if is_render_cmd && render_paths.is_empty() && turntable_frames.is_none() {
        eprintln!("ERR: `schnapps render` requires `--out preview.png` or `--turntable N`");
        process::exit(2);
    }
    if preset_option && camera_path.is_some() {
        eprintln!("ERR: --camera supplies both view and image dimensions");
        process::exit(2)
    }
    if is_draw_cmd && draw_paths.is_empty() {
        eprintln!("ERR: `schnapps draw` requires `--out blueprint.svg`");
        process::exit(2);
    }
    if turntable_frames.is_none() {
        for path in &render_paths {
            if PreviewFormat::from_path(path).is_none() {
                let flag = if is_render_cmd { "--out" } else { "--render" };
                let extra = if PreviewFormat::JPEG_ENABLED {
                    " or a .jpg/.jpeg path"
                } else {
                    ""
                };
                eprintln!(
                    "ERR: {flag} expects a .png path{extra} (got '{}')",
                    path.display()
                );
                process::exit(2);
            }
        }
    }
    for draw_path in &draw_paths {
        let ext = draw_path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        if !matches!(ext.as_str(), "svg" | "pdf" | "dxf") {
            let flag = if is_draw_cmd { "--out" } else { "--draw" };
            eprintln!(
                "ERR: {flag} expects a .svg, .pdf, or .dxf path (got '{}')",
                draw_path.display()
            );
            process::exit(2);
        }
    }

    let fail_io = |msg: String| -> ! {
        if as_json {
            write_stdout_line(&serde_json::json!({ "ok": false, "error": msg }).to_string());
        } else {
            eprintln!("ERR: {msg}");
        }
        process::exit(1);
    };

    let src = match in_file.as_deref() {
        None | Some("-") => {
            let mut buf = String::new();
            if let Err(e) = io::stdin().read_to_string(&mut buf) {
                fail_io(format!("stdin read failed: {e}"));
            }
            buf
        }
        Some(path) => read_script(path).unwrap_or_else(|e| fail_io(e)),
    };

    let mut scene = Scene::new();
    scene.strict_manifold = strict;
    scene.allow_fs_import = allow_fs_import;
    scene.fs_import_root = fs_import_root;
    if let Some(path) = in_file.as_deref().filter(|p| *p != "-") {
        if let Some(dir) = Path::new(path)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
        {
            scene.set_script_dir(Some(dir.to_path_buf()));
        }
    }
    // Script statements `pivot(...)` / `smooth(...)` override these command-line defaults.
    scene.export_settings = export_settings;
    if let Some(u) = unit {
        scene.unit = u;
    }
    if let Some(tol) = chord_tol {
        scene.set_chord_tol(Some(tol));
    }

    let (result, budget_rows) = if budget {
        schnapps_lang::with_budget(|| eval_script_typed(&mut scene, dialect, &src))
    } else {
        (
            eval_script_typed(&mut scene, dialect, &src),
            Default::default(),
        )
    };
    match result {
        Ok(mut obs) => {
            let wrote_any =
                !out_paths.is_empty()
                    || (!render_paths.is_empty()
                        && focus_part.is_none()
                        && !(is_render_cmd && camera_path.is_none()))
                    || !draw_paths.is_empty();
            if !export_scene && wrote_any {
                let clips = if scene.animations().is_empty() {
                    ""
                } else {
                    ", with their animations"
                };
                let single = scene.implicit_single_export_omitted().or_else(|| {
                    let last = scene.last_part_name().filter(|_| !clips.is_empty())?;
                    Some((last.into(), Vec::new(), 0))
                });
                if let Some((last, omitted, total_omitted)) = single {
                    let total_objs = 1 + total_omitted;
                    let omitted_str = if total_omitted > omitted.len() {
                        format!(
                            "{}, ... (+{} more)",
                            omitted.join(", "),
                            total_omitted - omitted.len()
                        )
                    } else {
                        omitted.join(", ")
                    };
                    let omitted_str = if omitted_str.is_empty() {
                        omitted_str
                    } else {
                        format!(" (omitted: {omitted_str})")
                    };
                    let note = format!(
                        "scene has {total_objs} objects, but exported/rendered only the last part ('{last}') because --scene was not set{omitted_str}. Pass --scene to export/render all {total_objs} objects together{clips}."
                    );
                    eprintln!("NOTE: {note}");
                    // A caller that reads only the JSON on stdout must see it too.
                    if as_json {
                        obs.warnings.push(note);
                    }
                }
            }
            if export_scene && wrote_any {
                let helpers = scene.consumed_helper_names();
                if !helpers.is_empty() {
                    eprintln!(
                        "NOTE: --scene includes {} consumed helper part(s) [{}]; prefix helpers with '_' or call del() to omit them from multi-part exports.",
                        helpers.len(),
                        helpers.join(", ")
                    );
                }
            }
            let fail_output = |msg: String| -> ! {
                if as_json {
                    let mut payload = serde_json::json!({ "ok": false, "error": msg });
                    if !obs.warnings.is_empty() {
                        if let Some(obj) = payload.as_object_mut() {
                            obj.insert("warnings".into(), serde_json::json!(obs.warnings));
                        }
                    }
                    write_stdout_line(&payload.to_string());
                } else {
                    for warning in &obs.warnings {
                        eprintln!("WARN: {warning}");
                    }
                    eprintln!("ERR: {msg}");
                }
                process::exit(1);
            };
            // Reject an unsupported later format before replacing any earlier output.
            if out_paths.len() > 1 {
                for out in &out_paths {
                    if PreviewFormat::from_path(out).is_some() {
                        continue; // CLI previews use the renderer, even for single parts.
                    }
                    if let Err(err) = schnapps_core::export::validate_export_path(out, export_scene)
                    {
                        fail_output(format!("{}: {err}", out.display()));
                    }
                }
            }
            if let Some(frames) = turntable_frames {
                let target_dir = out_paths
                    .first()
                    .or(render_paths.first())
                    .cloned()
                    .unwrap_or_else(|| PathBuf::from("frames"));
                if let Err(e) =
                    camera::render_turntable(&scene, export_scene, frames, render_size, &target_dir)
                {
                    fail_output(format!("turntable render failed: {e}"));
                }
                out_paths.clear();
                render_paths.clear();
            }
            for out in out_paths.iter().chain(render_paths.iter()) {
                if let Some(format) = PreviewFormat::from_path(out) {
                    let preview_opts = schnapps_core::render::PreviewOptions {
                        mode: render_mode,
                        aa: render_aa,
                        unit_label: Some(scene.unit.symbol()),
                        ..Default::default()
                    };
                    let res = if let Some(ref path) = camera_path {
                        let mesh = if export_scene {
                            scene.scene_mesh_view()
                        } else {
                            scene.mesh_view(None)
                        }
                        .unwrap_or_else(|e| fail_output(format!("render failed: {e}")));
                        camera::render(&mesh, path, format).map(Some)
                    } else if format == PreviewFormat::Png
                        && render_mode == schnapps_core::RenderMode::Shaded
                        && !render_aa
                    {
                        // `eval --render` without --scene draws only the last part, as before.
                        let only = (!is_render_cmd && !export_scene && focus_part.is_none())
                            .then(|| scene.last_part_name())
                            .flatten();
                        let size = (size_given || !is_render_cmd).then_some(render_size);
                        render_look(
                            &scene,
                            &look,
                            sheet.as_deref(),
                            &render_view,
                            angle_given,
                            focus_part.as_deref(),
                            focus_zoom,
                            size,
                            !is_render_cmd,
                            only,
                            out,
                        )
                        .map(|()| None)
                        .map_err(|e| e.to_string())
                    } else if export_scene {
                        scene
                            .render_scene_preview(render_size, &render_view, preview_opts, format)
                            .map(Some)
                            .map_err(|e| e.to_string())
                    } else {
                        let mesh = scene
                            .mesh_view(None)
                            .unwrap_or_else(|e| fail_output(format!("render failed: {e}")));
                        if format == PreviewFormat::Png {
                            schnapps_core::render::render_view_png_with_options(
                                &mesh,
                                render_size,
                                &render_view,
                                preview_opts,
                            )
                        } else {
                            render_view_bytes(&mesh, render_size, &render_view, format)
                        }
                        .map(Some)
                    }
                    .and_then(|bytes| match bytes {
                        Some(bytes) => std::fs::write(out, bytes)
                            .map_err(|e| format!("write {}: {e}", out.display())),
                        None => Ok(()), // the look renderer wrote the file itself
                    });
                    if let Err(e) = res {
                        fail_output(format!("render failed: {e}"));
                    }
                } else if export_scene {
                    if let Err(e) = scene.export_scene_path(out) {
                        fail_output(format!("scene export failed: {e}"));
                    }
                } else if let Err(e) = scene.export(out, None) {
                    fail_output(format!("export failed: {e}"));
                }
            }
            for draw_path in &draw_paths {
                let ext = draw_path
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(str::to_ascii_lowercase)
                    .unwrap_or_default();
                let res = match ext.as_str() {
                    "pdf" => {
                        if export_scene {
                            scene
                                .export_blueprint_pdf_scene_with_options(draw_path, &blueprint_opts)
                        } else {
                            scene.export_blueprint_pdf_with_options(
                                draw_path,
                                None,
                                &blueprint_opts,
                            )
                        }
                    }
                    "dxf" => {
                        if export_scene {
                            scene.export_scene_path(draw_path).map(|_| ())
                        } else {
                            scene.export(draw_path, None).map(|_| ())
                        }
                    }
                    _ => {
                        if export_scene {
                            scene
                                .export_blueprint_svg_scene_with_options(draw_path, &blueprint_opts)
                        } else {
                            scene.export_blueprint_svg_with_options(
                                draw_path,
                                None,
                                &blueprint_opts,
                            )
                        }
                    }
                };
                if let Err(e) = res {
                    fail_output(format!("draw failed: {e}"));
                }
            }
            let lint_report = if critique {
                let mut opts = LintOptions::for_profile(lint_profile);
                opts.include_raw_box = include_raw_box;
                opts.contact_tolerance = contact_tolerance;
                opts.seat_tolerance = seat_tolerance;
                opts.report_disjoint = report_disjoint;
                Some(scene.lint(opts))
            } else {
                None
            };
            if is_lint_cmd {
                let rep = lint_report.expect("is_lint_cmd forces critique = true");
                if as_json {
                    let mut value =
                        serde_json::to_value(&rep).expect("LintReport serialization is infallible");
                    if let Some(obj) = value.as_object_mut() {
                        obj.insert("warnings".into(), serde_json::json!(obs.warnings));
                        obj.insert(
                            "boolean_approximate".into(),
                            serde_json::json!(obs.boolean_approximate),
                        );
                    }
                    write_stdout_line(&value.to_string());
                } else {
                    write_stdout_line(&rep.full_text());
                    for warning in &obs.warnings {
                        eprintln!("WARN: {warning}");
                    }
                }
            } else if as_json {
                if let Some(rep) = lint_report {
                    let mut val = serde_json::to_value(&obs)
                        .expect("Observation serialization is infallible");
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert(
                            "lint".into(),
                            serde_json::to_value(&rep)
                                .expect("LintReport serialization is infallible"),
                        );
                    }
                    write_stdout_line(&val.to_string());
                } else {
                    write_stdout_line(
                        &serde_json::to_string(&obs)
                            .expect("Observation serialization is infallible"),
                    );
                }
            } else if write_stdout_line(&obs.text) {
                if let Some(rep) = lint_report {
                    if let Some(crit) = rep.critique_text() {
                        write_stdout_line(&crit);
                    }
                }
            }
            if budget {
                let table = budget_text(&scene, budget_rows);
                // Keep stdout a single JSON document in --json mode.
                if as_json {
                    eprintln!("{table}");
                } else {
                    write_stdout_line(&table);
                }
            }
            if strict && !obs.ok {
                process::exit(3);
            }
        }
        Err(e) => {
            let msg = e.to_string();
            if as_json {
                write_stdout_line(&serde_json::json!({ "ok": false, "error": msg }).to_string());
            } else {
                eprintln!("ERR: {msg}");
            }
            if strict && e.is_invariant_violation() {
                process::exit(3);
            }
            process::exit(1);
        }
    }
}

/// A boolean whose result is larger than this many triangles gets a WARN line under `--budget`.
const BOOL_TRIS_WARN: usize = 20_000;

/// `--budget` report: the heaviest assignments and booleans, then every scene part's triangles as exported.
fn budget_text(scene: &Scene, budget: schnapps_lang::Budget) -> String {
    const TOP: usize = 25;
    let schnapps_lang::Budget {
        assignments: mut rows,
        booleans: mut bools,
    } = budget;
    rows.sort_by(|a, b| b.tris.cmp(&a.tris).then(a.line.cmp(&b.line)));
    let mut out = vec![format!(
        "budget: top {} of {} mesh assignments by triangles",
        TOP.min(rows.len()),
        rows.len()
    )];
    out.push(format!("  {:>5}  {:>8}  name", "line", "tris"));
    for r in rows.iter().take(TOP) {
        out.push(format!("  {:>5}  {:>8}  {}", r.line, r.tris, r.name));
    }
    if !bools.is_empty() {
        bools.sort_by(|a, b| b.result.cmp(&a.result).then(a.line.cmp(&b.line)));
        out.push(format!(
            "budget booleans: top {} of {} by result triangles",
            TOP.min(bools.len()),
            bools.len()
        ));
        out.push(format!(
            "  {:>5}  {:>8}  {:>8}  {:>8}  {:>6}  op -> target",
            "line", "input", "tools", "result", "grow"
        ));
        for b in bools.iter().take(TOP) {
            let grow = b.result as f64 / (b.input + b.tools).max(1) as f64;
            out.push(format!(
                "  {:>5}  {:>8}  {:>8}  {:>8}  {:>5.1}x  {} -> {}",
                b.line, b.input, b.tools, b.result, grow, b.op, b.target
            ));
        }
        for b in bools.iter().filter(|b| b.result > BOOL_TRIS_WARN) {
            out.push(format!(
                "WARN budget: line {} {}() -> {}: result {} tris > {BOOL_TRIS_WARN} (input {} + tools {})",
                b.line, b.op, b.target, b.result, b.input, b.tools
            ));
        }
    }
    match scene
        .export_scene_glb_bytes(true)
        .map_err(|e| e.to_string())
        .and_then(|b| glb_node_tris(&b))
    {
        Ok(mut parts) => {
            parts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let total: usize = parts.iter().map(|p| p.1).sum();
            out.push(format!(
                "budget parts (scene GLB, index_count/3): total={total}"
            ));
            for (name, tris) in parts {
                out.push(format!("  {tris:>8}  {name}"));
            }
        }
        Err(e) => out.push(format!("budget parts: GLB export failed: {e}")),
    }
    out.join("\n")
}

/// Triangles per mesh node of a GLB, counted the way a glTF reader does: each triangle
/// primitive's index count / 3 (vertex count / 3 when unindexed).
fn glb_node_tris(glb: &[u8]) -> Result<Vec<(String, usize)>, String> {
    let u32_at = |o: usize| {
        glb.get(o..o + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
    };
    let len = u32_at(12).ok_or("GLB too short")?;
    let json: serde_json::Value =
        serde_json::from_slice(glb.get(20..20 + len).ok_or("bad GLB JSON chunk")?)
            .map_err(|e| e.to_string())?;
    let accessors = json["accessors"].as_array().cloned().unwrap_or_default();
    let count = |i: &serde_json::Value| {
        i.as_u64()
            .and_then(|i| accessors.get(i as usize)?["count"].as_u64())
    };
    let mesh_tris: Vec<usize> = json["meshes"]
        .as_array()
        .map(|ms| {
            ms.iter()
                .map(|m| {
                    m["primitives"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter(|p| p["mode"].as_u64().unwrap_or(4) == 4)
                        .filter_map(|p| {
                            count(&p["indices"]).or_else(|| count(&p["attributes"]["POSITION"]))
                        })
                        .map(|n| n as usize / 3)
                        .sum()
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(json["nodes"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|n| {
            let tris = *mesh_tris.get(n["mesh"].as_u64()? as usize)?;
            Some((n["name"].as_str().unwrap_or("?").to_string(), tris))
        })
        .collect())
}
