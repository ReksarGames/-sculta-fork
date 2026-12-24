use schnapps_core::{LintOptions, LintProfile};
use std::io::Write;
use std::process::{Command, Stdio};

fn run_schnapps(args: &[&str], stdin_data: &str) -> (i32, String, String) {
    run_command(
        &mut Command::new(env!("CARGO_BIN_EXE_schnapps")),
        args,
        stdin_data,
    )
}

fn run_command(cmd: &mut Command, args: &[&str], stdin_data: &str) -> (i32, String, String) {
    let mut child = cmd
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn schnapps binary");
    if let Some(mut stdin) = child.stdin.take() {
        match stdin.write_all(stdin_data.as_bytes()) {
            Ok(()) => {}
            // Commands that reject bad flags or paths exit before reading stdin.
            Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => {}
            Err(e) => panic!("write stdin to schnapps: {e}"),
        }
    }
    let out = child.wait_with_output().expect("wait for schnapps process");
    let code = out.status.code().unwrap_or(-1);
    (
        code,
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[cfg(unix)]
#[test]
fn blender_python_exception_fails_json_export() {
    let blender = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/blender-python-error.sh");
    let dest = std::env::temp_dir().join(format!("schnapps_failed_{}.blend", std::process::id()));
    let (code, stdout, _) = run_command(
        Command::new(env!("CARGO_BIN_EXE_schnapps")).env("BLENDER_BIN", blender),
        &["eval", "--json", "--out", dest.to_str().unwrap(), "-"],
        "p = box(1,1,1)\n",
    );
    assert_eq!(code, 1, "{stdout}");
    let json: serde_json::Value = serde_json::from_str(&stdout).expect("one JSON object");
    assert_eq!(json["ok"], false);
    assert!(json["error"]
        .as_str()
        .unwrap()
        .contains("Simulated Blender Python exception"));
    assert!(!dest.exists());
}

#[test]
fn issue_84_strict_invariant_failure_exits_with_code_3() {
    // 1. Self-intersecting revolve (bow-tie profile) in --strict mode exits 3
    let (code, _, stderr) = run_schnapps(
        &["eval", "--strict", "-"],
        "a = revolve([(0.2, 0), (1, 0), (0.2, 1), (1, 1)])\n",
    );
    assert_eq!(
        code, 3,
        "expected exit code 3 for strict self-intersection, stderr={stderr}"
    );
    assert!(stderr.contains("invariant violation"), "stderr={stderr}");

    // 2. Overlapping multi-shell array in --strict mode exits 3
    let (code2, _, stderr2) = run_schnapps(
        &["eval", "--strict", "-"],
        "a = box(1, 1, 1) | array(2, step=(0.5, 0, 0), union=false)\n",
    );
    assert_eq!(
        code2, 3,
        "expected exit code 3 for overlapping shells, stderr={stderr2}"
    );

    // 3. JSON mode still exits 3 on strict invariant failure
    let (code3, stdout3, _) = run_schnapps(
        &["eval", "--strict", "--json", "-"],
        "a = revolve([(0.2, 0), (1, 0), (0.2, 1), (1, 1)])\n",
    );
    assert_eq!(
        code3, 3,
        "expected exit code 3 in --json mode, stdout={stdout3}"
    );
    assert!(stdout3.contains("\"ok\":false"), "stdout={stdout3}");

    // 4. Syntax/script error still exits 1
    let (code_syn, _, _) = run_schnapps(&["eval", "--strict", "-"], "a = box(1,\n");
    assert_eq!(code_syn, 1, "syntax error must still exit 1");

    // 5. Unknown flag still exits 2
    let (code_flag, _, _) = run_schnapps(&["eval", "--bogus-flag"], "a = box(1,1,1)\n");
    assert_eq!(code_flag, 2, "unknown flag must still exit 2");

    // 6. Valid solid exits 0
    let (code_ok, stdout_ok, _) = run_schnapps(&["eval", "--strict", "-"], "a = box(1,1,1)\n");
    assert_eq!(code_ok, 0);
    assert!(stdout_ok.contains("WT=ok"));
}

#[test]
fn output_write_errors_preserve_earlier_files_and_use_the_requested_format() {
    let dir = std::env::temp_dir().join(format!("schnapps_output_errors_{}", std::process::id()));
    std::fs::create_dir(&dir).expect("create test directory");
    let glb = dir.join("part.glb");
    let png = dir.join("preview.png");
    let missing = dir.join("missing");
    let src = "part=box(1,1,1)\n";

    for (flag, file, message, scene) in [
        ("--out", "part.glb", "export failed", false),
        ("--out", "scene.glb", "scene export failed", true),
        ("--render", "preview.png", "render failed", false),
        ("--draw", "drawing.svg", "draw failed", true),
    ] {
        let dest = missing.join(file);
        for json in [false, true] {
            let mut args = vec!["eval", "--size", "128"];
            if json {
                args.push("--json");
            }
            if scene {
                args.push("--scene");
            }
            if flag != "--out" {
                args.extend(["--out", glb.to_str().expect("GLB path")]);
            }
            if flag == "--draw" {
                args.extend(["--render", png.to_str().expect("PNG path")]);
            }
            args.extend([flag, dest.to_str().expect("output path"), "-"]);
            let (code, stdout, stderr) = run_schnapps(&args, src);
            assert_eq!(code, 1);
            if json {
                let value: serde_json::Value =
                    serde_json::from_str(&stdout).expect("one JSON object");
                assert_eq!(value["ok"], false);
                assert!(value["error"]
                    .as_str()
                    .expect("error string")
                    .starts_with(message));
                assert!(stderr.is_empty(), "{stderr}");
            } else {
                assert!(stdout.is_empty(), "{stdout}");
                assert!(stderr.starts_with(&format!("ERR: {message}:")), "{stderr}");
            }
            if flag != "--out" {
                assert!(std::fs::read(&glb)
                    .expect("earlier GLB")
                    .starts_with(b"glTF"));
                std::fs::remove_file(&glb).expect("reset GLB fixture");
            }
            if flag == "--draw" {
                assert!(std::fs::read(&png)
                    .expect("earlier PNG")
                    .starts_with(b"\x89PNG"));
                std::fs::remove_file(&png).expect("reset PNG fixture");
            }
        }
    }
    std::fs::remove_dir(dir).expect("remove empty test directory");
}

#[test]
fn issue_145_closed_stdout_pipe_exits_cleanly_without_panic() {
    let bin = env!("CARGO_BIN_EXE_schnapps");

    // 1. `schnapps spec` with stdout closed before reading must not panic with BrokenPipe.
    let mut child = Command::new(bin)
        .args(["spec", "--gbnf"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn schnapps spec");
    drop(child.stdout.take());
    let out = child.wait_with_output().expect("wait for schnapps spec");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("panicked") && !stderr.contains("Broken pipe"),
        "unexpected BrokenPipe panic on stderr: {stderr}"
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "expected clean exit 0, stderr={stderr}"
    );

    // 2. Large `--json` eval output into a closed stdout pipe must also exit cleanly without panicking.
    let mut script = String::new();
    for i in 0..80 {
        script.push_str(&format!("p{i} = box(1, 1, 1, at=({}, 0, 0))\n", i * 3));
    }
    let mut child2 = Command::new(bin)
        .args(["eval", "--strict", "--json", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn schnapps eval --json");
    drop(child2.stdout.take());
    child2
        .stdin
        .as_mut()
        .expect("stdin piped")
        .write_all(script.as_bytes())
        .expect("write script");
    drop(child2.stdin.take());
    let out2 = child2
        .wait_with_output()
        .expect("wait for schnapps eval --json");
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(
        !stderr2.contains("panicked") && !stderr2.contains("Broken pipe"),
        "unexpected BrokenPipe panic on stderr: {stderr2}"
    );
    assert_eq!(
        out2.status.code(),
        Some(0),
        "expected clean exit 0, stderr={stderr2}"
    );
}

#[test]
fn missing_script_serializes_error_in_json_mode() {
    let bin = env!("CARGO_BIN_EXE_schnapps");
    let missing = std::env::temp_dir().join(format!(
        "schnapps_missing_script_{}.schnapps",
        std::process::id()
    ));
    let missing_str = missing.to_str().expect("missing script path");

    for subcmd in ["eval", "lint"] {
        let out = Command::new(bin)
            .args([subcmd, "--json", missing_str])
            .stdin(Stdio::null())
            .output()
            .expect("run schnapps with missing script in --json mode");
        assert_eq!(out.status.code(), Some(1));
        assert!(
            out.stderr.is_empty(),
            "stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let val: serde_json::Value =
            serde_json::from_slice(&out.stdout).expect("valid JSON error on stdout");
        assert_eq!(val["ok"], false);
        assert!(
            val["error"]
                .as_str()
                .expect("error string")
                .contains("cannot read"),
            "{val}"
        );
    }

    let out_text = Command::new(bin)
        .args(["eval", missing_str])
        .stdin(Stdio::null())
        .output()
        .expect("run schnapps with missing script in text mode");
    assert_eq!(out_text.status.code(), Some(1));
    assert!(out_text.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&out_text.stderr);
    assert!(stderr.starts_with("ERR: cannot read "), "{stderr}");
}

#[test]
fn help_gives_the_contact_tolerance_default_each_lint_profile_uses() {
    let (code, help, _) = run_schnapps(&["--help"], "");
    assert_eq!(code, 0);
    let start = help
        .find("--contact-tolerance L ")
        .unwrap_or_else(|| panic!("no --contact-tolerance in help: {help}"));
    let end = help[start..]
        .find("--report-disjoint")
        .map_or(help.len(), |n| start + n);
    let line = help[start..end]
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let general = LintOptions::for_profile(LintProfile::General).grazing_ratio;
    let mechanical = LintOptions::for_profile(LintProfile::Mechanical).grazing_ratio;
    assert_eq!(
        mechanical,
        LintOptions::for_profile(LintProfile::Print).grazing_ratio
    );
    assert!(
        line.contains(&format!("default: {general:e} *")),
        "general default {general:e}: {line}"
    );
    assert!(
        line.contains(&format!("{mechanical:e} with --profile mechanical|print")),
        "{line}"
    );
    assert!(
        line.contains("pair") && !line.contains("scene diagonal"),
        "the window is per pair: {line}"
    );
}

#[test]
fn render_and_draw_paths_with_the_wrong_extension_are_rejected() {
    let dir = std::env::temp_dir().join(format!("schnapps_render_draw_ext_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = |name: &str| dir.join(name).to_string_lossy().into_owned();
    // --render writes PNG (or JPEG when enabled) and --draw writes SVG/PDF/DXF; reject unsupported extensions before writing any files.
    let cases: Vec<(Vec<String>, &str, &str)> = vec![
        (
            vec!["eval".into(), "--render".into(), p("shot.jpg")],
            "--render expects a .png path",
            "shot.jpg",
        ),
        (
            vec!["eval".into(), "--render".into(), p("shot")],
            "--render expects a .png path",
            "shot",
        ),
        (
            vec!["eval".into(), "--draw".into(), p("sheet.png")],
            "--draw expects a .svg, .pdf, or .dxf path",
            "sheet.png",
        ),
        (
            vec![
                "eval".into(),
                "--scene".into(),
                "--draw".into(),
                p("scene.jpg"),
            ],
            "--draw expects a .svg, .pdf, or .dxf path",
            "scene.jpg",
        ),
        (
            vec!["render".into(), "--out".into(), p("r.jpg")],
            "--out expects a .png path",
            "r.jpg",
        ),
        (
            vec!["draw".into(), "--out".into(), p("d.png")],
            "--out expects a .svg, .pdf, or .dxf path",
            "d.png",
        ),
    ];
    for (args, msg, file) in cases {
        if file.ends_with(".jpg") && schnapps_core::render::PreviewFormat::JPEG_ENABLED {
            continue;
        }
        let args: Vec<&str> = args.iter().map(String::as_str).chain(["-"]).collect();
        let (code, _, stderr) = run_schnapps(&args, "a = box(1, 1, 1)\n");
        assert_eq!(code, 2, "{args:?}: stderr={stderr}");
        assert!(stderr.contains(msg), "{args:?}: stderr={stderr}");
        assert!(!dir.join(file).exists(), "{args:?} still wrote {file}");
    }

    if schnapps_core::render::PreviewFormat::JPEG_ENABLED {
        for args in [
            vec!["eval", "--render", &p("shot.jpg"), "-"],
            vec!["render", "--out", &p("r.JPEG"), "-"],
        ] {
            let (code, _, stderr) = run_schnapps(&args, "a = box(1,1,1)\n");
            assert_eq!(code, 0, "{stderr}");
            let bytes = std::fs::read(args[2]).unwrap();
            assert!(bytes.starts_with(&[0xff, 0xd8]) && bytes.ends_with(&[0xff, 0xd9]));
        }
    }

    // The matching extensions are accepted in any case (including vector .pdf blueprints, #338).
    let (code, _, stderr) = run_schnapps(
        &[
            "eval",
            "--render",
            &p("ok.PNG"),
            "--draw",
            &p("ok.Svg"),
            "-",
        ],
        "a = box(1, 1, 1)\n",
    );
    assert_eq!(code, 0, "stderr={stderr}");
    assert!(std::fs::read(dir.join("ok.PNG"))
        .unwrap()
        .starts_with(b"\x89PNG"));
    assert!(std::fs::read_to_string(dir.join("ok.Svg"))
        .unwrap()
        .contains("<svg"));
    let (code_pdf, _, stderr_pdf) =
        run_schnapps(&["eval", "--draw", &p("ok.PDF"), "-"], "a = box(1, 1, 1)\n");
    assert_eq!(code_pdf, 0, "stderr={stderr_pdf}");
    assert!(std::fs::read(dir.join("ok.PDF"))
        .unwrap()
        .starts_with(b"%PDF-1.4"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn preview_options_and_dash_prefixed_scripts() {
    for args in [
        ["eval", "--out", "--json"],
        ["eval", "--view", "-o"],
        ["eval", "--size", "4294967296"],
    ] {
        let (code, _, stderr) = run_schnapps(&args, "");
        assert_eq!(code, 2, "{args:?} {stderr}");
        assert!(stderr.contains(args[1]), "{stderr}");
    }

    let dir = std::env::temp_dir().join(format!("schnapps-cli-options-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(
        dir.join("-part.schnapps"),
        "a=box(1,2,3)\nb=box(1,1,1)|move(3,0,0)",
    )
    .unwrap();
    for scene in [false, true] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_schnapps"));
        cmd.current_dir(&dir).arg("eval");
        if scene {
            cmd.arg("--scene");
        }
        let r = cmd
            .args([
                "--size",
                "192",
                "--view",
                "top",
                "--out",
                "direct.PNG",
                "--render",
                "reference.png",
                "--",
                "-part.schnapps",
            ])
            .output()
            .unwrap();
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        let direct = std::fs::read(dir.join("direct.PNG")).unwrap();
        assert_eq!(&direct[16..20], &192u32.to_be_bytes());
        assert_eq!(direct, std::fs::read(dir.join("reference.png")).unwrap());
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn budget_prints_assignment_and_exported_part_triangles() {
    let (code, out, err) = run_schnapps(
        &["eval", "--strict", "--budget", "-"],
        "_tmp = box(1, 1, 1)\na = _tmp | move(2, 0, 0)\nb = cyl(0.5, 1, segs=8, at=(5, 0, 0))\n",
    );
    assert_eq!(code, 0, "{err}");
    assert!(
        out.contains("budget: top 3 of 3 mesh assignments by triangles"),
        "{out}"
    );
    assert!(out.contains("1        12  _tmp"), "{out}");
    // A part's GLB triangles: 8-gon prism = 6 + 6 caps + 16 sides.
    assert!(
        out.contains("budget parts (scene GLB, index_count/3): total=40"),
        "{out}"
    );
    assert!(out.contains("      28  b"), "{out}");
}

#[test]
fn seat_tolerance_rejects_a_negative_length() {
    let (code, _, err) = run_schnapps(&["eval", "--seat-tolerance", "-1", "-"], "a = box(1,1,1)\n");
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("--seat-tolerance"), "{err}");
}

#[test]
fn budget_lists_booleans_and_warns_on_a_heavy_result() {
    let (code, out, err) = run_schnapps(
        &["eval", "--strict", "--budget", "-"],
        "a = box(2, 2, 1) | cut(cyl(0.3, 2, segs=8))\nb = box(2, 2, 2, at=(5, 0, 0)) | add(sphere(0.9, segs=96, rings=48), at=[(4, 0, 1), (6, 0, 1), (4, 0, -1), (6, 0, -1)])\n",
    );
    assert_eq!(code, 0, "{err}");
    assert!(
        out.contains("budget booleans: top 2 of 2 by result triangles"),
        "{out}"
    );
    assert!(out.contains("      12        28"), "{out}");
    assert!(out.contains("cut -> a"), "{out}");
    assert!(
        out.contains("WARN budget: line 2 add() -> b: result"),
        "{out}"
    );
    assert!(!out.contains("WARN budget: line 1"), "{out}");
}


#[test]
fn issue_757_doctor_reports_env_and_validates_mcp_root() {
    let dir = std::env::temp_dir().join(format!("schnapps-doctor-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Text + JSON mode with valid SCHNAPPS_MCP_ROOT.
    let text_out = Command::new(env!("CARGO_BIN_EXE_schnapps"))
        .arg("doctor")
        .env("SCHNAPPS_MCP_ROOT", &dir)
        .output()
        .unwrap();
    assert!(
        text_out.status.success(),
        "{}",
        String::from_utf8_lossy(&text_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&text_out.stdout);
    assert!(
        stdout.contains("schnapps doctor") && stdout.contains("mcp_root: ok"),
        "{stdout}"
    );

    let json_out = Command::new(env!("CARGO_BIN_EXE_schnapps"))
        .args(["doctor", "--json"])
        .env("SCHNAPPS_MCP_ROOT", &dir)
        .output()
        .unwrap();
    assert!(
        json_out.status.success(),
        "{}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(parsed["ok"], true);
    assert_eq!(parsed["mcp_root"]["status"], "ok");
    assert!(parsed["cli"]["version"].as_str().is_some());

    // 2. Missing optional tools (empty PATH) still succeeds.
    let empty_path = Command::new(env!("CARGO_BIN_EXE_schnapps"))
        .args(["doctor", "--json"])
        .env("PATH", "")
        .env_remove("SCHNAPPS_MCP_ROOT")
        .output()
        .unwrap();
    assert!(empty_path.status.success());
    let ep: serde_json::Value = serde_json::from_slice(&empty_path.stdout).unwrap();
    assert_eq!(ep["ok"], true);
    assert_eq!(ep["node"]["present"], false);

    // 3. Nonexistent SCHNAPPS_MCP_ROOT fails with exit 1.
    let missing_dir = dir.join("does-not-exist");
    let bad_root = Command::new(env!("CARGO_BIN_EXE_schnapps"))
        .args(["doctor", "--json"])
        .env("SCHNAPPS_MCP_ROOT", &missing_dir)
        .output()
        .unwrap();
    assert_eq!(bad_root.status.code(), Some(1));
    let br: serde_json::Value = serde_json::from_slice(&bad_root.stdout).unwrap();
    assert_eq!(br["ok"], false);
    assert_eq!(br["mcp_root"]["status"], "error");

    // 4. Unknown flag exits 2.
    let (code, _, stderr) = run_schnapps(&["doctor", "--bogus"], "");
    assert_eq!(code, 2, "{stderr}");

    let _ = std::fs::remove_dir_all(&dir);
}
