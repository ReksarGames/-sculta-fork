use std::process::Command;

fn schnapps(args: &[&str]) -> std::process::Output {
    let output = Command::new(env!("CARGO_BIN_EXE_schnapps"))
        .args(args)
        .output()
        .expect("run schnapps");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

#[test]
fn inspect_checks_each_glb_node_on_its_own() {
    // Two closed revolves stacked so their center vertices meet at (0, 0, 1).
    // Each part is watertight; welding the two nodes together made one non-manifold vertex.
    let dir = std::env::temp_dir().join(format!("schnapps-inspect-glb-parts-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("stack.schnapps");
    let glb = dir.join("stack.glb");
    std::fs::write(
        &script,
        "a = revolve([(4,0),(4,1)],segs=16)\nb = revolve([(2,1),(2,3)],segs=16)\n",
    )
    .unwrap();
    let (script, glb) = (script.to_str().unwrap(), glb.to_str().unwrap());
    schnapps(&["eval", "--strict", "--scene", "--out", glb, script]);

    let report: serde_json::Value =
        serde_json::from_slice(&schnapps(&["inspect", "--json", glb]).stdout).unwrap();
    let inv = &report["invariants"];
    assert_eq!(inv["watertight"], true, "{inv}");
    assert_eq!(inv["non_manifold_verts"], 0, "{inv}");
    assert_eq!(inv["components"], 2, "{inv}");
    assert_eq!(inv["verts"], 68, "{inv}");
    let parts = report["parts"].as_array().expect("parts");
    let names: Vec<&str> = parts.iter().map(|p| p["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["a", "b"]);
    for p in parts {
        assert_eq!(p["invariants"]["watertight"], true, "{p}");
        assert_eq!(p["invariants"]["components"], 1, "{p}");
    }

    let text = String::from_utf8(schnapps(&["inspect", glb]).stdout).unwrap();
    assert!(text.contains("\n  - a: V=34 F=48 WT=ok NM=0 B=0"), "{text}");
    assert!(text.contains("\n  - b: V=34 F=48 WT=ok NM=0 B=0"), "{text}");
    assert_eq!(text.matches("tags:").count(), 1, "{text}");
    // A collision helper must not reappear just because only one visual node remains.
    std::fs::write(script, "base = box(1,1,1)\nUCX_base = box(2,2,2)\n").unwrap();
    schnapps(&["eval", "--strict", "--scene", "--out", glb, script]);
    let report: serde_json::Value =
        serde_json::from_slice(&schnapps(&["inspect", "--json", glb]).stdout).unwrap();
    assert_eq!(report["invariants"]["verts"], 8, "{report}");
    assert!(report.get("parts").is_none(), "{report}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn look_check_and_lint_open_a_glb_directly() {
    let dir = std::env::temp_dir().join(format!("schnapps-glb-input-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (script, glb, png) = (dir.join("m.schnapps"), dir.join("m.glb"), dir.join("m.png"));
    std::fs::write(&script, "Lid = box(1,1,0.1,at=(0,0,1))\nBody = box(1,1,1)\n").unwrap();
    let run = |args: &[&std::ffi::OsStr]| {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_schnapps")).args(args).output().unwrap();
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success(), "{args:?}: {text}");
        text
    };
    run(&["eval".as_ref(), script.as_ref(), "--scene".as_ref(), "-o".as_ref(), glb.as_ref()]);
    assert!(run(&["check".as_ref(), glb.as_ref()]).contains("parts: Body 12, Lid 12"));
    run(&["look".as_ref(), glb.as_ref(), "-o".as_ref(), png.as_ref()]);
    assert!(png.exists());
    run(&["lint".as_ref(), glb.as_ref()]);
    std::fs::remove_dir_all(&dir).ok();
}
