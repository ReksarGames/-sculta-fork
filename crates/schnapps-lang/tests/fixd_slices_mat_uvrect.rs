//! Python slices, name-only `mat("Name")` reuse, and `uvrect` defaults / per-side projection.
use schnapps_core::Scene;
use schnapps_lang::{eval_script, Dialect};

/// Evaluates `xs[...]` on xs = [1..=6] and returns (len, sum, first) via a box's size.
fn slice(expr: &str) -> (f64, f64, f64) {
    let mut s = Scene::new();
    let src = format!("xs = [1,2,3,4,5,6]\ns = {expr}\np = box(len(s), sum(s), s[0])");
    eval_script(&mut s, Dialect::Pipe, &src).unwrap_or_else(|e| panic!("{expr}: {e}"));
    let b = s.get_part("p").unwrap().aabb();
    let d = b.max - b.min;
    ((d.x * 1e6).round() / 1e6, (d.y * 1e6).round() / 1e6, (d.z * 1e6).round() / 1e6)
}

#[test]
fn list_slices_follow_python() {
    assert_eq!(slice("xs[1:3]"), (2.0, 5.0, 2.0));
    assert_eq!(slice("xs[:2]"), (2.0, 3.0, 1.0));
    assert_eq!(slice("xs[4:]"), (2.0, 11.0, 5.0));
    assert_eq!(slice("xs[-2:]"), (2.0, 11.0, 5.0));
    assert_eq!(slice("xs[1:-1]"), (4.0, 14.0, 2.0));
    assert_eq!(slice("xs[::2]"), (3.0, 9.0, 1.0));
    assert_eq!(slice("xs[::-1]"), (6.0, 21.0, 6.0));
    assert_eq!(slice("xs[-1:0:-2]"), (3.0, 12.0, 6.0));
    assert_eq!(slice("xs[2:100]"), (4.0, 18.0, 3.0));
    assert_eq!(slice("xs[:]"), (6.0, 21.0, 1.0));
    assert_eq!(slice("[v*2 for v in xs[1:3]]"), (2.0, 10.0, 4.0));
    let err = |src: &str| eval_script(&mut Scene::new(), Dialect::Pipe, src).unwrap_err();
    assert!(err("xs = [1,2]\ny = xs[::0]").contains("step cannot be zero"));
    assert!(err("xs = [1,2]\ny = xs[0.5:]").contains("must be an integer"));
    assert!(err("y = 3[1:]").contains("requires a list or string"));
    // ':' outside brackets is still an error.
    assert!(err("a: 1").contains("':'"));
}

#[test]
fn name_only_mat_reuses_the_defined_material() {
    let mut s = Scene::new();
    eval_script(
        &mut s,
        Dialect::Pipe,
        "a = box(1,1,1) | mat(\"Steel\", color=(0.2,0.3,0.4), metallic=1, roughness=0.3)\n\
         b = box(1,1,1, at=(2,0,0)) | mat(\"Steel\")\n\
         c = box(1,1,1, at=(4,0,0)) | mat(name=\"Steel\", faces=\"top\")",
    )
    .unwrap();
    let a = s.get_part("a").unwrap().materials[0].clone();
    assert_eq!(s.get_part("b").unwrap().materials[0], a);
    assert!(s.get_part("c").unwrap().materials.iter().any(|m| *m == a));
    // A later eval of the same scene (MCP session) finds it on the scene's parts.
    eval_script(&mut s, Dialect::Pipe, "d = box(1,1,1) | mat(\"Steel\")").unwrap();
    assert_eq!(s.get_part("d").unwrap().materials[0], a);
    // Redefinition with arguments: later name-only calls take the newest one.
    eval_script(
        &mut s,
        Dialect::Pipe,
        "e = box(1,1,1) | mat(\"Steel\", color=(1,0,0))\nf = box(1,1,1) | mat(\"Steel\")",
    )
    .unwrap();
    assert_eq!(s.get_part("f").unwrap().materials[0].color, [1.0, 0.0, 0.0, 1.0]);
    // Undefined name: the default material, with one clear warning instead of a silent grey.
    let mut s2 = Scene::new();
    let obs = eval_script(&mut s2, Dialect::Pipe, "a = box(1,1,1) | mat(\"Rust\")\nb = box(1,1,1) | mat(\"Rust\")").unwrap();
    let w = obs.warnings.join(" | ");
    assert_eq!(w.matches("none named \"Rust\" is defined yet").count(), 1, "{w}");
    // mat() with no name keeps the default material.
    eval_script(&mut Scene::new(), Dialect::Pipe, "a = box(1,1,1) | mat()").unwrap();
}

#[test]
fn uvrect_defaults_to_all_faces_and_maps_every_side() {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, "a = box(1,0.1,2) | uvrect(0.5,0,1,0.5)").unwrap();
    let m = s.get_part("a").unwrap();
    for f in &m.faces {
        let us: Vec<f32> = f.uvs.iter().map(|uv| uv[0]).collect();
        let (lo, hi) = us.iter().fold((f32::MAX, f32::MIN), |(l, h), &u| (l.min(u), h.max(u)));
        assert!((lo - 0.5).abs() < 1e-6 && (hi - 1.0).abs() < 1e-6, "side squeezed: {lo}..{hi}");
    }
}
