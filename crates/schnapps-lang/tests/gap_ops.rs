//! Weighted bevel, nudge (soft vertex move) and join (glue without a boolean).

use schnapps_core::{MeshInvariants, Scene};
use schnapps_lang::{eval_script, Dialect};

fn run(src: &str) -> Scene {
    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_script(&mut s, Dialect::Pipe, src).unwrap_or_else(|e| panic!("{e}"));
    s
}

#[test]
fn weighted_bevel_gives_each_group_its_width() {
    let s = run(r#"a = box(2, 1, 1) | bevel([("vertical", 0.2), ("top_rim", 0.05)], segs=3)"#);
    let m = s.get_part("a").unwrap();
    let inv = MeshInvariants::compute(m);
    assert!(inv.watertight && inv.non_manifold_edges == 0);
    let top_max_x = m.verts.iter().filter(|v| v.z > 0.5 - 1e-9).map(|v| v.x).fold(f64::MIN, f64::max);
    assert!((top_max_x - 0.95).abs() < 1e-6, "top rim keeps 0.05: {top_max_x}");
    // The vertical fillet (0.2) keeps every side vertex off the sharp corner line.
    let near_corner = m.verts.iter().filter(|v| v.z.abs() < 0.3).map(|v| (v.x - 1.0).hypot(v.y - 0.5)).fold(f64::MAX, f64::min);
    assert!(near_corner > 0.05, "vertical edges beveled at 0.2: {near_corner}");
}

#[test]
fn weighted_bevel_clamps_only_the_tight_corner() {
    // Thin floor under the slot: corners there clamp, the outer top rim keeps the full width.
    let mut s = Scene::new();
    s.strict_manifold = true;
    let obs = eval_script(
        &mut s,
        Dialect::Pipe,
        "b = box(1.2, 1, 0.8) | cut(box(0.5, 2, 0.75) | move(0.2, 0, 0.1)) | bevel([(\"all\", 0.08)], segs=2)",
    )
    .unwrap();
    let warnings = obs.warnings;
    let m = s.get_part("b").unwrap();
    let top_min_x = m.verts.iter().filter(|v| v.z > 0.4 - 1e-9).map(|v| v.x).fold(f64::MAX, f64::min);
    assert!((top_min_x - (-0.6 + 0.08)).abs() < 1e-6, "outer rim keeps 0.08: {top_min_x}");
    assert!(warnings.iter().any(|w| w.contains("tightest corner")), "{warnings:?}");
}

#[test]
fn weighted_bevel_rejects_bad_width() {
    let mut s = Scene::new();
    let e = eval_script(&mut s, Dialect::Pipe, r#"a = box(1,1,1) | bevel([("vertical", -0.1)])"#).unwrap_err();
    assert!(e.to_string().contains("width #1"), "{e}");
}

#[test]
fn nudge_moves_region_with_falloff_and_keeps_uvs() {
    let grid = "sheet([[(x*0.1-1, y*0.1-1, 0) for x in range(21)] for y in range(21)], t=0.04) | uvbox()";
    let base = run(&format!("p = {grid}"));
    let s = run(&format!("p = {grid} | nudge(box((-0.2,-0.2,-1),(0.2,0.2,1)), (0,0,0.3), falloff=0.5, curve=\"linear\")"));
    let (a, b) = (base.get_part("p").unwrap(), s.get_part("p").unwrap());
    assert_eq!(a.faces.len(), b.faces.len());
    for (fa, fb) in a.faces.iter().zip(&b.faces) {
        assert_eq!(fa.uvs, fb.uvs, "per-corner UVs untouched");
    }
    for (pa, pb) in a.verts.iter().zip(&b.verts) {
        let d = (pa.x.abs() - 0.2).max(0.0).hypot((pa.y.abs() - 0.2).max(0.0));
        let want = if d < 0.5 { 0.3 * (1.0 - d / 0.5) } else { 0.0 };
        assert!((pb.z - pa.z - want).abs() < 1e-9, "at {pa:?}: moved {} want {want}", pb.z - pa.z);
    }
}

#[test]
fn nudge_point_region_and_empty_region() {
    let s = run("c = box(1,1,1) | nudge((0.5,0.5,0.5), (0.2,0,0))");
    let m = s.get_part("c").unwrap();
    assert!(m.verts.iter().any(|v| (v.x - 0.7).abs() < 1e-9));
    let mut s = Scene::new();
    let e = eval_script(&mut s, Dialect::Pipe, "c = box(1,1,1) | nudge((3,3,3), (1,0,0))").unwrap_err();
    assert!(e.to_string().contains("0 vertices"), "{e}");
}

#[test]
fn join_keeps_materials_and_passes_strict_with_overlap() {
    let s = run(
        "_k = cyl(0.3, 1) | move(0.3, 0, 0.5) | mat(\"knob\", color=(1,0,0)) | uvbox()\n\
         p = box(1, 1, 1) | mat(\"body\", color=(0.5,0.5,0.5)) | vcolor(color=(0.2,0.4,0.6)) | join(_k)",
    );
    let m = s.get_part("p").unwrap();
    assert_eq!(m.materials.len(), 2);
    assert!(m.glued);
    let inv = MeshInvariants::compute(m);
    assert_eq!(inv.components, 2);
    assert_eq!(m.faces.len(), 6 + 34, "plain concatenation, no boolean split");
    assert!(m.faces.iter().take(6).all(|f| f.colors.len() == f.verts.len()), "COLOR_0 kept");
    assert!(m.faces.iter().skip(6).all(|f| f.uvs.len() == f.verts.len()), "UVs kept");
}

#[test]
fn join_weld_closes_face_to_face_contact() {
    let s = run("_k = box(1,1,1) | move(0,0,1)\np = box(1,1,1) | join([_k], weld=1e-6)");
    let m = s.get_part("p").unwrap();
    let inv = MeshInvariants::compute(m);
    assert!(inv.watertight && inv.non_manifold_edges == 0, "{inv:?}");
    assert_eq!(inv.components, 1);
    assert_eq!(m.faces.len(), 10, "the two touching faces cancel");
    assert!((inv.volume - 2.0).abs() < 1e-9);
}

#[test]
fn join_touching_shells_export_a_valid_glb() {
    // Pry bar lip: the two boxes share corner vertices; a GLB reader welds them by position.
    let s = run("t = box(0.06,0.044,0.003) | join(box(0.004,0.044,0.0065) | move(0.028,0,0.00475))");
    let m = s.get_part("t").unwrap();
    let glb = schnapps_core::export::write_glb_bytes(m, true).unwrap();
    let back = schnapps_core::import::read_glb_bytes(&glb).unwrap();
    let inv = MeshInvariants::compute(&back);
    assert!(inv.watertight && inv.non_manifold_edges == 0, "{inv:?}");
    assert!((inv.volume - 0.06 * 0.044 * 0.003 - 0.004 * 0.044 * 0.0065).abs() < 1e-10, "{inv:?}");
}

#[test]
fn cut_after_overlapping_join_unions_the_shells() {
    let s = run("t = box(0.02,0.05,0.005) | join(cyl(0.0045,0.02,axis=x)) | cut(cyl(0.0026,0.03,axis=x))");
    let m = s.get_part("t").unwrap();
    let inv = MeshInvariants::compute(m);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.components == 1, "{inv:?}");
    assert!(!m.glued);
}

#[test]
fn bevel_end_on_collinear_split_is_not_reported_as_clamp() {
    // The selected edge ends where the crease continues almost in line (a boolean split):
    // the strip tapers there by design, so no "clamped to ~0" warning.
    let mut s = Scene::new();
    s.strict_manifold = true;
    let obs = eval_script(
        &mut s,
        Dialect::Pipe,
        "p = extrude2d([(0,0),(1,0),(2,0.05),(2,1),(0,1)], 0, 1) | bevel(box((-0.1,-0.1,0.9),(1.01,0.01,1.1)), 0.05)",
    )
    .unwrap();
    assert!(!obs.warnings.iter().any(|w| w.contains("clamped")), "{:?}", obs.warnings);
    let m = s.get_part("p").unwrap();
    let top_min_y = m.verts.iter().filter(|v| v.z > 1.0 - 1e-9 && v.x < 0.5).map(|v| v.y).fold(f64::MAX, f64::min);
    assert!((top_min_y - 0.05).abs() < 1e-9, "full width on the selected edge: {top_min_y}");
}

#[test]
fn a_boolean_keeps_the_outline_of_a_coarse_cocircular_plate() {
    // All eight corners of this chamfered plate lie on one circle, but it is not a cylinder:
    // a bolt on its corner or a cut into it must not round the outline.
    let s = run("o = [(-0.75,-1),(0.75,-1),(1,-0.75),(1,0.75),(0.75,1),(-0.75,1),(-1,0.75),(-1,-0.75)]\n\
         a = extrude2d(o,0,0.2) | add(cyl(0.04,0.02,segs=8) | move(-0.89,-0.85,0.205))\n\
         c = extrude2d(o,0,0.2) | cut(cyl(0.04,0.1,segs=8) | move(-0.89,-0.85,0.205))");
    for n in ["a", "c"] {
        let size = s.get_part(n).unwrap().aabb().size();
        assert!((size.x - 2.0).abs() < 1e-9 && (size.y - 2.0).abs() < 1e-9, "{n}: {size:?}");
    }
}
