//! rot/scale about=, mesh parents, extrude2d plane=, deform slab control.
use schnapps_core::{import::read_glb_parts, Scene};
use schnapps_lang::{eval_script, Dialect};
use serde_json::{json, Value};

fn scene(code: &str) -> Scene {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, code).expect("valid script");
    s
}

fn bounds(s: &Scene, name: &str) -> ([f64; 3], [f64; 3]) {
    let bb = s.get_part(name).unwrap().aabb();
    let r = |v: f64| (v * 1e6).round() / 1e6;
    ([r(bb.min.x), r(bb.min.y), r(bb.min.z)], [r(bb.max.x), r(bb.max.y), r(bb.max.z)])
}

fn gltf(bytes: &[u8]) -> Value {
    let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    serde_json::from_slice(&bytes[20..20 + len as usize]).unwrap()
}

fn node_idx(doc: &Value, name: &str) -> usize {
    doc["nodes"].as_array().unwrap().iter().position(|n| n["name"] == name).expect(name)
}

#[test]
fn rot_and_scale_about_a_point_or_bounds() {
    let s = scene(
        r#"
        a = box(2,1,1,at=(5,0,0)) | rot(0,0,90,about=(4,0,0))
        b = box(2,2,2,at=(5,5,5)) | scale(2,about="center")
        c = box(2,2,2,at=(5,5,5)) | scale(2,about="base")
        d = box(2,2,2,at=(5,5,5)) | rot(0,0,90)
    "#,
    );
    // The box spans x 4..6 and rotates about its left end: now x -0.5..0.5 around 4, y 0..2.
    assert_eq!(bounds(&s, "a"), ([3.5, 0.0, -0.5], [4.5, 2.0, 0.5]));
    assert_eq!(bounds(&s, "b"), ([3.0, 3.0, 3.0], [7.0, 7.0, 7.0]));
    assert_eq!(bounds(&s, "c"), ([3.0, 3.0, 4.0], [7.0, 7.0, 8.0]));
    // Without about= the rotation stays about the world origin.
    assert_eq!(bounds(&s, "d"), ([-6.0, 4.0, 4.0], [-4.0, 6.0, 6.0]));
}

#[test]
fn extrude2d_on_side_planes() {
    let s = scene(
        r#"
        xy = extrude2d([(0,0),(2,0),(2,1),(0,1)], 0, 3)
        xz = extrude2d([(0,0),(2,0),(2,1),(0,1)], 0, 3, plane="xz")
        yz = extrude2d([(0,0),(2,0),(2,1),(0,1)], 0, 3, plane="yz")
    "#,
    );
    assert_eq!(bounds(&s, "xy"), ([0.0, 0.0, 0.0], [2.0, 1.0, 3.0]));
    assert_eq!(bounds(&s, "xz"), ([0.0, 0.0, 0.0], [2.0, 3.0, 1.0]));
    assert_eq!(bounds(&s, "yz"), ([0.0, 0.0, 0.0], [3.0, 2.0, 1.0]));
    for p in ["xz", "yz"] {
        assert!(s.get_part(p).unwrap().signed_volume() > 5.9, "{p} stays outward");
    }
    let mut bad = Scene::new();
    assert!(eval_script(&mut bad, Dialect::Pipe, r#"q = extrude2d([(0,0),(1,0),(0,1)], 0, 1, plane="zx")"#).is_err());
}

#[test]
fn mesh_parent_writes_child_under_parent_node() {
    let s = scene(
        r#"
        Canister = cyl(1, 4, at=(10,0,2)) | pivot("base")
        Glass = cyl(0.8, 2, at=(10,0,3)) | pivot("base") | parent("Canister")
        Cap = box(1,1,0.2,at=(10,0,4.1)) | pivot("base")
        parent("Cap", "Glass")
        group("rig", ["Canister"])
    "#,
    );
    let bytes = s.export_scene_glb_bytes(false).unwrap();
    let doc = gltf(&bytes);
    let names: Vec<_> = doc["nodes"].as_array().unwrap().iter().map(|n| n["name"].clone()).collect();
    assert_eq!(names.iter().filter(|n| **n == "Canister").count(), 1, "no duplicate node: {names:?}");
    assert_eq!(names.iter().filter(|n| **n == "Glass").count(), 1, "no duplicate node: {names:?}");
    let (rig, can, glass, cap) =
        (node_idx(&doc, "rig"), node_idx(&doc, "Canister"), node_idx(&doc, "Glass"), node_idx(&doc, "Cap"));
    let nodes = &doc["nodes"];
    assert_eq!(nodes[rig]["children"], json!([can]));
    assert_eq!(nodes[can]["children"], json!([glass]));
    assert_eq!(nodes[glass]["children"], json!([cap]));
    assert!(nodes[can].get("mesh").is_some() && nodes[glass].get("mesh").is_some());
    // Child translations are relative to the parent's pivot (z-up export).
    assert_eq!(nodes[can]["translation"], json!([10.0, 0.0, 0.0]));
    assert_eq!(nodes[glass]["translation"], json!([0.0, 0.0, 2.0]));
    assert_eq!(nodes[cap]["translation"], json!([0.0, 0.0, 2.0]));
    // World geometry survives the round trip.
    for (name, mesh) in read_glb_parts(&bytes, Some(false)).unwrap() {
        if name == "Cap" {
            assert!((mesh.aabb().min.z - 4.0).abs() < 1e-5);
        }
    }
    let mut cyc = scene("a = box(1,1,1)\nb = box(1,1,1) | parent(\"a\")");
    assert!(eval_script(&mut cyc, Dialect::Pipe, "parent(\"a\", \"b\")").is_err());
}

#[test]
fn deform_honours_slab_count_and_reports_triangles() {
    let mut s = Scene::new();
    let obs = eval_script(&mut s, Dialect::Pipe, "a = box(1,1,10) | deform(\"bend\", axis=z, angle=30, subdivs=1)").unwrap();
    assert_eq!(s.get_part("a").unwrap().faces.iter().map(|f| f.verts.len() - 2).sum::<usize>(), 12);
    let notes = obs.text;
    assert!(notes.contains("slabs=1, tris 12 -> 12 (+0)"), "{notes}");

    let obs = eval_script(&mut s, Dialect::Pipe, "b = box(1,1,10) | deform(\"bend\", axis=z, angle=30, max_edge=2.5)").unwrap();
    assert!(obs.text.contains("slabs=4, tris 12 -> 60 (+48)"), "{}", obs.text);
    let mut both = Scene::new();
    assert!(eval_script(&mut both, Dialect::Pipe, "c = box(1,1,10) | deform(\"bend\", axis=z, subdivs=2, max_edge=1)").is_err());
}

#[test]
fn lattice_keeps_triangles_unless_refined() {
    let c = "c = [(-0.5,-0.5,-0.5),(0.5,-0.5,-0.5),(-0.5,0.5,-0.5),(0.5,0.5,-0.5),(-0.3,-0.2,0.5),(0.3,-0.2,0.5),(-0.3,0.6,0.5),(0.3,0.6,0.5)]\n";
    let mut s = Scene::new();
    let obs = eval_script(&mut s, Dialect::Pipe, &format!("{c}a = box(1,1,1) | bevel(all, 0.1) | deform(\"lattice\", corners=c)")).unwrap();
    assert!(obs.text.contains("deform(lattice): no refinement"), "{}", obs.text);
    let tris = |s: &Scene, n: &str| s.get_part(n).unwrap().faces.iter().map(|f| f.verts.len() - 2).sum::<usize>();
    let a = tris(&s, "a");
    assert!(obs.text.contains(&format!("tris {a} -> {a} (+0)")), "{}", obs.text);
    // The part follows the cage: its top leans to +y (cage top spans y -0.2..0.6).
    let bb = s.get_part("a").unwrap().aabb();
    assert!(bb.max.y > 0.55 && bb.max.y <= 0.6 + 1e-9 && (bb.max.z - 0.5).abs() < 1e-9, "{bb:?}");

    let obs = eval_script(&mut s, Dialect::Pipe, &format!("{c}b = box(1,1,1) | bevel(all, 0.1) | deform(\"lattice\", corners=c, max_edge=0.25)")).unwrap();
    let b = tris(&s, "b");
    assert!(b > a && b < 20 * a, "{a} -> {b}");
    assert!(obs.text.contains("max_edge=0.2500"), "{}", obs.text);
}

#[test]
fn sweep_up_and_roll_orient_the_profile() {
    // A 0.2 x 0.02 strip along +x: up=z keeps it flat, up=y or roll=90 stands it on edge.
    let s = scene(
        "p = [(-0.1,-0.01),(0.1,-0.01),(0.1,0.01),(-0.1,0.01)]\n\
         a = sweep(p, [(0,0,0),(1,0,0)], up=(0,0,1))\n\
         b = sweep(p, [(0,0,0),(1,0,0)], up=(0,1,0))\n\
         c = sweep(p, [(0,0,0),(1,0,0)], up=(0,0,1), roll=90)",
    );
    let ext = |n: &str| {
        let (lo, hi) = bounds(&s, n);
        ((hi[1] - lo[1]) * 1e3).round() / 1e3
    };
    assert_eq!(ext("a"), 0.2);
    assert_eq!(ext("b"), 0.02);
    assert_eq!(ext("c"), 0.02);
    let mut bad = Scene::new();
    assert!(eval_script(&mut bad, Dialect::Pipe, "p = [(0,0),(1,0),(0,1)]\nx = sweep(p, [(0,0,0),(1,0,0)], frame=\"up\")").is_err());
    assert!(eval_script(&mut bad, Dialect::Pipe, "p = [(0,0),(1,0),(0,1)]\nx = sweep(p, [(0,0,0),(1,0,0)], up=(0,0,1), frame=\"spin\")").is_err());
}

#[test]
fn conform_lays_a_plate_on_a_cylinder() {
    let mut s = Scene::new();
    let obs = eval_script(
        &mut s,
        Dialect::Pipe,
        "body = cyl(0.3, 0.8, segs=48)\n\
         p = box(0.015, 0.4, 0.25, at=(0.45,0,-0.15)) | rot(0,0,120) | bevel(all, 0.004) | conform(body, offset=0.003, max_edge=0.03)\n\
         q = box(0.015, 0.4, 0.25, at=(0.45,0,0.15)) | conform(body, 0.003, dir=(-1,0,0), max_edge=0.05)",
    )
    .unwrap();
    assert!(obs.text.contains("conform:"), "{}", obs.text);
    for n in ["p", "q"] {
        for v in &s.get_part(n).unwrap().verts {
            let r = (v.x * v.x + v.y * v.y).sqrt();
            assert!(r > 0.299 && r < 0.3 + 0.003 + 0.015 + 1e-3, "{n}: r {r}");
        }
    }
}
