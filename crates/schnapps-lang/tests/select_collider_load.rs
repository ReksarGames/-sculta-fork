//! Region/normal/material selectors, Godot collider nodes and `load(parts=true)` round trips.
use schnapps_core::Scene;
use schnapps_lang::{eval_script, Dialect};

fn gltf_nodes(bytes: &[u8]) -> Vec<serde_json::Value> {
    let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let doc: serde_json::Value = serde_json::from_slice(&bytes[20..20 + len]).unwrap();
    doc["nodes"].as_array().unwrap().clone()
}

fn node<'a>(nodes: &'a [serde_json::Value], name: &str) -> &'a serde_json::Value {
    nodes.iter().find(|n| n["name"] == name).unwrap_or_else(|| panic!("no node {name}: {nodes:?}"))
}

#[test]
fn box_facing_and_material_selectors_drive_ops() {
    let mut scene = Scene::new();
    eval_script(&mut scene, Dialect::Pipe, r#"
a = box(1,1,1, z0=0) | bevel([box((-1,-1,0.9),(1,1,2)), "sharp"], 0.05)
b = box(1,1,1, z0=0) | extrude(facing((0,-1,0), 10), 0.2)
c = box(1,1,1, z0=0) | mat("M_Body") | mat("M_Lid", faces=[facing((0,0,1), 5), box((-1,-1,0.5),(1,1,2))])
d = c | inset("mat:M_Lid", 0.1, depth=0.05)
e = c | mat("M_Steel", faces="mat:M_Body")
"#).unwrap();
    // top rim only: 4 bevel strips
    let a = scene.get_part("a").unwrap();
    assert_eq!(a.faces.iter().filter(|f| f.has_tag("bevel")).count(), 4);
    assert!((scene.get_part("b").unwrap().aabb().min.y + 0.7).abs() < 1e-9);
    let c = scene.get_part("c").unwrap();
    let lid = c.materials.iter().position(|m| m.name == "M_Lid").unwrap() as u16;
    assert_eq!(c.faces.iter().filter(|f| f.mat_id == lid).count(), 1);
    // inset on the M_Lid face sinks the top centre
    assert!(scene.get_part("d").unwrap().faces.len() > c.faces.len());
    // material remap: every former M_Body face is now M_Steel, the lid stays
    let e = scene.get_part("e").unwrap();
    let name = |f: &schnapps_core::mesh::Face| e.materials[f.mat_id as usize].name.clone();
    assert_eq!(e.faces.iter().filter(|f| name(f) == "M_Steel").count(), 5);
    assert_eq!(e.faces.iter().filter(|f| name(f) == "M_Lid").count(), 1);

    let err = eval_script(&mut scene, Dialect::Pipe, "x = box(1,1,1) | extrude(facing((0,0,0)), 0.1)").unwrap_err();
    assert!(err.contains("facing"), "{err}");
}

#[test]
fn collider_emits_godot_suffix_nodes_in_the_part_group() {
    let mut scene = Scene::new();
    let obs = eval_script(&mut scene, Dialect::Pipe, r#"
door = box(1, 0.1, 2, z0=0) | pivot((-0.5, 0, 0))
group("hinge", ["door"])
collider("door", "box")
collider(door, "convex", name="door_hull")
frame = sphere(0.3, segs=48, at=(3,0,0))
collider(frame, "trimesh", faces=100)
lamp = box(0.1,0.1,0.1, at=(5,0,0))
collider("lamp", "convex", only=false)
"#).unwrap();
    assert!(obs.ok, "{}", obs.text);
    let boxc = scene.get_part("door_col-convcolonly").unwrap();
    assert_eq!(boxc.faces.len(), 6);
    assert!(boxc.materials.is_empty());
    assert_eq!(scene.part_group("door_col-convcolonly"), Some("hinge"));
    assert!(scene.get_part("door_hull-convcolonly").is_ok());
    assert!(scene.get_part("frame_col-colonly").unwrap().faces.len() <= 100);
    // only=false tags the visual part itself (Godot keeps the mesh and adds a body)
    assert!(scene.get_part("lamp").is_err());
    assert!(scene.get_part("lamp-convcol").is_ok());

    let nodes = gltf_nodes(&scene.export_scene_glb_bytes(true).unwrap());
    // collider shares the part pivot, so it moves with the hinge
    assert_eq!(node(&nodes, "door")["translation"], node(&nodes, "door_col-convcolonly")["translation"]);

    // colliders overlap their part by design: no PART_INTERSECTION
    let report = scene.lint(Default::default());
    assert!(report.findings.iter().all(|f| f.code != "PART_INTERSECTION"), "{:?}", report.findings);

    for (bad, needle) in [
        (r#"collider("door", "sphere")"#, "kind"),
        (r#"collider("door", "box", only=false)"#, "only=true"),
        (r#"collider("nope")"#, "nope"),
        (r#"collider(box(1,1,1))"#, "not a scene part"),
    ] {
        let err = eval_script(&mut scene, Dialect::Pipe, bad).unwrap_err();
        assert!(err.contains(needle), "{bad}: {err}");
    }
}

#[test]
fn load_parts_keeps_names_groups_pivots_and_materials() {
    let mut src = Scene::new();
    eval_script(&mut src, Dialect::Pipe, r#"
body = box(1,1,2, z0=0) | mat("Steel")
door = box(0.8,0.05,1.6, at=(0,-0.55,1)) | mat("PaintOlive") | pivot((-0.4,-0.55,1))
group("hinge", ["door"])
"#).unwrap();
    let bytes = src.export_scene_glb_bytes(true).unwrap();
    let before = gltf_nodes(&bytes);

    let mut scene = Scene::new();
    scene.insert_asset("v.glb", bytes);
    eval_script(&mut scene, Dialect::Pipe, r#"
load("v.glb", parts=true)
rename("door", "Door")
Door = Door | mat("PaintGrey", faces="mat:PaintOlive")
"#).unwrap();
    assert_eq!(scene.part_group("Door"), Some("hinge"));
    assert!(scene.get_part("door").is_err());
    let after = gltf_nodes(&scene.export_scene_glb_bytes(true).unwrap());
    // the node origin (hinge pivot) survives the round trip
    assert_eq!(node(&before, "door")["translation"], node(&after, "Door")["translation"]);
    assert!(scene.get_part("Door").unwrap().materials.iter().any(|m| m.name == "PaintGrey"));
    assert!(scene.get_part("body").unwrap().materials.iter().any(|m| m.name == "Steel"));

    let err = eval_script(&mut scene, Dialect::Pipe, r#"rename("Door", "body")"#).unwrap_err();
    assert!(err.contains("already exists"), "{err}");
}
