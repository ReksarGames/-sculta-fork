//! Fast box/planar/atlas-cell UVs and image textures in `mat(..., texture=)`.
use schnapps_core::Scene;
use schnapps_lang::{eval_script, Dialect};

// 1x1 PNG; bytes are embedded as is, never decoded.
const PNG: &[u8] = &[
    0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0x0D, 0x49, 0x48, 0x44, 0x52, 0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0,
    0x1F, 0x15, 0xC4, 0x89, 0, 0, 0, 0x0D, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0xF8, 0xCF, 0xC0, 0xF0, 0x1F, 0, 0x05, 0x00,
    0x01, 0xFF, 0x89, 0x99, 0x3D, 0x1D, 0, 0, 0, 0, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
];

fn gltf_json(bytes: &[u8]) -> serde_json::Value {
    let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    serde_json::from_slice(&bytes[20..20 + len]).unwrap()
}

#[test]
fn texture_and_atlas_cell_reach_the_glb() {
    let mut scene = Scene::new();
    scene.insert_asset("atlas.png", PNG.to_vec());
    let obs = eval_script(&mut scene, Dialect::Pipe, r#"
crate = box(0.6,0.4,0.4, z0=0) | mat("Crate", texture="atlas.png") | uvbox(scale=0.5, offset=(0.25,0.75))
label = box(0.2,0.004,0.1, at=(0,-0.202,0.2)) | mat("Label", texture="atlas.png") | uvbox(scale=0) | uvrect(0.5,0.0,1.0,0.25, faces=["front"])
side = box(1,1,1) | uvplanar("-y", 2, (0.5, 0.5), faces="mat:default")
"#)
    .unwrap();
    assert!(obs.ok, "{}", obs.text);
    let crate_ = scene.get_part("crate").unwrap();
    assert!(crate_.faces.iter().all(|f| f.uvs.len() == f.verts.len()));
    assert_eq!(crate_.materials[0].color, [1.0; 4], "a textured material is untinted by default");
    let label = scene.get_part("label").unwrap();
    let front: Vec<_> = label.faces.iter().filter(|f| f.has_tag("front")).collect();
    for uv in front.iter().flat_map(|f| &f.uvs) {
        assert!((0.5..=1.0).contains(&uv[0]) && (0.75..=1.0).contains(&uv[1]), "{uv:?} outside the cell (internal V-up)");
    }

    let j = gltf_json(&scene.export_scene_glb_bytes(true).unwrap());
    assert_eq!(j["images"].as_array().unwrap().len(), 1, "one shared atlas image");
    assert_eq!(j["images"][0]["mimeType"], "image/png");
    for m in j["materials"].as_array().unwrap().iter().filter(|m| m["name"] == "Crate" || m["name"] == "Label") {
        assert!(m["pbrMetallicRoughness"]["baseColorTexture"].is_object(), "{m}");
    }
    let prim = &j["meshes"][0]["primitives"][0]["attributes"];
    assert!(prim.get("TEXCOORD_0").is_some() && prim.get("TANGENT").is_some(), "{prim}");

    // The GLB reads back with its texture.
    let mut back = Scene::new();
    back.insert_asset("c.glb", scene.export_scene_glb_bytes(true).unwrap());
    eval_script(&mut back, Dialect::Pipe, "x = load(\"c.glb\")").unwrap();
    assert!(back.get_part("x").unwrap().materials.iter().any(|m| m.base_color_tex.is_some()));
}

#[test]
fn uv_errors_are_clear() {
    let mut scene = Scene::new();
    scene.insert_asset("note.txt", b"hello".to_vec());
    let err = eval_script(&mut scene, Dialect::Pipe, r#"a = box(1,1,1) | mat("M", texture="note.txt")"#).unwrap_err();
    assert!(err.contains("PNG or JPEG"), "{err}");
    let err = eval_script(&mut scene, Dialect::Pipe, "a = box(1,1,1) | uvrect(0,0,1,1, faces=\"missing\")").unwrap_err();
    assert!(err.contains("empty"), "{err}");
    let err = eval_script(&mut scene, Dialect::Pipe, "a = box(1,1,1) | uvrect(0,0,1, faces=\"top\")").unwrap_err();
    assert!(err.contains("4 numbers"), "{err}");
    let err = eval_script(&mut scene, Dialect::Pipe, "a = box(1,1,1) | uvplanar(\"q\")").unwrap_err();
    assert!(err.contains("axis"), "{err}");
}
