//! Textures, UVs and vertex colours survive booleans/unions; relative paths; external images.
use schnapps_core::Scene;
use schnapps_lang::{eval_script, Dialect};

const PNG: &[u8] = &[
    0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0x0D, 0x49, 0x48, 0x44, 0x52, 0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0,
    0x1F, 0x15, 0xC4, 0x89, 0, 0, 0, 0x0D, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0xF8, 0xCF, 0xC0, 0xF0, 0x1F, 0, 0x05, 0x00,
    0x01, 0xFF, 0x89, 0x99, 0x3D, 0x1D, 0, 0, 0, 0, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
];

fn gltf_json(bytes: &[u8]) -> serde_json::Value {
    let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    serde_json::from_slice(&bytes[20..20 + len]).unwrap()
}

fn image_count(scene: &Scene) -> usize {
    let j = gltf_json(&scene.export_scene_glb_bytes(true).unwrap());
    j["images"].as_array().map_or(0, |a| a.len())
}

const BODY: &str = r#"
a = box(1,1,1) | mat("Q1", color=(1,0,0))
b = box(1,1,1, at=(1,0,0)) | mat("Q2", color=(0,1,0))
lab = box(0.3,0.02,0.2, at=(0,-0.51,0)) | mat("Label", texture="atlas.png") | uvbox()
"#;

#[test]
fn texture_survives_union_into_multi_material_part() {
    for tail in [
        "body = a | union([b, lab])",
        "body = [a, b, lab] | flat()",
        "ab = a | union(b)\nbody = ab | union(lab)",
        "ab = a | add(b)\nbody = ab | add(lab)",
        "ab = union([a, b])\nbody = lab | add(ab)",
        "ab = union([a, b])\nbody = ab | cut(box(0.1,0.1,3)) | add(lab)\nbody2 = body | cut(box(0.05,3,0.05))",
    ] {
        let mut scene = Scene::new();
        scene.insert_asset("atlas.png", PNG.to_vec());
        let src = format!("{BODY}{tail}\n");
        let obs = eval_script(&mut scene, Dialect::Pipe, &src).unwrap_or_else(|e| panic!("{tail}: {e}"));
        assert!(obs.ok, "{tail}: {}", obs.text);
        let last = if tail.contains("body2") { "body2" } else { "body" };
        let p = scene.get_part(last).unwrap();
        let m = p.materials.iter().position(|m| m.name == "Label").unwrap_or_else(|| panic!("{tail}: no Label mat"));
        assert!(p.materials[m].base_color_tex.is_some(), "{tail}: texture lost");
        let lf: Vec<_> = p.faces.iter().filter(|f| f.mat_id as usize == m).collect();
        assert!(!lf.is_empty() && lf.iter().all(|f| f.uvs.len() == f.verts.len()), "{tail}: label UVs lost");
        for n in ["a", "b", "lab", "ab"] { let _ = scene.remove_part(n); }
        assert_eq!(image_count(&scene), 1, "{tail}: GLB lost the image");
    }
}

#[test]
fn textured_part_without_uvs_gets_uvbox_and_warning() {
    let mut scene = Scene::new();
    scene.insert_asset("atlas.png", PNG.to_vec());
    let obs = eval_script(&mut scene, Dialect::Pipe, "x = box(1,1,1) | mat(\"T\", texture=\"atlas.png\")\n").unwrap();
    assert!(obs.text.contains("uvbox"), "expected a warning: {}", obs.text);
    let p = scene.get_part("x").unwrap();
    assert!(p.faces.iter().all(|f| f.uvs.len() == f.verts.len()));
    assert_eq!(image_count(&scene), 1);
}

#[test]
fn vertex_colours_survive_boolean_after_bake() {
    for tail in ["b = a | cut(box(0.3,0.3,3))", "b = a | add(box(0.3,0.3,3))", "b = box(0.3,0.3,3) | add(a)", "b = a | vcolor((1,0,0)) | cut(box(0.3,0.3,3))"] {
        let mut scene = Scene::new();
        let src = format!("a = box(1,1,1) | mat(\"M\")\nbake_ao()\nbake_wear()\n{tail}\n");
        let obs = eval_script(&mut scene, Dialect::Pipe, &src).unwrap();
        assert!(obs.ok, "{}", obs.text);
        let p = scene.get_part("b").unwrap();
        assert!(p.faces.iter().all(|f| f.colors.len() == f.verts.len()), "{tail}: COLOR_0 dropped by the boolean");
        let j = gltf_json(&scene.export_part_glb_bytes(Some("b")).unwrap());
        assert!(j["meshes"][0]["primitives"][0]["attributes"].get("COLOR_0").is_some(), "{tail}");
    }
}

fn tmp_dir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("schnapps_fixa_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("tex dir")).unwrap();
    d
}

#[test]
fn relative_paths_resolve_next_to_the_script() {
    let d = tmp_dir("rel");
    std::fs::write(d.join("tex dir/atlas.png"), PNG).unwrap();
    let mut src = Scene::new();
    eval_script(&mut src, Dialect::Pipe, "p = box(1,1,1)\n").unwrap();
    src.export(&d.join("piece.glb"), Some("p")).unwrap();

    let mut scene = Scene::new();
    scene.set_script_dir(Some(d.clone()));
    let obs = eval_script(&mut scene, Dialect::Pipe, r#"
a = load("piece.glb")
b = box(1,1,1) | mat("T", texture="tex dir/atlas.png") | uvbox()
"#).unwrap();
    assert!(obs.ok, "{}", obs.text);
    // Absolute paths still work.
    let abs = d.join("tex dir/atlas.png");
    eval_script(&mut scene, Dialect::Pipe, &format!("c = box(1,1,1) | mat(\"T\", texture=\"{}\") | uvbox()\n", abs.display())).unwrap();
    // Without a script dir, a path relative to the script folder is not found from the CWD.
    let mut cwd = Scene::new();
    assert!(eval_script(&mut cwd, Dialect::Pipe, "a = load(\"piece.glb\")\n").is_err());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn external_image_uri_relative_to_the_glb() {
    let d = tmp_dir("uri");
    std::fs::write(d.join("tex dir/atlas.png"), PNG).unwrap();
    std::fs::create_dir_all(d.join("out")).unwrap();
    let mut scene = Scene::new();
    scene.set_script_dir(Some(d.clone()));
    let obs = eval_script(&mut scene, Dialect::Pipe, r#"
a = box(1,1,1) | mat("Ext", texture="tex dir/atlas.png", embed=false) | uvbox()
b = box(1,1,1, at=(2,0,0)) | mat("Emb", texture="tex dir/atlas.png") | uvbox()
"#).unwrap();
    assert!(obs.ok, "{}", obs.text);
    scene.export_scene_path(&d.join("out/scene.glb")).unwrap();
    let j = gltf_json(&std::fs::read(d.join("out/scene.glb")).unwrap());
    let imgs = j["images"].as_array().unwrap();
    assert_eq!(imgs.len(), 2, "{imgs:?}");
    let ext = imgs.iter().find(|i| i.get("uri").is_some()).expect("one image by uri");
    assert_eq!(ext["uri"], "../tex%20dir/atlas.png");
    let emb = imgs.iter().find(|i| i.get("bufferView").is_some()).expect("one embedded image");
    let bv = emb["bufferView"].as_u64().unwrap() as usize;
    assert_eq!(j["bufferViews"][bv]["byteLength"].as_u64().unwrap() as usize, PNG.len());
    // Byte-only export (no file to be relative to) embeds both.
    let j = gltf_json(&scene.export_scene_glb_bytes(true).unwrap());
    assert!(j["images"].as_array().unwrap().iter().all(|i| i.get("bufferView").is_some()));
    // Single-part export too.
    scene.export(&d.join("out/a.glb"), Some("a")).unwrap();
    let j = gltf_json(&std::fs::read(d.join("out/a.glb")).unwrap());
    assert_eq!(j["images"][0]["uri"], "../tex%20dir/atlas.png");
    let _ = std::fs::remove_dir_all(&d);
}
