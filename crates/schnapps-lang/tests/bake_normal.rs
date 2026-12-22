//! `bake_normal`: high-poly detail baked into a glTF normal map on a low part.

use schnapps_core::math::Vec3;
use schnapps_core::mesh::PolyMesh;
use schnapps_core::Scene;
use schnapps_core::texbake::{bake_normal_tex, NormalBakeParams};
use schnapps_lang::{eval_script, Dialect};

fn parse_glb_chunks(glb: &[u8]) -> (serde_json::Value, &[u8]) {
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let json_end = 20 + json_len;
    let root: serde_json::Value = serde_json::from_slice(&glb[20..json_end]).unwrap();
    let bin_len = u32::from_le_bytes(glb[json_end..json_end + 4].try_into().unwrap()) as usize;
    (root, &glb[json_end + 8..json_end + 8 + bin_len])
}

fn read_accessor_f32<const N: usize>(root: &serde_json::Value, bin: &[u8], acc_idx: u64) -> Vec<[f32; N]> {
    let acc = &root["accessors"][acc_idx as usize];
    let count = acc["count"].as_u64().unwrap() as usize;
    let bv = &root["bufferViews"][acc["bufferView"].as_u64().unwrap() as usize];
    let offset = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
    (0..count)
        .map(|i| std::array::from_fn(|c| {
            let b = offset + (i * N + c) * 4;
            f32::from_le_bytes(bin[b..b + 4].try_into().unwrap())
        }))
        .collect()
}

fn quad(m: &mut PolyMesh, p: [Vec3; 4]) {
    let v: Vec<usize> = p.iter().map(|&q| m.add_vert(q)).collect();
    m.add_face(v, 1, None);
}

/// The baked texel, decoded with the exported NORMAL/TANGENT the way a glTF viewer does
/// (n = T*r + cross(N,T)*w*g + N*b), must give back the high normal, for plain and mirrored UVs.
#[test]
fn baked_texel_decodes_with_exported_tangents_to_the_high_normal() {
    let t = 0.3f64;
    let mut high = PolyMesh::new();
    // z rises with y: normal ∝ (0, -t, 1).
    quad(&mut high, [Vec3::new(0.0, 0.0, -t / 2.0), Vec3::new(1.0, 0.0, -t / 2.0), Vec3::new(1.0, 1.0, t / 2.0), Vec3::new(0.0, 1.0, t / 2.0)]);
    let want = Vec3::new(0.0, -t, 1.0).normalized();
    for mirrored in [false, true] {
        let mut low = PolyMesh::new();
        quad(&mut low, [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 0.0), Vec3::new(0.0, 1.0, 0.0)]);
        let v = |y: f32| if mirrored { 1.0 - y } else { y };
        low.faces[0].uvs = vec![[0.0, v(0.0)], [1.0, v(0.0)], [1.0, v(1.0)], [0.0, v(1.0)]];
        let mut lows = vec![low];
        let p = NormalBakeParams { size: 32, own_uv: true, cage: 0.3, ..Default::default() };
        bake_normal_tex(&mut lows, &[&high], &p).unwrap();

        let glb = schnapps_core::export::write_glb_bytes(&lows[0], false).unwrap();
        let (doc, bin) = parse_glb_chunks(&glb);
        assert!(doc["materials"][0]["normalTexture"]["index"].is_u64(), "{}", doc["materials"]);
        let a = &doc["meshes"][0]["primitives"][0]["attributes"];
        let n = read_accessor_f32::<3>(&doc, bin, a["NORMAL"].as_u64().unwrap())[0];
        let tg = read_accessor_f32::<4>(&doc, bin, a["TANGENT"].as_u64().unwrap())[0];
        assert_eq!(tg[3], if mirrored { -1.0 } else { 1.0 }, "handedness");
        let (n, tv) = (Vec3::new(n[0] as f64, n[1] as f64, n[2] as f64), Vec3::new(tg[0] as f64, tg[1] as f64, tg[2] as f64));
        let b = n.cross(tv) * tg[3] as f64;

        let png = lows[0].materials[0].normal_tex.as_ref().unwrap();
        let img = schnapps_core::render::png_decode::decode_png(&png.data).unwrap();
        let i = 4 * (16 * 32 + 16);
        let c = [0, 1, 2].map(|k| img.rgba[i + k] as f64 / 255.0 * 2.0 - 1.0);
        let got = (tv * c[0] + b * c[1] + n * c[2]).normalized();
        assert!((got - want).len() < 0.02, "mirrored={mirrored}: {got:?} vs {want:?}");
    }
}

#[test]
fn pipe_bake_normal_plate_with_rivets_and_groove() {
    let mut s = Scene::new();
    let obs = eval_script(
        &mut s,
        Dialect::Pipe,
        "low = box(1, 0.6, 0.04, at=(0,0,-0.02)) | mat(\"M_Plate\", color=(0.5,0.5,0.5))\n\
         high = box(1, 0.6, 0.04, at=(0,0,-0.02)) | cut(box(0.8, 0.02, 0.02, rot=(45,0,0)), at=(0,-0.05,0)) \
         | add(sphere(0.025, segs=16), at=(-0.4,0.22,0)) | add(sphere(0.025, segs=16), at=(0.4,-0.22,0))\n\
         bake_normal(from=\"high\", to=\"low\", size=128, cage=0.03)",
    )
    .expect("bake_normal");
    assert!(obs.text.contains("normal map"), "{}", obs.text);
    assert!(s.get_part("high").is_err(), "high part must leave the scene");
    let low = s.get_part("low").unwrap();
    assert!(low.faces.iter().all(|f| f.uvs.len() == f.verts.len()));
    let png = low.materials[0].normal_tex.as_ref().unwrap();
    let img = schnapps_core::render::png_decode::decode_png(&png.data).unwrap();
    // Rivets and the groove tilt some texels well away from flat.
    let bent = img.rgba.chunks(4).filter(|p| p[0].abs_diff(128) > 40 || p[1].abs_diff(128) > 40).count();
    assert!(bent > 20, "bent texels: {bent}");

    let glb = s.export_scene_glb_bytes(true).unwrap();
    let (doc, _) = parse_glb_chunks(&glb);
    assert_eq!(doc["meshes"].as_array().unwrap().len(), 1, "only the low part is exported");
    assert!(doc["materials"][0]["normalTexture"].is_object());
    assert!(doc["meshes"][0]["primitives"][0]["attributes"]["TANGENT"].is_u64());

    let err = eval_script(&mut Scene::new(), Dialect::Pipe, "a = box(1,1,1)\nbake_normal(from=\"a\", to=\"a\")").unwrap_err();
    assert!(err.contains("both"), "{err}");
    let err = eval_script(&mut Scene::new(), Dialect::Pipe, "a = box(1,1,1)\nb = box(1,1,1)\nbake_normal(from=\"a\", to=\"b\", uv=1)").unwrap_err();
    assert!(err.contains("unwrap"), "{err}");
}
