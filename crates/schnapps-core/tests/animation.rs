//! Rigid clips in the scene `.glb`: the written keys, played back from the raw file, must put
//! every vertex where the geometry says.
use schnapps_core::instancing::{GlbSceneOptions, Trs};
use schnapps_core::look::{look, look_video, LookOptions};
use schnapps_core::math::{Aabb, Vec3};
use schnapps_core::primitives::make_box;
use schnapps_core::{Animation, Ease, Flex, Motion, Pivot, Scene, Track, Unit};
use serde_json::Value;

struct Glb {
    json: Value,
    bin: Vec<u8>,
}

impl Glb {
    fn read(bytes: &[u8]) -> Self {
        let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        Self { json: serde_json::from_slice(&bytes[20..20 + len]).unwrap(), bin: bytes[28 + len..].to_vec() }
    }

    fn floats(&self, accessor: &Value) -> Vec<Vec<f64>> {
        let a = &self.json["accessors"][accessor.as_u64().unwrap() as usize];
        assert_eq!(a["componentType"], 5126);
        let n = match a["type"].as_str().unwrap() { "SCALAR" => 1, "VEC3" => 3, "MAT4" => 16, _ => 4 };
        let v = &self.json["bufferViews"][a["bufferView"].as_u64().unwrap() as usize];
        let (off, count) = (v["byteOffset"].as_u64().unwrap() as usize, a["count"].as_u64().unwrap() as usize);
        assert_eq!((off % 4, v["byteLength"].as_u64().unwrap() as usize), (0, count * n * 4));
        self.bin[off..off + count * n * 4]
            .chunks(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
            .collect::<Vec<_>>()
            .chunks(n)
            .map(<[f64]>::to_vec)
            .collect()
    }

    fn node(&self, name: &str) -> usize {
        self.json["nodes"].as_array().unwrap().iter().position(|n| n["name"] == name && n.get("mesh").is_some()).unwrap()
    }

    /// Local transform of a node at `t`, by the glTF rules: LINEAR, held outside the keys.
    fn local(&self, node: usize, clip: usize, t: f64) -> Trs {
        let mut trs = Trs::IDENTITY;
        let n = &self.json["nodes"][node];
        let rest = |key: &str| n[key].as_array().map(|a| a.iter().map(|v| v.as_f64().unwrap()).collect::<Vec<_>>());
        if let Some(v) = rest("translation") { trs.translation.copy_from_slice(&v); }
        if let Some(v) = rest("rotation") { trs.rotation.copy_from_slice(&v); }
        let anim = &self.json["animations"][clip];
        for c in anim["channels"].as_array().unwrap().iter().filter(|c| c["target"]["node"] == node) {
            let s = &anim["samplers"][c["sampler"].as_u64().unwrap() as usize];
            if c["target"]["path"] == "scale" {
                continue;
            }
            assert_eq!(s["interpolation"], "LINEAR");
            let (times, vals) = (self.floats(&s["input"]), self.floats(&s["output"]));
            assert_eq!(times.len(), vals.len());
            assert!(times.windows(2).all(|w| w[0][0] < w[1][0]));
            let i = times.partition_point(|k| k[0] <= t).clamp(1, times.len().max(2) - 1);
            let u = ((t - times[i - 1][0]) / (times[i][0] - times[i - 1][0])).clamp(0.0, 1.0);
            let (a, b) = (&vals[i - 1], &vals[i]);
            if c["target"]["path"] == "translation" {
                for k in 0..3 { trs.translation[k] = a[k] + (b[k] - a[k]) * u; }
            } else {
                let dot: f64 = (0..4).map(|k| a[k] * b[k]).sum();
                assert!(dot > 0.4, "a step turns the long way round: dot {dot}");
                let th = dot.min(1.0).acos();
                let (p, q) = if th < 1e-6 { (1.0 - u, u) } else { (((1.0 - u) * th).sin() / th.sin(), (u * th).sin() / th.sin()) };
                for k in 0..4 { trs.rotation[k] = a[k] * p + b[k] * q; }
            }
        }
        trs
    }

    /// Bounds of a part's vertices in the file's world space at `t`.
    fn bounds(&self, name: &str, clip: usize, t: f64) -> Aabb {
        let mut bb = Aabb::empty();
        self.points(name, clip, t).into_iter().for_each(|p| bb.include(p));
        bb
    }

    /// A part's vertices in the file's world space at `t`.
    fn points(&self, name: &str, clip: usize, t: f64) -> Vec<Vec3> {
        let nodes = self.json["nodes"].as_array().unwrap();
        // The transforms of a node and of everything above it.
        let chain = |node: usize| {
            let (mut out, mut at) = (Vec::new(), Some(node));
            while let Some(i) = at {
                out.push(self.local(i, clip, t));
                at = nodes.iter().position(|n| n["children"].as_array().is_some_and(|c| c.iter().any(|c| c == i)));
            }
            out
        };
        let place = |chain: &[Trs], p: Vec3| chain.iter().fold(p, |p, t| t.apply_point(p));
        let own = self.node(name);
        let prims = self.json["meshes"][nodes[own]["mesh"].as_u64().unwrap() as usize]["primitives"].as_array().unwrap();
        let positions = |prim: &Value| self.floats(&prim["attributes"]["POSITION"]).into_iter().map(|v| Vec3::new(v[0], v[1], v[2]));
        let Some(skin) = nodes[own]["skin"].as_u64().map(|i| &self.json["skins"][i as usize]) else {
            let own = chain(own);
            return prims.iter().flat_map(positions).map(|p| place(&own, p)).collect();
        };
        // glTF: a skinned mesh goes with its joints, not with its own node.
        let joints: Vec<Vec<Trs>> = skin["joints"].as_array().unwrap().iter().map(|j| chain(j.as_u64().unwrap() as usize)).collect();
        let binds = self.floats(&skin["inverseBindMatrices"]);
        assert_eq!(binds.len(), joints.len());
        let mut out = Vec::new();
        for prim in prims {
            let a = &self.json["accessors"][prim["attributes"]["JOINTS_0"].as_u64().unwrap() as usize];
            assert_eq!((&a["componentType"], &a["type"]), (&Value::from(5121), &Value::from("VEC4")));
            let start = self.json["bufferViews"][a["bufferView"].as_u64().unwrap() as usize]["byteOffset"].as_u64().unwrap() as usize;
            let weights = self.floats(&prim["attributes"]["WEIGHTS_0"]);
            for (v, (p, w)) in positions(prim).zip(&weights).enumerate() {
                assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-6);
                out.push((0..4).filter(|&k| w[k] > 0.0).fold(Vec3::ZERO, |sum, k| {
                    let (j, m) = (self.bin[start + v * 4 + k] as usize, |r: usize| &binds[self.bin[start + v * 4 + k] as usize][r..]);
                    let bound = Vec3::new(m(0)[0], m(1)[0], m(2)[0]) * p.x + Vec3::new(m(4)[0], m(5)[0], m(6)[0]) * p.y + Vec3::new(m(8)[0], m(9)[0], m(10)[0]) * p.z + Vec3::new(m(12)[0], m(13)[0], m(14)[0]);
                    sum + place(&joints[j], bound) * w[k]
                }));
            }
            assert_eq!(weights.len(), a["count"].as_u64().unwrap() as usize);
        }
        out
    }
}

const HINGE: Vec3 = Vec3::new(0.0, 0.5, 1.0);

fn block(size: [f64; 3], at: [f64; 3]) -> schnapps_core::PolyMesh {
    let mut m = make_box(size[0], size[1], size[2], 1);
    m.translate(Vec3::from_array(at));
    m
}

/// A box, a lid hinged on its rear edge, a knob on the lid and a latch that slides inside the lid.
fn chest() -> Scene {
    let mut s = Scene::new();
    s.set_part("Body", block([2.0, 1.0, 1.0], [0.0, 0.0, 0.5])).unwrap();
    let mut lid = block([2.0, 1.0, 0.1], [0.0, 0.0, 1.05]);
    lid.pivot = Some(Pivot::Point(HINGE.to_array()));
    s.set_part("Lid", lid).unwrap();
    s.set_part("Knob", block([0.1, 0.2, 0.3], [0.4, -0.3, 1.25])).unwrap();
    s.set_part("Latch", block([0.2, 0.1, 0.2], [-0.5, -0.55, 0.95])).unwrap();
    for (child, parent) in [("Lid", "Body"), ("Knob", "Lid"), ("Latch", "Lid")] {
        s.set_part_parent(child, parent).unwrap();
    }
    s
}

fn eased(keys: &[(f64, f64)], ease: Ease) -> Vec<(f64, f64, Ease)> {
    keys.iter().map(|&(t, v)| (t, v, ease)).collect()
}

fn turn(part: &str, axis: Vec3, keys: &[(f64, f64)], ease: Ease) -> Track {
    Track::new(part.into(), Motion::Turn(axis), &eased(keys, ease)).unwrap()
}

fn slide(part: &str, dir: Vec3, keys: &[(f64, f64)]) -> Track {
    Track::new(part.into(), Motion::Slide(dir), &eased(keys, Ease::Linear)).unwrap()
}

fn open_clip() -> Animation {
    Animation {
        name: "open".into(),
        length: Some(1.5),
        tracks: vec![
            slide("Latch", Vec3::X, &[(0.0, 0.0), (0.2, 0.3)]),
            turn("Lid", -Vec3::X, &[(0.2, 0.0), (1.0, 250.0), (1.2, 90.0)], Ease::Out),
            slide("Latch", Vec3::Z, &[(0.1, 0.0), (0.4, -0.1)]),
        ],
        marks: vec![("release".into(), 0.2)],
        ..Default::default()
    }
}

fn close(a: Aabb, b: Aabb) -> bool {
    (a.min - b.min).len() < 1e-5 && (a.max - b.max).len() < 1e-5
}

#[test]
fn played_file_matches_the_geometry_in_every_up_axis_and_unit() {
    for (y_up, yup, unit) in [(false, true, Unit::Meter), (false, false, Unit::Meter), (true, true, Unit::Meter), (false, true, Unit::Centimeter)] {
        let mut s = chest();
        s.unit = unit;
        s.export_settings.y_up = y_up;
        s.set_animation(open_clip()).unwrap();
        let glb = Glb::read(&s.export_scene_glb_bytes(yup).unwrap());
        let k = unit.meters_per_unit();
        assert!(s.posed("opn", 0.0).unwrap_err().to_string().contains("unknown animation 'opn' (animations: open)"));
        for (t, degrees, dx, dz) in [(0.0, 0.0, 0.0, 0.0), (0.1, 0.0, 0.15, 0.0), (1.0, 250.0, 0.3, -0.1), (1.2, 90.0, 0.3, -0.1), (1.5, 90.0, 0.3, -0.1)] {
            let posed = s.posed("open", t).unwrap();
            for part in ["Body", "Lid", "Knob", "Latch"] {
                let mut want = Aabb::empty();
                for &v in &s.get_part(part).unwrap().verts {
                    let mut p = v;
                    if part == "Latch" {
                        p = p + Vec3::new(dx, 0.0, dz);
                    }
                    if part != "Body" {
                        p = (p - HINGE).rotate_x(-f64::to_radians(degrees)) + HINGE;
                    }
                    let p = p * k;
                    want.include(if yup && !y_up { Vec3::new(p.x, p.z, -p.y) } else { p });
                }
                // Previews and checks see the same pose as the file.
                let mut seen = Aabb::empty();
                for &p in &posed.get_part(part).unwrap().verts {
                    let p = p * k;
                    seen.include(if yup && !y_up { Vec3::new(p.x, p.z, -p.y) } else { p });
                }
                assert!(close(seen, want), "posed {part} at {t} s: {seen:?} != {want:?}");
                let got = glb.bounds(part, 0, t);
                assert!(close(got, want), "{part} at {t} s, y_up={y_up} yup={yup}: {got:?} != {want:?}");
            }
        }
    }
}

#[test]
fn a_collider_is_written_under_the_part_that_a_clip_moves() {
    let mut s = chest();
    for part in ["Body", "Lid", "Knob"] {
        let hull = (**s.get_part(part).unwrap()).clone();
        s.set_part(format!("{part}_col-convcolonly"), hull).unwrap();
        s.set_collider_part(&format!("{part}_col-convcolonly"), part);
    }
    let parent = |glb: &Glb, name: &str| {
        let i = glb.node(name);
        glb.json["nodes"].as_array().unwrap().iter().find(|n| n["children"].as_array().is_some_and(|c| c.iter().any(|c| c == i))).map(|n| n["name"].as_str().unwrap().to_string())
    };
    let parents = |s: &Scene| {
        let glb = Glb::read(&s.export_scene_glb_bytes(true).unwrap());
        ["Body", "Lid", "Knob"].map(|p| parent(&glb, &format!("{p}_col-convcolonly")).unwrap_or_default())
    };
    let still = s.export_scene_glb_bytes(true).unwrap();
    assert_eq!(parents(&s), ["", "", ""], "no clip, no change");

    s.checkpoint("still");
    s.set_animation(open_clip()).unwrap();
    assert_eq!(parents(&s), ["", "Lid", "Knob"], "the body stands still, the knob rides on the lid");
    let glb = Glb::read(&s.export_scene_glb_bytes(true).unwrap());
    for t in [0.0, 1.0, 1.5] {
        let posed = s.posed("open", t).unwrap();
        for part in ["Body", "Lid", "Knob"] {
            let col = format!("{part}_col-convcolonly");
            assert!(close(glb.bounds(&col, 0, t), glb.bounds(part, 0, t)), "{part} at {t} s");
            assert!(close(posed.get_part(&col).unwrap().aabb(), posed.get_part(part).unwrap().aabb()), "posed {part} at {t} s");
        }
    }

    // An explicit parent wins, and so does a track of the collider itself.
    s.set_part_parent("Lid_col-convcolonly", "Body").unwrap();
    let mut clip = open_clip();
    clip.tracks.push(slide("Knob_col-convcolonly", Vec3::X, &[(0.0, 0.0), (1.0, 1.0)]));
    s.set_animation(clip).unwrap();
    assert_eq!(parents(&s), ["", "Body", ""]);
    s.rollback("still").unwrap();
    assert_eq!(s.export_scene_glb_bytes(true).unwrap(), still);
}

#[test]
fn turns_of_one_part_apply_in_statement_order() {
    // The spin about X runs through the swing about Z; the second spin adds to the first.
    let spin = [(0.0, 0.0), (1.0, 400.0)];
    let swing = [(0.5, 0.0), (1.5, 200.0)];
    let more = [(0.25, 0.0), (0.75, 300.0), (2.0, 300.0)];
    let at = |keys: &[(f64, f64)], t: f64| turn("Lid", Vec3::X, keys, Ease::Linear).value(t).to_radians();
    let clip = Animation {
        name: "a".into(),
        tracks: vec![turn("Lid", Vec3::X, &spin, Ease::Linear), turn("Lid", Vec3::X, &more, Ease::Linear), turn("Lid", Vec3::Z, &swing, Ease::Linear)],
        ..Default::default()
    };
    let mut s = chest();
    s.set_animation(clip).unwrap();
    let glb = Glb::read(&s.export_scene_glb_bytes(false).unwrap());
    assert_eq!(glb.json["animations"][0]["channels"].as_array().unwrap().len(), 1, "glTF allows one rotation channel per node");
    for i in 0..=80 {
        let t = i as f64 / 40.0;
        let posed = s.posed("a", t).unwrap();
        for part in ["Lid", "Knob"] {
            let mut want = Aabb::empty();
            for &v in &s.get_part(part).unwrap().verts {
                want.include((v - HINGE).rotate_x(at(&spin, t) + at(&more, t)).rotate_z(at(&swing, t)) + HINGE);
            }
            assert!(close(posed.get_part(part).unwrap().aabb(), want), "posed {part} at {t} s");
            let got = glb.bounds(part, 0, t);
            assert!((got.min - want.min).len() < 1e-3 && (got.max - want.max).len() < 1e-3, "{part} at {t} s: {got:?} != {want:?}");
        }
    }
}

/// Every part, as the file plays it and as previews and checks see it.
fn assert_plays(s: &Scene, clip: usize, times: &[f64], parts: &[&str], yup: bool) {
    let glb = Glb::read(&s.export_scene_glb_bytes(yup).unwrap());
    let k = s.unit.meters_per_unit();
    for &t in times {
        let posed = s.posed(&s.animations()[clip].name, t).unwrap();
        for part in parts {
            let mut want = Aabb::empty();
            for &p in &posed.get_part(part).unwrap().verts {
                want.include(if yup { Vec3::new(p.x, p.z, -p.y) * k } else { p * k });
            }
            let got = glb.bounds(part, clip, t);
            assert!(close(got, want), "{part} at {t} s, yup={yup}: {got:?} != {want:?}");
        }
    }
}

#[test]
fn a_group_moves_about_its_pivot_with_everything_in_it() {
    let mut s = chest();
    s.unit = Unit::Centimeter;
    s.set_part_group("Lid", "rig/top").unwrap();
    s.set_part("Lid_col-convcolonly", (**s.get_part("Lid").unwrap()).clone()).unwrap();
    s.set_part_group("Lid_col-convcolonly", "rig/top").unwrap();
    s.set_collider_part("Lid_col-convcolonly", "Lid");
    s.add_instances("Rivet", make_box(0.1, 0.1, 0.1, 1), vec![Trs::from_translation(Vec3::new(0.0, -0.5, 1.1))], Some("rig/top".into())).unwrap();
    s.set_group_pivot("rig/top", Pivot::Point(HINGE.to_array())).unwrap();
    s.set_group_pivot("rig", Pivot::Center).unwrap();
    let keys = [(0.0, 0.0), (1.0, 250.0)];
    s.set_animation(Animation {
        name: "open".into(),
        tracks: vec![turn("rig/top", -Vec3::X, &keys, Ease::Out), slide("rig", Vec3::Y, &[(0.0, 0.0), (1.0, 2.0)]), turn("Lid", Vec3::X, &keys, Ease::Out)],
        ..Default::default()
    }).unwrap();
    // The lid turns back about the same hinge, so the slide is all that is left; the rivet only has the group.
    let posed = s.posed("open", 1.0).unwrap();
    let up = |bb: Aabb| Aabb { min: bb.min + Vec3::Y * 2.0, max: bb.max + Vec3::Y * 2.0 };
    for part in ["Lid", "Knob", "Lid_col-convcolonly"] {
        assert!(close(posed.get_part(part).unwrap().aabb(), up(s.get_part(part).unwrap().aabb())), "{part}");
    }
    let rivet = posed.placed_nodes().find(|n| n.name == "Rivet").unwrap().world_mesh().aabb().center();
    let want = (Vec3::new(0.0, -0.5, 1.1) - HINGE).rotate_x(-f64::to_radians(250.0)) + HINGE + Vec3::Y * 2.0;
    assert!((rivet - want).len() < 1e-9, "{rivet:?} != {want:?}");
    for yup in [true, false] {
        assert_plays(&s, 0, &[0.0, 0.5, 1.0], &["Body", "Lid", "Knob", "Latch", "Lid_col-convcolonly"], yup);
    }
}

/// The file must put every part where the preview does, `off` apart at most.
fn assert_plays_within(s: &Scene, off: f64, parts: &[&str]) {
    let glb = Glb::read(&s.export_scene_glb_bytes(false).unwrap());
    let clip = &s.animations()[0];
    for i in 0..=40 {
        let t = clip.length() * i as f64 / 40.0;
        let posed = s.posed(&clip.name, t).unwrap();
        for part in parts {
            let (got, want) = (glb.bounds(part, 0, t), posed.get_part(part).unwrap().aabb());
            assert!((got.min - want.min).len() < off && (got.max - want.max).len() < off, "{part} at {t} s: {got:?} != {want:?}");
        }
    }
}

fn hinged(size: [f64; 3], at: Vec3, pivot: Vec3) -> schnapps_core::PolyMesh {
    let mut m = block(size, at.to_array());
    m.pivot = Some(Pivot::Point(pivot.to_array()));
    m
}

/// Both halves of a gas strut between the body and the lid, 0.4 of its length from their own ends.
fn add_strut(s: &mut Scene, low: Vec3, high: Vec3) {
    s.set_part("Cylinder", hinged([0.1; 3], low.lerp(high, 0.4), low)).unwrap();
    s.set_part("Rod", hinged([0.1; 3], high.lerp(low, 0.4), high)).unwrap();
    s.set_part_parent("Cylinder", "Body").unwrap();
    s.set_part_parent("Rod", "Lid").unwrap();
}

#[test]
fn both_halves_of_a_strut_stay_in_line_while_the_lid_opens() {
    let (low, high) = (Vec3::new(1.2, 0.3, 0.2), Vec3::new(1.2, -0.3, 1.05));
    let mut s = chest();
    add_strut(&mut s, low, high);
    let tracks = vec![
        Track::aim("Cylinder".into(), "Rod".into()),
        turn("Lid", -Vec3::X, &[(0.0, 0.0), (1.0, 110.0), (1.5, 90.0)], Ease::InOut),
        Track::aim("Rod".into(), "Cylinder".into()),
    ];
    s.set_animation(Animation { name: "open".into(), length: Some(2.0), tracks: tracks.clone(), ..Default::default() }).unwrap();
    let lid = turn("Lid", -Vec3::X, &[(0.0, 0.0), (1.0, 110.0), (1.5, 90.0)], Ease::InOut);
    for i in 0..=20 {
        let t = i as f64 / 10.0;
        let end = (high - HINGE).rotate_x(-lid.value(t).to_radians()) + HINGE;
        let along = (end - low).normalized() * (0.4 * (high - low).len());
        let posed = s.posed("open", t).unwrap();
        for (part, want) in [("Cylinder", low + along), ("Rod", end - along)] {
            let got = posed.get_part(part).unwrap().aabb().center();
            assert!((got - want).len() < 1e-9, "{part} at {t} s: {got:?} != {want:?}");
        }
    }
    assert_plays_within(&s, 5e-4, &["Lid", "Cylinder", "Rod"]);
    let glb = Glb::read(&s.export_scene_glb_bytes(true).unwrap());
    assert_eq!(glb.json["animations"][0]["channels"].as_array().unwrap().len(), 3);
    let ends = |i: usize| glb.floats(&glb.json["animations"][0]["samplers"][i]["input"]).last().unwrap()[0];
    assert_eq!([ends(0), ends(1), ends(2)], [2.0; 3]);

    // On a turning body nothing changes inside the assembly, and aims follow renames.
    let mut body = (**s.get_part("Body").unwrap()).clone();
    body.pivot = Some(Pivot::Point([0.3, 0.1, 0.0]));
    s.set_part("Body", body).unwrap();
    s.rename_part_refs("Rod", "Lid");
    assert!(s.export_scene_glb_bytes(true).unwrap_err().to_string().contains("'Lid' takes its turn from aim()"));
    let mut tracks = tracks;
    tracks[1] = turn("Body", Vec3::new(0.6, 0.0, 0.8), &[(0.0, 0.0), (1.0, 170.0)], Ease::Linear);
    s.set_animation(Animation { name: "open".into(), tracks, ..Default::default() }).unwrap();
    let mut alone = s.clone();
    alone.set_animation(Animation { name: "open".into(), tracks: vec![turn("Body", Vec3::new(0.6, 0.0, 0.8), &[(0.0, 0.0), (1.0, 170.0)], Ease::Linear)], ..Default::default() }).unwrap();
    for part in ["Cylinder", "Rod"] {
        let at = |s: &Scene| s.posed("open", 0.7).unwrap().get_part(part).unwrap().aabb();
        assert!(close(at(&s), at(&alone)), "{part}");
    }
}

#[test]
fn a_connecting_rod_aims_all_the_way_round() {
    // Crank pin at (0, 1, 0) on a wheel about X, crosshead at (0, 5, 0): opposite after half a turn.
    let mut s = Scene::new();
    s.set_part("Wheel", hinged([0.2, 2.0, 2.0], Vec3::ZERO, Vec3::ZERO)).unwrap();
    s.set_part("Link", hinged([0.1, 0.4, 0.1], Vec3::new(0.3, 2.0, 0.0), Vec3::new(0.3, 1.0, 0.0))).unwrap();
    s.set_part("Head", hinged([0.2; 3], Vec3::new(0.3, 5.0, 0.0), Vec3::new(0.3, 5.0, 0.0))).unwrap();
    s.set_part_parent("Link", "Wheel").unwrap();
    s.set_part_group("Head", "slider").unwrap();
    s.set_group_pivot("slider", Pivot::Point([0.3, 5.0, 0.0])).unwrap();
    let tracks = vec![turn("Wheel", Vec3::X, &[(0.0, 0.0), (1.0, 180.0), (2.0, 540.0)], Ease::Linear), Track::aim("Link".into(), "slider".into())];
    s.set_animation(Animation { name: "run".into(), tracks, ..Default::default() }).unwrap();
    for (t, degrees) in [(0.0, 0.0), (0.5, 90.0), (1.0, 180.0), (1.5, 360.0), (1.75, 450.0)] {
        let pin = Vec3::new(0.3, 1.0, 0.0).rotate_x(f64::to_radians(degrees));
        let want = pin + (Vec3::new(0.3, 5.0, 0.0) - pin).normalized();
        let bb = s.posed("run", t).unwrap().get_part("Link").unwrap().aabb();
        assert!((bb.center() - want).len() < 1e-9 && (bb.size().x - 0.1).abs() < 1e-9, "{t} s: {bb:?}, centre {want:?}");
    }
    assert_plays_within(&s, 2e-3, &["Wheel", "Link"]);
}

#[test]
fn followers_keep_the_ratio_at_every_moment() {
    let mut s = chest();
    let mut clip = open_clip();
    clip.follow("Knob", "Latch", 0.5, None).unwrap();
    clip.follow("Body", "Lid", -0.001, Some(Motion::Slide(Vec3::Z))).unwrap();
    clip.follow("Lid", "Lid", 0.01, Some(Motion::Slide(Vec3::Y))).unwrap();
    s.set_animation(clip.clone()).unwrap();
    assert_plays_within(&s, 1e-3, &["Body", "Lid", "Knob", "Latch"]);
    let value = |part: &str, dir: Vec3, t: f64| clip.tracks.iter().filter(|k| k.part == part && k.motion == Motion::Slide(dir)).map(|k| k.value(t)).sum::<f64>();
    for t in [0.05, 0.15, 0.33, 0.9, 1.1] {
        let lid = clip.tracks[1].value(t);
        assert!((value("Knob", Vec3::X, t) - 0.5 * value("Latch", Vec3::X, t)).abs() < 1e-12);
        assert!((value("Knob", Vec3::Z, t) - 0.5 * value("Latch", Vec3::Z, t)).abs() < 1e-12);
        assert!((value("Body", Vec3::Z, t) + 0.001 * lid).abs() < 1e-9 && (value("Lid", Vec3::Y, t) - 0.01 * lid).abs() < 1e-9);
    }
}

#[test]
fn a_part_is_swapped_for_another_at_a_moment() {
    let mut s = chest();
    s.set_part("Wall", block([1.0, 0.1, 1.0], [0.4, -1.0, 1.0])).unwrap();
    let mut clip = Animation { name: "swap".into(), tracks: vec![slide("Lid", -Vec3::Y, &[(0.0, 0.0), (1.0, 1.0)])], ..Default::default() };
    clip.show("Knob".into(), 0.5, false).unwrap();
    clip.show("Lid".into(), 0.75, true).unwrap();
    clip.show("Knob".into(), 0.9, true).unwrap();
    assert!(clip.show("Knob".into(), 0.9, false).unwrap_err().contains("'Knob' already changes at 0.9 s"));
    assert!(clip.show("Knob".into(), -1.0, false).unwrap_err().contains("0 s or later"));
    s.set_animation(clip.clone()).unwrap();
    // The lid takes everything on it along.
    let size = |t: f64, part: &str| s.posed("swap", t).unwrap().get_part(part).unwrap().aabb().size().len();
    for (t, lid, knob) in [(0.0, false, false), (0.6, false, false), (0.8, true, false), (0.95, true, true)] {
        assert_eq!((size(t, "Lid") > 0.0, size(t, "Knob") > 0.0, size(t, "Latch") > 0.0), (lid, knob, lid), "{t} s");
    }
    let glb = Glb::read(&s.export_scene_glb_bytes(true).unwrap());
    let anim = &glb.json["animations"][0];
    let scales: Vec<_> = anim["channels"].as_array().unwrap().iter().filter(|c| c["target"]["path"] == "scale").collect();
    assert_eq!(scales.len(), 2);
    let sampler = &anim["samplers"][scales[0]["sampler"].as_u64().unwrap() as usize];
    assert_eq!((&scales[0]["target"]["node"], &sampler["interpolation"]), (&serde_json::json!(glb.node("Knob")), &serde_json::json!("STEP")));
    assert_eq!(glb.floats(&sampler["output"]), [[1.0; 3], [f64::from(0.001f32); 3], [1.0; 3], [1.0; 3]]);
    let times: Vec<f32> = glb.floats(&sampler["input"]).iter().map(|t| t[0] as f32).collect();
    assert_eq!(times, [0.0, 0.5, 0.9, 1.0]);

    // Parts collide only while they are shown: the lid front (y -0.5) meets the wall at 0.45 s.
    let hits = s.clip_hits("swap").unwrap().hits;
    let from = |b: &str| hits.iter().find(|h| h.b == "Wall" && h.a == b).map(|h| h.from);
    assert!(from("Lid").unwrap() >= 0.75 && from("Knob").is_none_or(|t| t >= 0.9), "{hits:?}");
    let still = |t: &str| {
        let mut o = LookOptions { size: 64, ..Default::default() };
        [("anim", "swap"), ("time", t)].iter().for_each(|(k, v)| o.set(k, v).unwrap());
        look(&s, &o).unwrap()
    };
    assert_ne!(still("0.89").png, still("0.9").png);
    let text = schnapps_core::check::check(&s, None, &Default::default()).unwrap().text;
    assert!(text.contains("  moves: slide Lid 0..1 to 1 at 1 s, hide Knob at 0.5 s, show Knob at 0.9 s, show Lid at 0.75 s"), "{text}");
}

#[test]
fn a_group_of_gpu_instances_moves_as_one_node() {
    let mut s = chest();
    // One instance has the name of its group.
    s.add_instances("Bolts", make_box(0.1, 0.1, 0.1, 1), vec![Trs::IDENTITY], Some("Bolts".into())).unwrap();
    s.add_instances("Bolt", make_box(0.1, 0.2, 0.1, 1), (0..64).map(|i| Trs::from_translation(Vec3::new(i as f64, 0.0, 0.0))).collect(), Some("Bolts".into())).unwrap();
    s.set_animation(Animation { name: "a".into(), tracks: vec![slide("Bolts", Vec3::Z, &[(0.0, 0.0), (0.1, 0.02)])], ..Default::default() }).unwrap();
    let glb = Glb::read(&s.export_scene_glb_bytes_with_options(GlbSceneOptions::realtime()).unwrap());
    let node = &glb.json["nodes"][glb.json["animations"][0]["channels"][0]["target"]["node"].as_u64().unwrap() as usize];
    assert!(node["name"] == "Bolts" && node.get("mesh").is_none(), "{node}");
    let packed = |i: &Value| glb.json["nodes"][i.as_u64().unwrap() as usize].get("extensions").is_some();
    assert!(node["children"].as_array().unwrap().iter().any(packed), "{node}");
}

#[test]
fn an_imported_group_with_turned_axes_moves_along_scene_axes() {
    let mut s = Scene::new();
    s.set_part("Hand", block([0.3, 0.2, 0.1], [1.0, 0.5, 0.2])).unwrap();
    s.set_part_group("Hand", "body/arm").unwrap();
    let turned = schnapps_core::export_opts::patch_glb_json(&s.export_scene_glb_bytes(true).unwrap(), |json| {
        for node in json["nodes"].as_array_mut().unwrap() {
            let h = std::f64::consts::FRAC_1_SQRT_2;
            match node["name"].as_str().unwrap() {
                "body" => node["rotation"] = serde_json::json!([0.0, h, 0.0, h]),
                "arm" => {
                    node["rotation"] = serde_json::json!([0.6, 0.0, 0.0, 0.8]);
                    node["translation"] = serde_json::json!([0.1, 0.2, 0.3]);
                }
                _ => {}
            }
        }
    }).unwrap();
    let path = std::env::temp_dir().join(format!("schnapps-turned-{}.glb", std::process::id()));
    std::fs::write(&path, turned).unwrap();
    let mut s = Scene::new();
    s.import_glb_scene_with_warnings(path.to_str().unwrap(), None, true, &mut Default::default()).unwrap();
    std::fs::remove_file(&path).unwrap();
    let keys = [(0.0, 0.0), (1.0, 100.0)];
    let tracks = vec![turn("body/arm", Vec3::X, &keys, Ease::Linear), slide("body/arm", Vec3::Z, &[(0.0, 0.0), (1.0, 2.0)]), turn("body/arm", Vec3::Z, &keys, Ease::Linear)];
    s.set_animation(Animation { name: "a".into(), tracks, ..Default::default() }).unwrap();
    for yup in [true, false] {
        assert_plays(&s, 0, &[0.0, 1.0], &["Hand"], yup);
    }
}

#[test]
fn clip_header_holds_length_marks_and_loop() {
    let mut s = chest();
    s.set_animation(open_clip()).unwrap();
    s.set_animation(Animation { name: "spin".into(), looped: true, tracks: vec![turn("Lid", Vec3::Z, &[(0.0, 0.0), (2.0, 720.0)], Ease::Linear)], ..Default::default() }).unwrap();
    let glb = Glb::read(&s.export_scene_glb_bytes(true).unwrap());
    let clips = glb.json["animations"].as_array().unwrap();
    assert_eq!(clips.iter().map(|c| c["name"].as_str().unwrap()).collect::<Vec<_>>(), ["open", "spin-loop"]);
    let meta = &clips[0]["extras"]["schnapps"];
    assert_eq!((meta["length"].as_f64(), meta["loop"].as_bool()), (Some(1.5), Some(false)));
    assert_eq!(meta["marks"], serde_json::json!([{"name": "release", "time": 0.2}]));
    assert_eq!(clips[1]["extras"]["schnapps"]["loop"], true);
    // Two slides of one part share a channel: glTF allows one per node and path.
    assert_eq!(clips[0]["channels"].as_array().unwrap().len(), 2);
    for c in clips {
        for s in c["samplers"].as_array().unwrap() {
            let (times, a) = (glb.floats(&s["input"]), &glb.json["accessors"][s["input"].as_u64().unwrap() as usize]);
            assert_eq!(a["min"][0].as_f64().unwrap(), times[0][0]);
            assert_eq!(a["max"][0].as_f64().unwrap(), times[times.len() - 1][0]);
        }
    }
    let ends: Vec<f64> = clips[0]["samplers"].as_array().unwrap().iter().map(|s| glb.floats(&s["input"]).last().unwrap()[0]).collect();
    assert_eq!(ends, [1.5, 1.5], "every channel holds to the end of the clip");
}

#[test]
fn easing_is_baked_and_ends_exactly() {
    let t = turn("Lid", Vec3::X, &[(0.0, 0.0), (1.0, 90.0)], Ease::InOut);
    assert_eq!((t.value(-1.0), t.value(1.0), t.value(9.0)), (0.0, 90.0, 90.0));
    assert!((t.value(0.5) - 45.0).abs() < 1e-9 && t.value(0.25) < 22.0);
    // Fall, hit and rebound: every segment has the ease of the key it ends at.
    let keys = [(0.0, 0.0, Ease::Linear), (1.0, 90.0, Ease::In), (2.0, 60.0, Ease::Out), (3.0, 90.0, Ease::Linear)];
    let t = Track::new("Lid".into(), Motion::Turn(Vec3::X), &keys).unwrap();
    for (at, want) in [(0.5, 22.5), (1.0, 90.0), (1.5, 67.5), (2.0, 60.0), (2.5, 75.0)] {
        assert!((t.value(at) - want).abs() < 1e-9, "{at} s: {} != {want}", t.value(at));
    }
}

#[test]
fn swinging_eases_end_on_their_keys() {
    let track = |ease: Ease, keys: &[(f64, f64)]| Track::new("Lid".into(), Motion::Turn(Vec3::X), &eased(keys, ease)).unwrap();
    let most = |t: &Track| (0..=1000).map(|i| t.value(i as f64 / 1000.0)).fold(0.0, f64::max);
    let over = track(Ease::Overshoot, &[(0.0, 0.0), (1.0, 100.0)]);
    assert_eq!((over.value(0.0), over.value(1.0)), (0.0, 100.0));
    assert!((most(&over) - 110.0).abs() < 0.1, "{}", most(&over));
    // Settling swings to both sides, less every time.
    let settle = track(Ease::Settle, &[(0.0, 0.0), (1.0, 100.0)]);
    assert_eq!((settle.value(0.0), settle.value(1.0)), (0.0, 100.0));
    let at = |from: usize, to: usize| (from..to).map(|i| settle.value(i as f64 / 1000.0) - 100.0).fold((0.0_f64, 0.0_f64), |(lo, hi), v| (lo.min(v), hi.max(v)));
    let (first, second, third) = (at(120, 330).1, -at(334, 555).0, at(556, 777).1);
    assert!(first > 20.0 && first < 25.0 && second > 3.0 && third > 0.3 && first > second && second > third, "{first} {second} {third}");
    // A shake needs no way of its own: its size comes from the whole track.
    let shake = track(Ease::Shake, &[(0.0, 0.0), (0.5, 100.0), (1.0, 100.0)]);
    let off = (510..1000).map(|i| (shake.value(i as f64 / 1000.0) - 100.0).abs()).fold(0.0, f64::max);
    assert!(off > 2.5 && off <= 4.0 && shake.value(0.5) == 100.0 && shake.value(1.0) == 100.0, "{off}");
    let still = Track::new("Lid".into(), Motion::Turn(Vec3::X), &eased(&[(0.0, 5.0), (1.0, 5.0)], Ease::Shake)).unwrap_err();
    assert!(still.contains("all its keys have one value"), "{still}");
    // Fast turns still get keys that no player turns the wrong way round.
    let mut s = chest();
    for ease in [Ease::Overshoot, Ease::Settle, Ease::Shake] {
        s.set_animation(Animation { name: "a".into(), tracks: vec![turn("Lid", Vec3::X, &[(0.0, 0.0), (0.2, 720.0)], ease)], ..Default::default() }).unwrap();
        assert_plays(&s, 0, &[0.0, 0.2], &["Lid", "Knob"], true);
    }
}

/// A chest with a slack cable from its side to the edge of the lid.
fn wired_chest() -> Scene {
    let mut s = chest();
    let path = [[1.0, 0.0, 0.3], [1.2, 0.0, 0.3], [1.5, -0.1, 0.5], [1.5, -0.2, 0.9], [1.2, -0.3, 1.05], [1.0, -0.3, 1.05]].map(Vec3::from_array);
    let path = schnapps_core::primitives::catmull_rom_path(&path, 6, false);
    s.set_part("Cable", schnapps_core::primitives::make_tube(&path, 0.03, 8, false, 1).unwrap()).unwrap();
    assert_eq!(s.set_flex("Cable", tied("Body", "Lid", None)).unwrap(), None);
    s
}

fn tied(a: &str, b: &str, axis: Option<Vec3>) -> Flex {
    Flex { ends: [a.into(), b.into()], axis }
}

#[test]
fn a_cable_bends_in_the_file_as_in_the_preview() {
    for (parent, y_up, yup, unit) in [("", false, true, Unit::Meter), ("Body", false, true, Unit::Centimeter), ("Lid", false, false, Unit::Meter), ("Knob", true, true, Unit::Meter)] {
        let mut s = wired_chest();
        s.unit = unit;
        s.export_settings.y_up = y_up;
        if !parent.is_empty() {
            s.set_part_parent("Cable", parent).unwrap();
        }
        let mut pivoted = (**s.get_part("Cable").unwrap()).clone();
        pivoted.pivot = Some(Pivot::Center);
        s.set_part("Cable", pivoted).unwrap();
        s.set_animation(Animation {
            name: "open".into(),
            tracks: vec![turn("Lid", -Vec3::X, &[(0.0, 0.0), (1.0, 100.0)], Ease::InOut), slide("Body", Vec3::Y, &[(0.0, 0.0), (1.0, 0.5)])],
            ..Default::default()
        }).unwrap();
        let bytes = s.export_scene_glb_bytes(yup).unwrap();
        let glb = Glb::read(&bytes);
        assert_eq!(glb.json["buffers"][0]["byteLength"], glb.bin.len());
        assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize, bytes.len());
        let world = |p: Vec3| if yup && !y_up { Vec3::new(p.x, p.z, -p.y) } else { p } * unit.meters_per_unit();
        for t in [0.0, 0.21, 0.5, 0.83, 1.0] {
            let posed = s.posed("open", t).unwrap();
            let want: Vec<Vec3> = posed.get_part("Cable").unwrap().verts.iter().map(|&v| world(v)).collect();
            let got = glb.points("Cable", 0, t);
            for p in &got {
                let off = want.iter().map(|w| (*w - *p).len()).fold(f64::INFINITY, f64::min);
                assert!(off < 2e-3 * unit.meters_per_unit(), "{parent} at {t} s: {p:?} is {off} from the preview");
            }
        }
        // At rest nothing is bent, and the end on the lid goes with the lid.
        let (rest, open) = (s.posed("open", 0.0).unwrap(), s.posed("open", 1.0).unwrap());
        let cable = &s.get_part("Cable").unwrap().verts;
        for (i, v) in cable.iter().enumerate() {
            assert!((rest.get_part("Cable").unwrap().verts[i] - *v).len() < 1e-9);
            let lid = (*v - HINGE).rotate_x(-f64::to_radians(100.0)) + HINGE + Vec3::Y * 0.5;
            let off = (open.get_part("Cable").unwrap().verts[i] - lid).len();
            assert!(v.z < 1.0 || v.x > 1.001 || off < 1e-3, "{v:?}: {off}");
        }
    }
}

#[test]
fn only_a_clip_that_moves_an_end_bends_a_cable() {
    let mut s = wired_chest();
    let count = |s: &Scene, key: &str| Glb::read(&s.export_scene_glb_bytes(true).unwrap()).json[key].as_array().map_or(0, Vec::len);
    assert_eq!(count(&s, "skins"), 0);
    s.set_animation(Animation { name: "slip".into(), tracks: vec![slide("Latch", Vec3::X, &[(0.0, 0.0), (0.2, 0.3)])], ..Default::default() }).unwrap();
    assert_eq!(count(&s, "skins"), 0);
    s.set_animation(open_clip()).unwrap();
    let glb = Glb::read(&s.export_scene_glb_bytes(true).unwrap());
    assert_eq!(glb.json["skins"].as_array().unwrap().len(), 1);
    let bent = |clip: usize| glb.json["animations"][clip]["channels"].as_array().unwrap().iter().filter(|c| glb.json["nodes"][c["target"]["node"].as_u64().unwrap() as usize]["name"].as_str().unwrap().starts_with("Cable_")).count();
    assert_eq!((bent(0), bent(1)), (0, 26));
}

#[test]
fn a_spring_is_pressed_evenly_along_its_axis() {
    let mut s = Scene::new();
    s.set_part("Base", block([1.0, 1.0, 0.1], [0.0, 0.0, -0.05])).unwrap();
    s.set_part("Button", block([0.5, 0.5, 0.1], [0.0, 0.0, 1.05])).unwrap();
    let coil: Vec<Vec3> = (0..=96).map(|i| (f64::from(i) * std::f64::consts::TAU / 16.0, 0.03 + 0.94 * f64::from(i) / 96.0)).map(|(a, z)| Vec3::new(0.2 * a.cos(), 0.2 * a.sin(), z)).collect();
    s.set_part("Spring", schnapps_core::primitives::make_tube(&coil, 0.02, 6, false, 1).unwrap()).unwrap();
    let err = s.set_flex("Spring", tied("Base", "Button", None)).unwrap_err().to_string();
    assert!(err.contains("give the direction of its length: axis=z"), "{err}");
    // The order of the ends does not matter: each goes to the part it is near.
    for ends in [["Base", "Button"], ["Button", "Base"]] {
        assert_eq!(s.set_flex("Spring", tied(ends[0], ends[1], Some(Vec3::Z))).unwrap(), None);
        s.set_animation(Animation { name: "press".into(), tracks: vec![slide("Button", -Vec3::Z, &[(0.0, 0.0), (0.2, 0.4)])], ..Default::default() }).unwrap();
        let (rest, pressed) = (s.get_part("Spring").unwrap(), s.posed("press", 0.2).unwrap());
        let (lo, hi) = (rest.aabb().min.z, rest.aabb().max.z);
        for (v, p) in rest.verts.iter().zip(&pressed.get_part("Spring").unwrap().verts) {
            let want = Vec3::new(v.x, v.y, v.z - 0.4 * (v.z - lo) / (hi - lo));
            assert!((*p - want).len() < 1e-9, "{v:?}: {p:?} != {want:?}");
        }
    }
    assert_plays(&s, 0, &[0.0, 0.1, 0.2], &["Spring", "Button"], true);
}

#[test]
fn unusable_flexible_parts_are_refused() {
    let mut s = wired_chest();
    let fails = |s: &mut Scene, part: &str, flex: Flex, want: &str| {
        let err = s.set_flex(part, flex).unwrap_err().to_string();
        assert!(err.contains(want), "{err}");
    };
    fails(&mut s, "Cable", tied("Body", "Lit", None), "flex 'Cable': unknown part or group 'Lit' (existing parts: Body, Cable");
    fails(&mut s, "Cable", tied("Body", "Cable", None), "cannot hold its own end");
    fails(&mut s, "Knob", tied("Body", "Cable", None), "'Cable' is flexible itself");
    let two_rings = schnapps_core::primitives::make_tube(&[Vec3::new(-1.2, 0.0, 0.2), Vec3::new(-1.2, 0.0, 1.0)], 0.02, 8, false, 1).unwrap();
    s.set_part("Hose", two_rings).unwrap();
    assert!(s.set_flex("Hose", tied("Body", "Lid", None)).unwrap().unwrap().contains("% of its length has no vertices"));
    let moved = Animation { name: "a".into(), tracks: vec![slide("Cable", Vec3::X, &[(0.0, 0.0), (1.0, 1.0)])], ..Default::default() };
    assert!(s.set_animation(moved).unwrap_err().to_string().contains("'Cable' is flexible: it follows the parts that hold its ends"));
    s.set_animation(open_clip()).unwrap();
    s.checkpoint("tied");
    s.remove_part("Cable").unwrap();
    assert_eq!(s.flexible_parts(), ["Hose"]);
    s.rollback("tied").unwrap();
    s.remove_part("Knob").unwrap();
    s.remove_part("open").unwrap();
    s.remove_part("Lid").unwrap();
    s.set_animation(Animation { name: "a".into(), tracks: vec![slide("Body", Vec3::X, &[(0.0, 0.0), (1.0, 1.0)])], ..Default::default() }).map(drop).unwrap_err();
}

#[test]
fn a_video_keeps_a_bending_cable_in_the_picture() {
    let mut s = wired_chest();
    s.set_animation(Animation { name: "off".into(), tracks: vec![slide("Lid", Vec3::Z, &[(0.0, 0.0), (0.2, 3.0)])], ..Default::default() }).unwrap();
    let mut o = LookOptions { size: 128, anim: Some("off".into()), views: vec!["left".into()], ..Default::default() };
    // Only the cable is drawn, so nothing else makes room for it.
    o.render.hide = ["Body", "Lid", "Knob", "Latch"].map(String::from).to_vec();
    let mut frames = Vec::new();
    look_video(&s, &o, 10.0, 0.0, |f| { frames.push(f.rgb.clone()); Ok(()) }).unwrap();
    let edge = |f: &[u8]| -> Vec<u8> {
        (22..150).flat_map(|y| [0, 127].map(|x| f[(y * 128 + x) * 3])).chain((0..128).map(|x| f[(22 * 128 + x) * 3])).collect()
    };
    assert!(frames.len() == 3 && frames[0] != frames[2]);
    assert!(frames.iter().all(|f| edge(f) == edge(&frames[0])));
}

#[test]
fn unusable_clips_are_refused() {
    let key = |keys: &[(f64, f64)]| Track::new("Lid".into(), Motion::Turn(Vec3::X), &eased(keys, Ease::Linear)).unwrap_err();
    assert!(key(&[]).contains("at least one"));
    assert!(key(&[(0.5, 0.0), (0.2, 1.0)]).contains("0.2 s follows 0.5 s"));
    assert!(key(&[(-1.0, 0.0)]).contains("0 or later"));
    assert!(key(&[(0.0, 0.0), (1.0, 1e12)]).contains("more than"));
    assert!(key(&[(10.0, 0.0), (10.0 + 1e-9, 1.0)]).contains("too close"));
    assert!(Track::new("Lid".into(), Motion::Slide(Vec3::ZERO), &[(0.0, 0.0, Ease::Linear)]).is_err());

    let mut s = chest();
    s.add_instances("Bolt", make_box(0.1, 0.1, 0.1, 1), vec![Trs::IDENTITY; 2], Some("Bolts".into())).unwrap();
    let mut fails = |part: &str, turning: bool, want: &str| {
        let motion = if turning { Motion::Turn(Vec3::X) } else { Motion::Slide(Vec3::X) };
        let track = Track::new(part.into(), motion, &eased(&[(0.0, 0.0), (1.0, 1.0)], Ease::Linear)).unwrap();
        let err = s.set_animation(Animation { name: "a".into(), tracks: vec![track], ..Default::default() }).unwrap_err().to_string();
        assert!(err.contains(want), "{err}");
    };
    fails("Lit", false, "unknown part 'Lit' (existing parts:");
    fails("Bolt", false, "inst() copies");
    fails("Knob", true, "no hinge to turn about; add | pivot((x, y, z)) to the part");
    fails("Bolts", true, "no hinge to turn about; add pivot=(x, y, z) to group(\"Bolts\", ...)");
    fails("Body/Lid", false, "'Body/Lid' is the part 'Lid'; use its name");
    fails("Boltz", false, "; groups: Bolts)");
    let mut clip = open_clip();
    clip.length = Some(1.0);
    assert!(s.set_animation(clip.clone()).unwrap_err().to_string().contains("after the end"));
    // Computed times may miss the end by rounding.
    clip.length = Some(1.2 - 1e-12);
    clip.marks.push(("end".into(), 1.2));
    s.set_animation(clip.clone()).unwrap();
    s.remove_part("open").unwrap();
    clip.length = None;
    clip.marks.push(("late".into(), -0.1));
    assert!(s.set_animation(clip.clone()).unwrap_err().to_string().contains("mark 'late'"));
    clip.marks.clear();
    for _ in 0..2 {
        clip.tracks.push(turn("Lid", Vec3::Y, &[(0.0, 0.0), (1.0, 1e6)], Ease::Linear));
    }
    assert!(s.set_animation(clip.clone()).unwrap_err().to_string().contains("the turns of 'Lid' need more than 100000 keys"));
    clip.tracks.clear();
    assert!(s.set_animation(clip).unwrap_err().to_string().contains("nothing moves"));
    assert!(s.animations().is_empty());
}

#[test]
fn an_animated_part_stays_out_of_gpu_instancing() {
    let mut s = Scene::new();
    let shared = block([0.1, 0.1, 0.1], [0.0; 3]);
    s.set_part("Key0", shared.clone()).unwrap();
    s.add_instances("Key", shared, (0..64).map(|i| Trs::from_translation(Vec3::new(i as f64, 0.0, 0.0))).collect(), None).unwrap();
    s.set_animation(Animation { name: "press".into(), tracks: vec![slide("Key0", -Vec3::Z, &[(0.0, 0.0), (0.1, 0.02)])], ..Default::default() }).unwrap();
    let glb = Glb::read(&s.export_scene_glb_bytes_with_options(GlbSceneOptions::realtime()).unwrap());
    assert!(glb.json["extensionsUsed"].to_string().contains("EXT_mesh_gpu_instancing"));
    assert_eq!(glb.json["animations"][0]["channels"][0]["target"]["node"], glb.node("Key0"));
}

#[test]
fn clips_follow_undo_renames_and_removed_parts() {
    let mut s = chest();
    s.checkpoint("still");
    s.set_animation(open_clip()).unwrap();
    s.rename_part_refs("Latch", "Hook");
    assert!(s.export_scene_glb_bytes(true).unwrap_err().to_string().contains("animation 'open': unknown part 'Hook'"));
    s.remove_part("open").unwrap();
    assert!(s.animations().is_empty());
    s.set_animation(open_clip()).unwrap();
    s.rollback("still").unwrap();
    assert!(s.animations().is_empty());
}

#[test]
fn instances_under_a_moving_part_follow_in_the_preview() {
    let mut s = chest();
    s.add_instances("Rivet", make_box(0.1, 0.1, 0.1, 1), vec![Trs::from_translation(Vec3::new(0.0, -0.5, 1.1))], Some("Body/Lid".into())).unwrap();
    s.set_animation(open_clip()).unwrap();
    let posed = s.posed("open", 1.5).unwrap();
    let rivet = posed.placed_nodes().find(|n| n.name.starts_with("Rivet")).unwrap().world_mesh().aabb().center();
    let want = (Vec3::new(0.0, -0.5, 1.1) - HINGE).rotate_x(-f64::to_radians(90.0)) + HINGE;
    assert!((rivet - want).len() < 1e-9, "{rivet:?} != {want:?}");
}

#[test]
fn a_still_shows_the_pose_and_a_video_holds_its_camera() {
    let mut s = chest();
    // The lid stays above the body, so the body's lower half is never covered.
    let lid = turn("Lid", -Vec3::X, &[(0.0, 0.0), (1.0, 90.0)], Ease::Out);
    s.set_animation(Animation { name: "open".into(), length: Some(1.5), tracks: vec![lid], ..Default::default() }).unwrap();
    let mut o = LookOptions { size: 128, anim: Some("open".into()), ..Default::default() };
    assert!(look(&s, &o).err().unwrap().contains("needs a time, 0..1.5 s"));
    o.time = Some(1.5);
    let still = look(&s, &o).unwrap();
    // Hinge (0.5, 1.0): the knob top at z 1.4 swings back to y 0.9, the latch front at y -0.6 up to z 2.1.
    assert!(still.text.contains("anim 'open' at 1.5 of 1.5 s") && still.text.contains("max 1.0000,0.9000,2.1000"), "{}", still.text);
    o.time = Some(2.0);
    assert!(look(&s, &o).err().unwrap().contains("outside animation 'open'"));

    // The knob slides in a clip of its own, on the lid that another clip left open.
    s.set_animation(Animation { name: "knob".into(), tracks: vec![slide("Knob", Vec3::Z, &[(0.0, 0.0), (1.0, 1.0)])], ..Default::default() }).unwrap();
    s.set_animation(Animation { name: "back".into(), tracks: vec![turn("Lid", -Vec3::X, &[(0.0, 90.0), (1.0, 0.0)], Ease::Linear)], ..Default::default() }).unwrap();
    let still = |keys: &[(&str, &str)]| {
        let mut o = LookOptions { size: 64, ..Default::default() };
        keys.iter().try_for_each(|(k, v)| o.set(k, v)).and_then(|()| look(&s, &o)).map(|l| l.text)
    };
    let both = still(&[("anim", "open"), ("time", "1.5"), ("anim", "knob"), ("time", "1")]).unwrap();
    assert!(both.contains("anim 'knob' at 1 of 1 s after 'open' at 1.5 s") && both.contains("max 1.0000,1.9000,2.1000"), "{both}");
    // A clip starts from the rest pose: the later one moves the lid alone.
    let shut = still(&[("anim", "open"), ("time", "1.5"), ("anim", "back"), ("time", "1")]).unwrap();
    assert!(shut.contains("max 1.0000,0.5000,1.4000"), "{shut}");
    assert!(still(&[("anim", "open"), ("anim", "knob"), ("time", "1")]).unwrap_err().contains("give the time of 'open' before the next anim"));
    assert!(still(&[("anim", "open"), ("time", "2"), ("anim", "knob"), ("time", "1")]).unwrap_err().contains("outside animation 'open'"));

    o.time = None;
    for (view, orbit) in [("left", 0.0), ("34", 0.0), ("34", 90.0), ("-90,10", 360.0)] {
        o.views = vec![view.into()];
        let mut frames = Vec::new();
        let text = look_video(&s, &o, 8.0, orbit, |f| {
            frames.push(f.rgb.clone());
            Ok(())
        }).unwrap();
        assert!(text.contains("13 frames of 128x150 at 8 fps"), "{text}");
        assert_ne!(frames[0], frames[12]);
        // The panel starts below its 22 px label. Its background is a fixed vertical ramp, so an
        // unchanged border means that no part reached the edge of the picture in any frame.
        let edge = |f: &[u8]| -> Vec<u8> {
            (22..150).flat_map(|y| [0, 127].map(|x| f[(y * 128 + x) * 3])).chain((0..128).map(|x| f[(22 * 128 + x) * 3])).collect()
        };
        assert!(frames.iter().all(|f| edge(f) == edge(&frames[0])), "{view} orbit {orbit}");
        if orbit == 0.0 {
            // The body stands still: so do its lower pixels when the camera does not move.
            let floor = |f: &[u8]| f[(125 * 128 * 3)..(140 * 128 * 3)].to_vec();
            assert!(frames.iter().all(|f| floor(f) == floor(&frames[0])), "{view}");
        }
    }
    assert!(look_video(&s, &o, 0.0, 0.0, |_| Ok(())).unwrap_err().contains("fps must be above 0"));
    assert!(look_video(&s, &o, 1e9, 0.0, |_| Ok(())).unwrap_err().contains("too many"));
}

#[test]
fn check_names_the_parts_a_clip_drives_into_each_other() {
    let block = |x: f64, y: f64, z: f64, at: Vec3| {
        let mut m = make_box(x, y, z, 1);
        m.translate(at);
        m
    };
    let mut s = Scene::new();
    s.set_part("Wall", block(1.0, 1.0, 1.0, Vec3::new(2.0, 0.0, 0.0))).unwrap();
    s.set_part("Door", block(0.4, 0.4, 0.4, Vec3::new(1.0, 0.0, 0.0))).unwrap();
    // Modelled 0.05 into the door and stays so while the door slides along it.
    s.set_part("Rail", block(5.0, 0.2, 0.2, Vec3::new(1.0, -0.25, 0.0))).unwrap();
    // Sunk into the door and carried by it.
    s.set_part("Knob", block(0.1, 0.1, 0.1, Vec3::new(0.8, 0.0, 0.0))).unwrap();
    s.set_part_parent("Knob", "Door").unwrap();
    let clip = |name: &str, far: f64| {
        let track = slide("Door", Vec3::X, &[(0.0, 0.0), (0.5, far), (1.0, 0.0)]);
        Animation { name: name.into(), tracks: vec![track], ..Default::default() }
    };
    s.set_animation(clip("bump", 0.5)).unwrap();
    s.set_animation(clip("near", 0.3)).unwrap();

    // Door front at 1.2 + t meets the wall at 1.5 and is deepest at 0.5 s.
    let hits = s.clip_hits("bump").unwrap().hits;
    let names: Vec<_> = hits.iter().map(|h| (h.a.as_str(), h.b.as_str(), h.drag.is_some())).collect();
    assert_eq!(names, [("Door", "Wall", false), ("Door", "Rail", true)], "{hits:?}");
    let (h, rail) = (&hits[0], &hits[1]);
    assert!(h.rest == 0.0 && (h.depth - 0.2).abs() < 1e-9 && (h.time - 0.5).abs() < 1e-9, "{h:?}");
    assert!(h.from > 0.3 && h.from < 0.302, "{h:?}");
    assert!((rail.rest - 0.05).abs() < 1e-9 && (rail.drag.unwrap() - 0.5).abs() < 1e-9 && rail.time == 0.5, "{rail:?}");
    // At 0.3 the door only touches the wall.
    let near = s.clip_hits("near").unwrap();
    assert!(near.hits.iter().all(|h| h.b == "Rail") && near.coarse.is_empty(), "{near:?}");

    let text = schnapps_core::check::check(&s, None, &Default::default()).unwrap().text;
    assert!(text.contains("anim 'bump' 1 s: 2 pair(s) collide") && text.contains("Door<->Wall: 0.2000 m deep at 0.50 s, from 0.30 s"), "{text}");
    assert!(text.contains("Door<->Rail: modelled 0.0500 m into each other and dragged 0.3000 along by 0.50 s"), "{text}");
    assert!(text.contains("  moves: slide Door 0..0.5 to 0 at 1 s"), "{text}");
}

#[test]
fn a_clip_too_long_to_check_at_every_step_says_so() {
    let mut s = Scene::new();
    s.set_part("Floor", block([1.0, 5000.0, 1.0], [0.0, 0.0, 0.0])).unwrap();
    s.set_part("Cart", block([1.0, 1.0, 1.0], [0.0, 0.0, 1.0])).unwrap();
    s.set_animation(Animation { name: "ride".into(), tracks: vec![slide("Cart", Vec3::Y, &[(0.0, 0.0), (1.0, 1000.0)])], ..Default::default() }).unwrap();
    let found = s.clip_hits("ride").unwrap();
    assert!(found.hits.is_empty() && found.coarse[0].2 > 0.001 && found.coarse[0].2 < 1.0, "{found:?}");
    let text = schnapps_core::check::check(&s, None, &Default::default()).unwrap().text;
    assert!(text.contains("no collision found, but not every step was checked") && text.contains("Cart<->Floor: moves too far"), "{text}");
}

#[test]
fn importing_an_animated_file_says_that_the_clips_are_lost() {
    let mut s = chest();
    s.set_animation(open_clip()).unwrap();
    let path = std::env::temp_dir().join(format!("schnapps-animated-{}.glb", std::process::id()));
    std::fs::write(&path, s.export_scene_glb_bytes(true).unwrap()).unwrap();
    let mut warnings = schnapps_core::import::GlbImportWarnings::default();
    let mut back = Scene::new();
    back.allow_fs_import = true;
    back.import_glb_scene_with_warnings(path.to_str().unwrap(), None, false, &mut warnings).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(warnings.message().as_deref(), Some("GLB features not kept on import: animations"));
    assert!(back.animations().is_empty());
}
