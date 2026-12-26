//! What modelling agents tripped over: silent wrong results first, then errors that did not say
//! what to write, then missing conveniences.

use schnapps_core::mesh::PolyMesh;
use schnapps_core::Scene;
use schnapps_lang::pipeline::eval_pipe;

fn eval(src: &str) -> Scene {
    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_pipe(&mut s, src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    s
}

fn err(src: &str) -> String {
    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_pipe(&mut s, src).expect_err(src)
}

fn part(s: &Scene, name: &str) -> PolyMesh {
    (**s.get_part(name).unwrap()).clone()
}

/// Corner colours of the faces whose centre passes `at`.
fn colors(m: &PolyMesh, at: impl Fn(schnapps_core::math::Vec3) -> bool) -> Vec<[f32; 4]> {
    let mut out = Vec::new();
    for f in &m.faces {
        let c = f
            .verts
            .iter()
            .fold(schnapps_core::math::Vec3::ZERO, |s, &v| s + m.verts[v])
            * (1.0 / f.verts.len() as f64);
        if at(c) {
            assert_eq!(f.colors.len(), f.verts.len(), "face at {c:?} has no colours");
            out.extend(&f.colors);
        }
    }
    assert!(!out.is_empty());
    out
}

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const WHITE: [f32; 4] = [1.0; 4];

#[test]
fn a_union_does_not_tint_the_unpainted_part() {
    for join in ["_a | add(_b)", "union([_a, _b])", "union([_b, _a])", "_b | add(_a)"] {
        let s = eval(&format!(
            "_a = box(1,1,1) | vcolor(color=(1,0,0))\n_b = box(0.4,0.4,2)\nA = {join}"
        ));
        let m = part(&s, "A");
        assert!(colors(&m, |c| c.z.abs() > 0.51).iter().all(|&c| c == WHITE), "{join}");
        assert!(colors(&m, |c| c.x.abs() > 0.4).iter().all(|&c| c == RED), "{join}");
    }
}

#[test]
fn after_a_vertex_bake_an_added_piece_still_continues_the_shade() {
    let s = eval("A = box(1,1,1)\nbake_wear()\nA = A | add(box(0.4,0.4,2))");
    let m = part(&s, "A");
    // White would mean alpha 1: "fully worn" for the wear mask.
    assert!(colors(&m, |c| c.z.abs() > 0.51).iter().any(|c| c[3] < 0.99));
}

#[test]
fn ops_that_rebuild_faces_keep_vertex_colour() {
    for op in [
        "bevel(all,0.05)",
        "bevel([(\"vertical\",0.1),(\"top_rim\",0.03)],segs=2)",
        "shell(0.1)",
        "extrude(top,-0.2)",
        "subsurf(1)",
        "solidify(0.1)",
        "bisect(normal=(0,0,1),offset=0)",
        "repair()",
        "remesh(0.1)",
        "smooth_cut(sphere(0.3,at=(0,0,0.5)),0.05,voxel_size=0.1)",
        "conform(sphere(3,at=(0,0,-4)),max_edge=0.2)",
        "deform(\"bend\",axis=z,angle=45)",
        "deform(\"curve\",path=[(0,0,0),(0,0,1),(0,1,2)],axis=z)",
    ] {
        let s = eval(&format!(
            "A = box(1,1,1) | vcolor(color=(1,0,0)) | {op}"
        ));
        let m = part(&s, "A");
        let c = colors(&m, |_| true);
        if op.starts_with("smooth_cut") {
            assert!(c.contains(&RED), "{op}");
        } else {
            assert!(c.iter().all(|&c| c == RED), "{op}");
        }
    }
}

#[test]
fn a_cut_interpolates_a_colour_gradient_and_uvs() {
    let s = eval(
        "A = box(1,1,1) | vcolor(low=(0,0,0),high=(1,1,1),axis=z) | uvplanar(axis=x) | deform(\"twist\",axis=z,angle=20,subdivs=4)",
    );
    let m = part(&s, "A");
    for f in &m.faces {
        assert_eq!(f.uvs.len(), f.verts.len());
        for (&v, c) in f.verts.iter().zip(&f.colors) {
            assert!((f64::from(c[0]) - (m.verts[v].z + 0.5)).abs() < 1e-5, "{c:?}");
        }
    }
}

fn volume(s: &Scene, name: &str) -> f64 {
    let inv = schnapps_core::MeshInvariants::compute(s.get_part(name).unwrap());
    assert!(inv.watertight && inv.non_manifold_edges == 0, "{name}: {inv:?}");
    inv.volume
}

fn size(s: &Scene, name: &str) -> [f64; 3] {
    let v = s.get_part(name).unwrap().aabb().size();
    [v.x, v.y, v.z]
}

#[test]
fn a_loft_follows_sections_that_turn_back_in_z() {
    // A cup: up the outside, over the rim, down inside. Sorted by z it was a solid blob.
    let sq = "def sq(r) = [(-r,-r),(r,-r),(r,r),(-r,r)]\n";
    let s = eval(&format!(
        "{sq}Cup = loft([(0,sq(1)),(2,sq(1)),(2,sq(0.9)),(0.1,sq(0.9))])\n\
         Up = loft([(0,sq(1)),(1,sq(0.5)),(2,sq(1))])\n\
         Down = loft([(2,sq(1)),(1,sq(0.5)),(0,sq(1))])"
    ));
    assert!((volume(&s, "Cup") - (8.0 - 1.8 * 1.8 * 1.9)).abs() < 1e-6);
    assert!((volume(&s, "Up") - volume(&s, "Down")).abs() < 1e-9);
    assert!(err(&format!("{sq}A = loft([(0,sq(1)),(2,sq(1)),(1,sq(0.9))], interp=\"pchip\")"))
        .contains("turn back"));
}

#[test]
fn an_off_axis_profile_revolves_as_a_ring_without_the_first_point_again() {
    let s = eval(
        "Same = revolve([(0.2,0),(0.2,1),(0.5,1),(0.5,0)])\n\
         Closed = revolve([(0.2,0),(0.5,0),(0.5,1),(0.2,1)], closed=true)\n\
         By_hand = revolve([(0.2,0),(0.5,0),(0.5,1),(0.2,1),(0.2,0)])",
    );
    let want = volume(&s, "By_hand");
    assert!((volume(&s, "Same") - want).abs() < 1e-9 && (volume(&s, "Closed") - want).abs() < 1e-9);
}

#[test]
fn revolve_and_torus_take_an_axis() {
    let s = eval(
        "X = revolve([(0,0),(1,0),(0.5,3)], axis=x)\nY = revolve([(0,0),(1,0),(0.5,3)], axis=y)\n\
         T = torus(1, 0.1, axis=x)",
    );
    for (name, i) in [("X", 0), ("Y", 1)] {
        let bb = s.get_part(name).unwrap().aabb();
        assert!((size(&s, name)[i] - 3.0).abs() < 1e-9);
        assert!([bb.min.x, bb.min.y, bb.min.z][i].abs() < 1e-9, "{name} starts at 0 and goes up");
    }
    assert!(size(&s, "T")[0] < 0.21);
}

#[test]
fn a_tube_takes_a_radius_per_point_and_round_elbows() {
    let s = eval(
        "A = tube([(0,0,0),(0,0,1),(0,0,2)], r=[0.1,0.3,0.05])\n\
         L = tube([(0,0,0),(0,0,1),(0,1,1)], r=0.1, bend=0.3)\n\
         R = tube([(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,0)], r=0.05, bend=0.2)\n\
         T = tube([(0,0,0),(0,0,1),(0,1,1)], r=0.1, smooth=6, scale_end=0.5)",
    );
    volume(&s, "A");
    assert!((size(&s, "A")[0] - 0.6).abs() < 1e-9);
    volume(&s, "L");
    // The straight runs stay on their lines and the corner is cut, not overshot as smooth= does.
    let bb = s.get_part("L").unwrap().aabb();
    assert!((bb.max.z - 1.1).abs() < 0.01 && bb.min.y > -0.101, "{bb:?}");
    let near = s.get_part("L").unwrap().verts.iter().map(|v| v.y.hypot(v.z - 1.0)).fold(9.0, f64::min);
    assert!(near < 0.1, "elbow passes {near} from the corner");
    let inv = schnapps_core::MeshInvariants::compute(s.get_part("R").unwrap());
    assert!(inv.watertight && inv.genus == 1);
    // smooth= was dropped without a word as soon as the tube tapered.
    assert!(s.get_part("T").unwrap().verts.len() > 60);
    assert!(err("A = tube([(0,0,0),(0,0,1)], r=[0.1,0.2,0.3])").contains("one radius per path point"));
}

#[test]
fn a_sheet_closes_on_a_pole_row() {
    let s = eval(
        "Dome = sheet([[(r*cos(2*pi*i/12),r*sin(2*pi*i/12),1-r*r) for i in range(12)] for r in [0,0.6,1]], t=0.02, closed=true)\n\
         Both = sheet([[(sin(k*pi/4)*cos(2*pi*i/12),sin(k*pi/4)*sin(2*pi*i/12),cos(k*pi/4)) for i in range(12)] for k in range(5)], t=0.02, closed=true)\n\
         Fan = sheet([[(0,0,0) for i in range(4)],[(i,1,0) for i in range(4)]], t=0.02)",
    );
    for p in ["Dome", "Both", "Fan"] {
        assert!(volume(&s, p) > 0.0, "{p}");
    }
}

fn warnings(src: &str) -> Vec<String> {
    let mut s = Scene::new();
    s.strict_manifold = true;
    schnapps_lang::eval_script(&mut s, schnapps_lang::Dialect::Pipe, src)
        .unwrap_or_else(|e| panic!("{e}\n{src}"))
        .warnings
}

#[test]
fn a_material_can_be_defined_on_its_own_line_and_after_its_use() {
    let src = "A = box(1,1,1) | mat(\"Steel\")\n\
               B = box(1,1,1) | mat(\"Steel\", faces=top)\n\
               inst(box(0.1,0.1,0.1) | mat(\"Steel\"), at=[(3,0,0),(4,0,0)], name=\"S\")\n\
               mat(\"Steel\", color=(0.1,0.2,0.3), metallic=1)\n\
               C = box(1,1,1) | mat(\"Steel\")";
    assert!(warnings(src).is_empty(), "{:?}", warnings(src));
    let s = eval(src);
    for p in ["A", "B", "C"] {
        let m = part(&s, p);
        let steel: Vec<_> = m.materials.iter().filter(|m| m.name == "Steel").collect();
        assert_eq!(steel.len(), 1, "{p}");
        assert_eq!((steel[0].color, steel[0].metallic), ([0.1, 0.2, 0.3, 1.0], 1.0), "{p}");
    }
    let inst: Vec<_> = s.placed_nodes().filter(|n| n.name.starts_with("S")).collect();
    assert!(inst.iter().all(|i| i.mesh.materials[0].metallic == 1.0));
    assert!(std::sync::Arc::ptr_eq(inst[0].mesh, inst[1].mesh), "copies still share one mesh");
    assert!(err("mat(\"Steel\")").contains("give its arguments"));
    assert!(err("A = mat(\"Steel\", metallic=1)").contains("A = part | mat(...)"));
}

#[test]
fn faces_that_match_nothing_are_reported() {
    for op in ["mat(\"n\",color=(1,0,0),faces=\"mat:Rust\")", "vcolor(color=(1,0,0),faces=\"mat:Rust\")", "uvbox(faces=\"mat:Rust\")"] {
        let w = warnings(&format!("A = box(1,1,1) | mat(\"Steel\",color=(1,1,1)) | {op}")).join("\n");
        assert!(w.contains("matches no face") && w.contains("\"mat:Steel\""), "{op}: {w}");
    }
    assert!(warnings("A = box(1,1,1) | mat(\"n\",color=(1,0,0),faces=top)").is_empty());
}

#[test]
fn a_cut_that_misses_the_part_says_so() {
    let w = warnings("A = box(1,1,1) | cut(box(1,1,1), at=(5,0,0))").join("\n");
    assert!(w.contains("not reach the part") && w.contains("x 4.5000..5.5000"), "{w}");
    let w = warnings("A = box(1,1,1) | cut(cyl(0.1,2), at=[(0,0,0),(3,0,0),(0,3,0)])").join("\n");
    assert!(w.contains("2 of 3 tools"), "{w}");
    // Inside the box of the part, but in the hole of the ring.
    let w = warnings("A = pipe(1,0.8,1) | cut(box(0.1,0.1,0.1))").join("\n");
    assert!(w.contains("only passes beside"), "{w}");
    assert!(warnings("A = box(1,1,1) | cut(box(1,1,1), at=(0.5,0,0))").is_empty());
    // Once per line, however many times a macro runs it.
    let w = warnings("def f(i) = box(1,1,1,at=(3*i,0,0)) | cut(box(1,1,1,at=(0,9,0)))\nA = [f(i) for i in range(5)] | flat()");
    assert_eq!(w.len(), 1, "{w:?}");
}

#[test]
fn joined_details_that_sit_on_the_part_do_not_float() {
    let lint = |src: &str| {
        let s = eval(src);
        s.lint(Default::default())
            .findings
            .into_iter()
            .filter(|f| f.code == "FLOATING_SHELL")
            .map(|f| f.message)
            .collect::<Vec<_>>()
    };
    // Studs sunk into the top, one on another: nothing hangs in the air.
    let stud = "box(0.1,0.1,0.1,at=(i*0.2,0,0.52))";
    let on = format!("A = box(1,1,1) | join([{stud} for i in range(3)] + [box(0.05,0.05,0.1,at=(0,0,0.6))])");
    assert_eq!(lint(&on), Vec::<String>::new());
    // One that really hangs is named alone.
    let off = format!("A = box(1,1,1) | join([{stud} for i in range(3)] + [box(0.1,0.1,0.1,at=(0,0,2))])");
    let found = lint(&off);
    assert_eq!(found.len(), 1);
    assert!(found[0].starts_with("2 disconnected shells") && found[0].matches("c=(").count() == 1, "{found:?}");
}

#[test]
fn a_line_that_ends_in_an_operator_goes_on() {
    let s = eval("w = 1 +\n  1\nA = box(w,1,1) |\n  # to the side\n  move(3,0,0) |\n\n  rot(0,0,90)\nB =\n  box(1,1,1)\n");
    assert_eq!(size(&s, "A").map(|v| (v * 1e6).round() / 1e6), [1.0, 2.0, 1.0]);
    assert!(s.get_part("B").is_ok());
    assert!(err("A = box(1,1,1) |").contains("expected op name after '|'"));
}

#[test]
fn join_says_what_to_write() {
    assert!(err("A = join([box(1,1,1)])").contains("join(a, [b, c])"));
    assert_eq!(part(&eval("A = box(1,1,1) | join([])"), "A").faces.len(), 6);
    let e = err("A = join(pipe(1,0.8,2), [cyl(1,0.1,z0=1), cyl(1,0.1,z0=-1.1)], weld=1e-5)");
    assert!(e.contains("Drop weld=") && e.contains("at ("), "{e}");
    let e = err("A = box(1,1,1)\nB = box(1,1,1,at=(3,0,0))\n[A,B] | group(\"G\")");
    assert!(e.contains("group(\"Group\", [\"A\", \"B\"])"), "{e}");
    let s = eval("A = box(1,1,1)\nB = box(1,1,1,at=(3,0,0))\ngroup(\"G\",[\"A\",\"B\"])");
    assert_eq!(s.part_group("B"), Some("G"));
}

#[test]
fn a_selector_that_misses_names_what_would_match() {
    let e = err("A = box(1,1,1) | bevel(seam, 0.1)");
    assert!(e.contains("vertical (4)") && e.contains("tagged back, bottom"), "{e}");
    let bevelled = "A = box(1,1,1) | bevel(top, 0.1, 3) | inset(";
    let e = err(&format!("{bevelled}top, 0.1)"));
    assert!(e.contains("facing((0,0,1), 5)"), "{e}");
    eval(&format!("{bevelled}facing((0,0,1), 5), 0.1)"));
}

#[test]
fn a_bake_can_leave_parts_out() {
    let body = "Floor = box(4,4,0.2)\nLamp = box(1,1,1,at=(0,0,0.65))\n";
    let s = eval(&format!("{body}bake_ao(max_edge=0.3, dist=1, skip=[\"Lamp\"])"));
    assert_eq!(part(&s, "Lamp").faces.len(), 6);
    assert!(!schnapps_core::spatial::has_corner_colors(&part(&s, "Lamp")));
    // The lamp still shades the floor around it.
    let floor = colors(&part(&s, "Floor"), |_| true);
    assert!(floor.iter().any(|c| c[0] < 0.8), "{floor:?}");
    assert!(err(&format!("{body}bake_wear(skip=\"Lamb\")")).contains("Lamb"));
    assert!(err(&format!("{body}bake_wear(skip=[1])")).contains("in quotes"));
}

#[test]
fn rot_to_puts_a_part_onto_a_slope() {
    // A pin standing on Z goes along the normal of a 45 degree face.
    let s = eval("A = cyl(0.01, 2, 8) | move(0,0,1) | rot(to=(0,-1,1))");
    let bb = part(&s, "A").aabb();
    let d = 2.0 / 2f64.sqrt();
    assert!((bb.min.y + d).abs() < 0.02 && (bb.max.z - d).abs() < 0.02 && bb.max.x < 0.011, "{bb:?}");
    let s = eval("A = box(3,1,1) | rot(from=(1,0,0), to=(0,0,-1))\nB = box(1,2,3,at=(0,0,1.5)) | rot(to=(0,0,-5))\nC = box(1,2,3) | rot(to=(0,0,1))");
    assert_eq!(size(&s, "A").map(f64::round), [1.0, 1.0, 3.0]);
    assert!((part(&s, "B").aabb().min.z + 3.0).abs() < 1e-9 && volume(&s, "B") > 5.99);
    assert_eq!(size(&s, "C"), [1.0, 2.0, 3.0]);
    assert!(err("A = box(1,1,1) | rot(to=(0,0,0))").contains("to=(0,-1,1)"));
    assert!(err("A = box(1,1,1) | rot(from=(1,0,0))").contains("needs to="));
}

#[test]
fn a_blob_ellipsoid_can_be_turned() {
    let s = eval("A = blob([(0,0,0,0.4,0.1,0.1,0,0,90)], res=0.02)\nB = blob([(0,0,0,0.1,0.4,0.1)], res=0.02)\nC = blob([(0,0,0,0.4,0.1,0.1,0,45,0)], res=0.02)");
    let (a, b, c) = (size(&s, "A"), size(&s, "B"), size(&s, "C"));
    assert!((0..3).all(|i| (a[i] - b[i]).abs() < 0.02), "{a:?} {b:?}");
    // Turned by 45 degrees the tips reach sqrt((0.4^2 + 0.1^2) / 2) on both axes.
    assert!((c[0] - 0.583).abs() < 0.03 && (c[2] - 0.583).abs() < 0.03, "{c:?}");
}

#[test]
fn load_keeps_the_normal_map() {
    let s = eval("Low = box(1,1,0.2)\nHigh = box(1,1,0.2) | add(box(0.3,0.3,0.01,at=(0,0,0.105)))\nbake_normal(from=\"High\", to=\"Low\", size=64, cage=0.03)");
    let map = part(&s, "Low").materials.iter().find_map(|m| m.normal_tex.clone()).unwrap();
    let glb = s.export_scene_glb_bytes(true).unwrap();
    let mut back = Scene::new();
    back.insert_asset("low.glb", glb);
    eval_pipe(&mut back, "load(\"low.glb\", parts=true)").unwrap();
    let warned = back.take_warnings();
    assert!(warned.is_empty(), "{warned:?}");
    let got = part(&back, "Low").materials.iter().find_map(|m| m.normal_tex.clone()).unwrap();
    assert_eq!(got.data, map.data);
    let again = back.export_scene_glb_bytes(true).unwrap();
    assert!(String::from_utf8_lossy(&again).contains("normalTexture"));
}

fn nodes(glb: &[u8]) -> serde_json::Value {
    let len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    serde_json::from_slice(&glb[20..20 + len]).unwrap()
}

#[test]
fn an_empty_node_is_written_under_its_parent() {
    let s = eval(
        "Lid = box(1,1,0.1,at=(0,0,1)) | pivot((0,0.5,1))\nBody = box(1,1,1)\nBody2 = box(1,1,1,at=(4,0,0))\ngroup(\"G\", [\"Lid\"], pivot=(0,0,2))\n\
         empty(\"Screen\", at=(0,-0.5,1.2), rot=(90,0,0), parent=\"Lid\")\nempty(\"InGroup\", at=(0,0,3), parent=\"G\")\nempty(\"Free\", at=(1,2,3))\nempty(\"OnBody2\", at=(4,0,1), parent=\"Body2\")",
    );
    for yup in [false, true] {
        let j = nodes(&s.export_scene_glb_bytes(yup).unwrap());
        let list = j["nodes"].as_array().unwrap();
        let find = |n: &str| list.iter().position(|x| x["name"] == n).unwrap();
        let under = |p: &str, c: &str| list[find(p)]["children"].as_array().unwrap().iter().any(|i| i == find(c));
        assert!(under("G", "Lid") && under("Lid", "Screen") && under("G", "InGroup") && under("Body2", "OnBody2"));
        assert!(j["scenes"][0]["nodes"].as_array().unwrap().iter().any(|i| i == find("Free")));
        let near = |n: &str, k: &str, want: &[f64]| {
            let got: Vec<f64> = list[find(n)][k].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6), "{n} {k} {got:?}");
        };
        let q = std::f64::consts::FRAC_1_SQRT_2;
        near("Screen", "translation", if yup { &[0.0, 0.2, 1.0] } else { &[0.0, -1.0, 0.2] });
        near("Screen", "rotation", &[q, 0.0, 0.0, q]);
        near("InGroup", "translation", if yup { &[0.0, 1.0, 0.0] } else { &[0.0, 0.0, 1.0] });
        near("Free", "translation", if yup { &[1.0, 3.0, -2.0] } else { &[1.0, 2.0, 3.0] });
        near("OnBody2", "translation", if yup { &[4.0, 1.0, 0.0] } else { &[4.0, 0.0, 1.0] });
    }
    assert!(err("A = box(1,1,1)\nempty(\"X\", parent=\"B\")").contains("neither a part nor a group"));
    assert!(err("A = box(1,1,1)\nempty(\"A\")").contains("name of its own"));
}

#[test]
fn the_example_of_the_new_forms_runs_clean() {
    let s = eval(include_str!("../../../examples/agent_syntax.schnapps"));
    assert_eq!(s.lint(Default::default()).findings.len(), 0);
    assert_eq!(s.empties()["ScreenAnchor"].parent.as_deref(), Some("Body"));
}

#[test]
fn a_macro_that_swaps_materials_does_not_nag() {
    let swap = "| mat(\"B\", faces=\"mat:Old\")";
    let a = "mat(\"B\", color=(1,0,0))\nA = box(1,1,1) | mat(\"New\", color=(0,1,0)) ";
    assert!(warnings(&format!("{a}{swap}")).iter().any(|w| w.contains("matches no face")));
    assert_eq!(warnings(&format!("def s(m) = m {swap}\n{a}| s()")), Vec::<String>::new());
}

fn tris(m: &PolyMesh) -> usize {
    m.faces.iter().map(|f| f.verts.len() - 2).sum()
}

/// Evaluated strictly, so every part below is closed.
fn made(src: &str) -> PolyMesh {
    let m = part(&eval(src), "A");
    let inv = schnapps_core::MeshInvariants::compute(&m);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.degenerate_faces == 0, "{src}");
    m
}

#[test]
fn knurl_is_one_closed_mesh() {
    for (args, most) in [
        ("0.02, 0.05", 2 * 48 * 24),
        ("0.02, 0.02, n=20, pattern=\"ribs\"", 700),
        ("0.02, 0.05, n=8, pattern=\"rings\", segs=24", 1700),
        ("0.02, 0.02, n=12, pattern=\"ribs\", flat=0", 400),
        ("size=(0.06,0.04), t=0.01, n=8", 700),
        ("size=(0.06,0.04), t=0.01, n=8, pattern=\"ribs\"", 300),
        ("size=(0.06,0.04), t=0.01, n=8, pattern=\"rings\"", 300),
    ] {
        let m = made(&format!("A = knurl({args})"));
        assert!(tris(&m) <= most, "{args}: {} tris", tris(&m));
        assert!(m.faces.iter().any(|f| f.tags.iter().any(|t| &**t == "knurl")));
        assert!(m.signed_volume() > 0.0, "{args} faces outward");
    }
    // The size is over the crests.
    let s = eval("A = knurl(0.02, 0.05, axis=x)");
    let got = size(&s, "A");
    assert!((got[0] - 0.05).abs() < 1e-9 && got[1] > 0.0399 && got[1] < 0.0401, "{got:?}");
    assert!(err("A = knurl(0.02, 0.05, n=2)").contains("n must be 3..512"));
    assert!(err("A = knurl(0.02, 0.05, depth=0.03)").contains("depth"));
    assert!(err("A = knurl(0.02, 0.05, pattern=\"waves\")").contains("diamond, ribs, rings"));
}

#[test]
fn perforate2d_makes_a_grille_without_booleans() {
    // A 9 x 9 grid of square holes.
    let m = made("A = rect2d(1,1) | perforate2d(0.02, 0.1, margin=0.05, segs=4, stagger=false) | extrude2d(0,0.01)");
    let n = 81.0;
    assert!((m.signed_volume() - 0.01 * (1.0 - n * 2.0 * 0.02 * 0.02)).abs() < 1e-9, "{}", m.signed_volume());
    let staggered = made("A = rect2d(1,1,r=0.1) | perforate2d(0.02, 0.06) | extrude2d(0,0.01)");
    assert!(tris(&staggered) > 200 * 24, "{}", tris(&staggered));
    // An opening of the outline is kept clear, and only= gives one tool for a bevelled panel.
    made("A = (rect2d(1,1) | cut2d(circle2d(0.2))) | perforate2d(slot2d(0.08,0.02), (0.1,0.04)) | extrude2d(0,0.01)");
    let cut = made("A = box(1,1,0.05) | bevel(horizontal,0.01) | cut(circle2d(0.4) | perforate2d(0.02, 0.07, margin=0, only=true) | extrude2d(-1,1))");
    assert!(tris(&cut) > 1000);
    assert!(err("A = rect2d(1,1) | perforate2d(0.05, 0.09) | extrude2d(0,1)").contains("touch each other"));
    assert!(err("A = rect2d(1,1) | perforate2d(0.001, 0.004) | extrude2d(0,1)").contains("more than 512 holes"));
    assert!(err("A = rect2d(0.1,0.1) | perforate2d(0.06, 0.2, margin=0) | extrude2d(0,1)").contains("no hole fits"));
}

#[test]
fn groove_follows_the_surface() {
    // A flat groove takes its section times its length.
    let m = made("A = box(1,1,0.2) | groove([(-0.3,0,0.1),(0.3,0,0.1)], w=0.02, d=0.01, shape=\"flat\")");
    assert!((0.2 - m.signed_volume() - 0.6 * 0.02 * 0.01).abs() < 1e-9, "{}", m.signed_volume());
    // A closed profile from above, a ring on a sphere, a line up a cylinder from points off it.
    made("A = box(1,1,0.2) | groove(rect2d(0.8,0.8,r=0.1), w=0.02, d=0.01)");
    made("A = sphere(0.5,48) | groove(circle2d(0.3), w=0.03, d=0.02, shape=\"round\")");
    let plain = made("A = cyl(0.2,1,48)").signed_volume();
    let cut = made("A = cyl(0.2,1,48) | groove([(0.3*cos(a*deg),0.3*sin(a*deg),a*0.001) for a in range(0,180,20)], w=0.02, d=0.01)");
    let took = plain - cut.signed_volume();
    // Half the section of a V, times the length of the helix.
    assert!((took / (0.5 * 0.02 * 0.01 * 0.2 * 160f64.to_radians()) - 1.0).abs() < 0.2, "{took}");
    assert!(err("A = box(1,1,1) | groove([(0,0,0.5),(0.5,0,0)], w=0.02, d=0.01)").contains("sharp edge"));
    assert!(err("A = box(1,1,1) | groove(circle2d(2), w=0.02, d=0.01)").contains("misses the part"));
}

#[test]
fn along_spaces_copies_evenly() {
    let m = made("A = box(0.1,0.02,0.02) | along(circle2d(1,segs=64), n=8)");
    assert_eq!(m.faces.len(), 8 * 6);
    for i in 0..8 {
        // The long side of each copy lies along the circle.
        let v = &m.verts[i * 8..i * 8 + 8];
        let c = v.iter().fold(schnapps_core::math::Vec3::ZERO, |s, &p| s + p) * 0.125;
        assert!((c.len() - 1.0).abs() < 2e-3, "copy {i} at {c:?}");
        let radial = v.iter().map(|p| (p.dot(c.normalized()) - c.len()).abs()).fold(0.0, f64::max);
        assert!(radial < 0.011, "copy {i} is turned: {radial}");
    }
    // Ends included on an open path; crossing copies become one solid, linked rings stay apart.
    assert_eq!(size(&eval("A = box(0.1,0.1,0.1) | along([(0,0,0),(1,0,0)], step=0.25)"), "A")[0], 1.1);
    let bar = made("A = box(0.3,0.1,0.1) | along([(0,0,0),(1,0,0)], step=0.25)");
    assert!((bar.signed_volume() - 1.3 * 0.01).abs() < 1e-9, "{}", bar.signed_volume());
    let chain = made("A = torus(0.03,0.005,24,rings=8) | along([(0,0,0),(0.2,0,0)], step=0.045, twist=90)");
    assert_eq!(chain.faces.len() % 5, 0);
    assert!(err("A = box(1,1,1) | along(circle2d(1))").contains("n= copies or step="));
}

#[test]
fn web_spans_two_curves_with_round_holes() {
    let m = made("A = web([(0,0,0),(1,0,0)], [(0,0,0.5),(1,0,0.5)], 0.01, segs=4, holes=[(0.5,0.5,0.1)], hole_segs=32)");
    let hole = 0.5 * 32.0 * 0.01 * (std::f64::consts::TAU / 32.0).sin();
    assert!((m.signed_volume() - 0.01 * (0.5 - hole)).abs() < 1e-9, "{}", m.signed_volume());
    made("_a = [(cos(a*deg),sin(a*deg),0) for a in range(0,91,15)]\n_b = [(0.5*cos(a*deg),0.5*sin(a*deg),0.6) for a in range(0,91,15)]\nA = web(_a, _b, 0.02, holes=[(0.25,0.5,0.1),(0.75,0.5,0.1)])");
    assert!(err("A = web([(0,0,0),(1,0,0)], [(0,0,1),(1,0,1)], 0.01, holes=[(1.5,0.5,0.1)])").contains("hole 0"));
}

#[test]
fn a_clamped_bevel_says_where() {
    let warn = |src: &str| {
        let mut s = Scene::new();
        let w = schnapps_lang::eval_script(&mut s, schnapps_lang::Dialect::Pipe, src).unwrap().warnings.join("\n");
        assert!(w.contains("clamped to"), "{src}: {w}");
        w
    };
    // The step is 0.1 deep, so its corners allow least.
    let w = warn("A = box(1,1,1) | cut(box(0.1,2,0.1,at=(0.5,0,0.5))) | bevel(sharp, 0.08)");
    assert!(w.contains("at the corner (0."), "{w}");
    let w = warn("A = extrude2d([(0,0),(1,0),(1,1),(0.9,1),(0.9,0.5),(0,0.5)],0,0.2) | bevel(vertical, 0.08)");
    assert!(w.contains("at the corner (1.0000, 1.0000, 0.2000)") || w.contains("at the corner (0.9000, 1.0000, 0.2000)"), "{w}");
    assert!(warn("A = box(1,1,0.1) | bevel(outer_rim, 0.08)").contains("the part is too low"));
}

#[test]
fn a_library_keeps_its_own_axes() {
    let kit = "axes(\"z_up\")\ndef foot(r) = cyl(r, 0.2, z0=0) | pivot((0,0,0.2))\ndef cap(p) = p | add(box(0.1,0.1,0.1,at=(0,0,1)))";
    let run = |src: &str| {
        let mut s = Scene::new();
        s.strict_manifold = true;
        s.insert_asset("kit.schnapps", kit.as_bytes().to_vec());
        eval_pipe(&mut s, src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        s
    };
    let s = run("axes(\"y_up\")\ninclude(\"kit.schnapps\")\nA = foot(0.05)\nB = cap(box(0.2,1.9,0.2))\nC = cyl(0.1,1,axis=y)");
    assert!(s.export_settings.y_up, "the script's axes stay");
    let bb = part(&s, "A").aabb();
    assert!(bb.min.y.abs() < 1e-12 && (bb.max.y - 0.2).abs() < 1e-12, "{bb:?}");
    assert_eq!(part(&s, "A").pivot, Some(schnapps_core::Pivot::Point([0.0, 0.2, 0.0])));
    // A part handed to a macro comes back in place, with the addition on top in the script's axes.
    let b = part(&s, "B").aabb();
    assert!((b.min.y + 0.95).abs() < 1e-9 && (b.max.y - 1.05).abs() < 1e-9 && b.max.z < 0.11, "{b:?}");
    // Without axes() around the macro nothing changes.
    let s = eval("def foot(r) = cyl(r, 0.2, z0=0)\naxes(\"y_up\")\nA = foot(0.05)");
    assert!((part(&s, "A").aabb().max.z - 0.2).abs() < 1e-12);
}

#[test]
fn load_keeps_occlusion_and_roughness_maps() {
    let s = eval("A = box(1,1,0.2) | mat(\"M\", roughness=0.4)\nB = cyl(0.2,1) | move(2,0,0)\nbake_ao_tex(size=64, samples=4)");
    let ao = part(&s, "A").materials[0].occlusion_tex.clone().unwrap();
    let glb = s.export_scene_glb_bytes(true).unwrap();
    let round = |glb: Vec<u8>| {
        let mut back = Scene::new();
        back.insert_asset("a.glb", glb);
        eval_pipe(&mut back, "load(\"a.glb\", parts=true)").unwrap();
        let warned = back.take_warnings();
        assert!(warned.is_empty(), "{warned:?}");
        back
    };
    let back = round(glb.clone());
    let a = part(&back, "A");
    let m = a.materials.iter().find(|m| m.name == "M").unwrap();
    assert_eq!(m.occlusion_tex.as_ref().unwrap().data, ao.data);
    assert!(!m.occlusion_on_uv && a.faces.iter().all(|f| f.uv2.len() == f.verts.len()));
    let again = nodes(&back.export_scene_glb_bytes(true).unwrap());
    assert_eq!(again["materials"][0]["occlusionTexture"]["texCoord"], 1, "{}", again["materials"]);

    // One image for occlusion, roughness and metal on the first UV set, as engines pack it.
    let mut doc = nodes(&glb);
    for m in doc["materials"].as_array_mut().unwrap() {
        m["occlusionTexture"] = serde_json::json!({ "index": 0 });
        m["pbrMetallicRoughness"]["metallicRoughnessTexture"] = serde_json::json!({ "index": 0 });
    }
    for mesh in doc["meshes"].as_array_mut().unwrap() {
        mesh["primitives"][0]["attributes"].as_object_mut().unwrap().remove("TEXCOORD_1");
    }
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let mut json = serde_json::to_vec(&doc).unwrap();
    json.resize(json.len().next_multiple_of(4), b' ');
    let mut packed = glb[..12].to_vec();
    packed.extend((json.len() as u32).to_le_bytes());
    packed.extend(b"JSON");
    packed.extend(&json);
    packed.extend(&glb[20 + json_len..]);
    let total = packed.len() as u32;
    packed[8..12].copy_from_slice(&total.to_le_bytes());
    let back = round(packed);
    let a = part(&back, "A");
    let m = a.materials.iter().find(|m| m.name == "M").unwrap();
    assert!(m.occlusion_on_uv && m.orm_tex.as_ref().unwrap().data == ao.data);
    let again = nodes(&back.export_scene_glb_bytes(true).unwrap());
    let m = &again["materials"][0];
    assert!(m["occlusionTexture"]["index"] == m["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"], "{m}");
    assert!(m["occlusionTexture"].get("texCoord").is_none(), "{m}");
}

#[test]
fn own_macros_named_like_the_new_operations_still_win() {
    let s = eval("def web(w) = box(w,1,1)\ndef knurl(p, n) = p | move(n,0,0)\ndef groove(p) = p | scale(2)\nA = web(2) | groove()\nB = box(1,1,1) | knurl(3)");
    assert_eq!(size(&s, "A"), [4.0, 2.0, 2.0]);
    assert_eq!(part(&s, "B").aabb().max.x, 3.5);
}
