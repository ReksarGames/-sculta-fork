//! `anim(...) | turn(...) | slide(...) | mark(...)` statements.
use schnapps_core::Scene;
use schnapps_lang::{eval_script, op_usage_hint, spec_topic, Dialect};

const CHEST: &str = r#"
Body = box(0.4, 0.3, 0.2, z0=0)
Lid = box(0.4, 0.3, 0.02, z0=0.2) | pivot((0, 0.15, 0.2)) | parent("Body")
Latch = box(0.04, 0.01, 0.04, at=(0, -0.155, 0.2)) | parent("Lid")
"#;

fn run(script: &str) -> Result<(Scene, String), String> {
    let mut s = Scene::new();
    let obs = eval_script(&mut s, Dialect::Pipe, &format!("{CHEST}{script}"))?;
    Ok((s, obs.text))
}

#[test]
fn clip_statement_reaches_the_scene() {
    let (s, text) = run(r#"
anim("open", length=1.2)
  | turn(Lid, axis="-x", keys=[(0.2, 0), (1, 105)], ease="out")
  | slide("Latch", z, [(0, 0), (0.2, 0.02), (0.4, 0.01, "in"), (0.6, 0.02, "linear")], ease="out")
  | mark("release", 0.2) | hide("Latch", 0.7) | show(Lid, 0)
spin = anim("spin", loop=true) | turn("Lid", (0, 0, 2), [(0, 0), (1, 360)])
"#).unwrap();
    let clips = s.animations();
    assert_eq!(clips.iter().map(|c| (c.name.as_str(), c.length(), c.looped)).collect::<Vec<_>>(), [("open", 1.2, false), ("spin", 1.0, true)]);
    assert_eq!(clips[0].tracks.iter().map(|t| t.part.as_str()).collect::<Vec<_>>(), ["Lid", "Latch", "Latch", "Lid"]);
    assert_eq!(clips[0].marks, [("release".to_string(), 0.2)]);
    assert_eq!(clips[0].tracks[0].value(1.0), 105.0);
    for (t, want) in [(0.1, 0.015), (0.3, 0.0175), (0.5, 0.015)] {
        assert!((clips[0].tracks[1].value(t) - want).abs() < 1e-9, "{t} s: {}", clips[0].tracks[1].value(t));
    }
    assert!(text.contains("anim 'open' 1.2 s: turn Lid, slide Latch, hide Latch 0.7 s, show Lid 0 s, mark release 0.2 s"), "{text}");
    s.export_scene_glb_bytes(true).unwrap();
}

#[test]
fn clips_can_be_built_in_a_loop_or_a_macro_and_follow_renames() {
    let (mut s, _) = run(r#"
def press(part, n) = anim(n) | slide(part, "-z", [(0, 0), (0.1, 0.004), (0.2, 0)])
[press(p, "press_" + p) for p in ["Lid", "Latch"]]
press("Lid", "press_Lid")
rename("Latch", "Hook")
"#).unwrap();
    assert_eq!(s.animations().iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["press_Lid", "press_Latch"]);
    assert_eq!(s.animations()[1].tracks[0].part, "Hook");
    s.export_scene_glb_bytes(true).unwrap();
    eval_script(&mut s, Dialect::Pipe, "del(\"press_Latch\")").unwrap();
    assert_eq!(s.animations().len(), 1);
    s.undo().unwrap();
    assert_eq!(s.animations().len(), 2);
}

#[test]
fn turns_compose_like_rot_on_a_mesh() {
    let (s, text) = run(r#"
Want = Lid | rot(30, 0, 0, about=(0, 0.15, 0.2)) | rot(0, 0, 90, about=(0, 0.15, 0.2))
anim("a") | turn("Lid", x, [(0,0),(1,30)]) | turn("Lid", z, [(0,0),(1,90)])
"#).unwrap();
    assert!(text.contains("anim 'a' 1 s: turn Lid, turn Lid"), "{text}");
    let (got, want) = (s.posed("a", 1.0).unwrap().get_part("Lid").unwrap().aabb(), s.get_part("Want").unwrap().aabb());
    assert!((got.min - want.min).len() < 1e-9 && (got.max - want.max).len() < 1e-9, "{got:?} != {want:?}");
}

#[test]
fn a_group_turns_as_one_and_check_sees_it() {
    let (s, text) = run(r#"
group("door", ["Lid", "Latch"], pivot=(0, 0.15, 0.2))
Wall = box(0.4, 0.1, 0.4, at=(0, 0.4, 0.4))
anim("open") | turn("door", "-x", [(0,0),(1,170)])
"#).unwrap();
    assert!(text.contains("anim 'open' 1 s: turn door"), "{text}");
    let latch = s.posed("open", 1.0).unwrap().get_part("Latch").unwrap().aabb();
    assert!(latch.min.y > 0.4, "{latch:?}");
    let report = schnapps_core::check::check(&s, None, &Default::default()).unwrap().text;
    assert!(report.contains("Lid<->Wall") && !report.contains("Latch<->Lid"), "{report}");
    s.export_scene_glb_bytes(true).unwrap();
}

#[test]
fn linked_parts_move_together() {
    let (s, text) = run(r#"
Stay = cyl(0.004, 0.1, at=(0.19, 0.05, 0.12)) | pivot((0.19, 0.05, 0.07)) | parent("Body")
Pin = cyl(0.004, 0.01, at=(0.19, 0.05, 0.2)) | pivot((0.19, 0.05, 0.2)) | parent("Lid")
Needle = box(0.002, 0.002, 0.02, at=(0, -0.16, 0.1)) | pivot((0, -0.16, 0.09))
anim("open") | turn("Lid", "-x", [(0, 0), (1, 90)], ease="in_out")
  | aim(Stay, at="Pin")
  | follow("Needle", "Lid", 2, axis=y)
  | follow("Latch", "Lid", 0.09/360, dir=x)
"#).unwrap();
    assert!(text.contains("anim 'open' 1 s: turn Lid, aim Stay at Pin, turn Needle, slide Latch"), "{text}");
    let posed = s.posed("open", 0.5).unwrap();
    let centre = |part: &str| posed.get_part(part).unwrap().aabb().center();
    // The lid is at 45 degrees, so the needle is at 90: from up to +X.
    assert!((centre("Needle") - schnapps_core::math::Vec3::new(0.01, -0.16, 0.09)).len() < 1e-9, "{:?}", centre("Needle"));
    assert!((centre("Latch").x - 0.09 / 8.0).abs() < 1e-9);
    let from = schnapps_core::math::Vec3::new(0.19, 0.05, 0.07);
    assert!((centre("Stay") - from).normalized().cross((centre("Pin") - from).normalized()).len() < 1e-9);
    s.export_scene_glb_bytes(true).unwrap();
}

#[test]
fn a_cable_is_tied_with_one_word() {
    let (mut s, text) = run(r#"
Cable = tube([(0.2, 0, 0.05), (0.28, 0, 0.06), (0.30, -0.05, 0.15), (0.2, -0.1, 0.21)], r=0.004, smooth=6) | flex("Body", "Lid")
rename("Lid", "Door")
anim("open") | turn("Door", "-x", [(0, 0), (0.5, 90, "overshoot"), (0.9, 90, "shake")])
"#).unwrap();
    assert_eq!(s.flexible_parts(), ["Cable"]);
    assert!(!text.contains("WARN"), "{text}");
    let top = |s: &Scene| s.get_part("Cable").unwrap().aabb().max;
    assert!(top(&s.posed("open", 0.9).unwrap()).z > top(&s).z + 0.1);
    let report = schnapps_core::check::check(&s, None, &Default::default()).unwrap().text;
    assert!(report.contains("flexible, not checked for collisions: Cable"), "{report}");
    // Copies share the mesh of the part, and stay straight.
    eval_script(&mut s, Dialect::Pipe, "Spare = inst(Cable, at=[(1, 0, 0), (2, 0, 0)])").unwrap();
    let glb = s.export_scene_glb_bytes(true).unwrap();
    let len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let json: serde_json::Value = serde_json::from_slice(&glb[20..20 + len]).unwrap();
    for n in json["nodes"].as_array().unwrap().iter().filter(|n| n["mesh"].is_u64()) {
        let joints = &json["meshes"][n["mesh"].as_u64().unwrap() as usize]["primitives"][0]["attributes"]["JOINTS_0"];
        assert_eq!((n["skin"].is_u64(), joints.is_u64()), (n["name"] == "Cable", n["name"] == "Cable"), "{n}");
    }
    eval_script(&mut s, Dialect::Pipe, "del(\"Cable\")").unwrap();
    assert!(s.flexible_parts().is_empty());
}

#[test]
fn check_sees_fast_thin_and_modelled_in_collisions() {
    let wall = "Wall = box(0.2, 0.2, 0.002, at=(0, 0, 0.1))\n";
    let pin = "Pin = box(0.02, 0.02, 0.002) | pivot(\"center\")\n";
    let block = "Block = box(0.1, 0.1, 0.1)\n";
    for (parts, moves, want) in [
        // A 2 mm pin through a 2 mm wall, slow and fast.
        ([wall, pin], r#"slide("Pin", z, [(0,0),(3,0.31)])"#, "Pin<->Wall: 0.0010 m deep at 0.9"),
        ([wall, pin], r#"slide("Pin", z, [(0,0),(0.3,0.31)])"#, "Pin<->Wall: 0.0010 m deep at 0.1"),
        // A wall thinner than twice the 0.5 mm limit.
        (["Wall = box(0.2, 0.2, 0.0006, at=(0, 0, 0.1))\n", pin], r#"slide("Pin", z, [(0,0),(0.3,0.31)])"#, "Pin<->Wall: 0.0003 m deep"),
        // A cube that jumps over the wall within 0.02 s of a clip of 1 s.
        ([wall, "Pin = box(0.02, 0.02, 0.02)\n"], r#"slide("Pin", z, [(0.4,0),(0.42,0.4),(1,0.4)])"#, "Pin<->Wall: 0.0010 m deep at 0.4"),
        // A thin blade that turns 180 degrees through a thin post, no corner of either in the other.
        (["Post = box(0.004, 0.004, 0.1, at=(0.1, 0, 0))\n", "Blade = box(0.004, 0.12, 0.01, at=(0, 0.06, 0)) | pivot((0,0,0))\n"],
            r#"turn("Blade", "-z", [(0,0),(1.02,0),(1.32,180),(3,180)])"#, "Blade<->Post: 0.0019 m deep at 1.17 s"),
        // Modelled 2.5 mm into a rail and dragged along it; deeper; pulled straight out; turning in place.
        (["Rail = box(0.02, 0.4, 0.02)\n", "Post = box(0.01, 0.01, 0.04, at=(0, 0, 0.0275))\n"], r#"slide("Post", y, [(0,0),(1,0.03)])"#,
            "Post<->Rail: modelled 0.0025 m into each other and dragged 0.0300 along by 1.00 s"),
        ([block, "Post = box(0.01, 0.01, 0.04, at=(0, 0, 0.0675))\n"], r#"slide("Post", "-z", [(0,0),(1,0.01)])"#,
            "Block<->Post: modelled 0.0025 m into each other, 0.0125 deep at 1.00 s"),
        ([block, "Post = box(0.01, 0.01, 0.04, at=(0, 0, 0.0675))\n"], r#"slide("Post", z, [(0,0),(1,0.01)])"#, "nothing collides"),
        ([block, "Shaft = cyl(0.01, 0.1, at=(0, 0, 0.08)) | pivot((0,0,0))\n"], r#"turn("Shaft", z, [(0,0),(1,720)])"#, "nothing collides"),
        // Bars of one profile meet edge on edge.
        ([block, "Bar = box(0.1, 0.1, 0.1, at=(0.15, 0, 0))\n"], r#"slide("Bar", "-x", [(0,0),(1,0.07)])"#, "Bar<->Block: 0.0"),
        // An 8 mm pin 0.04 mm into the wall of its 9 mm hole.
        (["Eye = cyl(0.0085, 0.0144, axis=x, segs=20) | cut(cyl(0.0045, 0.04, axis=x, segs=14))\n", "Pin = cyl(0.004, 0.036, axis=x, segs=12)\n"],
            r#"slide("Eye", y, [(0,0),(1,0.00054)])"#, "nothing collides"),
    ] {
        let mut s = Scene::new();
        eval_script(&mut s, Dialect::Pipe, &format!("{}{}anim(\"a\") | {moves}", parts[0], parts[1])).unwrap();
        let report = schnapps_core::check::check(&s, None, &Default::default()).unwrap().text;
        assert!(report.contains(want), "{moves}\n{report}");
    }
}

#[test]
fn a_looping_clip_has_the_name_that_godot_loops() {
    let (mut s, text) = run(r#"
anim("fan-loop") | turn("Lid", z, [(0,0),(1,360)])
anim("spin", loop=true) | turn("Lid", z, [(0,0),(1,360)])
anim("spin", loop=true) | turn("Lid", z, [(0,0),(2,360)])
"#).unwrap();
    assert_eq!(s.animations().iter().map(|c| (c.name.as_str(), c.looped)).collect::<Vec<_>>(), [("fan-loop", true), ("spin", true)]);
    assert!(text.contains("anim 'fan-loop' 1 s, loop: ") && text.contains("anim 'spin' 2 s, loop: "), "{text}");
    let glb = s.export_scene_glb_bytes(true).unwrap();
    let json = String::from_utf8_lossy(&glb);
    assert!(json.contains(r#""name":"fan-loop""#) && json.contains(r#""name":"spin-loop""#) && !json.contains(r#""name":"spin""#));
    // Both spellings are the clip.
    for name in ["fan", "fan-loop", "spin", "spin-loop"] {
        s.posed(name, 0.5).unwrap();
    }
    let err = eval_script(&mut s, Dialect::Pipe, r#"anim("fan") | slide("Lid", z, [(0,0),(1,1)])"#).unwrap_err();
    assert!(err.contains("clips 'fan-loop' and 'fan' are one name in Godot"), "{err}");
}

#[test]
fn colliders_follow_their_part_in_any_statement_order() {
    let col = "Lid_col-convcolonly";
    for (script, want) in [
        ("collider(\"Lid\", \"box\")\nanim(\"a\") | slide(\"Lid\", z, [(0,0),(1,1)])", 1.2),
        ("anim(\"a\") | slide(\"Lid\", z, [(0,0),(1,1)])\ncollider(\"Lid\", \"box\")\nrename(\"Lid\", \"Top\")", 1.2),
        ("collider(\"Lid\", \"box\")\nparent(\"Lid_col-convcolonly\", \"Body\")\nanim(\"a\") | slide(\"Lid\", z, [(0,0),(1,1)])", 0.2),
        ("collider(\"Lid\", \"box\")\nanim(\"a\") | slide(\"Body\", z, [(0,0),(1,1)])", 1.2),
    ] {
        let (s, _) = run(script).unwrap();
        assert!((s.get_part(col).unwrap().aabb().min.z - 0.2).abs() < 1e-9);
        let z = s.posed("a", 1.0).unwrap().get_part(col).unwrap().aabb().min.z;
        assert!((z - want).abs() < 1e-9, "{script}\n  {z}");
        s.export_scene_glb_bytes(true).unwrap();
    }
}

#[test]
fn mistakes_are_explained() {
    for (script, want) in [
        (r#"anim("a") | turn("Lit", x, [(0,0),(1,9)])"#, "unknown part 'Lit' (existing parts: Body, Latch, Lid)"),
        (r#"group("door", ["Lid"])
anim("a") | turn("door", x, [(0,0),(1,9)])"#, "'door' has no hinge to turn about; add pivot=(x, y, z) to group(\"door\", ...)"),
        (r#"anim("a") | turn("Latch", x, [(0,0),(1,9)])"#, "'Latch' has no hinge to turn about; add | pivot((x, y, z))"),
        (r#"anim("a") | turn("Lid", x, [(0.5,0),(0.2,9)])"#, "0.2 s follows 0.5 s"),
        (r#"anim("a") | turn("Lid", keys=[(0,0),(1,9)])"#, "missing axis (usage: turn("),
        (r#"anim("a") | turn("Lid", "top", [(0,0),(1,9)])"#, "axis must be x, y, z"),
        (r#"anim("a") | turn("Lid", (0,0,0), [(0,0),(1,9)])"#, "must not be zero"),
        (r#"anim("a") | turn("Lid", x, [0, 1])"#, "keys must be [(seconds, degrees), ...], or (seconds, degrees, \"in\") with an ease of its own"),
        (r#"anim("a") | slide("Lid", x, [(0,0),(1,9,"in",2)])"#, "keys must be [(seconds, distance), ...]"),
        (r#"anim("a") | slide("Lid", x, [(0,0),(1,9,"fast")])"#, "unknown ease 'fast' (linear, in, out, in_out, overshoot, settle, shake)"),
        (r#"anim("a") | slide("Lid", x, [(0,0,"in"),(1,9)])"#, "nothing ends at the first key"),
        (r#"anim("a") | turn("Lid", x, [(0,0),(1,9)], ease="bounce")"#, "unknown ease 'bounce' (linear, in, out, in_out, overshoot, settle, shake)"),
        (r#"anim("a") | turn("Lid", x, [(0,0),(1,9)], easing="in")"#, "unknown keyword argument 'easing' (valid: part, axis, keys, ease)"),
        (r#"anim("a", length=0.5) | slide("Lid", x, [(0,0),(1,9)])"#, "after the end of the clip (0.5 s)"),
        (r#"anim("a") | move(1,0,0)"#, "a clip takes turn(), slide(), follow(), aim(), show(), hide() or mark(), not move()"),
        (r#"anim("a") | follow("Latch", "Lid", 2) | turn("Lid", x, [(0,0),(1,9)])"#, "'Lid' has no turn() or slide() above this line to follow (usage: follow("),
        (r#"anim("a") | turn("Lid", x, [(0,0),(1,9)]) | follow("Lid", "Lid", 2)"#, "'Lid' follows itself; give dir="),
        (r#"anim("a") | turn("Lid", x, [(0,0),(1,9)]) | follow("Latch", "Lid", 2)"#, "'Latch' has no hinge to turn about"),
        (r#"anim("a") | turn("Lid", x, [(0,0),(1,9)]) | turn("Lid", y, [(0,0),(1,9)]) | follow("Latch", "Lid", 2, dir=x)"#, "'Lid' moves along several axes"),
        (r#"anim("a") | turn("Lid", x, [(0,0),(1,9)]) | follow("Latch", "Lid", 2, axis=x, dir=x)"#, "not both"),
        (r#"anim("a") | slide("Body", x, [(0,0),(1,9)]) | aim("Latch", at="Lid")"#, "'Latch' has no hinge to turn about; add | pivot((x, y, z))"),
        (r#"anim("a") | slide("Body", x, [(0,0),(1,9)]) | aim("Lid", at="Body")"#, "'Body' has no pivot to aim at; add | pivot((x, y, z))"),
        (r#"anim("a") | slide("Body", x, [(0,0),(1,9)]) | aim("Lid", at="Rod")"#, "unknown part 'Rod'"),
        (r#"anim("a") | aim("Lid")"#, "missing at (usage: aim("),
        (r#"Latch = Latch | pivot((0, -0.155, 0.2)) | parent("Lid")
anim("a") | slide("Body", x, [(0,0),(1,9)]) | aim("Lid", at="Latch")"#, "aim() goes in a circle: 'Lid' at 'Latch'"),
        (r#"Latch = Latch | pivot((0, 0.15, 0.2)) | parent("Body")
anim("a") | slide("Body", x, [(0,0),(1,9)]) | aim("Lid", at="Latch")"#, "have the same pivot"),
        (r#"Latch = Latch | pivot((0, -0.155, 0.2)) | parent("Body")
anim("a") | aim("Lid", at="Latch") | turn("Lid", x, [(0,0),(1,9)])"#, "'Lid' takes its turn from aim()"),
        (r#"anim("a")"#, "nothing moves"),
        (r#"anim("a") | aim("Lid", at="Latch")"#, "nothing moves"),
        (r#"anim("a-loop", loop=false) | slide("Lid", x, [(0,0),(1,9)])"#, "rename 'a-loop' or drop loop=false"),
        (r#"Lid = Lid | turn("Lid", x, [(0,0),(1,9)])"#, "belongs to a clip, not to a part"),
        (r#"Wire = tube([(0,0,0),(1,0,0)], r=0.01) | flex("Body")"#, "needs the two parts that hold the ends"),
        (r#"Wire = tube([(0,0,0),(1,0,0)], r=0.01) | flex("Body", "Lit")"#, "unknown part or group 'Lit'"),
        (r#"Wire = tube([(0,0,0),(1,0,0)], r=0.01) | flex("Body", "Lid")
anim("a") | slide("Wire", x, [(0,0),(1,9)])"#, "'Wire' is flexible: it follows the parts"),
        (r#"anim(length=1) | mark("m", 0)"#, "missing clip name"),
    ] {
        let err = run(script).map(|_| ()).unwrap_err();
        assert!(err.contains(want), "{script}\n  {err}");
    }
}

#[test]
fn a_failed_statement_leaves_the_old_clip() {
    let (mut s, _) = run(r#"anim("a") | slide("Lid", x, [(0,0),(1,9)])"#).unwrap();
    eval_script(&mut s, Dialect::Pipe, r#"anim("a") | slide("Lid", y, [(0,0),(2,9)])
anim("b") | slide("Nope", y, [(0,0),(2,9)])"#).unwrap_err();
    assert_eq!(s.animations()[0].length(), 1.0);
}

#[test]
fn spec_lists_the_statements() {
    let topic = spec_topic("anim").unwrap();
    assert!(op_usage_hint("flex").is_some() && topic.contains("flex(") && schnapps_lang::SPEC_PIPE.contains("flex("));
    for op in ["anim", "turn", "slide", "follow", "aim", "show", "hide", "mark"] {
        assert!(op_usage_hint(op).is_some() && topic.contains(&format!("{op}(")) && schnapps_lang::SPEC_PIPE.contains(&format!("{op}(")), "{op}");
    }
}

/// Darkest vertex colour of a part: 1 = open sky.
fn darkest(s: &Scene, part: &str) -> f32 {
    s.get_part(part).unwrap().faces.iter().flat_map(|f| f.colors.iter().map(|c| c[0])).fold(1.0, f32::min)
}

/// A rail with a knob on it, hidden in the bore of a fixed body.
const RAIL: &str = r#"
Body = box(0.4, 0.4, 0.2) | cut(box(0.3, 0.3, 0.3))
Rail = box(0.2, 0.2, 0.05)
Knob = box(0.05, 0.05, 0.05, at=(0, 0, 0.05)) | parent("Rail")
"#;

#[test]
fn bakes_do_not_shade_parts_a_clip_moves_apart() {
    let go = "anim(\"go\") | slide(\"Rail\", z, [(0, 0), (1, 0.5)])\n";
    let run = |clip: &str, tail: &str| {
        let mut s = Scene::new();
        eval_script(&mut s, Dialect::Pipe, &format!("{RAIL}{clip}bake_ao(dist=0.2, {tail})\n")).unwrap();
        s
    };
    let alone = |part: &str| {
        let mut s = Scene::new();
        let gone: String = ["Body", "Rail", "Knob"].iter().filter(|n| **n != part).map(|n| format!("del(\"{n}\")\n")).collect();
        eval_script(&mut s, Dialect::Pipe, &format!("{RAIL}{gone}bake_ao(dist=0.2)\n")).unwrap();
        darkest(&s, part)
    };
    let (closed, moving) = (run("", ""), run(go, ""));
    assert!(darkest(&closed, "Rail") < 0.7, "{}", darkest(&closed, "Rail"));
    // The body keeps its own inner shade; the knob still shades the rail it rides on.
    assert_eq!(darkest(&moving, "Body"), alone("Body"));
    assert!(darkest(&moving, "Knob") < alone("Knob") && darkest(&moving, "Rail") > darkest(&closed, "Rail"));
    // Refined parts, the wear mask and the texture bake follow the same rule.
    assert!(darkest(&run(go, "max_edge=0.05"), "Rail") > darkest(&run("", "max_edge=0.05"), "Rail"));
    let cavity = |clip: &str| {
        let mut s = Scene::new();
        eval_script(&mut s, Dialect::Pipe, &format!("{RAIL}{clip}bake_wear(edge=0, cavity=0.2, width=1)\n")).unwrap();
        s.get_part("Rail").unwrap().faces.iter().flat_map(|f| f.colors.iter().map(|c| c[3])).fold(1.0, f32::min)
    };
    assert!(cavity(go) > cavity(""), "{} {}", cavity(go), cavity(""));
    // Two plates face to face: nothing is left to shade once one of them moves away.
    let tex = |clip: &str, opts: &str| {
        let mut s = Scene::new();
        eval_script(&mut s, Dialect::Pipe, &format!("Plate = box(1, 1, 0.1)\nLid = box(1, 1, 0.1, z0=0.1)\n{clip}bake_ao_tex(size=64, samples=8, dist=1{opts})\n")).unwrap();
        s.get_part("Plate").unwrap().materials[0].occlusion_tex.clone().unwrap().data
    };
    let lift = "anim(\"go\") | slide(\"Lid\", z, [(0, 0), (1, 0.5)])\n";
    assert_ne!(tex("", ""), tex("", ", strength=0"));
    assert_eq!(tex(lift, ""), tex("", ", strength=0"));
}

#[test]
fn a_clip_after_the_bake_warns_about_baked_parts_only() {
    let warned = |script: &str| run(script).unwrap().1.contains("keeps the shade of the closed pose");
    let open = "anim(\"open\") | turn(\"Lid\", x, [(0, 0), (1, 90)])";
    assert!(warned(&format!("bake_ao()\n{open}")));
    assert!(!warned(&format!("{open}\nbake_ao()")));
    assert!(!warned("bake_ao()\nNew = box(1, 1, 1)\nanim(\"a\") | slide(\"New\", x, [(0, 0), (1, 1)])"));
}

#[test]
fn see_through_materials_can_let_light_pass() {
    let dial = |glass: &str, opts: &str| {
        let mut s = Scene::new();
        eval_script(&mut s, Dialect::Pipe, &format!("Dial = box(1, 1, 0.1)\nGlass = box(1, 1, 0.1, at=(0, 0, 0.2)) | mat(\"G\", {glass})\nbake_ao(dist=1{opts})\n")).unwrap();
        s.get_part("Dial").unwrap().faces.iter().flat_map(|f| f.colors.iter().map(|c| c[0]).collect::<Vec<_>>()).fold(1.0, f32::min)
    };
    assert_eq!(dial("alpha=0.1", ""), dial("alpha=1", ", see_through=true"));
    assert!(dial("alpha=0.1", "") < 0.95);
    assert!(["alpha=0.1", "transmission=1"].iter().all(|glass| dial(glass, ", see_through=true") > 0.999));
}
