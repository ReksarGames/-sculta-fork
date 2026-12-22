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
  | slide("Latch", z, [(0, 0), (0.2, 0.02)])
  | mark("release", 0.2)
spin = anim("spin", loop=true) | turn("Lid", (0, 0, 2), [(0, 0), (1, 360)])
"#).unwrap();
    let clips = s.animations();
    assert_eq!(clips.iter().map(|c| (c.name.as_str(), c.length(), c.looped)).collect::<Vec<_>>(), [("open", 1.2, false), ("spin", 1.0, true)]);
    assert_eq!(clips[0].tracks.iter().map(|t| t.part.as_str()).collect::<Vec<_>>(), ["Lid", "Latch"]);
    assert_eq!(clips[0].marks, [("release".to_string(), 0.2)]);
    assert_eq!(clips[0].tracks[0].value(1.0), 105.0);
    assert!(text.contains("anim 'open' 1.2 s: turn Lid, slide Latch, mark release 0.2 s"), "{text}");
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
fn a_clip_named_loop_loops_and_no_clip_is_renamed() {
    let (s, text) = run(r#"
anim("fan-loop") | turn("Lid", z, [(0,0),(1,360)])
anim("spin", loop=true) | turn("Lid", z, [(0,0),(1,360)])
"#).unwrap();
    assert_eq!(s.animations().iter().map(|c| (c.name.as_str(), c.looped)).collect::<Vec<_>>(), [("fan-loop", true), ("spin", true)]);
    assert!(text.contains("anim 'fan-loop' 1 s, loop: ") && text.contains("anim 'spin' 1 s, loop (for Godot name it 'spin-loop'): "), "{text}");
    let glb = s.export_scene_glb_bytes(true).unwrap();
    let json = String::from_utf8_lossy(&glb);
    assert!(json.contains(r#""name":"fan-loop""#) && json.contains(r#""name":"spin""#));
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
        (r#"anim("a") | turn("Lid", x, [0, 1])"#, "keys=[(seconds, degrees), ...]: expected list of (a, b) pairs"),
        (r#"anim("a") | turn("Lid", x, [(0,0),(1,9)], ease="bounce")"#, "unknown ease 'bounce' (linear, in, out, in_out)"),
        (r#"anim("a") | turn("Lid", x, [(0,0),(1,9)], easing="in")"#, "unknown keyword argument 'easing' (valid: part, axis, keys, ease)"),
        (r#"anim("a", length=0.5) | slide("Lid", x, [(0,0),(1,9)])"#, "after the end of the clip (0.5 s)"),
        (r#"anim("a") | move(1,0,0)"#, "a clip takes turn(), slide() or mark(), not move()"),
        (r#"anim("a")"#, "nothing moves"),
        (r#"anim("a-loop", loop=false) | slide("Lid", x, [(0,0),(1,9)])"#, "rename 'a-loop' or drop loop=false"),
        (r#"Lid = Lid | turn("Lid", x, [(0,0),(1,9)])"#, "belongs to a clip, not to a part"),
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
    for op in ["anim", "turn", "slide", "mark"] {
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
