//! `blob()`, `| noise()`, `vcolor(by=...)` and focus renders.

use schnapps_core::{MeshInvariants, Scene};
use schnapps_lang::{eval_script, spec_topic, Dialect};

fn eval(script: &str) -> Scene {
    let mut s = Scene::new();
    s.strict_manifold = true;
    let obs = eval_script(&mut s, Dialect::Pipe, script).unwrap_or_else(|e| panic!("{e}"));
    assert!(obs.ok, "{}", obs.text);
    s
}

fn err(script: &str) -> String {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, script).unwrap_err()
}

fn tris(m: &schnapps_core::mesh::PolyMesh) -> usize {
    m.faces.iter().map(|f| f.verts.len() - 2).sum()
}

const GROWTH: &str = "Body = box(0.06, 0.2, 0.07) | bevel(all, 0.004)\n\
    Bio = blob([(0, 0.03, 0.035, 0.03, 0.04, 0.014), (-0.03, 0.04, 0.01, 0.01, 0.03, 0.02), \
                (0.0, 0.05, 0.04, 0.008, 0.01, 0.07, 0.08, 0.0015)], \
               k=0.01, res=0.002, tris=900, noise=(0.002, 0.012, 3), \
               honey=[(-0.035, 0.04, 0.01, 0.02, 0.005, 0.009)], pits=[(0.02, 0.0, 0.04, 0.006)], on=Body, gap=-0.001) \
      | vcolor(by=\"noise\", colors=[(0.3,0.1,0.1),(0.6,0.3,0.3)], scale=0.02) \
      | vcolor(by=\"near\", at=(-0.035, 0.04, 0.01), r=0.03, colors=[(0.8,0.6,0.2)]) \
      | vcolor(by=\"cavity\", colors=[(0.1,0.05,0.05)])\n";

#[test]
fn blob_growth_is_a_closed_budgeted_coloured_solid_on_its_body() {
    let s = eval(GROWTH);
    let bio = s.get_part("Bio").unwrap();
    let inv = MeshInvariants::compute(bio);
    // Lumps on two faces of the box may part where the body cut their joint: shells, each closed.
    assert!(inv.is_valid_solid(), "{inv:?}");
    assert!(tris(bio) <= 900, "{}", tris(bio));
    assert!(bio.faces.iter().all(|f| f.colors.len() == f.verts.len()));
    // Hugging: nothing of the growth sits deep inside the body (box half-size 0.03 x 0.1 x 0.035).
    let deep = bio.verts.iter().filter(|p| p.x.abs() < 0.025 && p.y.abs() < 0.095 && p.z.abs() < 0.03).count();
    assert_eq!(deep, 0);
    // Deterministic.
    assert_eq!(bio.verts, eval(GROWTH).get_part("Bio").unwrap().verts);
    // Thorn reaches well above the body top.
    assert!(bio.aabb().max.z > 0.07, "{:?}", bio.aabb());
}

#[test]
fn noise_pipe_displaces_without_breaking_the_solid() {
    let s = eval("a = sphere(0.2, segs=32) | noise(0.01, scale=0.05, seed=2)\nb = sphere(0.2, segs=32)\n");
    let (a, b) = (s.get_part("a").unwrap(), s.get_part("b").unwrap());
    assert!(MeshInvariants::compute(a).is_valid_solid());
    assert_eq!(a.faces.len(), b.faces.len());
    assert_ne!(a.verts, b.verts);
}

#[test]
fn organic_errors_name_the_fix() {
    assert!(err("a = blob([(0,0,0)])").contains("(x,y,z,r) sphere"), "{}", err("a = blob([(0,0,0)])"));
    assert!(err("a = blob([(0,0,0,0.1)], on=3)").contains("on= takes a part"));
    assert!(err("a = blob([(0,0,0,0.1)], noise=(0.1,))").contains("noise=(amp, scale"));
    assert!(err("a = sphere(1) | vcolor(by=\"swirl\", colors=[(1,0,0)])").contains("by must be"));
    assert!(err("a = sphere(1) | vcolor(by=\"cavity\")").contains("needs colors"));
    assert!(err("a = blob()").contains("usage: blob("));
    assert!(spec_topic("organic").unwrap().contains("honey="));
}

#[test]
fn focus_render_frames_one_part_in_its_scene() {
    let s = eval(GROWTH);
    let a = s.render_focus_bytes("Bio", 200, "-50,30", 1.0).unwrap();
    let b = s.render_focus_bytes("Bio", 200, "-50,30", 2.5).unwrap();
    let c = s.render_focus_bytes("Bio", 200, "iso", 1.0).unwrap();
    assert_eq!(&a[1..4], b"PNG");
    assert_eq!(u32::from_be_bytes(a[16..20].try_into().unwrap()), 200);
    assert!(a != b && a != c);
    assert!(s.render_focus_bytes("Nope", 200, "iso", 1.0).is_err());
    assert!(s.render_focus_bytes("Bio", 200, "sideways", 1.0).is_err());
}
