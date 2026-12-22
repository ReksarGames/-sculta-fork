//! Welded details of another material (rivets on a painted plate) simplify as well as same-material ones:
//! split vertices on their rim slide along the plate/rivet ridge, which is the material boundary.

use schnapps_core::Scene;
use schnapps_lang::{eval_script, Dialect};

fn tris(src: &str) -> (usize, usize) {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, src).unwrap();
    let m = s.get_part("a").unwrap();
    (m.faces.iter().map(|f| f.verts.len() - 2).sum(), m.materials.len())
}

#[test]
fn rivets_of_another_material_cost_no_extra_triangles() {
    let base = "def rv() = revolve([(0,-0.002),(0.007,-0.002),(0.00275,0.0021),(0,0.0031)],segs=8) | rot(90,0,0)\n\
                p = box(0.8,0.02,0.66) | inset(facing((0,-1,0)),0.03,depth=-0.005) | mat(\"Paint\",color=(0,1,0))\n";
    let row = "rv() | array(12,(0.065,0,0)) | move(-0.3575,-0.01,0.315)";
    let (same, m1) = tris(&format!("{base}a = p | add({row} | mat(\"Paint\",color=(0,1,0)))"));
    let (mixed, m2) = tris(&format!("{base}a = p | add({row} | mat(\"Steel\",color=(1,0,0)))"));
    assert_eq!((m1, m2), (1, 2));
    assert_eq!(mixed, same, "mixed materials {mixed} tris vs one material {same}");
}
