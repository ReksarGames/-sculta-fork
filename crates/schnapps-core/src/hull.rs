//! Convex hull of a point cloud (quickhull, farthest point first).

use crate::math::{Aabb, Vec3};
use crate::mesh::PolyMesh;
use smallvec::SmallVec;
use std::collections::HashMap;

struct Facet {
    v: [usize; 3],
    n: Vec3,
    /// Points above this facet more than above its neighbours: height and index.
    above: Vec<(f64, usize)>,
}

impl Facet {
    fn new(pts: &[Vec3], v: [usize; 3]) -> Self {
        let n = (pts[v[1]] - pts[v[0]]).cross(pts[v[2]] - pts[v[0]]).normalized();
        Self { v, n, above: Vec::new() }
    }

    fn height(&self, pts: &[Vec3], i: usize) -> f64 {
        self.n.dot(pts[i] - pts[self.v[0]])
    }

    fn edges(&self) -> [(usize, usize); 3] {
        let [a, b, c] = self.v;
        [(a, b), (b, c), (c, a)]
    }
}

/// Convex hull of `pts` as a closed mesh with at most `max_tris` triangles (never under 4). The
/// second value is how far the points left out by that limit stick out of its planes (0 = the hull
/// holds them all). `None` when the points lie in one plane (or are not finite).
pub fn convex_hull(pts: &[Vec3], max_tris: usize, op_id: u32) -> Option<(PolyMesh, f64)> {
    let (tris, miss) = hull_triangles(pts, max_tris)?;
    let mut m = PolyMesh::new();
    m.verts = pts.to_vec();
    for t in tris {
        m.add_face(SmallVec::from_slice(&t), op_id, None);
    }
    m.compact_unused_verts();
    Some((m, miss))
}

/// Outward triangles over indices of `pts`, and the leftover.
fn hull_triangles(pts: &[Vec3], max_tris: usize) -> Option<(Vec<[usize; 3]>, f64)> {
    let mut bb = Aabb::empty();
    pts.iter().for_each(|&p| bb.include(p));
    let eps = 1e-6 * bb.size().len();
    let farthest = |dist: &dyn Fn(Vec3) -> f64| (0..pts.len()).max_by(|&i, &j| dist(pts[i]).total_cmp(&dist(pts[j])));
    let a = farthest(&|p| (p - pts[0]).len())?;
    let b = farthest(&|p| (p - pts[a]).len())?;
    let c = farthest(&|p| (p - pts[a]).cross(pts[b] - pts[a]).len())?;
    let n = (pts[b] - pts[a]).cross(pts[c] - pts[a]).normalized();
    let d = farthest(&|p| n.dot(p - pts[a]).abs())?;
    let height = n.dot(pts[d] - pts[a]);
    if height.abs() <= eps {
        return None;
    }
    let (b, c) = if height > 0.0 { (c, b) } else { (b, c) };

    let mut facets: Vec<Option<Facet>> = Vec::new();
    // Facet on the left of every directed edge.
    let mut side: HashMap<(usize, usize), usize> = HashMap::new();
    let add = |facets: &mut Vec<Option<Facet>>, side: &mut HashMap<_, _>, tris: &[[usize; 3]], free: &[usize]| {
        let mut new: Vec<Facet> = tris.iter().map(|&v| Facet::new(pts, v)).collect();
        for &i in free {
            let best = (0..new.len()).map(|k| (new[k].height(pts, i), k)).max_by(|x, y| x.0.total_cmp(&y.0));
            if let Some((h, k)) = best.filter(|b| b.0 > eps) {
                new[k].above.push((h, i));
            }
        }
        for f in new {
            side.extend(f.edges().map(|e| (e, facets.len())));
            facets.push(Some(f));
        }
    };
    let all: Vec<usize> = (0..pts.len()).collect();
    add(&mut facets, &mut side, &[[a, b, c], [b, a, d], [c, b, d], [a, c, d]], &all);
    let mut count = 4;
    loop {
        let top = facets.iter().enumerate().flat_map(|(fi, f)| f.iter().flat_map(move |f| f.above.iter().map(move |&(h, i)| (h, i, fi))));
        let next = top.max_by(|x, y| x.0.total_cmp(&y.0));
        let Some((_, p, seed)) = next.filter(|_| count + 2 <= max_tris) else {
            let done: Vec<Facet> = facets.into_iter().flatten().collect();
            let miss = done.iter().flat_map(|f| &f.above).flat_map(|&(_, i)| done.iter().map(move |f| f.height(pts, i)));
            let miss = miss.fold(0.0, f64::max);
            return Some((done.iter().map(|f| f.v).collect(), miss));
        };
        // Replace what the point sees by a fan from it. Facets in its plane go too, so points on a
        // flat side or a straight edge do not leave slivers.
        let (mut seen, mut rim, mut next) = (vec![seed], Vec::new(), 0);
        while next < seen.len() {
            for (u, v) in facets[seen[next]].as_ref()?.edges() {
                let other = *side.get(&(v, u))?;
                if facets[other].as_ref()?.height(pts, p) <= -eps {
                    rim.push((u, v));
                } else if !seen.contains(&other) {
                    seen.push(other);
                }
            }
            next += 1;
        }
        let mut free = Vec::new();
        for &fi in &seen {
            let f = facets[fi].take()?;
            for e in f.edges() {
                side.remove(&e);
            }
            free.extend(f.above.into_iter().map(|a| a.1).filter(|&i| i != p));
        }
        count = count + rim.len() - seen.len();
        let fan: Vec<[usize; 3]> = rim.into_iter().map(|(u, v)| [u, v, p]).collect();
        add(&mut facets, &mut side, &fan, &free);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{make_box, make_cylinder};

    /// Closed, outward, convex, and nothing sticks out by more than reported.
    fn check(pts: &[Vec3], max: usize) -> (f64, usize, f64) {
        let (hull, miss) = convex_hull(pts, max, 1).expect("solid");
        let inv = crate::MeshInvariants::compute(&hull);
        assert!(inv.watertight && inv.consistent_winding && inv.non_manifold_edges == 0 && inv.signed_volume > 0.0, "{inv:?}");
        assert!(hull.faces.len() <= max.max(4), "{} > {max}", hull.faces.len());
        let mut bb = Aabb::empty();
        pts.iter().for_each(|&p| bb.include(p));
        let slack = miss + 1e-4 * bb.size().len();
        for (fi, f) in hull.faces.iter().enumerate() {
            let out = pts.iter().map(|&p| hull.face_normal(fi).dot(p - hull.verts[f.verts[0]])).fold(0.0, f64::max);
            assert!(out <= slack, "a point sticks out by {out}, reported {miss}");
        }
        (inv.signed_volume, hull.faces.len(), miss)
    }

    #[test]
    fn hulls_of_solids_are_exact() {
        // A box with its sides split into a grid: only the corners count.
        let grid: Vec<Vec3> = (0..125).map(|i| Vec3::new((i % 5) as f64, (i / 5 % 5) as f64 * 0.5, (i / 25) as f64 * 0.1)).collect();
        let (vol, tris, miss) = check(&grid, 500);
        assert!((vol - 4.0 * 2.0 * 0.4).abs() < 1e-9 && tris == 12 && miss == 0.0, "{vol} {tris}");
        let cyl = make_cylinder(1.0, 2.0, 32, 1);
        let (vol, tris, _) = check(&cyl.verts, 500);
        assert!((vol - crate::MeshInvariants::compute(&cyl).signed_volume).abs() < 1e-9 && tris == 124, "{vol} {tris}");
        // Two shells far apart make one hull; a flat sheet has none.
        let mut two = make_box(1.0, 1.0, 1.0, 1);
        let mut far = make_box(1.0, 1.0, 1.0, 1);
        far.translate(Vec3::new(3.0, 0.0, 0.0));
        two.append_mesh(&far);
        assert!((check(&two.verts, 500).0 - 4.0).abs() < 1e-9);
        assert!(convex_hull(&grid[..25], 500, 1).is_none() && convex_hull(&[], 500, 1).is_none());
    }

    #[test]
    fn a_limited_hull_reports_what_sticks_out() {
        let ball = crate::primitives::make_sphere(1.0, 32, 16, 1);
        let (vol, tris, miss) = check(&ball.verts, 200);
        assert!(tris > 190 && miss > 0.0 && miss < 0.04 && vol > 3.9, "{tris} {miss} {vol}");
        assert_eq!(check(&ball.verts, 5000).2, 0.0);
    }

    #[test]
    fn random_and_rounded_clouds_give_closed_hulls() {
        let mut seed = 7u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5
        };
        for round in 0..400 {
            let size = Vec3::new(1.0, 10f64.powf(rnd() * 4.0), 10f64.powf(rnd() * 4.0));
            // Coarse grids are full of points in one plane or line; turned and stored as f32 they are only nearly so.
            let step = [0.0, 0.5, 0.25, 0.05][round % 4];
            let snap = |x: f64| if step > 0.0 { (x / step).round() * step } else { x };
            let turn = crate::instancing::Trs::from_translation_rot_deg_scale(
                Vec3::new(rnd() * 9.0, 0.0, 0.0),
                Vec3::new(rnd(), rnd(), rnd()) * if round % 8 < 4 { 0.0 } else { 360.0 },
                Vec3::splat(1.0),
            );
            let pts: Vec<Vec3> = (0..20 + round)
                .map(|_| {
                    let p = turn.apply_point(Vec3::new(snap(rnd()) * size.x, snap(rnd()) * size.y, snap(rnd()) * size.z));
                    let [x, y, z] = p.to_f32_array();
                    Vec3::new(x as f64, y as f64, z as f64)
                })
                .collect();
            check(&pts, if round % 3 == 0 { 60 } else { 5000 });
        }
    }
}
