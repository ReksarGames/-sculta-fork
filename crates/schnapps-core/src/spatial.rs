//! Spatial constraint & geometric inspection queries for LLM agents:
//! - `clearance(a, b)`: exact 3D minimum surface distance + collision/overlap detection
//! - `section_z(mesh, z)`: exact 2D horizontal cross-section area, perimeter, loop count, and bounds
//! - `align_mesh` & `place_on_mesh`: relational placement eliminating manual offset arithmetic.

use crate::bvh4::Bvh4;
use crate::math::{Aabb, Vec3};
use crate::mesh::PolyMesh;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClearanceReport {
    /// Separation for `NEAR_GAP`/`DISJOINT`, penetration depth for `SEATED`, else 0.
    pub min_distance: f64,
    pub intersecting: bool,
    #[serde(default)]
    pub flush_contact: bool,
    pub closest_a: [f64; 3],
    pub closest_b: [f64; 3],
    pub aabb_gap: [f64; 3],
}

impl ClearanceReport {
    pub fn summary(&self, a_name: &str, b_name: &str) -> String {
        if self.intersecting {
            format!(
                "clearance({a_name}, {b_name}): INTERSECTING (min_dist=0.0000, aabb_gap=[{:.3},{:.3},{:.3}])",
                self.aabb_gap[0], self.aabb_gap[1], self.aabb_gap[2]
            )
        } else if self.flush_contact {
            format!(
                "clearance({a_name}, {b_name}): CONTACT (min_dist=0.0000, aabb_gap=[{:.3},{:.3},{:.3}])",
                self.aabb_gap[0], self.aabb_gap[1], self.aabb_gap[2]
            )
        } else {
            format!(
                "clearance({a_name}, {b_name}): CLEAR min_dist={:.4} closest_a=[{:.3},{:.3},{:.3}] closest_b=[{:.3},{:.3},{:.3}]",
                self.min_distance,
                self.closest_a[0], self.closest_a[1], self.closest_a[2],
                self.closest_b[0], self.closest_b[1], self.closest_b[2],
            )
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SectionReport {
    pub z: f64,
    pub area: f64,
    pub perimeter: f64,
    pub loops: usize,
    pub bbox_min: [f64; 2],
    pub bbox_max: [f64; 2],
    pub size: [f64; 2],
}

impl SectionReport {
    pub fn summary(&self, name: &str) -> String {
        format!(
            "section({name}, z={:.3}): loops={} area={:.4} perim={:.4} xy=[{:.3},{:.3}]..[{:.3},{:.3}] size=[{:.3},{:.3}]",
            self.z,
            self.loops,
            self.area,
            self.perimeter,
            self.bbox_min[0], self.bbox_min[1],
            self.bbox_max[0], self.bbox_max[1],
            self.size[0], self.size[1],
        )
    }
}

struct FastTri {
    v: [Vec3; 3],
    aabb: Aabb,
}

fn mesh_tris(m: &PolyMesh) -> Vec<FastTri> {
    let mut out = Vec::with_capacity(m.faces.len() * 2);
    for fi in 0..m.faces.len() {
        for [a, b, c] in m.triangulate_face(fi) {
            let va = m.verts[a];
            let vb = m.verts[b];
            let vc = m.verts[c];
            out.push(FastTri {
                v: [va, vb, vc],
                aabb: Aabb {
                    min: va.min(vb).min(vc),
                    max: va.max(vb).max(vc),
                },
            });
        }
    }
    out
}

#[inline]
fn aabb_dist_sq(a: &Aabb, b: &Aabb) -> f64 {
    let dx = (a.min.x - b.max.x).max(b.min.x - a.max.x).max(0.0);
    let dy = (a.min.y - b.max.y).max(b.min.y - a.max.y).max(0.0);
    let dz = (a.min.z - b.max.z).max(b.min.z - a.max.z).max(0.0);
    dx * dx + dy * dy + dz * dz
}

/// Closest point on triangle `(a, b, c)` to point `p` (Ericson, Real-Time Collision Detection).
#[inline]
pub(crate) fn closest_pt_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

/// Squared distance from `p` to triangle `t` and the barycentric weights of its nearest point,
/// or `None` for a degenerate triangle.
pub(crate) fn closest_barycentric_on_tri(p: Vec3, t: &[Vec3; 3]) -> Option<(f64, [f64; 3])> {
    let q = closest_pt_on_tri(p, t[0], t[1], t[2]);
    let (e0, e1, e2) = (t[1] - t[0], t[2] - t[0], q - t[0]);
    let (d00, d01, d11) = (e0.dot(e0), e0.dot(e1), e1.dot(e1));
    let den = d00 * d11 - d01 * d01;
    if !den.is_finite() || den.abs() <= 1e-300 {
        return None;
    }
    let (d20, d21) = (e2.dot(e0), e2.dot(e1));
    let w1 = ((d11 * d20 - d01 * d21) / den).clamp(0.0, 1.0);
    let w2 = ((d00 * d21 - d01 * d20) / den).clamp(0.0, 1.0 - w1);
    Some(((q - p).len_sq(), [1.0 - w1 - w2, w1, w2]))
}

/// The display sRGB + alpha colors at a triangle's three corners.
pub(crate) type CornerColors = [[f32; 4]; 3];

/// The color at barycentric weights `w` of a triangle with corner colors `c`.
fn mix_corner_colors(w: [f64; 3], c: &CornerColors) -> [f32; 4] {
    let mix = |k: usize| (w[0] * c[0][k] as f64 + w[1] * c[1][k] as f64 + w[2] * c[2][k] as f64) as f32;
    [mix(0), mix(1), mix(2), mix(3)]
}

/// The color at `p` of the triangle of `tris` nearest to it, interpolated from its corner colors.
pub(crate) fn nearest_corner_color<'a>(
    p: Vec3,
    tris: impl IntoIterator<Item = (&'a [Vec3; 3], &'a CornerColors)>,
) -> Option<[f32; 4]> {
    let mut best: Option<(f64, [f32; 4])> = None;
    for (t, c) in tris {
        let Some((d, w)) = closest_barycentric_on_tri(p, t) else { continue };
        if best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, mix_corner_colors(w, c)));
        }
    }
    best.map(|(_, c)| c)
}

/// The corner colors of a mesh, to read the color of its surface nearest to a point: how an
/// operation that rebuilds the faces, such as `decimate()`, carries the colors over.
pub(crate) struct CornerColorField {
    /// Each face triangle.
    tris: Vec<FastTri>,
    /// The corner colors of each triangle in `tris`, when its face has a color per corner.
    colors: Vec<Option<CornerColors>>,
    bvh: SpatialBvh,
}

impl CornerColorField {
    /// `None` when no face of `mesh` has a color per corner.
    pub(crate) fn of(mesh: &PolyMesh) -> Option<Self> {
        let colored = |f: &crate::mesh::Face| !f.colors.is_empty() && f.colors.len() == f.verts.len();
        if !mesh.faces.iter().any(colored) {
            return None;
        }
        let mut tris = Vec::with_capacity(mesh.faces.len() * 2);
        let mut colors = Vec::with_capacity(mesh.faces.len() * 2);
        for (fi, f) in mesh.faces.iter().enumerate() {
            for t in mesh.triangulate_face_corners(fi) {
                let [a, b, c] = t.map(|ci| mesh.verts[f.verts[ci]]);
                tris.push(FastTri { v: [a, b, c], aabb: Aabb { min: a.min(b).min(c), max: a.max(b).max(c) } });
                colors.push(colored(f).then(|| t.map(|ci| f.colors[ci])));
            }
        }
        let bvh = SpatialBvh::build(&tris);
        Some(Self { tris, colors, bvh })
    }

    /// The color at `p`, read on the triangle nearest to `inside` (a point just inside the face
    /// `p` belongs to), or `None` when that triangle has no colors.
    fn color_near(&self, p: Vec3, inside: Vec3) -> Option<[f32; 4]> {
        let ti = self.bvh.nearest_tri(&self.tris, inside)?;
        let (_, w) = closest_barycentric_on_tri(p, &self.tris[ti].v)?;
        Some(mix_corner_colors(w, self.colors[ti].as_ref()?))
    }

    /// Colors every face of `out` from this surface. Each corner takes the color of its nearest
    /// point on the triangle nearest to a point just inside the face, so a corner on a color seam
    /// takes the side its face lies on; a face nearest to faces without colors gets none.
    pub(crate) fn paint(&self, out: &mut PolyMesh) {
        for f in &mut out.faces {
            let inv_n = 1.0 / f.verts.len().max(1) as f64;
            let centroid = f.verts.iter().fold(Vec3::ZERO, |s, &vi| s + out.verts[vi]) * inv_n;
            f.colors.clear();
            for &vi in &f.verts {
                let p = out.verts[vi];
                let Some(c) = self.color_near(p, p + (centroid - p) * 0.01) else {
                    f.colors.clear();
                    break;
                };
                f.colors.push(c);
            }
        }
    }
}

/// Color the faces of `mesh` that have no per-corner colors from its colored faces, when it has
/// both (a boolean tool or an added piece without a bake next to baked faces): each corner takes
/// the color of the nearest colored surface, so a cut wall continues the rim it starts from
/// instead of exporting as white. Returns how many faces it colored.
pub fn fill_missing_corner_colors(mesh: &mut PolyMesh) -> usize {
    let colored = |f: &crate::mesh::Face| !f.colors.is_empty() && f.colors.len() == f.verts.len();
    let missing = mesh.faces.iter().filter(|f| !colored(f)).count();
    if missing == 0 || missing == mesh.faces.len() {
        return 0;
    }
    let mut src = mesh.clone();
    src.faces.retain(colored);
    let Some(field) = CornerColorField::of(&src) else { return 0 };
    for f in mesh.faces.iter_mut().filter(|f| !colored(f)) {
        f.colors = f.verts.iter().map(|&vi| field.color_near(mesh.verts[vi], mesh.verts[vi]).unwrap_or([1.0; 4])).collect();
    }
    missing
}

/// Closest pair of points between segments `(p1, q1)` and `(p2, q2)`.
#[inline]
fn closest_pts_seg_seg(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.len_sq();
    let e = d2.len_sq();
    let f = d2.dot(r);
    let (s, t) = if a <= 1e-14 && e <= 1e-14 {
        (0.0, 0.0)
    } else if a <= 1e-14 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-14 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-14 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (p1 + d1 * s, p2 + d2 * t)
}

/// A transverse segment can pierce the interior of a face with every vertex
/// and edge pair still a positive distance apart. Coplanar contact is already
/// covered by the vertex/face and edge/edge distance tests below.
fn piercing_point(edges: &[Vec3; 3], face: &[Vec3; 3]) -> Option<Vec3> {
    let normal = (face[1] - face[0]).cross(face[2] - face[0]);
    let heights = edges.map(|p| (p - face[0]).dot(normal));
    for i in 0..3 {
        let j = (i + 1) % 3;
        let (a, b) = (heights[i], heights[j]);
        if a == b || a.min(b) > 0.0 || a.max(b) < 0.0 {
            continue;
        }
        let p = edges[i].lerp(edges[j], a / (a - b));
        let inside = (0..3).all(|k| {
            let edge = face[(k + 1) % 3] - face[k];
            edge.cross(p - face[k]).dot(normal) >= 0.0
        });
        if inside {
            return Some(p);
        }
    }
    None
}

#[inline]
fn tri_tri_closest(t1: &[Vec3; 3], t2: &[Vec3; 3]) -> (f64, Vec3, Vec3) {
    let mut best_d2 = f64::INFINITY;
    let mut best_a = t1[0];
    let mut best_b = t2[0];

    // Vertex-to-triangle checks (6)
    for &p in t1 {
        let q = closest_pt_on_tri(p, t2[0], t2[1], t2[2]);
        let d2 = (p - q).len_sq();
        if d2 < best_d2 {
            best_d2 = d2;
            best_a = p;
            best_b = q;
        }
    }
    for &q in t2 {
        let p = closest_pt_on_tri(q, t1[0], t1[1], t1[2]);
        let d2 = (p - q).len_sq();
        if d2 < best_d2 {
            best_d2 = d2;
            best_a = p;
            best_b = q;
        }
    }
    // Edge-to-edge checks (9)
    for i in 0..3 {
        let a0 = t1[i];
        let a1 = t1[(i + 1) % 3];
        for j in 0..3 {
            let b0 = t2[j];
            let b1 = t2[(j + 1) % 3];
            let (p, q) = closest_pts_seg_seg(a0, a1, b0, b1);
            let d2 = (p - q).len_sq();
            if d2 < best_d2 {
                best_d2 = d2;
                best_a = p;
                best_b = q;
            }
        }
    }
    (best_d2, best_a, best_b)
}

fn point_inside_tris(tris: &[FastTri], p: Vec3) -> bool {
    point_inside_triangles(tris.iter().map(|t| t.v), p)
}

pub(crate) fn point_inside_triangles(tris: impl Iterator<Item = [Vec3; 3]>, p: Vec3) -> bool {
    let mut sum = 0.0;
    for [a, b, c] in tris {
        let (a, b, c) = (a - p, b - p, c - p);
        let la = a.len();
        let lb = b.len();
        let lc = c.len();
        let det = a.dot(b.cross(c));
        let denom = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
        sum += 2.0 * det.atan2(denom);
    }
    (sum / (4.0 * PI)).abs() > 0.5
}

/// Compact 4-wide SIMD AABB-BVH for O(log N) closest-surface, point-distance, and overlap queries.
struct SpatialBvh(Bvh4);

impl SpatialBvh {
    fn build(tris: &[FastTri]) -> Self {
        Self(Bvh4::build(
            tris.len(),
            |i| tris[i].aabb,
            |i| tris[i].aabb.min + tris[i].aabb.max,
        ))
    }

    /// Branch-and-bound closest triangle search against `ta`, updating `best` in place.
    /// Returns `true` if exact contact (`d2 == 0.0`) is found.
    fn closest_to_tri(&self, tris_b: &[FastTri], ta: &FastTri, best: &mut (f64, Vec3, Vec3)) -> bool {
        let mut best_d2 = best.0;
        self.0.traverse_closest(&ta.aabb, &mut best_d2, false, |leaf, cur_best_d2| {
            for &bi in leaf {
                let tb = &tris_b[bi as usize];
                let lb = aabb_dist_sq(&ta.aabb, &tb.aabb);
                if lb >= *cur_best_d2 {
                    continue;
                }
                if lb == 0.0 {
                    if let Some(p) =
                        piercing_point(&ta.v, &tb.v).or_else(|| piercing_point(&tb.v, &ta.v))
                    {
                        *best = (0.0, p, p);
                        *cur_best_d2 = 0.0;
                        return true;
                    }
                }
                let cand = tri_tri_closest(&ta.v, &tb.v);
                if cand.0 < *cur_best_d2 {
                    *best = cand;
                    *cur_best_d2 = cand.0;
                    if *cur_best_d2 == 0.0 {
                        return true;
                    }
                }
            }
            false
        })
    }

    fn query_overlap(&self, q: &Aabb, out: &mut Vec<u32>) {
        self.0.query_aabb(q, 0.0, out);
    }

    /// Index of the triangle of `tris` nearest to point `p`.
    fn nearest_tri(&self, tris: &[FastTri], p: Vec3) -> Option<usize> {
        let pbb = Aabb { min: p, max: p };
        let mut best_d2 = f64::INFINITY;
        let mut best = None;
        self.0.traverse_closest(&pbb, &mut best_d2, false, |leaf, cur| {
            for &ti in leaf {
                let t = &tris[ti as usize];
                if aabb_dist_sq(&pbb, &t.aabb) >= *cur {
                    continue;
                }
                let d2 = (closest_pt_on_tri(p, t.v[0], t.v[1], t.v[2]) - p).len_sq();
                if d2 < *cur {
                    *cur = d2;
                    best = Some(ti as usize);
                }
            }
            false
        });
        best
    }

    /// Returns `true` if point `p` is within `<= max_d2` squared distance of any triangle in `tris`.
    fn point_within_dist_sq(&self, tris: &[FastTri], p: Vec3, max_d2: f64) -> bool {
        let pbb = Aabb { min: p, max: p };
        let mut limit = max_d2;
        self.0.traverse_closest(&pbb, &mut limit, true, |leaf, _| {
            for &ti in leaf {
                let t = &tris[ti as usize];
                if aabb_dist_sq(&pbb, &t.aabb) > max_d2 {
                    continue;
                }
                let q = closest_pt_on_tri(p, t.v[0], t.v[1], t.v[2]);
                if (p - q).len_sq() <= max_d2 {
                    return true;
                }
            }
            false
        })
    }
}

fn closest_surfaces_with_bvh(
    a: &[FastTri],
    b: &[FastTri],
    bvh_b: Option<&SpatialBvh>,
    bounds_b: &Aabb,
) -> (f64, Vec3, Vec3) {
    if a.is_empty() || b.is_empty() {
        return (f64::INFINITY, Vec3::ZERO, Vec3::ZERO);
    }
    if let Some(bvh) = bvh_b {
        // Order triangles of `a` by lower-bound distance to `bounds_b` so the tightest bound is found immediately.
        let mut order: Vec<(f64, u32)> = Vec::with_capacity(a.len());
        for (i, ta) in a.iter().enumerate() {
            order.push((aabb_dist_sq(&ta.aabb, bounds_b), i as u32));
        }
        order.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
        let mut best = (f64::INFINITY, Vec3::ZERO, Vec3::ZERO);
        for &(lb, ai) in &order {
            if lb >= best.0 {
                break;
            }
            if bvh.closest_to_tri(b, &a[ai as usize], &mut best) {
                return best;
            }
        }
        return best;
    }
    let mut best = (f64::INFINITY, Vec3::ZERO, Vec3::ZERO);
    for ta in a {
        if aabb_dist_sq(&ta.aabb, bounds_b) >= best.0 {
            continue;
        }
        for tb in b {
            let lower_bound = aabb_dist_sq(&ta.aabb, &tb.aabb);
            if lower_bound >= best.0 {
                continue;
            }
            if lower_bound == 0.0 {
                if let Some(p) = piercing_point(&ta.v, &tb.v).or_else(|| piercing_point(&tb.v, &ta.v)) {
                    return (0.0, p, p);
                }
            }
            let candidate = tri_tri_closest(&ta.v, &tb.v);
            if candidate.0 < best.0 {
                best = candidate;
                if best.0 == 0.0 {
                    return best;
                }
            }
        }
    }
    best
}

/// With disjoint surfaces, containment is constant on each connected component.
/// Sample each used component once, including smaller islands after the first.
fn has_contained_component(mesh: &PolyMesh, other: &[FastTri], bounds: &Aabb) -> bool {
    use crate::invariants::{dsu_find, dsu_union};
    let mut parents: Vec<u32> = (0..mesh.verts.len() as u32).collect();
    for face in &mesh.faces {
        for pair in face.verts.windows(2) {
            dsu_union(&mut parents, pair[0] as u32, pair[1] as u32);
        }
    }
    let mut checked = vec![false; parents.len()];
    for face in &mesh.faces {
        let Some(&vertex) = face.verts.first() else { continue };
        let id = dsu_find(&mut parents, vertex as u32) as usize;
        if !std::mem::replace(&mut checked[id], true) {
            let p = mesh.verts[vertex];
            if bounds.overlaps(&Aabb { min: p, max: p }, 0.0) && point_inside_tris(other, p) {
                return true;
            }
        }
    }
    false
}

/// Minimum surface distance with flush-contact vs. volumetric-intersection detection,
/// consistent with `classify_pair_contact` (`lint`).
pub fn clearance(a: &PolyMesh, b: &PolyMesh) -> ClearanceReport {
    let bba = a.aabb();
    let bbb = b.aabb();
    let gap = [
        (bba.min.x - bbb.max.x).max(bbb.min.x - bba.max.x),
        (bba.min.y - bbb.max.y).max(bbb.min.y - bba.max.y),
        (bba.min.z - bbb.max.z).max(bbb.min.z - bba.max.z),
    ];
    let tris_a = mesh_tris(a);
    let tris_b = mesh_tris(b);
    let bvh_b = if tris_b.len() > 24 && tris_a.len() > 8 {
        Some(SpatialBvh::build(&tris_b))
    } else {
        None
    };
    let (d2, pa, pb) = closest_surfaces_with_bvh(&tris_a, &tris_b, bvh_b.as_ref(), &bbb);
    let scale = bba.size().len().max(bbb.size().len()).max(1e-12);
    let contact_eps = 1e-12 * scale;
    let contact_eps2 = contact_eps * contact_eps;
    let ov_x = bba.max.x.min(bbb.max.x) - bba.min.x.max(bbb.min.x);
    let ov_y = bba.max.y.min(bbb.max.y) - bba.min.y.max(bbb.min.y);
    let ov_z = bba.max.z.min(bbb.max.z) - bba.min.z.max(bbb.min.z);
    let flush_eps = 1e-4 * scale;
    let aabb_strictly_overlaps = ov_x > flush_eps && ov_y > flush_eps && ov_z > flush_eps;
    let contained = d2.is_finite()
        && aabb_strictly_overlaps
        && (has_contained_component(a, &tris_b, &bbb) || has_contained_component(b, &tris_a, &bba));
    let touching = d2 < contact_eps2;

    let (intersecting, flush_contact) = if contained {
        (true, false)
    } else if !touching {
        (false, false)
    } else if !aabb_strictly_overlaps {
        // AABBs overlap by <= 1e-4*scale along at least one axis: flush mating contact.
        (false, true)
    } else {
        let bvh_b_ref = bvh_b.unwrap_or_else(|| SpatialBvh::build(&tris_b));
        let bvh_a = SpatialBvh::build(&tris_a);
        if has_deep_penetration(&tris_a, &tris_b, &bvh_a, &bvh_b_ref, &bba, &bbb, scale) {
            (true, false)
        } else {
            (false, true)
        }
    };

    ClearanceReport {
        min_distance: if intersecting || flush_contact { 0.0 } else { d2.sqrt() },
        intersecting,
        flush_contact,
        closest_a: pa.to_array(),
        closest_b: pb.to_array(),
        aabb_gap: gap,
    }
}

/// Pairwise assembly contact classification for Layer A deterministic critique.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContactKind {
    Intersecting,
    /// Shallow interpenetration within the seat tolerance (a part sunk a little into its mount).
    Seated,
    FlushContact,
    NearGap,
    Disjoint,
}

impl ContactKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Intersecting => "INTERSECTING",
            Self::Seated => "SEATED",
            Self::FlushContact => "CONTACT",
            Self::NearGap => "NEAR_GAP",
            Self::Disjoint => "DISJOINT",
        }
    }
}

/// Pairwise contact entry between two named parts in a scene.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartContact {
    pub a: String,
    pub b: String,
    pub kind: ContactKind,
    /// Separation for `NEAR_GAP`/`DISJOINT`, penetration depth for `SEATED`, else 0.
    pub min_distance: f64,
}

/// Returns an inward-side witness point along an edge of `edges` if that edge strictly pierces
/// the interior of `face` (rejecting coplanar or boundary-edge grazes such as a flush pin in a bore).
fn strict_piercing_witness(edges: &[Vec3; 3], face: &[Vec3; 3], eps: f64, nudge: f64) -> Option<Vec3> {
    let normal = (face[1] - face[0]).cross(face[2] - face[0]);
    let nlen = normal.len();
    if nlen < 1e-14 {
        return None;
    }
    let n_hat = normal * (1.0 / nlen);
    let heights = edges.map(|p| (p - face[0]).dot(n_hat));
    for i in 0..3 {
        let j = (i + 1) % 3;
        let (a, b) = (heights[i], heights[j]);
        if a.min(b) > -eps || a.max(b) < eps {
            continue;
        }
        let p = edges[i].lerp(edges[j], a / (a - b));
        let strictly_inside = (0..3).all(|k| {
            let e = face[(k + 1) % 3] - face[k];
            let elen = e.len();
            elen > 1e-14 && e.cross(p - face[k]).dot(n_hat) > eps * elen
        });
        if strictly_inside {
            // Step from `p` along the piercing segment into the inward (-n_hat) half-space of `face`.
            let inward_end = if a < 0.0 { edges[i] } else { edges[j] };
            let dir = inward_end - p;
            let dlen = dir.len();
            if dlen > 1e-12 {
                let step = nudge.min(0.5 * dlen);
                return Some(p + dir * (step / dlen));
            }
        }
    }
    None
}

fn has_deep_penetration(
    tris_a: &[FastTri],
    tris_b: &[FastTri],
    bvh_a: &SpatialBvh,
    bvh_b: &SpatialBvh,
    bba: &Aabb,
    bbb: &Aabb,
    scale: f64,
) -> bool {
    let eps = (1e-4 * scale).max(1e-9);
    let nudge = (2e-4 * scale).max(1e-7);
    let min_clear_sq = (eps * 0.25) * (eps * 0.25);
    let is_strictly_inside = |p: Vec3, dst: &[FastTri], dst_bvh: &SpatialBvh, dst_bb: &Aabb| -> bool {
        if !dst_bb.overlaps(&Aabb { min: p, max: p }, 0.0) || !point_inside_tris(dst, p) {
            return false;
        }
        !dst_bvh.point_within_dist_sq(dst, p, min_clear_sq)
    };

    // 1. BVH-accelerated overlap: only test triangle pairs whose AABBs actually touch.
    let mut cands: Vec<u32> = Vec::with_capacity(32);
    for ta in tris_a {
        if aabb_dist_sq(&ta.aabb, bbb) > 0.0 {
            continue;
        }
        bvh_b.query_overlap(&ta.aabb, &mut cands);
        for &bi in &cands {
            let tb = &tris_b[bi as usize];
            if aabb_dist_sq(&ta.aabb, &tb.aabb) > 0.0 {
                continue;
            }
            if let Some(q) = strict_piercing_witness(&ta.v, &tb.v, eps, nudge) {
                if is_strictly_inside(q, tris_b, bvh_b, bbb) {
                    return true;
                }
            }
            if let Some(q) = strict_piercing_witness(&tb.v, &ta.v, eps, nudge) {
                if is_strictly_inside(q, tris_a, bvh_a, bba) {
                    return true;
                }
            }
        }
    }
    // 2. Check whether any inward-nudged face centroid of A is strictly inside B (catches full containment).
    let check_centroids = |src: &[FastTri], dst: &[FastTri], dst_bvh: &SpatialBvh, dst_bb: &Aabb| -> bool {
        for t in src {
            if aabb_dist_sq(&t.aabb, dst_bb) > 0.0 {
                continue;
            }
            let c = (t.v[0] + t.v[1] + t.v[2]) * (1.0 / 3.0);
            let n = (t.v[1] - t.v[0]).cross(t.v[2] - t.v[0]);
            let nl = n.len();
            if nl < 1e-14 {
                continue;
            }
            let p_in = c - n * (nudge / nl);
            if is_strictly_inside(p_in, dst, dst_bvh, dst_bb) {
                return true;
            }
        }
        false
    };
    check_centroids(tris_a, tris_b, bvh_b, bbb) || check_centroids(tris_b, tris_a, bvh_a, bba)
}

/// Classify pairwise contact between `a` and `b` using scale-invariant grazing ratio
/// (`0 < min_dist < grazing_ratio * pair_diag`, or an absolute `abs_tolerance` in model units)
/// and deep-penetration vs flush-contact disambiguation.
pub fn classify_contact(
    a: &PolyMesh,
    b: &PolyMesh,
    grazing_ratio: f64,
    abs_tolerance: Option<f64>,
) -> (ContactKind, f64) {
    let bba = a.aabb();
    let bbb = b.aabb();
    if !bba.is_valid() || !bbb.is_valid() {
        return (ContactKind::Disjoint, f64::INFINITY);
    }
    let mut union_bb = bba;
    union_bb.include(bbb.min);
    union_bb.include(bbb.max);
    let scale = union_bb.size().len().max(1e-9);
    let grazing_max = abs_tolerance.map_or(grazing_ratio * scale, |t| t.max(1e-12));

    // Fast AABB lower bound reject
    let bb_d2 = aabb_dist_sq(&bba, &bbb);
    if bb_d2 > grazing_max * grazing_max {
        return (ContactKind::Disjoint, bb_d2.sqrt());
    }

    // Build triangles and BVH once and reuse across clearance + deep-penetration checks
    let tris_a = mesh_tris(a);
    let tris_b = mesh_tris(b);
    let bvh_b = if tris_b.len() > 24 && tris_a.len() > 8 {
        Some(SpatialBvh::build(&tris_b))
    } else {
        None
    };
    let (d2, _, _) = closest_surfaces_with_bvh(&tris_a, &tris_b, bvh_b.as_ref(), &bbb);
    let cscale = bba.size().len().max(bbb.size().len()).max(1e-12);
    let contact_eps = (1e-5 * cscale).min(1e-5);
    let intersecting = d2 < contact_eps * contact_eps
        || (d2.is_finite()
            && bba.overlaps(&bbb, 0.0)
            && (has_contained_component(a, &tris_b, &bbb) || has_contained_component(b, &tris_a, &bba)));

    if !intersecting {
        let min_dist = d2.sqrt();
        if min_dist > 0.0 && min_dist < grazing_max {
            return (ContactKind::NearGap, min_dist);
        }
        return (ContactKind::Disjoint, min_dist);
    }

    // Disambiguate flush mating contact vs volumetric interpenetration:
    // if AABBs overlap by <= 1e-4*scale along any axis, the parts only touch along a plane.
    let ov_x = bba.max.x.min(bbb.max.x) - bba.min.x.max(bbb.min.x);
    let ov_y = bba.max.y.min(bbb.max.y) - bba.min.y.max(bbb.min.y);
    let ov_z = bba.max.z.min(bbb.max.z) - bba.min.z.max(bbb.min.z);
    let flush_eps = 1e-4 * scale;
    if ov_x <= flush_eps || ov_y <= flush_eps || ov_z <= flush_eps {
        return (ContactKind::FlushContact, 0.0);
    }

    let bvh_b_ref = bvh_b.unwrap_or_else(|| SpatialBvh::build(&tris_b));
    let bvh_a = SpatialBvh::build(&tris_a);
    if has_deep_penetration(&tris_a, &tris_b, &bvh_a, &bvh_b_ref, &bba, &bbb, scale) {
        (ContactKind::Intersecting, 0.0)
    } else {
        (ContactKind::FlushContact, 0.0)
    }
}

/// Overlap box of two AABBs (empty-ish with negative extents when they do not overlap).
pub fn aabb_overlap(a: &Aabb, b: &Aabb) -> Aabb {
    Aabb {
        min: Vec3::new(a.min.x.max(b.min.x), a.min.y.max(b.min.y), a.min.z.max(b.min.z)),
        max: Vec3::new(a.max.x.min(b.max.x), a.max.y.min(b.max.y), a.max.z.min(b.max.z)),
    }
}

/// Penetration depth of an interpenetrating pair if it is at most `seat_tol`, else `None`.
///
/// Cheap heuristic, conservative (when unsure it stays `None` = real intersection):
/// - Buried vertices: depth is the largest distance from a vertex of either mesh that lies inside
///   the other mesh to that other mesh's surface. A keypad sunk 2 mm into a door buries its back
///   face 2 mm; a rod rammed into a block buries its tip deep and stays an intersection.
/// - No buried vertex (edge-only crossing, e.g. two crossed bars): fall back to the thinnest
///   extent of the two AABBs' overlap, which bounds such a crossing.
pub fn seated_depth(a: &PolyMesh, b: &PolyMesh, seat_tol: f64) -> Option<f64> {
    if seat_tol.is_nan() || seat_tol <= 0.0 {
        return None;
    }
    let (bba, bbb) = (a.aabb(), b.aabb());
    let tris_a = mesh_tris(a);
    let tris_b = mesh_tris(b);
    let mut deepest: f64 = 0.0;
    for (src, dst, dst_bb) in [(a, &tris_b, &bbb), (b, &tris_a, &bba)] {
        let probes: Vec<Vec3> = src
            .verts
            .iter()
            .copied()
            .filter(|&p| dst_bb.overlaps(&Aabb { min: p, max: p }, 0.0))
            .collect();
        // shortcut: winding-number inside test is O(tris) per vertex; past this budget keep the
        // pair as PART_INTERSECTION instead of stalling lint. Upgrade to a BVH ray parity test if
        // big seated parts show up.
        if probes.len().saturating_mul(dst.len()) > 50_000_000 {
            return None;
        }
        // Deepest first: the first vertex that is inside settles it, so few need the costly inside test.
        let bvh = SpatialBvh::build(dst);
        let mut by_depth: Vec<(f64, Vec3)> = probes
            .into_iter()
            .filter_map(|p| {
                let t = &dst[bvh.nearest_tri(dst, p)?];
                Some(((closest_pt_on_tri(p, t.v[0], t.v[1], t.v[2]) - p).len(), p))
            })
            .filter(|&(d, _)| d > deepest)
            .collect();
        by_depth.sort_by(|a, b| b.0.total_cmp(&a.0));
        if let Some(&(d, _)) = by_depth.iter().find(|&&(_, p)| point_inside_tris(dst, p)) {
            if d > seat_tol {
                return None;
            }
            deepest = d;
        }
    }
    if deepest > 0.0 {
        return Some(deepest);
    }
    let ov = aabb_overlap(&bba, &bbb).size();
    let slab = ov.x.min(ov.y).min(ov.z).max(0.0);
    (slab <= seat_tol).then_some(slab)
}

/// Rotation, then shift: the pose of a rigid part.
pub(crate) type Pose = ([[f64; 3]; 3], Vec3);

/// The pose `b` as `a` sees it.
pub(crate) fn seen_from(a: &Pose, b: &Pose) -> Pose {
    let back = transposed(&a.0);
    (crate::instancing::mat3_mul(&back, &b.0), (b.1 - a.1).mul_mat3(&back))
}

fn transposed(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [0, 1, 2].map(|i| [m[0][i], m[1][i], m[2][i]])
}

fn placed(p: Vec3, pose: &Pose) -> Vec3 {
    p.mul_mat3(&pose.0) + pose.1
}

/// A rigid part prepared for many queries against other parts in other poses.
pub(crate) struct Solid {
    verts: Vec<Vec3>,
    edges: Vec<(usize, usize)>,
    corners: Vec<[usize; 3]>,
    tris: Vec<FastTri>,
    bvh: SpatialBvh,
    pub bb: Aabb,
    /// Mean wall: exact for a thin sheet, a third of the size of a cube.
    pub wall: f64,
}

impl Solid {
    pub fn new(mesh: &PolyMesh) -> Self {
        let mut edges: Vec<(usize, usize)> = mesh
            .faces
            .iter()
            .flat_map(|f| f.verts.iter().zip(f.verts.iter().cycle().skip(1)).map(|(&a, &b)| (a.min(b), a.max(b))))
            .collect();
        edges.sort_unstable();
        edges.dedup();
        let corners: Vec<[usize; 3]> = (0..mesh.faces.len()).flat_map(|f| mesh.triangulate_face(f)).collect();
        let tris = mesh_tris(mesh);
        let (volume, area) = tris.iter().fold((0.0, 0.0), |(v, s), FastTri { v: [a, b, c], .. }| {
            (v + a.dot(b.cross(*c)) / 6.0, s + (*b - *a).cross(*c - *a).len() / 2.0)
        });
        Self { verts: mesh.verts.clone(), edges, corners, bvh: SpatialBvh::build(&tris), tris, bb: mesh.aabb(), wall: 2.0 * volume.abs() / area }
    }

    /// Whether `other` can touch this part during a time step: 0 if not, else how far the parts of
    /// it that can touch move at most in half the step. `mid` and `ends` are its poses halfway and
    /// at both ends, as seen from this part.
    pub fn reach(&self, other: &Self, mid: &Pose, ends: [&Pose; 2]) -> f64 {
        // The path is a little longer than the straight line, which the poses give.
        let moved = |v: Vec3| {
            let p = placed(v, mid);
            (p, 1.02 * ends.map(|e| (placed(v, e) - p).len()).into_iter().fold(0.0, f64::max))
        };
        let (mut bb, mut far) = (Aabb::empty(), 0.0_f64);
        for i in 0..8 {
            let pick = |bit: usize, a: f64, b: f64| if i & bit == 0 { a } else { b };
            let (a, b) = (other.bb.min, other.bb.max);
            let (p, r) = moved(Vec3::new(pick(1, a.x, b.x), pick(2, a.y, b.y), pick(4, a.z, b.z)));
            bb.include(p);
            far = far.max(r);
        }
        if aabb_dist_sq(&bb, &self.bb) >= far * far {
            return 0.0;
        }
        let verts: Vec<(Vec3, f64)> = other.verts.iter().map(|&v| moved(v)).collect();
        let mut out = 0.0_f64;
        for t in &other.corners {
            let [(a, ra), (b, rb), (c, rc)] = t.map(|i| verts[i]);
            let r = ra.max(rb).max(rc);
            let tri = FastTri { v: [a, b, c], aabb: Aabb { min: a.min(b).min(c), max: a.max(b).max(c) } };
            if r > out && aabb_dist_sq(&tri.aabb, &self.bb) < r * r {
                let mut best = (r * r, Vec3::ZERO, Vec3::ZERO);
                self.bvh.closest_to_tri(&self.tris, &tri, &mut best);
                if best.0 < r * r {
                    out = r;
                }
            }
        }
        out
    }

    /// How deep the two parts are in each other: the largest distance to the nearest surface of the
    /// other part, over the corners, edges and faces inside it. Depths under `floor` count as 0.
    /// `nested`: also look where no edge crosses a surface, as with a pin buried in a block.
    pub fn depth(&self, other: &Self, pose: &Pose, floor: f64, nested: bool) -> f64 {
        let back = seen_from(pose, &([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], Vec3::ZERO));
        let (mut deepest, mut cuts) = (0.0, Vec::new());
        for (dst, src, pose) in [(self, other, pose), (other, self, &back)] {
            let mut look = |p: Vec3| {
                if dst.contains(p) {
                    if let Some(t) = dst.bvh.nearest_tri(&dst.tris, p).map(|i| dst.tris[i].v) {
                        deepest = f64::max(deepest, (closest_pt_on_tri(p, t[0], t[1], t[2]) - p).len());
                    }
                }
            };
            let verts: Vec<Vec3> = src.verts.iter().map(|&v| placed(v, pose)).collect();
            // Ends of the edges that cross a surface, and the edges that do not.
            let (mut near, mut whole) = (vec![nested; verts.len()], Vec::new());
            for &(i, j) in &src.edges {
                let (p, q) = (verts[i], verts[j]);
                let bb = Aabb { min: p.min(q), max: p.max(q) };
                if !dst.bb.overlaps(&bb, 0.0) {
                    continue;
                }
                let (len, dir) = ((q - p).len(), (q - p).normalized());
                cuts.clear();
                dst.bvh.0.for_each_aabb_overlap(&bb, 0.0, |leaf| {
                    cuts.extend(leaf.iter().filter_map(|&t| dst.crossing(t, p, dir)).map(|(t, _)| t).filter(|t| *t < len));
                });
                if cuts.is_empty() {
                    whole.push((i, j));
                    continue;
                }
                (near[i], near[j]) = (true, true);
                cuts.extend([0.0, len]);
                cuts.sort_by(f64::total_cmp);
                cuts.windows(2).for_each(|w| look(p + dir * (0.5 * (w[0] + w[1]))));
            }
            // Whatever else is inside hangs on them by edges that cross nothing.
            let mut inside: Vec<bool> = near.iter().zip(&verts).map(|(n, p)| *n && dst.contains(*p)).collect();
            let mut grown = true;
            while std::mem::take(&mut grown) {
                for &(i, j) in &whole {
                    if inside[i] != inside[j] {
                        (inside[i], inside[j], grown) = (true, true, true);
                    }
                }
            }
            verts.iter().zip(&inside).filter(|(_, i)| **i).for_each(|(p, _)| look(*p));
            // Parts of one profile meet edge on edge: only their faces are inside then.
            for t in src.corners.iter().filter(|t| t.iter().any(|&i| near[i] || inside[i])) {
                look((verts[t[0]] + verts[t[1]] + verts[t[2]]) * (1.0 / 3.0));
            }
        }
        if deepest < floor { 0.0 } else { deepest }
    }

    /// Winding number by signed crossings, so overlapping shells of one part count as solid.
    fn contains(&self, p: Vec3) -> bool {
        // No modelled edge or face is likely to line up with this direction.
        const DIR: Vec3 = Vec3::new(0.539_167_22, 0.267_262_90, 0.798_667_17);
        let (mut winding, mut endless) = (0, f64::INFINITY);
        if self.bb.overlaps(&Aabb { min: p, max: p }, 0.0) {
            self.bvh.0.traverse_ray_ordered(p, DIR, 1e-9, &mut endless, |leaf, _| {
                winding += leaf.iter().filter_map(|&t| self.crossing(t, p, DIR)).map(|(_, side)| side).sum::<i32>();
            });
        }
        winding != 0
    }

    /// Where the line from `o` along unit `dir` crosses a triangle ahead: the distance, and 1 on the
    /// way out of the part or -1 on the way in (Moller-Trumbore).
    fn crossing(&self, tri: u32, o: Vec3, dir: Vec3) -> Option<(f64, i32)> {
        let [a, b, c] = self.tris[tri as usize].v;
        let (e1, e2, s) = (b - a, c - a, o - a);
        let p = dir.cross(e2);
        let det = e1.dot(p);
        let (u, q) = (s.dot(p) / det, s.cross(e1));
        let (v, t) = (dir.dot(q) / det, e2.dot(q) / det);
        (det.abs() > 1e-18 && u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > 0.0).then_some((t, if det < 0.0 { 1 } else { -1 }))
    }
}

/// Exact 2D horizontal cross-section query at elevation `Z = z`.
pub fn section_z(mesh: &PolyMesh, z: f64) -> SectionReport {
    // Use exact half-open [z, +inf) vertex classification so horizontal faces at exact z
    // do not double-count cross-section edges.
    let mesh_bb = mesh.aabb();
    let mesh_scale = if mesh_bb.is_valid() {
        (mesh_bb.max.x - mesh_bb.min.x)
            .hypot(mesh_bb.max.y - mesh_bb.min.y)
            .max(1e-12)
    } else {
        1.0
    };
    let min_seg_len = (mesh_scale * 1e-9).max(f64::EPSILON * 1e3);
    let mut segs: Vec<((f64, f64), (f64, f64))> = Vec::new();
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for fi in 0..mesh.faces.len() {
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            let v = [mesh.verts[ia], mesh.verts[ib], mesh.verts[ic]];
            let d = [v[0].z - z, v[1].z - z, v[2].z - z];
            // Strictly above (>= 0) vs strictly below (< 0)
            let above = [d[0] >= 0.0, d[1] >= 0.0, d[2] >= 0.0];
            let cnt = above.iter().filter(|&&b| b).count();
            if cnt == 0 || cnt == 3 {
                continue;
            }
            let mut pts: [(f64, f64); 2] = [(0.0, 0.0); 2];
            let mut k = 0;
            for i in 0..3 {
                let j = (i + 1) % 3;
                if above[i] != above[j] {
                    let t = d[i] / (d[i] - d[j]);
                    let p = v[i].lerp(v[j], t);
                    if k < 2 {
                        pts[k] = (p.x, p.y);
                        k += 1;
                    }
                }
            }
            if k == 2 {
                let len = (pts[1].0 - pts[0].0).hypot(pts[1].1 - pts[0].1);
                if len > min_seg_len {
                    // Orient segment so interior of solid is to the LEFT (CCW outer, CW hole)
                    let n = (v[1] - v[0]).cross(v[2] - v[0]);
                    let seg_dx = pts[1].0 - pts[0].0;
                    let seg_dy = pts[1].1 - pts[0].1;
                    // Outward 2D normal of CCW segment (dx, dy) is (dy, -dx)
                    let oriented = if seg_dy * n.x - seg_dx * n.y >= 0.0 {
                        (pts[0], pts[1])
                    } else {
                        (pts[1], pts[0])
                    };
                    for &(x, y) in &[oriented.0, oriented.1] {
                        min_x = min_x.min(x);
                        min_y = min_y.min(y);
                        max_x = max_x.max(x);
                        max_y = max_y.max(y);
                    }
                    segs.push(oriented);
                }
            }
        }
    }

    if segs.is_empty() {
        return SectionReport {
            z,
            area: 0.0,
            perimeter: 0.0,
            loops: 0,
            bbox_min: [0.0, 0.0],
            bbox_max: [0.0, 0.0],
            size: [0.0, 0.0],
        };
    }

    let mut area2 = 0.0f64;
    let mut perimeter = 0.0f64;
    for &(a, b) in &segs {
        area2 += a.0 * b.1 - b.0 * a.1;
        perimeter += (b.0 - a.0).hypot(b.1 - a.1);
    }

    // Count connected closed loops via endpoint adjacency
    let diag = (max_x - min_x).hypot(max_y - min_y).max(mesh_scale);
    let min_len = segs
        .iter()
        .map(|&(a, b)| (b.0 - a.0).hypot(b.1 - a.1))
        .fold(f64::INFINITY, f64::min);
    let close_tol = (diag * 1e-5).min(min_len * 0.25).max(diag * 1e-9);
    let tol2 = close_tol * close_tol;
    let match_tol = (diag * 1e-4).max(close_tol * 4.0);
    let match_tol2 = match_tol * match_tol;

    let mut used = vec![false; segs.len()];
    let mut loops = 0usize;
    for start in 0..segs.len() {
        if used[start] {
            continue;
        }
        loops += 1;
        used[start] = true;
        let mut cur = segs[start].1;
        let origin = segs[start].0;
        let mut steps = 1usize;
        for _ in 0..segs.len() {
            if steps >= 2 && (cur.0 - origin.0).powi(2) + (cur.1 - origin.1).powi(2) < tol2 {
                break;
            }
            let mut next_idx = None;
            let mut best_d2 = match_tol2;
            for j in 0..segs.len() {
                if used[j] {
                    continue;
                }
                let d2 = (segs[j].0 .0 - cur.0).powi(2) + (segs[j].0 .1 - cur.1).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    next_idx = Some(j);
                }
            }
            if let Some(ni) = next_idx {
                used[ni] = true;
                cur = segs[ni].1;
                steps += 1;
            } else {
                break;
            }
        }
    }

    SectionReport {
        z,
        area: 0.5 * area2.abs(),
        perimeter,
        loops,
        bbox_min: [min_x, min_y],
        bbox_max: [max_x, max_y],
        size: [max_x - min_x, max_y - min_y],
    }
}

/// Align `mesh`'s `min`, `center`, or `max` coordinate along `axis` ('x'|'y'|'z') to `target`.
pub fn align_mesh(mesh: &mut PolyMesh, axis: char, mode: &str, target: f64) -> Result<(), String> {
    let bb = mesh.aabb();
    if !bb.is_valid() {
        return Ok(());
    }
    let (mn, mx) = match axis.to_ascii_lowercase() {
        'x' => (bb.min.x, bb.max.x),
        'y' => (bb.min.y, bb.max.y),
        'z' => (bb.min.z, bb.max.z),
        _ => return Err(format!("invalid align axis '{axis}' (use x, y, z)")),
    };
    let cur = match mode.to_lowercase().as_str() {
        "min" | "bottom" | "left" | "front" | "lo" => mn,
        "max" | "top" | "right" | "back" | "hi" => mx,
        "center" | "mid" | "middle" => 0.5 * (mn + mx),
        _ => return Err(format!("invalid align mode '{mode}' (use min, center, max)")),
    };
    let delta = target - cur;
    match axis.to_ascii_lowercase() {
        'x' => mesh.translate(Vec3::new(delta, 0.0, 0.0)),
        'y' => mesh.translate(Vec3::new(0.0, delta, 0.0)),
        _ => mesh.translate(Vec3::new(0.0, 0.0, delta)),
    }
    Ok(())
}

/// Place `mesh` directly on top of `base` (`mesh.min.z = base.max.z + gap`).
pub fn place_on_mesh(mesh: &mut PolyMesh, base: &PolyMesh, gap: f64) {
    let bb_base = base.aabb();
    let bb_m = mesh.aabb();
    if bb_base.is_valid() && bb_m.is_valid() {
        mesh.translate(Vec3::new(0.0, 0.0, (bb_base.max.z + gap) - bb_m.min.z));
    }
}

/// What [`conform_mesh`] did: vertices moved, how many fell back to the nearest surface point
/// because their projection ray missed the target, and the largest move.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConformStats {
    pub verts: usize,
    pub missed: usize,
    pub max_move: f64,
}

/// Barycentric weights of `p` (on or near triangle `a b c`).
fn bary(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (f64, f64, f64) {
    let (v0, v1, v2) = (b - a, c - a, p - a);
    let (d00, d01, d11) = (v0.dot(v0), v0.dot(v1), v1.dot(v1));
    let (d20, d21) = (v2.dot(v0), v2.dot(v1));
    let den = d00 * d11 - d01 * d01;
    if den.abs() < 1e-30 {
        return (1.0, 0.0, 0.0);
    }
    let v = (d11 * d20 - d01 * d21) / den;
    let w = (d00 * d21 - d01 * d20) / den;
    (1.0 - v - w, v, w)
}

/// Shrinkwrap `mesh` onto `target`'s surface, keeping its thickness: the side of `mesh` facing the
/// target (most advanced along the projection direction `d`) lands `offset` off the surface, and a
/// vertex `h` behind that side ends `offset + h` out along the target's shading normal (smoothed
/// across edges under 60 degrees). With `dir`, each vertex's column is projected along `dir` (first surface hit; a miss
/// falls back to the nearest point); without it `d` points from `mesh`'s centre to the nearest
/// target point and every column goes to its nearest surface point (wraps round blobs better).
/// `max_edge > 0` first cuts the part every `max_edge` across `d` so flat plates can bend. The target's winding must be
/// outward (closed solids are) for the nearest mode; the ray mode faces normals against `dir`.
pub fn conform_mesh(
    mesh: &PolyMesh,
    target: &PolyMesh,
    dir: Option<Vec3>,
    offset: f64,
    max_edge: f64,
    op_id: u32,
) -> Result<(PolyMesh, ConformStats), String> {
    if mesh.faces.is_empty() || target.faces.is_empty() {
        return Err("conform: empty mesh or target".into());
    }
    // Shading normals smoothed across edges under 60 degrees: a cylinder's side stays round while
    // its rim does not lean the plates toward the caps.
    let mut shaded = target.clone();
    shaded.smooth_angle_deg = Some(60.0);
    let (corner_n, offsets) = shaded.compute_corner_normals_flat();
    let mut tris = Vec::with_capacity(target.faces.len() * 2);
    let mut tri_n: Vec<[Vec3; 3]> = Vec::with_capacity(target.faces.len() * 2);
    for fi in 0..target.faces.len() {
        for cs in target.triangulate_face_corners(fi) {
            let v = cs.map(|c| target.verts[target.faces[fi].verts[c]]);
            tri_n.push(cs.map(|c| corner_n[offsets[fi] + c]));
            tris.push(FastTri { v, aabb: Aabb { min: v[0].min(v[1]).min(v[2]), max: v[0].max(v[1]).max(v[2]) } });
        }
    }
    let bvh = SpatialBvh::build(&tris);
    let normal_at = |ti: usize, p: Vec3| {
        let [a, b, c] = tris[ti].v;
        let (u, v, w) = bary(p, a, b, c);
        let [na, nb, nc] = tri_n[ti];
        let n = na * u + nb * v + nc * w;
        if n.len_sq() > 1e-30 { n.normalized() } else { (b - a).cross(c - a).normalized() }
    };
    let nearest = |p: Vec3| {
        let ti = bvh.nearest_tri(&tris, p)?;
        let t = &tris[ti];
        Some((ti, closest_pt_on_tri(p, t.v[0], t.v[1], t.v[2])))
    };
    let bb = mesh.aabb();
    let d = match dir {
        Some(d) if d.len_sq() > 1e-18 => d.normalized(),
        Some(_) => return Err("conform: dir must be a non-zero vector".into()),
        None => {
            let c = bb.center();
            let (_, q) = nearest(c).ok_or("conform: target has no triangles")?;
            let to = q - c;
            if to.len_sq() < 1e-18 {
                return Err("conform: the part's centre is on the target surface; give dir=".into());
            }
            // A centre inside the target is pushed out through the nearest surface.
            if point_inside_tris(&tris, c) { -to.normalized() } else { to.normalized() }
        }
    };
    let mut out = if max_edge > 0.0 {
        crate::deform::cut_across_dir(mesh, d, max_edge, op_id)
    } else {
        mesh.clone()
    };
    let reach = bb.size().len() + target.aabb().size().len() + (bb.center() - target.aabb().center()).len();
    let front = out.verts.iter().map(|v| v.dot(d)).fold(f64::NEG_INFINITY, f64::max);
    let mut stats = ConformStats { verts: out.verts.len(), ..Default::default() };
    // First surface hit of the ray from `o` along unit `dir` (Moller-Trumbore).
    let cast = |o: Vec3, dir: Vec3| {
        let mut best = 4.0 * reach;
        let mut hit = None;
        bvh.0.traverse_ray_ordered(o, dir, 1e-9, &mut best, |leaf, best| {
            for &ti in leaf {
                let [a, b, c] = tris[ti as usize].v;
                let (e1, e2) = (b - a, c - a);
                let p = dir.cross(e2);
                let det = e1.dot(p);
                if det.abs() < 1e-18 {
                    continue;
                }
                let s = o - a;
                let u = s.dot(p) / det;
                let q = s.cross(e1);
                let w = dir.dot(q) / det;
                let t = e2.dot(q) / det;
                // A little slack so a ray down a shared edge cannot slip between its two triangles.
                const E: f64 = 1e-9;
                if u >= -E && w >= -E && u + w <= 1.0 + E && t > 0.0 && t < *best {
                    *best = t;
                    hit = Some((ti as usize, o + dir * t));
                }
            }
        });
        hit
    };
    for v in &mut out.verts {
        let h = front - v.dot(d);
        let base = *v + d * h;
        let (s, n) = if dir.is_some() {
            let Some((ti, s)) = cast(base - d * reach, d).or_else(|| {
                stats.missed += 1;
                nearest(base)
            }) else {
                continue;
            };
            let n = normal_at(ti, s);
            (s, if n.dot(d) > 0.0 { -n } else { n })
        } else {
            // The nearest point alone would pile whole regions onto the target's edges and corners;
            // re-cast along its smooth normal instead, which turns continuously over the surface.
            let Some((ti, s)) = nearest(base) else { continue };
            let n = normal_at(ti, s);
            // shortcut: on a concave target the re-cast may land on a nearer lobe; give dir= there.
            match cast(base + n * reach, -n) {
                Some((t2, s2)) if (s2 - s).len() <= (base - s).len() + 1e-9 * reach => (s2, normal_at(t2, s2)),
                _ => (s, n),
            }
        };
        let nv = s + n * (offset + h);
        stats.max_move = stats.max_move.max((nv - *v).len());
        *v = nv;
    }
    out.ensure_outward_winding();
    Ok((out, stats))
}

#[cfg(test)]
mod conform_tests {
    use super::*;
    use crate::primitives::{make_box, make_cylinder};

    /// A thin flat plate laid on a cylinder's side ends at radius r + offset (bottom) and
    /// r + offset + t (top) everywhere, and keeps its triangle count apart from the refinement.
    #[test]
    fn plate_hugs_cylinder() {
        let r = 1.0;
        let cyl = make_cylinder(r, 2.0, 64, 1);
        let mut plate = make_box(0.04, 1.0, 0.6, 2);
        plate.translate(Vec3::new(1.3, 0.0, 0.0)); // floats off the +x side
        for dir in [Some(Vec3::new(-1.0, 0.0, 0.0)), None] {
            let (out, st) = conform_mesh(&plate, &cyl, dir, 0.01, 0.1, 3).unwrap();
            assert_eq!(st.missed, 0);
            let (si, at) = crate::boolean::check_self_intersections_with_witness(
                &out,
                crate::boolean::SELF_INTERSECTION_BUDGET,
            );
            assert_eq!(si, crate::boolean::OverlapCheck::Clear, "{dir:?} folds near {at:?}");
            for v in &out.verts {
                let rad = (v.x * v.x + v.y * v.y).sqrt();
                assert!(rad > r + 0.008 && rad < r + 0.01 + 0.04 + 2e-3, "{dir:?} rad {rad}");
            }
            // bent: plate edges at y=+-0.5 sit further toward -x than the middle
            let min_x = out.verts.iter().map(|v| v.x).fold(f64::INFINITY, f64::min);
            assert!(min_x < 0.96, "{min_x}"); // flat: 1.28
        }
    }
}
