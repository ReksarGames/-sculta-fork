//! Scene-aware per-corner bakes into `Face::colors` (glTF `COLOR_0`):
//! - [`bake_ao`]: ray-traced ambient occlusion into RGB (every placed mesh occludes every other).
//! - [`bake_wear`]: edge-wear / cavity mask into alpha (convex edges -> 1, cavities -> 0, flat 0.5).
//!
//! Both are deterministic (fixed Hammersley directions, per-vertex shift from a hash of the vertex
//! position) and independent of thread count.

use crate::bvh4::Bvh4;
use crate::export::{linear_to_srgb, srgb_to_linear};
use crate::math::{Aabb, Vec3};
use crate::mesh::PolyMesh;
use std::collections::HashMap;

/// Ray-traced ambient-occlusion parameters.
#[derive(Debug, Clone, Copy)]
pub struct AoParams {
    /// Cosine-weighted rays per unique corner (vertex + normal).
    pub samples: u32,
    /// Max occluder distance in model units; hits fade linearly to 0 at this range.
    pub dist: f64,
    /// 0 = no darkening, 1 = full occlusion goes black.
    pub strength: f32,
    /// Adaptive refinement before the bake (per-vertex AO interpolates into wedges across big
    /// faces): split triangles whose edges are longer than this, model units. 0 = off.
    pub max_edge: f64,
    /// Split a long edge only where AO varies more than this along it or across its faces
    /// (endpoint difference, midpoint or face-centre deviation). 0 = split every long edge.
    pub tol: f32,
    /// Most triangles the refinement may add over all targets.
    pub budget: usize,
    /// Faces of a see-through material (alpha below 1, or transmission) cast no occlusion.
    pub see_through: bool,
}

impl Default for AoParams {
    fn default() -> Self {
        Self {
            samples: 32,
            dist: 0.25,
            strength: 1.0,
            max_edge: 0.0,
            tol: 0.04,
            budget: 50_000,
            see_through: false,
        }
    }
}

/// Edge-wear / cavity mask parameters.
#[derive(Debug, Clone, Copy)]
pub struct WearParams {
    /// Gain on the topological convexity (mean of sin(angle below tangent plane) to edge neighbours).
    pub edge: f32,
    /// Ray range for cross-part cavities (seams, contact grooves), model units; 0 disables rays.
    pub cavity: f64,
    /// Rays per corner for the cavity term.
    pub samples: u32,
    /// Wear/dirt band width, model units. Per-vertex values spread over whole faces, so a face
    /// thicker than this (2·area/perimeter) gets its mask pulled toward neutral 0.5.
    pub width: f64,
    /// Debug view: write the mask into RGB (grey) and alpha = 1, for previews only.
    pub show: bool,
}

impl Default for WearParams {
    fn default() -> Self {
        Self {
            edge: 3.0,
            cavity: 0.02,
            samples: 16,
            width: 0.02,
            show: false,
        }
    }
}

struct Tri {
    a: Vec3,
    e1: Vec3,
    e2: Vec3,
}

/// Triangle soup + BVH over every occluder mesh (world space).
pub(crate) struct Occluders {
    tris: Vec<Tri>,
    bvh: Bvh4,
    eps: f64,
}

impl Occluders {
    /// One set of occluders per number in `sets` (one entry a mesh, targets first; empty = all in
    /// set 0): meshes of different sets move apart in a clip, so they do not shade each other.
    pub(crate) fn by_set(targets: &[PolyMesh], others: &[&PolyMesh], sets: &[usize], see_through: bool) -> Vec<Self> {
        let all: Vec<&PolyMesh> = targets.iter().chain(others.iter().copied()).collect();
        (0..=sets.iter().copied().max().unwrap_or(0))
            .map(|set| {
                let own: Vec<&PolyMesh> = (0..all.len()).filter(|&i| set_of(sets, i) == set).map(|i| all[i]).collect();
                Self::new(&own, see_through)
            })
            .collect()
    }

    fn new(meshes: &[&PolyMesh], see_through: bool) -> Self {
        let mut tris = Vec::new();
        let mut bb = Aabb::empty();
        for m in meshes {
            for fi in 0..m.faces.len() {
                let mat = m.materials.get(usize::from(m.faces[fi].mat_id));
                if see_through && mat.is_some_and(|m| m.color[3] < 1.0 || m.transmission > 0.0) {
                    continue;
                }
                let fv = &m.faces[fi].verts;
                for t in m.triangulate_face_corners(fi) {
                    let (a, b, c) = (m.verts[fv[t[0]]], m.verts[fv[t[1]]], m.verts[fv[t[2]]]);
                    bb.include(a);
                    bb.include(b);
                    bb.include(c);
                    tris.push(Tri {
                        a,
                        e1: b - a,
                        e2: c - a,
                    });
                }
            }
        }
        let bvh = Bvh4::build(
            tris.len(),
            |i| {
                let t = &tris[i];
                let mut b = Aabb::empty();
                b.include(t.a);
                b.include(t.a + t.e1);
                b.include(t.a + t.e2);
                b
            },
            |i| {
                let t = &tris[i];
                t.a * 3.0 + t.e1 + t.e2
            },
        );
        let diag = if bb.is_valid() { bb.size().len() } else { 1.0 };
        Self {
            tris,
            bvh,
            eps: (diag * 1e-5).max(1e-7),
        }
    }

    /// Nearest hit `(distance, back_facing)` in `(0, max_t)` along unit `dir` (Möller–Trumbore).
    fn hit(&self, o: Vec3, dir: Vec3, max_t: f64) -> Option<(f64, bool)> {
        let mut best = max_t;
        let mut back = false;
        let tris = &self.tris;
        // Origins sit eps off their own surface, so the surface itself lands at d <= -eps; a part
        // touching flush (contact plane through the origin) lands at d ~ 0 and must still count.
        let tol = -0.5 * self.eps;
        self.bvh
            .traverse_ray_ordered(o, dir, 1e-9, &mut best, |leaf, best| {
                for &ti in leaf {
                    let t = &tris[ti as usize];
                    let p = dir.cross(t.e2);
                    let det = t.e1.dot(p);
                    if det.abs() < 1e-18 {
                        continue;
                    }
                    let inv = 1.0 / det;
                    let s = o - t.a;
                    let u = s.dot(p) * inv;
                    if !(0.0..=1.0).contains(&u) {
                        continue;
                    }
                    let q = s.cross(t.e1);
                    let v = dir.dot(q) * inv;
                    if v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let d = t.e2.dot(q) * inv;
                    if d > tol && d < *best {
                        *best = d.max(0.0);
                        // det = -dir·(e1×e2): negative means the ray leaves a solid through its inside.
                        back = det < 0.0;
                    }
                }
            });
        (best < max_t).then_some((best, back))
    }

    /// Distance-weighted occluded fraction in `[0, 1]` over a cosine-weighted hemisphere around `n`.
    fn occlusion(&self, p: Vec3, n: Vec3, samples: u32, dist: f64) -> f32 {
        if samples == 0 || dist <= 0.0 || n.len_sq() < 1e-24 {
            return 0.0;
        }
        let (t, b) = basis(n);
        let o = p + n * self.eps;
        // Per-vertex Cranley–Patterson shift keyed on position: same answer for every corner copy.
        let h = hash3(p);
        let (s1, s2) = (
            (h & 0xFFFF) as f64 / 65536.0,
            ((h >> 16) & 0xFFFF) as f64 / 65536.0,
        );
        let mut occ = 0.0f64;
        for i in 0..samples {
            let u1 = ((i as f64 + 0.5) / samples as f64 + s1).fract();
            let u2 = (radical_inverse(i) + s2).fract();
            let r = u1.sqrt();
            let phi = std::f64::consts::TAU * u2;
            let d = t * (r * phi.cos()) + b * (r * phi.sin()) + n * (1.0 - u1).max(0.0).sqrt();
            // A back-face hit means the vertex is buried inside another part (e.g. under a bolt
            // head): it is hidden, and darkening it would smear across the visible faces it spans.
            if let Some((hit, false)) = self.hit(o, d, dist) {
                occ += 1.0 - hit / dist;
            }
        }
        (occ / samples as f64) as f32
    }
}

/// Set of mesh `i` in [`Occluders::by_set`].
pub(crate) fn set_of(sets: &[usize], i: usize) -> usize {
    sets.get(i).copied().unwrap_or(0)
}

fn radical_inverse(mut i: u32) -> f64 {
    i = i.reverse_bits();
    i as f64 / 4_294_967_296.0
}

fn hash3(p: Vec3) -> u64 {
    let q = |x: f64| ((x * 1e5).round() as i64) as u64;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in [q(p.x), q(p.y), q(p.z)] {
        h = (h ^ w).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(29);
    }
    h ^ (h >> 31)
}

/// Orthonormal tangent frame (Duff et al. 2017).
fn basis(n: Vec3) -> (Vec3, Vec3) {
    let s = if n.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    (
        Vec3::new(1.0 + s * n.x * n.x * a, s * b, -s * n.x),
        Vec3::new(b, s + n.y * n.y * a, -n.y),
    )
}

/// Corner shading normals: the mesh's own smoothing if set, else flat face normals.
pub(crate) fn corner_normals(m: &PolyMesh) -> (Vec<Vec3>, Vec<usize>) {
    if m.smooth_angle_deg.is_some() {
        return m.compute_corner_normals_flat();
    }
    let mut ns = Vec::new();
    let mut offs = vec![0];
    for fi in 0..m.faces.len() {
        let n = m.face_normal(fi);
        ns.extend(std::iter::repeat_n(n, m.faces[fi].verts.len()));
        offs.push(ns.len());
    }
    (ns, offs)
}

/// Occlusion of each `(point, normal)` job, in parallel.
pub(crate) fn occlusion_par(occ: &Occluders, jobs: &[(Vec3, Vec3)], samples: u32, dist: f64) -> Vec<f32> {
    let mut res = vec![0.0f32; jobs.len()];
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(16);
    if threads <= 1 || jobs.len() < 256 {
        for (r, &(p, n)) in res.iter_mut().zip(jobs) {
            *r = occ.occlusion(p, n, samples, dist);
        }
    } else {
        let chunk = jobs.len().div_ceil(threads);
        std::thread::scope(|s| {
            for (rc, jc) in res.chunks_mut(chunk).zip(jobs.chunks(chunk)) {
                s.spawn(move || {
                    for (r, &(p, n)) in rc.iter_mut().zip(jc) {
                        *r = occ.occlusion(p, n, samples, dist);
                    }
                });
            }
        });
    }
    res
}

/// Occlusion per face corner, computed once per unique (vertex, normal) and in parallel.
fn corner_occlusion(occ: &Occluders, m: &PolyMesh, samples: u32, dist: f64) -> Vec<Vec<f32>> {
    let (ns, offs) = corner_normals(m);
    let key = |vi: usize, n: Vec3| {
        (
            vi,
            (n.x * 1e4) as i32,
            (n.y * 1e4) as i32,
            (n.z * 1e4) as i32,
        )
    };
    let mut uniq: HashMap<(usize, i32, i32, i32), usize> = HashMap::new();
    let mut jobs: Vec<(Vec3, Vec3)> = Vec::new();
    let mut corner_job: Vec<Vec<usize>> = Vec::with_capacity(m.faces.len());
    for (fi, f) in m.faces.iter().enumerate() {
        let mut row = Vec::with_capacity(f.verts.len());
        for (ci, &vi) in f.verts.iter().enumerate() {
            let n = ns[offs[fi] + ci];
            let j = *uniq.entry(key(vi, n)).or_insert_with(|| {
                jobs.push((m.verts[vi], n));
                jobs.len() - 1
            });
            row.push(j);
        }
        corner_job.push(row);
    }
    let res = occlusion_par(occ, &jobs, samples, dist);
    corner_job
        .into_iter()
        .map(|row| row.into_iter().map(|j| res[j]).collect())
        .collect()
}

fn ensure_colors(m: &mut PolyMesh) {
    for f in &mut m.faces {
        if f.colors.len() != f.verts.len() {
            f.colors = vec![[1.0; 4]; f.verts.len()];
        }
    }
}

/// What [`bake_ao`]'s refinement did: triangles added per target (same order) and, when it stopped
/// before the AO error fell under `tol` everywhere, why.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AoRefineStats {
    pub added: Vec<usize>,
    /// `None`: converged (every long edge under `tol`), or refinement off.
    pub unfinished: Option<AoUnfinished>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AoUnfinished {
    /// True: stopped by `budget`; false: by the round limit.
    pub budget_hit: bool,
    /// Long edges still over `tol` and their worst AO error.
    pub edges_left: usize,
    pub worst: f32,
}

impl AoRefineStats {
    pub fn total(&self) -> usize {
        self.added.iter().sum()
    }
}

/// Multiply ray-traced AO into the RGB of each `targets` mesh (in linear light, so the GLB's
/// linear `COLOR_0.rgb` is exactly `existing * ao`). `occluders` are extra world meshes that cast
/// occlusion but are not written (e.g. instances). Targets occlude each other and themselves, except
/// across `sets`: a number per target, then per occluder (empty = all together).
///
/// With `params.max_edge > 0` the targets are first refined (see [`AoParams::max_edge`]): `budget`
/// is a cap, refinement stops as soon as the AO error is under `tol` everywhere.
pub fn bake_ao(
    targets: &mut [PolyMesh],
    occluders: &[&PolyMesh],
    sets: &[usize],
    params: &AoParams,
) -> Result<AoRefineStats, String> {
    if params.samples == 0 || params.samples > 4096 {
        return Err(format!(
            "bake_ao: samples must be in 1..=4096 (got {})",
            params.samples
        ));
    }
    if !params.dist.is_finite() || params.dist <= 0.0 {
        return Err(format!("bake_ao: dist must be > 0 (got {})", params.dist));
    }
    if !params.strength.is_finite() || !(0.0..=1.0).contains(&params.strength) {
        return Err(format!(
            "bake_ao: strength must be in [0, 1] (got {})",
            params.strength
        ));
    }
    if !params.max_edge.is_finite() || params.max_edge < 0.0 {
        return Err(format!(
            "bake_ao: max_edge must be >= 0 (got {})",
            params.max_edge
        ));
    }
    if !params.tol.is_finite() || !(0.0..=1.0).contains(&params.tol) {
        return Err(format!(
            "bake_ao: tol must be in [0, 1] (got {})",
            params.tol
        ));
    }
    let occ = Occluders::by_set(targets, occluders, sets, params.see_through);
    // Splitting keeps the surface itself, so the occluder BVH built above stays valid.
    let added = if params.max_edge > 0.0 {
        refine_for_ao(targets, &occ, sets, params)
    } else {
        AoRefineStats {
            added: vec![0; targets.len()],
            unfinished: None,
        }
    };
    let per_mesh: Vec<Vec<Vec<f32>>> = targets
        .iter()
        .enumerate()
        .map(|(i, m)| corner_occlusion(&occ[set_of(sets, i)], m, params.samples, params.dist))
        .collect();
    for (m, rows) in targets.iter_mut().zip(per_mesh) {
        ensure_colors(m);
        for (f, row) in m.faces.iter_mut().zip(rows) {
            for (c, o) in f.colors.iter_mut().zip(row) {
                let ao = 1.0 - params.strength * o.clamp(0.0, 1.0);
                for ch in c.iter_mut().take(3) {
                    *ch = linear_to_srgb(srgb_to_linear(*ch) * ao);
                }
            }
        }
    }
    Ok(added)
}

fn tri_count(m: &PolyMesh) -> usize {
    m.faces
        .iter()
        .map(|f| f.verts.len().saturating_sub(2))
        .sum()
}

fn edge_key(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

/// Repeatedly split edges longer than `max_edge` where AO varies by more than `tol` (worst first),
/// until none are left (converged), the triangle budget is spent or 16 rounds pass.
fn refine_for_ao(targets: &mut [PolyMesh], occ: &[Occluders], sets: &[usize], p: &AoParams) -> AoRefineStats {
    let before: Vec<usize> = targets.iter().map(tri_count).collect();
    let mut added = 0;
    let mut unfinished = None;
    // Triangle errors by sorted vertex ids: a triangle no split touched keeps its error.
    let mut cache: Vec<HashMap<[usize; 3], f32>> = vec![HashMap::new(); targets.len()];
    for _ in 0..16 {
        let mut cand: Vec<(f32, usize, (usize, usize))> = Vec::new();
        for (mi, m) in targets.iter().enumerate() {
            cand.extend(
                edge_errors(&occ[set_of(sets, mi)], m, p, &mut cache[mi])
                    .into_iter()
                    .filter(|&(_, e)| p.tol <= 0.0 || e > p.tol)
                    .map(|(k, e)| (e, mi, k)),
            );
        }
        if cand.is_empty() {
            unfinished = None;
            break;
        }
        let left = |budget_hit| AoUnfinished {
            budget_hit,
            edges_left: cand.len(),
            worst: cand.iter().map(|c| c.0).fold(0.0, f32::max),
        };
        // Each split of a manifold edge adds one triangle on either side.
        let take = cand.len().min(p.budget.saturating_sub(added) / 2);
        if take == 0 {
            unfinished = Some(left(true));
            break;
        }
        // Assume the round limit stops us; the next round's scan overwrites this.
        unfinished = Some(left(take < cand.len()));
        cand.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
        cand.truncate(take);
        for (mi, m) in targets.iter_mut().enumerate() {
            let mut keys: Vec<(usize, usize)> =
                cand.iter().filter(|c| c.1 == mi).map(|c| c.2).collect();
            if !keys.is_empty() {
                keys.sort_unstable();
                split_edges(m, &keys);
            }
        }
        added = targets.iter().map(tri_count).sum::<usize>() - before.iter().sum::<usize>();
    }
    AoRefineStats {
        added: targets.iter().zip(&before).map(|(m, b)| tri_count(m) - b).collect(),
        unfinished,
    }
}

/// AO error per long edge: for every triangle with an edge over `max_edge`, AO is sampled on a
/// barycentric grid of about `max_edge` spacing over its area (corners, edge points and interior,
/// 2..=16 steps per side) and compared with what per-vertex interpolation of the corners would show; the
/// worst deviation marks the triangle's long edges. Sampling the interior catches contact shadows
/// that fall inside a big face while its corners all stay light.
fn edge_errors(
    occ: &Occluders,
    m: &PolyMesh,
    p: &AoParams,
    cache: &mut HashMap<[usize; 3], f32>,
) -> HashMap<(usize, usize), f32> {
    let lim = p.max_edge * p.max_edge;
    let long = |a: usize, b: usize| (m.verts[a] - m.verts[b]).len_sq() > lim;
    let mut out: HashMap<(usize, usize), f32> = HashMap::new();
    if p.tol <= 0.0 {
        for f in &m.faces {
            let k = f.verts.len();
            for i in 0..k {
                let (a, b) = (f.verts[i], f.verts[(i + 1) % k]);
                if long(a, b) {
                    out.insert(edge_key(a, b), 1.0);
                }
            }
        }
        return out;
    }
    let (ns, offs) = corner_normals(m);
    let mut jobs: Vec<(Vec3, Vec3)> = Vec::new();
    // Per triangle: its global vertex ids, grid steps, and the first job of its grid.
    let mut plan: Vec<([usize; 3], usize, usize)> = Vec::new();
    let mut known: Vec<([usize; 3], f32)> = Vec::new();
    for fi in 0..m.faces.len() {
        let fv = &m.faces[fi].verts;
        for t in m.triangulate_face_corners(fi) {
            let v = t.map(|c| fv[c]);
            if !(0..3).any(|i| long(v[i], v[(i + 1) % 3])) {
                continue;
            }
            let mut key = v;
            key.sort_unstable();
            if let Some(&e) = cache.get(&key) {
                known.push((v, e));
                continue;
            }
            let (pa, pb, pc) = (m.verts[v[0]], m.verts[v[1]], m.verts[v[2]]);
            // Grid density by area, not edge length: a thin bevel strip gets corners + midpoints
            // (later rounds bisect it further), a broad panel gets an interior grid.
            let area = 0.5 * (pb - pa).cross(pc - pa).len();
            let n = (((2.0 * area).sqrt() / p.max_edge).ceil() as usize).clamp(2, 16);
            let nn = t.map(|c| ns[offs[fi] + c]);
            plan.push((v, n, jobs.len()));
            for i in 0..=n {
                for j in 0..=n - i {
                    let (u, w) = (i as f64 / n as f64, j as f64 / n as f64);
                    let a = 1.0 - u - w;
                    let nrm = (nn[0] * a + nn[1] * u + nn[2] * w).normalized();
                    jobs.push((pa * a + pb * u + pc * w, nrm));
                }
            }
        }
    }
    let r = occlusion_par(occ, &jobs, p.samples, p.dist);
    let mut mark = |v: [usize; 3], err: f32| {
        for i in 0..3 {
            let (a, b) = (v[i], v[(i + 1) % 3]);
            if long(a, b) {
                let slot = out.entry(edge_key(a, b)).or_insert(0.0);
                *slot = slot.max(err);
            }
        }
    };
    for (v, e) in known {
        mark(v, e);
    }
    for (v, n, base) in plan {
        // Corner jobs: (0,0) is the first, (n,0) and (0,n) close their rows.
        let row = |i: usize| base + (0..i).map(|k| n + 1 - k).sum::<usize>();
        let (oa, ob, oc) = (r[base], r[row(n)], r[base + n]);
        let mut err = 0.0f32;
        for i in 0..=n {
            for j in 0..=n - i {
                let (u, w) = (i as f32 / n as f32, j as f32 / n as f32);
                let lin = oa * (1.0 - u - w) + ob * u + oc * w;
                err = err.max((r[row(i) + j] - lin).abs());
            }
        }
        let err = err * p.strength;
        let mut key = v;
        key.sort_unstable();
        cache.insert(key, err);
        mark(v, err);
    }
    out
}

/// One face corner while splitting: vertex plus its per-corner attributes.
#[derive(Clone, Copy)]
struct Corner {
    v: usize,
    uv: [f32; 2],
    col: [f32; 4],
}

/// Split the given (sorted, undirected) edges at their midpoints. Faces touching a split edge are
/// triangulated and cut 1->2/3/4; both faces of an edge share its midpoint, so the mesh stays
/// watertight. Corner UVs and colors are interpolated per face (seams kept); material, tags,
/// lineage and surface are inherited. Positions are unchanged, so shading normals are too.
fn split_edges(m: &mut PolyMesh, keys: &[(usize, usize)]) {
    let mut mid: HashMap<(usize, usize), usize> = HashMap::with_capacity(keys.len());
    for &(a, b) in keys {
        mid.insert((a, b), m.verts.len());
        let pm = (m.verts[a] + m.verts[b]) * 0.5;
        m.verts.push(pm);
    }
    let tris: Vec<Option<_>> = (0..m.faces.len())
        .map(|fi| {
            let fv = &m.faces[fi].verts;
            let k = fv.len();
            (0..k)
                .any(|i| mid.contains_key(&edge_key(fv[i], fv[(i + 1) % k])))
                .then(|| m.triangulate_face_corners(fi))
        })
        .collect();
    let old = std::mem::take(&mut m.faces);
    let mut out = Vec::with_capacity(old.len() + 2 * keys.len());
    for (f, t) in old.into_iter().zip(tris) {
        let Some(t) = t else {
            out.push(f);
            continue;
        };
        let (has_uv, has_col) = (
            f.uvs.len() == f.verts.len(),
            f.colors.len() == f.verts.len(),
        );
        let c = |i: usize| Corner {
            v: f.verts[i],
            uv: if has_uv { f.uvs[i] } else { [0.0; 2] },
            col: if has_col { f.colors[i] } else { [1.0; 4] },
        };
        let half = |a: Corner, b: Corner| {
            mid.get(&edge_key(a.v, b.v)).map(|&v| Corner {
                v,
                uv: [0.5 * (a.uv[0] + b.uv[0]), 0.5 * (a.uv[1] + b.uv[1])],
                col: std::array::from_fn(|i| 0.5 * (a.col[i] + b.col[i])),
            })
        };
        let mut emit = |cs: [Corner; 3]| {
            let mut g = f.clone();
            g.verts = cs.iter().map(|c| c.v).collect();
            g.uvs = if has_uv {
                cs.iter().map(|c| c.uv).collect()
            } else {
                Vec::new()
            };
            g.colors = if has_col {
                cs.iter().map(|c| c.col).collect()
            } else {
                Vec::new()
            };
            out.push(g);
        };
        for [i, j, k] in t {
            let t = [c(i), c(j), c(k)];
            let ms = [half(t[0], t[1]), half(t[1], t[2]), half(t[2], t[0])];
            match ms.iter().filter(|x| x.is_some()).count() {
                0 => emit(t),
                1 => {
                    let r = ms.iter().position(Option::is_some).unwrap();
                    let (a, b, c, m0) = (t[r], t[(r + 1) % 3], t[(r + 2) % 3], ms[r].unwrap());
                    emit([a, m0, c]);
                    emit([m0, b, c]);
                }
                2 => {
                    // Rotate so edges a-b and b-c are split, c-a is not.
                    let r = (ms.iter().position(Option::is_none).unwrap() + 1) % 3;
                    let (a, b, c) = (t[r], t[(r + 1) % 3], t[(r + 2) % 3]);
                    let (m0, m1) = (ms[r].unwrap(), ms[(r + 1) % 3].unwrap());
                    emit([m0, b, m1]);
                    let pv = |x: Corner| m.verts[x.v];
                    if (pv(a) - pv(m1)).len_sq() <= (pv(m0) - pv(c)).len_sq() {
                        emit([a, m0, m1]);
                        emit([a, m1, c]);
                    } else {
                        emit([a, m0, c]);
                        emit([m0, m1, c]);
                    }
                }
                _ => {
                    let (m0, m1, m2) = (ms[0].unwrap(), ms[1].unwrap(), ms[2].unwrap());
                    emit([t[0], m0, m2]);
                    emit([m0, t[1], m1]);
                    emit([m2, m1, t[2]]);
                    emit([m0, m1, m2]);
                }
            }
        }
    }
    m.faces = out;
}

/// Write an edge-wear / cavity mask into the alpha of each `targets` corner color (`COLOR_0.a`):
/// `0.5` on flat areas, toward `1` on convex edges and corners (topological convexity), toward `0`
/// in concave edges and in short-range ray cavities between parts of one set (see [`bake_ao`]).
/// RGB is kept (white when absent).
pub fn bake_wear(
    targets: &mut [PolyMesh],
    occluders: &[&PolyMesh],
    sets: &[usize],
    params: &WearParams,
) -> Result<(), String> {
    if !params.edge.is_finite() || params.edge < 0.0 {
        return Err(format!(
            "bake_wear: edge must be >= 0 (got {})",
            params.edge
        ));
    }
    if !params.cavity.is_finite() || params.cavity < 0.0 {
        return Err(format!(
            "bake_wear: cavity must be >= 0 (got {})",
            params.cavity
        ));
    }
    if params.samples > 4096 {
        return Err(format!(
            "bake_wear: samples must be <= 4096 (got {})",
            params.samples
        ));
    }
    if !params.width.is_finite() || params.width <= 0.0 {
        return Err(format!(
            "bake_wear: width must be > 0 (got {})",
            params.width
        ));
    }
    let cav: Vec<Vec<Vec<f32>>> = if params.cavity > 0.0 && params.samples > 0 {
        let occ = Occluders::by_set(targets, occluders, sets, false);
        targets
            .iter()
            .enumerate()
            .map(|(i, m)| corner_occlusion(&occ[set_of(sets, i)], m, params.samples, params.cavity))
            .collect()
    } else {
        targets
            .iter()
            .map(|m| m.faces.iter().map(|f| vec![0.0; f.verts.len()]).collect())
            .collect()
    };
    for (m, rows) in targets.iter_mut().zip(cav) {
        let conv = vertex_convexity(m);
        let reach: Vec<f32> = (0..m.faces.len())
            .map(|fi| {
                let f = &m.faces[fi];
                let per: f64 = (0..f.verts.len())
                    .map(|i| {
                        (m.verts[f.verts[i]] - m.verts[f.verts[(i + 1) % f.verts.len()]]).len()
                    })
                    .sum();
                let thick = if per > 0.0 {
                    2.0 * m.face_area(fi) / per
                } else {
                    0.0
                };
                (params.width / thick.max(1e-12)).min(1.0) as f32
            })
            .collect();
        ensure_colors(m);
        for ((f, row), r) in m.faces.iter_mut().zip(rows).zip(reach) {
            for ((c, &vi), o) in f.colors.iter_mut().zip(&f.verts).zip(row) {
                let k = conv[vi] * params.edge;
                // A flat open surface sees o ~ 0; a 90° inside corner o ~ 0.5.
                let dark = (-k).max(2.0 * o).clamp(0.0, 1.0);
                c[3] = (0.5 + r * (0.5 * k.clamp(0.0, 1.0) - 0.5 * dark)).clamp(0.0, 1.0);
                if params.show {
                    c[0] = c[3];
                    c[1] = c[3];
                    c[2] = c[3];
                    c[3] = 1.0;
                }
            }
        }
    }
    Ok(())
}

/// Mean `dot(n_v, unit(p_v - p_u))` over edge neighbours `u`: > 0 convex, < 0 concave, 0 flat.
fn vertex_convexity(m: &PolyMesh) -> Vec<f32> {
    let nv = m.verts.len();
    let mut vn = vec![Vec3::ZERO; nv];
    for fi in 0..m.faces.len() {
        let w = m.face_normal(fi) * m.face_area(fi);
        for &vi in &m.faces[fi].verts {
            vn[vi] = vn[vi] + w;
        }
    }
    let mut sum = vec![0.0f64; nv];
    let mut cnt = vec![0u32; nv];
    for f in &m.faces {
        let k = f.verts.len();
        for i in 0..k {
            let (a, b) = (f.verts[i], f.verts[(i + 1) % k]);
            let d = m.verts[a] - m.verts[b];
            let l = d.len();
            if l < 1e-12 {
                continue;
            }
            // Each manifold edge is visited twice (once per face): symmetric, so the mean is unaffected.
            for (v, s) in [(a, 1.0), (b, -1.0)] {
                let n = vn[v];
                let nl = n.len();
                if nl > 1e-18 {
                    sum[v] += s * n.dot(d) / (nl * l);
                    cnt[v] += 1;
                }
            }
        }
    }
    sum.iter()
        .zip(&cnt)
        .map(|(&s, &c)| if c > 0 { (s / c as f64) as f32 } else { 0.0 })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::make_box;

    fn bx(sx: f64, sy: f64, sz: f64, z: f64) -> PolyMesh {
        let mut m = make_box(sx, sy, sz, 0);
        m.translate(Vec3::new(0.0, 0.0, z));
        m
    }

    fn alpha_range(m: &PolyMesh) -> (f32, f32) {
        let mut lo: f32 = 1.0;
        let mut hi: f32 = 0.0;
        for f in &m.faces {
            for c in &f.colors {
                lo = lo.min(c[3]);
                hi = hi.max(c[3]);
            }
        }
        (lo, hi)
    }

    #[test]
    fn ao_darkens_floor_under_a_box_but_not_far_away() {
        let floor = bx(4.0, 4.0, 0.1, -0.05);
        let cube = bx(1.0, 1.0, 1.0, 0.5);
        let mut parts = vec![floor, cube];
        bake_ao(
            &mut parts,
            &[], &[],
            &AoParams {
                samples: 64,
                dist: 1.0,
                strength: 1.0,
                ..Default::default()
            },
        )
        .unwrap();
        // Side faces: bottom corners sit in the floor contact groove, top corners see open sky.
        // RGB is display sRGB in `Face::colors`; the AO factor itself is linear.
        let cube = &parts[1];
        let side = (0..cube.faces.len())
            .find(|&fi| cube.face_normal(fi).x > 0.9)
            .unwrap();
        for (c, &vi) in cube.faces[side].colors.iter().zip(&cube.faces[side].verts) {
            let ao = srgb_to_linear(c[0]);
            if cube.verts[vi].z < 0.01 {
                assert!(ao < 0.7, "groove corner {ao}");
            } else {
                assert!(ao > 0.95, "top corner {ao}");
            }
        }
        // The bottom face is buried in the floor: back-face hits are ignored, so it stays light.
        let bottom = (0..cube.faces.len())
            .find(|&fi| cube.face_normal(fi).z < -0.9)
            .unwrap();
        assert!(cube.faces[bottom]
            .colors
            .iter()
            .all(|c| srgb_to_linear(c[0]) > 0.9));
        let top = (0..cube.faces.len())
            .find(|&fi| cube.face_normal(fi).z > 0.9)
            .unwrap();
        assert!(cube.faces[top].colors.iter().all(|c| c[0] > 0.99));
        // Deterministic: a second bake on fresh copies gives identical colors.
        let mut again = vec![bx(4.0, 4.0, 0.1, -0.05), bx(1.0, 1.0, 1.0, 0.5)];
        bake_ao(
            &mut again,
            &[], &[],
            &AoParams {
                samples: 64,
                dist: 1.0,
                strength: 1.0,
                ..Default::default()
            },
        )
        .unwrap();
        for (a, b) in again.iter().zip(&parts) {
            for (fa, fb) in a.faces.iter().zip(&b.faces) {
                assert_eq!(fa.colors, fb.colors);
            }
        }
    }

    #[test]
    fn wear_marks_box_corners_convex_and_contact_dark() {
        let mut parts = vec![bx(1.0, 1.0, 1.0, 0.0)];
        bake_wear(
            &mut parts,
            &[], &[],
            &WearParams {
                cavity: 0.0,
                width: 1.0,
                ..Default::default()
            },
        )
        .unwrap();
        let (lo, _) = alpha_range(&parts[0]);
        assert!(lo > 0.9, "box corners are all convex: {lo}");
        assert!(parts[0]
            .faces
            .iter()
            .all(|f| f.colors.iter().all(|c| c[0] == 1.0)));

        // A thin plate lying on a block.
        let block = bx(1.0, 1.0, 1.0, 0.0);
        let plate = bx(0.5, 0.5, 0.02, 0.51);
        let mut parts = vec![block, plate];
        bake_wear(
            &mut parts,
            &[], &[],
            &WearParams {
                edge: 0.0,
                cavity: 0.05,
                samples: 32,
                width: 1.0,
                show: false,
            },
        )
        .unwrap();
        // Plate side corners touching the block sit in the contact groove; plate top stays neutral.
        let (lo, hi) = alpha_range(&parts[1]);
        assert!(
            lo < 0.35 && hi <= 0.5 + 1e-6,
            "plate rim on the block is a cavity: {lo}..{hi}"
        );
    }

    #[test]
    fn wide_faces_fade_toward_neutral() {
        let mut parts = vec![bx(1.0, 1.0, 1.0, 0.0)];
        bake_wear(
            &mut parts,
            &[], &[],
            &WearParams {
                cavity: 0.0,
                width: 0.05,
                ..Default::default()
            },
        )
        .unwrap();
        let (lo, hi) = alpha_range(&parts[0]);
        assert!(
            lo >= 0.5 && hi < 0.56,
            "1 m faces with 5 cm bands stay near neutral: {lo}..{hi}"
        );
    }

    fn invariants(m: &PolyMesh) -> crate::invariants::MeshInvariants {
        crate::invariants::MeshInvariants::compute(m)
    }

    #[test]
    fn refinement_splits_only_where_ao_varies_and_keeps_attributes() {
        let mut floor = bx(4.0, 4.0, 0.1, -0.05);
        // Planar UVs = (x, y) and a second material on the top: both must survive the splits.
        let pos = floor.verts.clone();
        for (fi, f) in floor.faces.iter_mut().enumerate() {
            f.uvs = f
                .verts
                .iter()
                .map(|&v| [pos[v].x as f32, pos[v].y as f32])
                .collect();
            f.mat_id = fi as u16;
        }
        let cube = bx(0.4, 0.4, 0.4, 0.2);
        let inv0 = invariants(&floor);
        let mut parts = vec![floor.clone(), cube];
        let p = AoParams {
            samples: 32,
            dist: 0.5,
            max_edge: 0.2,
            budget: 3000,
            ..Default::default()
        };
        let st = bake_ao(&mut parts, &[], &[], &p).unwrap();
        let added = st.total();
        // Budget is a cap: this small scene converges (AO error under tol everywhere) well before it.
        assert_eq!(st.unfinished, None, "{st:?}");
        assert!(added < p.budget / 2, "{st:?}");
        assert_eq!(st.added.len(), 2);
        let f2 = &parts[0];
        assert_eq!(
            tri_count(f2) + tri_count(&parts[1]),
            tri_count(&floor) + 12 + added
        );
        assert!(tri_count(f2) > tri_count(&floor));
        assert!(added > 0 && added <= p.budget, "added {added}");
        let inv = invariants(f2);
        assert!(
            inv.watertight && inv.consistent_winding && inv.boundary_edges == 0,
            "{inv:?}"
        );
        assert!(
            (inv.volume - inv0.volume).abs() < 1e-9
                && (inv.surface_area - inv0.surface_area).abs() < 1e-9
        );
        for (fi, f) in f2.faces.iter().enumerate() {
            assert_eq!(f.uvs.len(), f.verts.len());
            assert_eq!(f.colors.len(), f.verts.len());
            for (uv, &v) in f.uvs.iter().zip(&f.verts) {
                let q = f2.verts[v];
                assert!(
                    (uv[0] - q.x as f32).abs() < 1e-5 && (uv[1] - q.y as f32).abs() < 1e-5,
                    "uv off on face {fi}"
                );
            }
            // Children keep the parent's material (= original face index here) and orientation.
            assert!(
                f2.face_normal(fi).dot(floor.face_normal(f.mat_id as usize)) > 0.999,
                "face {fi}"
            );
        }
        // Adaptive: far corners of the 4 m floor see no occlusion, so edges out there stay long.
        let long_far = f2.faces.iter().any(|f| {
            let k = f.verts.len();
            (0..k).any(|i| {
                let (a, b) = (f2.verts[f.verts[i]], f2.verts[f.verts[(i + 1) % k]]);
                (a - b).len() > 0.2 && a.x.abs().min(b.x.abs()) > 1.0
            })
        });
        assert!(long_far, "flat open areas are not refined");
        // A floor vertex next to the cube now carries the contact shadow.
        let near_dark = f2.faces.iter().any(|f| {
            f.verts.iter().zip(&f.colors).any(|(&v, c)| {
                let q = f2.verts[v];
                q.z.abs() < 1e-9
                    && (0.2..0.5).contains(&q.x.abs().max(q.y.abs()))
                    && srgb_to_linear(c[0]) < 0.8
            })
        });
        assert!(near_dark, "contact shadow reaches new floor vertices");

        // tol = 0: uniform split until every edge is short (budget permitting); deterministic.
        let mut a = vec![bx(1.0, 1.0, 1.0, 0.0)];
        let q = AoParams {
            max_edge: 0.3,
            tol: 0.0,
            ..Default::default()
        };
        let n = bake_ao(&mut a, &[], &[], &q).unwrap().total();
        let mut b = vec![bx(1.0, 1.0, 1.0, 0.0)];
        assert_eq!(bake_ao(&mut b, &[], &[], &q).unwrap().total(), n);
        assert_eq!(a[0].verts.len(), b[0].verts.len());
        assert!(a[0].faces.iter().all(|f| {
            let k = f.verts.len();
            (0..k).all(|i| (a[0].verts[f.verts[i]] - a[0].verts[f.verts[(i + 1) % k]]).len() <= 0.3)
        }));
        assert!(invariants(&a[0]).watertight);
        // Budget caps growth.
        let mut c = vec![bx(1.0, 1.0, 1.0, 0.0)];
        let st = bake_ao(
            &mut c,
            &[], &[],
            &AoParams {
                max_edge: 0.01,
                tol: 0.0,
                budget: 100,
                ..Default::default()
            },
        )
        .unwrap();
        let n = st.total();
        assert!(n > 0 && n <= 100, "{n}");
        let u = st.unfinished.expect("budget stops it");
        assert!(u.budget_hit && u.edges_left > 0, "{u:?}");
        // Off by default: topology unchanged.
        let mut d = vec![bx(1.0, 1.0, 1.0, 0.0)];
        assert_eq!(bake_ao(&mut d, &[], &[], &AoParams::default()).unwrap().total(), 0);
        assert_eq!(d[0].faces.len(), 6);
    }

    #[test]
    fn bad_params_are_rejected() {
        let mut parts = vec![bx(1.0, 1.0, 1.0, 0.0)];
        assert!(bake_ao(
            &mut parts,
            &[], &[],
            &AoParams {
                samples: 0,
                ..Default::default()
            }
        )
        .is_err());
        assert!(bake_ao(
            &mut parts,
            &[], &[],
            &AoParams {
                dist: 0.0,
                ..Default::default()
            }
        )
        .is_err());
        assert!(bake_wear(
            &mut parts,
            &[], &[],
            &WearParams {
                edge: -1.0,
                ..Default::default()
            }
        )
        .is_err());
    }
}
