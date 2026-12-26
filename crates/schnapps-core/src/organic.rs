//! Organic forms: signed-distance blobs (spheres, ellipsoids, tapered capsules) fused by smooth
//! union, honeycomb pit patches, sphere pits and fbm noise, contoured by the remesher's Surface
//! Nets and decimated to a triangle budget. Also deterministic noise displacement for any mesh.

use crate::bvh4::Bvh4;
use crate::math::{Aabb, Vec3};
use crate::mesh::PolyMesh;
use crate::spatial::closest_pt_on_tri;

/// One blob primitive in world coordinates.
#[derive(Clone, Copy, Debug)]
pub enum BlobPrim {
    Sphere { c: Vec3, r: f64 },
    Ellipsoid { c: Vec3, r: Vec3 },
    /// Ellipsoid turned by `rot` degrees about X, Y, Z, in that order (like `rot(x, y, z)`).
    TurnedEllipsoid { c: Vec3, r: Vec3, rot: Vec3 },
    /// Tapered capsule (round cone) from `a` (radius `ra`) to `b` (radius `rb`); thorns use `rb` ~ 0.
    Capsule { a: Vec3, b: Vec3, ra: f64, rb: f64 },
}

/// Deterministic fbm displacement: `amp` metres, feature size `scale` metres.
#[derive(Clone, Copy, Debug)]
pub struct Noise {
    pub amp: f64,
    pub scale: f64,
    pub seed: u32,
}

/// Honeycomb patch: cells of size `cell` pitted `depth` deep inside radius `r` around `at`.
#[derive(Clone, Copy, Debug)]
pub struct Honey {
    pub at: Vec3,
    pub r: f64,
    pub depth: f64,
    pub cell: f64,
}

pub struct BlobParams<'a> {
    pub prims: Vec<BlobPrim>,
    /// Smooth-union blend radius (0 = hard union).
    pub k: f64,
    /// Voxel size (0 = auto, longest side / 48).
    pub voxel: f64,
    /// Decimate to this many triangles (`None` = keep the contour).
    pub tris: Option<usize>,
    pub noise: Option<Noise>,
    /// Sphere pits `(centre, r)` smoothly carved out.
    pub pits: Vec<(Vec3, f64)>,
    pub honey: Vec<Honey>,
    pub seed: u32,
    /// Body the growth hugs: material inside `body` (offset by `gap`) is removed.
    pub on: Option<&'a PolyMesh>,
    pub gap: f64,
}

fn hash3(x: i64, y: i64, z: i64, seed: u32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ (z as u32).wrapping_mul(0xcb1a_b31f)
        ^ seed.wrapping_mul(0x9e37_79b9);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^ (h >> 15)
}

fn unit(h: u32) -> f64 {
    f64::from(h) / f64::from(u32::MAX)
}

/// Value noise in `[-1, 1]` with quintic interpolation (lattice spacing 1).
pub fn value_noise(p: Vec3, seed: u32) -> f64 {
    let (fx, fy, fz) = (p.x.floor(), p.y.floor(), p.z.floor());
    let (ix, iy, iz) = (fx as i64, fy as i64, fz as i64);
    let q = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let (u, v, w) = (q(p.x - fx), q(p.y - fy), q(p.z - fz));
    let g = |dx: i64, dy: i64, dz: i64| unit(hash3(ix + dx, iy + dy, iz + dz, seed)) * 2.0 - 1.0;
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let x00 = lerp(g(0, 0, 0), g(1, 0, 0), u);
    let x10 = lerp(g(0, 1, 0), g(1, 1, 0), u);
    let x01 = lerp(g(0, 0, 1), g(1, 0, 1), u);
    let x11 = lerp(g(0, 1, 1), g(1, 1, 1), u);
    lerp(lerp(x00, x10, v), lerp(x01, x11, v), w)
}

/// Three-octave fbm of [`value_noise`] at feature size `scale`, roughly in `[-1, 1]`.
pub fn fbm(p: Vec3, scale: f64, seed: u32) -> f64 {
    let mut q = p / scale.max(1e-9);
    let (mut sum, mut amp, mut norm) = (0.0, 1.0, 0.0);
    for o in 0..3u32 {
        sum += amp * value_noise(q, seed.wrapping_add(o * 101));
        norm += amp;
        amp *= 0.5;
        q = q * 2.03;
    }
    sum / norm
}

/// Worley distances `(F1, F2)` to the two nearest jittered cell points (cell size 1).
fn worley(p: Vec3, seed: u32) -> (f64, f64) {
    let (cx, cy, cz) = (p.x.floor() as i64, p.y.floor() as i64, p.z.floor() as i64);
    let (mut f1, mut f2) = (f64::INFINITY, f64::INFINITY);
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (x, y, z) = (cx + dx, cy + dy, cz + dz);
                let h = hash3(x, y, z, seed ^ 0x51ed);
                let fp = Vec3::new(
                    x as f64 + 0.15 + 0.7 * unit(h),
                    y as f64 + 0.15 + 0.7 * unit(hash3(x, y, z, h)),
                    z as f64 + 0.15 + 0.7 * unit(hash3(z, x, y, h ^ 7)),
                );
                let d = (fp - p).len();
                if d < f1 {
                    f2 = f1;
                    f1 = d;
                } else if d < f2 {
                    f2 = d;
                }
            }
        }
    }
    (f1, f2)
}

fn smin(a: f64, b: f64, k: f64) -> f64 {
    if k <= 0.0 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl BlobPrim {
    fn sdf(&self, p: Vec3) -> f64 {
        match *self {
            BlobPrim::Sphere { c, r } => (p - c).len() - r,
            BlobPrim::Ellipsoid { c, r } => {
                let q = p - c;
                let k0 = Vec3::new(q.x / r.x, q.y / r.y, q.z / r.z).len();
                let k1 = Vec3::new(q.x / (r.x * r.x), q.y / (r.y * r.y), q.z / (r.z * r.z)).len();
                if k1 < 1e-12 {
                    -r.x.min(r.y).min(r.z)
                } else {
                    k0 * (k0 - 1.0) / k1
                }
            }
            BlobPrim::TurnedEllipsoid { c, r, rot } => {
                // The rows of the inverse are the columns of the rotation.
                let m = Vec3::euler_xyz_deg_matrix(rot.x, rot.y, rot.z);
                let inv: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]));
                BlobPrim::Ellipsoid { c: Vec3::ZERO, r }.sdf((p - c).mul_mat3(&inv))
            }
            // Inigo Quilez's exact round-cone distance.
            BlobPrim::Capsule { a, b, ra, rb } => {
                let ba = b - a;
                let l2 = ba.dot(ba);
                let rr = ra - rb;
                let a2 = l2 - rr * rr;
                let il2 = 1.0 / l2;
                let pa = p - a;
                let y = pa.dot(ba);
                let z = y - l2;
                let x2 = (pa * l2 - ba * y).len_sq();
                let y2 = y * y * l2;
                let z2 = z * z * l2;
                let k = rr.signum() * rr * rr * x2;
                if z.signum() * a2 * z2 > k {
                    return (x2 + z2).sqrt() * il2 - rb;
                }
                if y.signum() * a2 * y2 < k {
                    return (x2 + y2).sqrt() * il2 - ra;
                }
                ((x2 * a2 * il2).sqrt() + y * rr) * il2 - ra
            }
        }
    }

    fn bounds(&self) -> Aabb {
        let mut bb = Aabb::empty();
        match *self {
            BlobPrim::Sphere { c, r } => {
                bb.include(c - Vec3::splat(r));
                bb.include(c + Vec3::splat(r));
            }
            BlobPrim::Ellipsoid { c, r } => {
                bb.include(c - r);
                bb.include(c + r);
            }
            BlobPrim::TurnedEllipsoid { c, r, rot } => {
                let m = Vec3::euler_xyz_deg_matrix(rot.x, rot.y, rot.z);
                let half = |row: [f64; 3]| Vec3::new(row[0] * r.x, row[1] * r.y, row[2] * r.z).len();
                let h = Vec3::new(half(m[0]), half(m[1]), half(m[2]));
                bb.include(c - h);
                bb.include(c + h);
            }
            BlobPrim::Capsule { a, b, ra, rb } => {
                bb.include(a - Vec3::splat(ra));
                bb.include(a + Vec3::splat(ra));
                bb.include(b - Vec3::splat(rb));
                bb.include(b + Vec3::splat(rb));
            }
        }
        bb
    }

    fn validate(&self) -> Result<(), String> {
        let ok = match *self {
            BlobPrim::Sphere { c, r } => c.is_finite() && r.is_finite() && r > 0.0,
            BlobPrim::Ellipsoid { c, r } => c.is_finite() && r.is_finite() && r.x > 0.0 && r.y > 0.0 && r.z > 0.0,
            BlobPrim::TurnedEllipsoid { c, r, rot } => {
                rot.is_finite() && BlobPrim::Ellipsoid { c, r }.validate().is_ok()
            }
            BlobPrim::Capsule { a, b, ra, rb } => {
                let l = (b - a).len();
                a.is_finite() && b.is_finite() && ra >= 0.0 && rb >= 0.0 && ra.max(rb) > 0.0 && l > (ra - rb).abs() + 1e-9
            }
        };
        if ok {
            Ok(())
        } else {
            Err(format!("blob: invalid primitive {self:?} (radii > 0; capsule length must exceed |r0 - r1|)"))
        }
    }
}

/// Signed distance to a closed mesh (positive outside), via BVH closest point; the sign comes from
/// the closest triangle's normal. shortcut: sign can flip right on a sharp concave vertex; use a
/// winding-number test if a body with deep notches shows stray holes.
pub struct MeshSdf {
    tris: Vec<[Vec3; 3]>,
    bvh: Bvh4,
}

impl MeshSdf {
    pub fn new(mesh: &PolyMesh) -> Self {
        let mut tris = Vec::new();
        for fi in 0..mesh.faces.len() {
            for [a, b, c] in mesh.triangulate_face(fi) {
                tris.push([mesh.verts[a], mesh.verts[b], mesh.verts[c]]);
            }
        }
        let bb = |t: &[Vec3; 3]| {
            let mut bb = Aabb::empty();
            t.iter().for_each(|&p| bb.include(p));
            bb
        };
        let bvh = Bvh4::build(tris.len(), |i| bb(&tris[i]), |i| tris[i][0] + tris[i][1] + tris[i][2]);
        Self { tris, bvh }
    }

    pub fn dist(&self, p: Vec3) -> f64 {
        let q = Aabb { min: p, max: p };
        let mut best_d2 = f64::INFINITY;
        let mut best: Option<(f64, f64)> = None; // (d2, signed dot)
        let tris = &self.tris;
        self.bvh.traverse_closest(&q, &mut best_d2, true, |leaf, cur| {
            for &ti in leaf {
                let [a, b, c] = tris[ti as usize];
                let cp = closest_pt_on_tri(p, a, b, c);
                let d = p - cp;
                let d2 = d.len_sq();
                let n = (b - a).cross(c - a);
                let ln = n.len();
                if ln < 1e-18 {
                    continue;
                }
                let s = d.dot(n) / ln;
                match best {
                    // Equally close (shared edge or vertex): the face seen most head-on decides.
                    Some((bd2, bs)) if (d2 - bd2).abs() <= 1e-12 * (1.0 + bd2) => {
                        if s.abs() > bs.abs() {
                            best = Some((bd2, s));
                        }
                    }
                    Some((bd2, _)) if d2 >= bd2 => {}
                    _ => {
                        best = Some((d2, s));
                        *cur = d2;
                    }
                }
            }
            false
        });
        match best {
            Some((d2, s)) => d2.sqrt() * if s < 0.0 { -1.0 } else { 1.0 },
            None => f64::INFINITY,
        }
    }
}

/// Mesh an organic blob. Watertight and manifold; decimated to `tris` when given.
pub fn blob_mesh(params: &BlobParams<'_>, op_id: u32) -> Result<PolyMesh, String> {
    if params.prims.is_empty() {
        return Err("blob: needs at least one primitive".into());
    }
    for p in &params.prims {
        p.validate()?;
    }
    if !params.k.is_finite() || params.k < 0.0 {
        return Err(format!("blob: k must be >= 0 (got {})", params.k));
    }
    if let Some(n) = params.noise {
        if !(n.amp.is_finite() && n.scale.is_finite() && n.scale > 0.0) {
            return Err("blob: noise needs finite amp and scale > 0".into());
        }
    }
    for hn in &params.honey {
        if !(hn.r > 0.0 && hn.cell > 0.0 && hn.depth.is_finite()) {
            return Err("blob: honey needs r > 0, cell > 0 and a finite depth".into());
        }
    }
    let mut bb = Aabb::empty();
    for p in &params.prims {
        let b = p.bounds();
        bb.include(b.min);
        bb.include(b.max);
    }
    let size = bb.size();
    let max_axis = size.x.max(size.y).max(size.z);
    let mut h = if params.voxel > 0.0 { params.voxel } else { max_axis / 48.0 };
    let amp = params.noise.map_or(0.0, |n| n.amp.abs());
    let margin = params.k + amp + 3.0 * h;
    bb.include(bb.min - Vec3::splat(margin));
    bb.include(bb.max + Vec3::splat(margin));
    let span = bb.size();
    let longest = span.x.max(span.y).max(span.z);
    // shortcut: 192 cells per axis caps memory (~7M samples); raise if finer organics are needed.
    if longest / h > 192.0 {
        h = longest / 192.0;
    }
    let n_of = |s: f64| (s / h).ceil() as usize + 1;
    let (nx, ny, nz) = (n_of(span.x), n_of(span.y), n_of(span.z));
    let origin = bb.min;
    let body = params.on.map(MeshSdf::new);

    let field = |p: Vec3| -> f64 {
        let mut d = f64::INFINITY;
        for prim in &params.prims {
            d = smin(d, prim.sdf(p), params.k);
        }
        if let Some(n) = params.noise {
            d -= n.amp * fbm(p, n.scale, n.seed);
        }
        for hn in &params.honey {
            let w = 1.0 - (p - hn.at).len() / hn.r;
            if w > 0.0 {
                let (f1, f2) = worley(p / hn.cell, params.seed);
                d += smoothstep(0.0, 1.0, w) * hn.depth * smoothstep(0.05, 0.35, f2 - f1);
            }
        }
        for &(c, r) in &params.pits {
            d = -smin(-d, (p - c).len() - r, params.k.min(r * 0.5));
        }
        if let Some(body) = &body {
            if d < 3.0 * h {
                d = d.max(params.gap - body.dist(p));
            }
        }
        d
    };

    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let mut vals = vec![0.0f64; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let p = origin + Vec3::new(x as f64, y as f64, z as f64) * h;
                let border = x == 0 || y == 0 || z == 0 || x == nx - 1 || y == ny - 1 || z == nz - 1;
                vals[idx(x, y, z)] = if border { f64::INFINITY } else { field(p) };
            }
        }
    }
    let mut inside: Vec<bool> = vals.iter().map(|&v| v < 0.0).collect();
    if !inside.iter().any(|&b| b) {
        return Err("blob: field has no inside (primitives fully removed by on=/pits?)".into());
    }
    let mut out = crate::remesh::surface_nets(&mut inside, nx, ny, nz, origin, h, op_id, 0, |x, y, z, axis, a, mid| {
        let ca = (x + (a & 1), y + ((a >> 1) & 1), z + ((a >> 2) & 1));
        let b = a | axis;
        let cb = (x + (b & 1), y + ((b >> 1) & 1), z + ((b >> 2) & 1));
        let (fa, fb) = (vals[idx(ca.0, ca.1, ca.2)], vals[idx(cb.0, cb.1, cb.2)]);
        if !(fa.is_finite() && fb.is_finite()) || (fa < 0.0) == (fb < 0.0) {
            return mid; // corner flipped by the manifold repair
        }
        let t = (fa / (fa - fb)).clamp(0.0, 1.0);
        let pa = origin + Vec3::new(ca.0 as f64, ca.1 as f64, ca.2 as f64) * h;
        let pb = origin + Vec3::new(cb.0 as f64, cb.1 as f64, cb.2 as f64) * h;
        pa.lerp(pb, t)
    })?;
    out.ensure_outward_winding();
    if let Some(t) = params.tris {
        if tri_count(&out) > t {
            out = crate::ops::decimate_mesh(&out, 1.0, Some(t), op_id)?;
        }
    }
    out.smooth_angle_deg = Some(75.0);
    out.weighted_normals = true;
    Ok(out)
}

/// Fan triangle count, as `--budget` reports it.
pub fn tri_count(m: &PolyMesh) -> usize {
    m.faces.iter().map(|f| f.verts.len().saturating_sub(2)).sum()
}

/// Area-weighted vertex normals over shared vertices.
pub fn vertex_normals(mesh: &PolyMesh) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; mesh.verts.len()];
    for fi in 0..mesh.faces.len() {
        for [a, b, c] in mesh.triangulate_face(fi) {
            let fnrm = (mesh.verts[b] - mesh.verts[a]).cross(mesh.verts[c] - mesh.verts[a]);
            n[a] += fnrm;
            n[b] += fnrm;
            n[c] += fnrm;
        }
    }
    n.iter().map(|v| if v.len_sq() > 1e-24 { v.normalized() } else { Vec3::ZERO }).collect()
}

/// Displace every vertex along its normal by `amp * fbm(p / scale)`; topology is unchanged, so a
/// watertight mesh stays watertight. Big `amp` on thin parts can self-intersect.
pub fn displace_noise(mesh: &PolyMesh, n: Noise) -> Result<PolyMesh, String> {
    if !(n.amp.is_finite() && n.scale.is_finite() && n.scale > 0.0) {
        return Err(format!("noise: needs finite amp and scale > 0 (amp={}, scale={})", n.amp, n.scale));
    }
    let normals = vertex_normals(mesh);
    let mut out = mesh.clone();
    for (v, nrm) in out.verts.iter_mut().zip(&normals) {
        *v += *nrm * (n.amp * fbm(*v, n.scale, n.seed));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::invariants::MeshInvariants;

    fn closed(m: &PolyMesh) {
        let inv = MeshInvariants::compute(m);
        assert!(inv.is_valid_solid() && inv.components == 1, "not a closed solid: {inv:?}");
    }

    #[test]
    fn blob_is_watertight_deterministic_and_on_budget() {
        let p = BlobParams {
            prims: vec![
                BlobPrim::Sphere { c: Vec3::ZERO, r: 0.1 },
                BlobPrim::Ellipsoid { c: Vec3::new(0.12, 0.0, 0.0), r: Vec3::new(0.08, 0.05, 0.04) },
                BlobPrim::Capsule { a: Vec3::new(0.0, 0.0, 0.08), b: Vec3::new(0.0, 0.0, 0.2), ra: 0.03, rb: 0.003 },
            ],
            k: 0.03,
            voxel: 0.008,
            tris: Some(800),
            noise: Some(Noise { amp: 0.01, scale: 0.05, seed: 3 }),
            pits: vec![(Vec3::new(-0.1, 0.0, 0.0), 0.03)],
            honey: vec![Honey { at: Vec3::new(0.0, -0.1, 0.0), r: 0.06, depth: 0.01, cell: 0.02 }],
            seed: 1,
            on: None,
            gap: 0.0,
        };
        let a = blob_mesh(&p, 1).unwrap();
        closed(&a);
        assert!(tri_count(&a) <= 800);
        let b = blob_mesh(&p, 1).unwrap();
        assert_eq!(a.verts, b.verts, "same inputs must give the same mesh");
        // The thorn survives; its tip is blunted where its radius drops below ~0.7 voxel.
        assert!(a.aabb().max.z > 0.15, "{:?}", a.aabb());
    }

    #[test]
    fn blob_on_body_stays_outside_it() {
        let body = crate::primitives::make_box(0.4, 0.4, 0.4, 1);
        let p = BlobParams {
            prims: vec![BlobPrim::Sphere { c: Vec3::new(0.0, 0.0, 0.2), r: 0.12 }],
            k: 0.0,
            voxel: 0.01,
            tris: None,
            noise: None,
            pits: vec![],
            honey: vec![],
            seed: 0,
            on: Some(&body),
            gap: 0.0,
        };
        let m = blob_mesh(&p, 2).unwrap();
        closed(&m);
        // The sphere sat half inside the box top: only the cap above z = 0.2 remains.
        assert!(m.aabb().min.z > 0.2 - 0.012, "{:?}", m.aabb());
        assert!(m.aabb().max.z > 0.3);
    }

    #[test]
    fn mesh_sdf_signs_box() {
        let body = crate::primitives::make_box(1.0, 1.0, 1.0, 1);
        let s = MeshSdf::new(&body);
        assert!((s.dist(Vec3::ZERO) + 0.5).abs() < 1e-9);
        assert!((s.dist(Vec3::new(0.0, 0.0, 1.0)) - 0.5).abs() < 1e-9);
        assert!((s.dist(Vec3::new(1.0, 1.0, 0.0)) - 0.5f64.hypot(0.5)).abs() < 1e-9);
    }

    #[test]
    fn noise_displacement_is_deterministic_and_keeps_topology() {
        let s = crate::primitives::make_sphere(0.2, 24, 12, 1);
        let n = Noise { amp: 0.02, scale: 0.05, seed: 9 };
        let a = displace_noise(&s, n).unwrap();
        assert_eq!(a.verts, displace_noise(&s, n).unwrap().verts);
        assert_ne!(a.verts, s.verts);
        assert_eq!(a.faces.len(), s.faces.len());
        closed(&a);
        assert!(fbm(Vec3::new(0.3, 0.1, 0.7), 0.1, 1).abs() <= 1.0);
    }
}
