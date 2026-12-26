//! Repeated detail in one operation: knurled and ribbed grips, a groove along a path on a surface,
//! copies along a path, and a web between two curves with holes in it.

use crate::math::Vec3;
use crate::mesh::PolyMesh;
use crate::boolean::{boolean_op, BoolOp};
use crate::spatial::{classify_contact, ContactKind, ShadedSurface};
use smallvec::smallvec;
use std::f64::consts::{PI, TAU};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnurlPattern {
    /// Pyramids between two crossing helices.
    Diamond,
    /// Ribs along the axis (along Y on a plate).
    Ribs,
    /// Ribs around the axis (along X on a plate).
    Rings,
}

#[derive(Clone, Copy, Debug)]
pub enum KnurlBody {
    /// Radius over the crests, height along Z; `segs` sides of `Rings`.
    Cylinder { r: f64, h: f64, segs: usize },
    /// Width X, length Y, thickness Z over the crests.
    Plate { w: f64, l: f64, t: f64 },
}

/// Most triangles of one [`make_knurl`].
const MAX_KNURL_TRIS: usize = 100_000;

/// Grid lines across `n` ribs on `len` as (position, height 0..1): valley, slope and slope share
/// what the crest (`flat` of a period) leaves. Starts and ends in a valley.
fn rib_levels(n: usize, len: f64, flat: f64) -> Vec<(f64, f64)> {
    let p = len / n as f64;
    let s = (1.0 - flat) / 3.0;
    let mut out = vec![(0.0, 0.0)];
    for i in 0..n {
        let at = |f: f64, h: f64| ((i as f64 + f) * p, h);
        if flat < 1e-6 {
            if i > 0 {
                out.push(at(0.0, 0.0));
            }
            out.push(at(0.5, 1.0));
        } else {
            out.extend([at(0.5 * s, 0.0), at(1.5 * s, 1.0), at(1.5 * s + flat, 1.0), at(2.5 * s + flat, 0.0)]);
        }
    }
    out.push((len, 0.0));
    out
}

/// A closed cylinder or plate with a knurled side (top face of a plate), tagged `knurl`. The
/// texture sinks to its floor at the ends, so caps and borders are plain. `n` counts ribs, rings or
/// diamonds around (across the width); `depth` defaults to half a diamond cell or a quarter period.
pub fn make_knurl(
    body: KnurlBody,
    pattern: KnurlPattern,
    n: usize,
    depth: Option<f64>,
    flat: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    // Width around / across, length along the ribs, and how much may be taken off.
    let (across, along, room, round) = match body {
        KnurlBody::Cylinder { r, h, .. } => (TAU * r, h, r, true),
        KnurlBody::Plate { w, l, t } => (w, l, t, false),
    };
    if ![across, along, room].iter().all(|v| v.is_finite() && *v > 1e-9) {
        return Err("knurl: sizes must be finite and > 0".into());
    }
    let least = if round && pattern != KnurlPattern::Rings { 3 } else { 1 };
    if n < least || n > 512 {
        return Err(format!("knurl: n must be {least}..512, got {n}"));
    }
    if !(0.0..=0.8).contains(&flat) {
        return Err(format!("knurl: flat is the crest's share of a period, 0..0.8, got {flat}"));
    }
    let period = if pattern == KnurlPattern::Rings { along } else { across } / n as f64;
    let d = depth.unwrap_or(0.25 * period);
    if !d.is_finite() || d <= 0.0 || d >= 0.9 * room {
        return Err(format!("knurl: depth must be > 0 and under 0.9 of the radius or thickness ({room}), got {d}; raise n or set depth="));
    }
    let faded = |len: f64| {
        (len > 2.2 * d)
            .then(|| vec![(0.0, 0.0), (d, 1.0), (len - d, 1.0), (len, 0.0)])
            .ok_or_else(|| format!("knurl: the ribs are {len} long, too short for depth {d}"))
    };
    let (us, vs) = match pattern {
        KnurlPattern::Diamond => {
            let cell = 0.5 * period;
            let rows = ((along / cell).round() as usize).max(2);
            let line = |k: usize, len: f64| (0..=k).map(|i| (len * i as f64 / k as f64, 1.0)).collect();
            (line(2 * n, across), line(rows, along))
        }
        KnurlPattern::Ribs => (rib_levels(n, across, flat), faded(along)?),
        KnurlPattern::Rings => {
            let us = match body {
                KnurlBody::Cylinder { segs, .. } => {
                    let k = segs.clamp(3, 128);
                    (0..=k).map(|i| (across * i as f64 / k as f64, 1.0)).collect()
                }
                KnurlBody::Plate { .. } => faded(across)?,
            };
            (us, rib_levels(n, along, flat))
        }
    };
    let (nu, nv) = (us.len(), vs.len());
    if 2 * nu * nv > MAX_KNURL_TRIS {
        return Err(format!("knurl: about {} triangles (limit {MAX_KNURL_TRIS}); lower n or shorten it", 2 * nu * nv));
    }
    // The seam of a cylinder: the last column is the first one.
    let cols = if round { nu - 1 } else { nu };
    let height = |i: usize, j: usize| {
        let border = j == 0 || j == nv - 1 || (!round && (i == 0 || i == nu - 1));
        match pattern {
            _ if border => 0.0,
            KnurlPattern::Diamond => ((i % cols + j) % 2) as f64,
            _ => us[i].1 * vs[j].1,
        }
    };
    let mut m = PolyMesh::new();
    for (j, v) in vs.iter().enumerate() {
        for (i, u) in us.iter().enumerate().take(cols) {
            let sunk = d * (1.0 - height(i, j));
            m.add_vert(match body {
                KnurlBody::Cylinder { r, h, .. } => {
                    let (s, c) = (u.0 / r).sin_cos();
                    Vec3::new((r - sunk) * c, (r - sunk) * s, v.0 - 0.5 * h)
                }
                KnurlBody::Plate { w, l, t } => Vec3::new(u.0 - 0.5 * w, v.0 - 0.5 * l, 0.5 * t - sunk),
            });
        }
    }
    let id = |i: usize, j: usize| j * cols + i % cols;
    let side = if round { "side" } else { "top" };
    let add = |m: &mut PolyMesh, f: &[usize]| {
        let fi = m.add_face(smallvec::SmallVec::from_slice(f), op_id, Some(side));
        m.faces[fi].add_tag("knurl");
    };
    for j in 0..nv - 1 {
        for i in 0..nu - 1 {
            let q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
            let [a, b, c, e] = q.map(|(i, j)| id(i, j));
            let [ha, hb, hc, he] = q.map(|(i, j)| height(i, j));
            if (ha == hb && he == hc) || (ha == he && hb == hc) {
                add(&mut m, &[a, b, c, e]);
            } else if ha + hc <= hb + he {
                // Split along the valley, so that a diamond keeps its four faces.
                add(&mut m, &[a, b, c]);
                add(&mut m, &[a, c, e]);
            } else {
                add(&mut m, &[a, b, e]);
                add(&mut m, &[b, c, e]);
            }
        }
    }
    match body {
        KnurlBody::Cylinder { .. } => {
            m.add_face((0..cols).rev().collect::<smallvec::SmallVec<[usize; 4]>>(), op_id, Some("bottom"));
            m.add_face((0..cols).map(|i| id(i, nv - 1)).collect::<smallvec::SmallVec<[usize; 4]>>(), op_id, Some("top"));
        }
        KnurlBody::Plate { w, l, t } => {
            let foot = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)].map(|(x, y)| m.add_vert(Vec3::new(x * w, y * l, -0.5 * t)));
            m.add_face(smallvec![foot[3], foot[2], foot[1], foot[0]], op_id, Some("bottom"));
            let rims: [(Vec<usize>, &str); 4] = [
                ((0..nu).map(|i| id(i, 0)).collect(), "front"),
                ((0..nv).map(|j| id(nu - 1, j)).collect(), "right"),
                ((0..nu).rev().map(|i| id(i, nv - 1)).collect(), "back"),
                ((0..nv).rev().map(|j| id(0, j)).collect(), "left"),
            ];
            for (k, (rim, tag)) in rims.iter().enumerate() {
                // A fan from the foot: the rim's points are in one line.
                let (a, b) = (foot[k], foot[(k + 1) % 4]);
                m.add_face(smallvec![a, b, rim[rim.len() - 1]], op_id, Some(tag));
                for s in rim.windows(2) {
                    m.add_face(smallvec![a, s[1], s[0]], op_id, Some(tag));
                }
            }
        }
    }
    Ok(m)
}

/// A polyline measured by length.
struct Line {
    pts: Vec<Vec3>,
    /// Length up to each point, and the total at the end.
    at: Vec<f64>,
    closed: bool,
}

impl Line {
    /// Repeated points are dropped; a path whose last point is its first is closed.
    fn new(path: &[Vec3], closed: bool, op: &str) -> Result<Self, String> {
        if path.iter().any(|p| !p.is_finite()) {
            return Err(format!("{op}: path points must be finite"));
        }
        let size = path.iter().map(|p| (*p - path[0]).len()).fold(0.0, f64::max);
        let mut pts: Vec<Vec3> = Vec::with_capacity(path.len());
        for &p in path {
            if pts.last().is_none_or(|q| (p - *q).len() > 1e-9 * size) {
                pts.push(p);
            }
        }
        let mut closed = closed;
        if pts.len() > 3 && (pts[0] - pts[pts.len() - 1]).len() <= 1e-9 * size {
            pts.pop();
            closed = true;
        }
        if pts.len() < if closed { 3 } else { 2 } {
            return Err(format!("{op}: the path needs at least {} different points", if closed { 3 } else { 2 }));
        }
        let mut at = vec![0.0];
        for k in 0..if closed { pts.len() } else { pts.len() - 1 } {
            at.push(at[k] + (pts[(k + 1) % pts.len()] - pts[k]).len());
        }
        Ok(Self { pts, at, closed })
    }

    fn len(&self) -> f64 {
        self.at[self.at.len() - 1]
    }

    fn dir(&self, k: usize) -> Vec3 {
        (self.pts[(k + 1) % self.pts.len()] - self.pts[k]).normalized()
    }

    /// Point and unit direction at length `s`; on a corner the mean of its two directions.
    fn sample(&self, s: f64) -> (Vec3, Vec3) {
        let last = self.at.len() - 2;
        let k = self.at.partition_point(|&a| a <= s).saturating_sub(1).min(last);
        let eps = 1e-9 * self.len();
        let p = self.pts[k] + self.dir(k) * (s - self.at[k]);
        let corner = if s - self.at[k] <= eps {
            if k > 0 { Some((k - 1, k)) } else { self.closed.then_some((last, 0)) }
        } else if self.at[k + 1] - s <= eps {
            if k < last { Some((k, k + 1)) } else { self.closed.then_some((last, 0)) }
        } else {
            None
        };
        let t = corner.map_or(Vec3::ZERO, |(a, b)| (self.dir(a) + self.dir(b)).normalized());
        (p, if t.len_sq() > 0.5 { t } else { self.dir(k) })
    }

    /// Normal of the plane the path turns in, its largest coordinate positive; `None` when straight.
    fn plane_normal(&self) -> Option<Vec3> {
        let c = self.pts[0];
        let sum = self.pts.windows(2).fold(Vec3::ZERO, |n, w| n + (w[0] - c).cross(w[1] - c));
        let n = (sum.len() > 1e-6 * self.len() * self.len()).then(|| sum.normalized())?;
        let big = [n.x, n.y, n.z].into_iter().fold(0.0, |a: f64, b| if b.abs() > a.abs() + 1e-9 { b } else { a });
        Some(if big < 0.0 { -n } else { n })
    }
}

/// How [`copies_along`] spaces its copies.
#[derive(Clone, Copy, Debug)]
pub enum Spacing {
    Count(usize),
    /// Rounded, so that whole steps fill the path.
    Step(f64),
}

/// Copies of `mesh` at even distances along a path: its +X along the path, its +Z toward `up` (the
/// normal of a closed path's plane, else `world_up`), each turned `twist` degrees about the path more
/// than the one before. Copies that go through each other are united, the others only put together.
#[expect(clippy::too_many_arguments, reason = "one layout with its options")]
pub fn copies_along(
    mesh: &PolyMesh,
    path: &[Vec3],
    closed: bool,
    spacing: Spacing,
    up: Option<Vec3>,
    world_up: Vec3,
    twist: f64,
    max_faces: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    const MAX_COPIES: usize = 512;
    let line = Line::new(path, closed, "along")?;
    let gaps = usize::from(!line.closed);
    let n = match spacing {
        Spacing::Count(n) => n,
        Spacing::Step(s) if s.is_finite() && s > 0.0 => (line.len() / s).round().min(1e6) as usize + gaps,
        Spacing::Step(s) => return Err(format!("along: step must be > 0, got {s}")),
    };
    if n == 0 || n > MAX_COPIES {
        return Err(format!("along: 1..{MAX_COPIES} copies, got {n}"));
    }
    let spots: Vec<(Vec3, Vec3)> = (0..n).map(|i| line.sample(line.len() * i as f64 / (n - gaps).max(1) as f64)).collect();
    let up = match up {
        Some(v) if v.len_sq() > 1e-18 => v.normalized(),
        Some(_) => return Err("along: up must not be zero".into()),
        None if line.closed => line.plane_normal().unwrap_or(world_up),
        None if spots.iter().all(|(_, t)| t.dot(world_up).abs() < 0.99) => world_up,
        None => line.plane_normal().unwrap_or(if world_up.x.abs() < 0.9 { Vec3::X } else { Vec3::Y }),
    };
    let mut out = PolyMesh::new();
    let mut placed: Vec<PolyMesh> = Vec::with_capacity(n);
    for (i, &(p, t)) in spots.iter().enumerate() {
        let side = up.cross(t);
        if side.len() < 1e-3 {
            return Err(format!("along: the path runs along up=({:.3}, {:.3}, {:.3}) at copy {i}; give another up=", up.x, up.y, up.z));
        }
        let side = side.normalized();
        let (s, c) = (twist * i as f64).to_radians().sin_cos();
        let z0 = t.cross(side);
        let (y, z) = (side * c + z0 * s, z0 * c - side * s);
        let mut one = mesh.clone();
        one.rotate_mat3(&[[t.x, y.x, z.x], [t.y, y.y, z.y], [t.z, y.z, z.z]]);
        one.translate(p);
        let bb = one.aabb();
        let hits = placed.iter().any(|q| {
            q.aabb().overlaps(&bb, 1e-5)
                && !matches!(classify_contact(q, &one, 0.0, None).0, ContactKind::Disjoint | ContactKind::NearGap)
        });
        if out.faces.is_empty() {
            out = one.clone();
        } else if hits {
            out = boolean_op(&out, &one, BoolOp::Union, None, op_id)?;
        } else {
            out.append_mesh(&one);
        }
        if max_faces > 0 && out.faces.len() > max_faces {
            return Err(format!("along: more than {max_faces} faces; fewer copies, a simpler part, or inst(part, at=[...], rot=[...])"));
        }
        placed.push(one);
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrooveShape {
    V,
    Flat,
    Round,
}

/// The tool that cuts a groove `w` wide and `d` deep into `mesh` along a path. The path is put on the
/// surface first: along `dir` when given, else onto the nearest point.
#[expect(clippy::too_many_arguments, reason = "one cut with its options")]
pub fn groove_cutter(
    mesh: &PolyMesh,
    path: &[Vec3],
    closed: bool,
    w: f64,
    d: f64,
    shape: GrooveShape,
    dir: Option<Vec3>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if ![w, d].iter().all(|v| v.is_finite() && *v > 1e-9) {
        return Err(format!("groove: w and d must be > 0, got w={w}, d={d}"));
    }
    let line = Line::new(path, closed, "groove")?;
    let dir = match dir {
        Some(v) if v.len_sq() > 1e-18 => Some(v.normalized()),
        Some(_) => return Err("groove: dir must not be zero".into()),
        None => None,
    };
    let surf = ShadedSurface::new(mesh, 35.0);
    let bb = mesh.aabb();
    let reach = 2.0 * (bb.size().len() + line.pts.iter().map(|p| (*p - bb.center()).len()).fold(0.0, f64::max));
    let put = |p: Vec3| -> Result<(Vec3, Vec3), String> {
        let hit = match dir {
            Some(v) => surf.cast(p - v * reach, v, 2.0 * reach),
            None => surf.nearest(p),
        };
        let (ti, q) = hit.ok_or_else(|| format!("groove: path point ({:.4}, {:.4}, {:.4}) misses the part along dir", p.x, p.y, p.z))?;
        Ok((q, surf.normal_at(ti, q)))
    };
    // Points on the surface, denser where it curves away from the straight line between two of them.
    let mut spots: Vec<(Vec3, Vec3)> = Vec::new();
    let ends: Vec<(Vec3, Vec3)> = line.pts.iter().map(|&p| put(p)).collect::<Result<_, _>>()?;
    let n = ends.len();
    for k in 0..line.at.len() - 1 {
        let b = ends[(k + 1) % n];
        let mut left = vec![(b, 0)];
        let mut a = ends[k];
        spots.push(a);
        while let Some(&(b, depth)) = left.last() {
            let mid = (a.0 + b.0) * 0.5;
            let on = put(mid)?;
            if depth < 6 && (on.0 - mid).len() > 0.08 * d.min(w) {
                left.pop();
                left.extend([(b, depth + 1), (on, depth + 1)]);
            } else {
                left.pop();
                if !left.is_empty() {
                    spots.push(b);
                }
                a = b;
            }
        }
    }
    if !line.closed {
        spots.push(ends[n - 1]);
    }
    let m = spots.len();
    let next = |i: usize| if i + 1 < m { Some(i + 1) } else { line.closed.then_some(0) };
    for i in 0..m {
        if let Some(j) = next(i).filter(|&j| spots[i].1.dot(spots[j].1) < 0.6) {
            let p = (spots[i].0 + spots[j].0) * 0.5;
            return Err(format!("groove: the path crosses a sharp edge near ({:.4}, {:.4}, {:.4}); end it there and start another groove", p.x, p.y, p.z));
        }
    }
    // Section across the path: (sideways, out of the surface).
    let (hw, out) = (0.5 * w, 0.5 * d + 0.1 * w);
    let section: Vec<(f64, f64)> = match shape {
        GrooveShape::V => {
            let wide = hw * (1.0 + out / d);
            vec![(-wide, out), (0.0, -d), (wide, out)]
        }
        GrooveShape::Flat => vec![(-hw, out), (-hw, -d), (hw, -d), (hw, out)],
        GrooveShape::Round => {
            let arc = (0..=6).map(|k| PI * k as f64 / 6.0).map(|a| (-hw * a.cos(), -d * a.sin()));
            [(-hw, out)].into_iter().chain(arc).chain([(hw, out)]).collect()
        }
    };
    let k = section.len();
    let mut tool = PolyMesh::new();
    for (i, &(p, nrm)) in spots.iter().enumerate() {
        let before = if i > 0 { Some(i - 1) } else { line.closed.then_some(m - 1) };
        let sides: Vec<Vec3> = [before.map(|b| p - spots[b].0), next(i).map(|a| spots[a].0 - p)]
            .into_iter()
            .flatten()
            .map(|t| t.cross(nrm).normalized())
            .collect();
        let mean = sides.iter().fold(Vec3::ZERO, |s, v| s + *v).normalized();
        let fit = mean.dot(sides[0]);
        if fit < 0.3 {
            return Err(format!("groove: the path turns back on itself near ({:.4}, {:.4}, {:.4})", p.x, p.y, p.z));
        }
        for &(x, y) in &section {
            tool.add_vert(p + mean * (x / fit) + nrm * y);
        }
    }
    for i in 0..m {
        let Some(j) = next(i) else { break };
        for c in 0..k {
            let e = (c + 1) % k;
            let q = [i * k + c, i * k + e, j * k + e, j * k + c];
            tool.add_face(smallvec![q[0], q[1], q[2]], op_id, Some("groove"));
            tool.add_face(smallvec![q[0], q[2], q[3]], op_id, Some("groove"));
        }
    }
    if !line.closed {
        tool.add_face((0..k).rev().collect::<smallvec::SmallVec<[usize; 4]>>(), op_id, Some("groove"));
        tool.add_face((0..k).map(|c| (m - 1) * k + c).collect::<smallvec::SmallVec<[usize; 4]>>(), op_id, Some("groove"));
    }
    tool.ensure_outward_winding();
    Ok(tool)
}

/// A round hole of a [`make_web`]: place along the curves and from the first to the second, both
/// 0..1, and its radius in model units.
pub type WebHole = (f64, f64, f64);

/// A sheet `t` thick stretched between two curves, cut in `segs` columns, with round holes.
pub fn make_web(a: &[Vec3], b: &[Vec3], t: f64, segs: usize, holes: &[WebHole], hole_segs: usize, op_id: u32) -> Result<PolyMesh, String> {
    if !t.is_finite() || t <= 1e-9 {
        return Err(format!("web: t must be > 0, got {t}"));
    }
    let (la, lb) = (Line::new(a, false, "web")?, Line::new(b, false, "web")?);
    if la.closed || lb.closed {
        return Err("web: the curves must be open; make a ring of two webs".into());
    }
    let segs = segs.clamp(1, crate::deform::MAX_DEFORM_SLABS);
    let row = |l: &Line| -> Vec<Vec3> { (0..=segs).map(|i| l.sample(l.len() * i as f64 / segs as f64).0).collect() };
    let (ra, rb) = (row(&la), row(&lb));
    // Flat pattern: x along the curves, y from the first to the second, about true to size.
    let len = 0.5 * (la.len() + lb.len());
    let wide = ra.iter().zip(&rb).map(|(p, q)| (*q - *p).len()).sum::<f64>() / (segs + 1) as f64;
    if wide < 1e-9 {
        return Err("web: the two curves are the same".into());
    }
    // The point of the web at (0..1, 0..1), flat between columns.
    let point = |u: f64, v: f64| {
        let x = u.clamp(0.0, 1.0) * segs as f64;
        let k = (x as usize).min(segs - 1);
        let f = x - k as f64;
        ra[k].lerp(ra[k + 1], f).lerp(rb[k].lerp(rb[k + 1], f), v)
    };
    let normal = |k: usize, v: f64| {
        let along = point((k + 1).min(segs) as f64 / segs as f64, v) - point(k.saturating_sub(1) as f64 / segs as f64, v);
        along.cross(rb[k] - ra[k]).normalized()
    };
    let mut loops = vec![vec![(0.0, 0.0), (len, 0.0), (len, wide), (0.0, wide)]];
    for (i, &(u, v, r)) in holes.iter().enumerate() {
        if !((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) && r.is_finite() && r > 0.0) {
            return Err(format!("web: hole {i} is (along 0..1, across 0..1, radius), got ({u}, {v}, {r})"));
        }
        // How much the pattern is stretched here, so that the hole comes out round.
        let h = 0.5 / segs as f64;
        let sx = (point(u + h, v) - point(u - h, v)).len() / ((u + h).min(1.0) - (u - h).max(0.0)) / len;
        let sy = (point(u, 1.0) - point(u, 0.0)).len() / wide;
        let ring = (0..hole_segs).map(|k| TAU * k as f64 / hole_segs as f64);
        loops.push(ring.map(|g| (u * len + r * g.cos() / sx, v * wide + r * g.sin() / sy)).collect());
    }
    let flat = crate::curves::make_extrude_2d_with_holes(&loops[0], &loops[1..], -0.5 * t, 0.5 * t, op_id).map_err(|e| e.replace("extrude2d", "web:"))?;
    let mut m = crate::deform::subdivide_across_axis(&flat, 'x', segs, op_id);
    for p in &mut m.verts {
        let (u, v) = (p.x / len, p.y / wide);
        let x = u.clamp(0.0, 1.0) * segs as f64;
        let k = (x as usize).min(segs - 1);
        let nrm = normal(k, v).lerp(normal(k + 1, v), x - k as f64).normalized();
        *p = point(u, v) + nrm * p.z;
    }
    m.clear_surfaces();
    m.ensure_outward_winding();
    Ok(m)
}
