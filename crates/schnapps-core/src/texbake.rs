//! Texture bakes for big props: a generated non-overlapping `uv2` (glTF `TEXCOORD_1`) atlas with
//! ray-traced ambient occlusion (glTF `occlusionTexture`, `texCoord: 1`) and an edge-wear mask.
//!
//! `uv2` charts: faces grouped by the signed dominant axis of their normal and edge connectivity,
//! box-projected (uniform texel density, at least 2 texels per side), shelf-packed with
//! `2 * margin` texels between charts. A chart whose projection folds onto itself (helical
//! surfaces) is split into single faces. Each covered texel is traced like a vertex in
//! [`crate::bake`], smoothed 3×3 inside its chart, then dilated `margin` texels into the gutter.

use crate::bake::{corner_normals, occlusion_par, set_of, AoParams, Occluders, WearParams};
use crate::math::Vec3;
use crate::mesh::{Material, PolyMesh, Texture};
use std::collections::HashMap;
use std::sync::Arc;

/// `bake_ao_tex` parameters.
#[derive(Debug, Clone, Copy)]
pub struct TexBakeParams {
    /// Square atlas side in texels.
    pub size: u32,
    /// Texels each chart is dilated past its edge (charts are `2 * margin` apart).
    pub margin: u32,
    /// Refinement fields are ignored.
    pub ao: AoParams,
    /// Edge-wear mask (`edge`, `cavity`, `samples`, `width`); `None` = no wear texture.
    pub wear: Option<WearParams>,
}

impl Default for TexBakeParams {
    fn default() -> Self {
        Self {
            size: 1024,
            margin: 4,
            ao: AoParams::default(),
            wear: Some(WearParams::default()),
        }
    }
}

/// What a texture bake produced.
#[derive(Debug, Clone, Default)]
pub struct TexBakeStats {
    pub charts: usize,
    /// Texels covered by some triangle (before dilation).
    pub texels: usize,
    /// Texels claimed by two triangles (rasterisation ties; 0 when charts are clean).
    pub overlap: usize,
    /// Charts split into single faces because their projection folded.
    pub split: usize,
}

struct Chart {
    mesh: usize,
    faces: Vec<usize>,
    axis: usize,
    /// In-plane rotation `(cos, sin)` giving the chart its smallest bounding box, wider than tall.
    rot: [f64; 2],
    lo: [f64; 2],
    hi: [f64; 2],
    /// Texels per model unit along each chart axis (after rotation).
    scale: [f64; 2],
    /// Texel position of the chart's `lo` corner.
    at: [f64; 2],
}

fn comp(v: Vec3, i: usize) -> f64 {
    match i {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

/// Signed dominant axis class `0..6` (x+, x-, y+, y-, z+, z-).
fn class_of(n: Vec3) -> usize {
    let a = [n.x.abs(), n.y.abs(), n.z.abs()];
    let ax = if a[2] >= a[0] && a[2] >= a[1] {
        2
    } else if a[1] >= a[0] {
        1
    } else {
        0
    };
    ax * 2 + (comp(n, ax) < 0.0) as usize
}

fn project(p: Vec3, axis: usize) -> [f64; 2] {
    match axis {
        0 => [p.y, p.z],
        1 => [p.x, p.z],
        _ => [p.x, p.y],
    }
}

impl Chart {
    /// Texel coordinates of a model-space point on this chart.
    fn texel(&self, p: Vec3) -> [f64; 2] {
        let q = rotate(project(p, self.axis), self.rot);
        [self.at[0] + (q[0] - self.lo[0]) * self.scale[0], self.at[1] + (q[1] - self.lo[1]) * self.scale[1]]
    }

    /// Chart extent in model units (after rotation).
    fn extent(&self) -> [f64; 2] {
        [self.hi[0] - self.lo[0], self.hi[1] - self.lo[1]]
    }
}

fn rotate(q: [f64; 2], r: [f64; 2]) -> [f64; 2] {
    [r[0] * q[0] + r[1] * q[1], -r[1] * q[0] + r[0] * q[1]]
}

fn bbox(pts: &[[f64; 2]], r: [f64; 2]) -> ([f64; 2], [f64; 2]) {
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for &q in pts {
        let q = rotate(q, r);
        for k in 0..2 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    (lo, hi)
}

/// Rotation (3° steps) with the smallest bounding box, then turned so the box is wider than tall:
/// slanted bevel strips otherwise waste most of their rectangle.
fn best_rotation(pts: &[[f64; 2]]) -> [f64; 2] {
    let area = |r| {
        let (lo, hi) = bbox(pts, r);
        (hi[0] - lo[0]) * (hi[1] - lo[1])
    };
    let mut best = [1.0, 0.0];
    let mut best_a = area(best) * 0.99; // keep axis-aligned unless clearly smaller
    for i in 1..30 {
        let t = (i as f64 * 3.0).to_radians();
        let r = [t.cos(), t.sin()];
        let a = area(r);
        if a < best_a {
            best = r;
            best_a = a;
        }
    }
    let (lo, hi) = bbox(pts, best);
    if hi[1] - lo[1] > hi[0] - lo[0] {
        best = [-best[1], best[0]]; // +90°
    }
    best
}

fn edge_faces(m: &PolyMesh) -> HashMap<(usize, usize), Vec<usize>> {
    let mut map: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (fi, f) in m.faces.iter().enumerate() {
        let k = f.verts.len();
        for i in 0..k {
            let (a, b) = (f.verts[i], f.verts[(i + 1) % k]);
            map.entry((a.min(b), a.max(b))).or_default().push(fi);
        }
    }
    map
}

/// Charts of every mesh; faces flagged in `single` become one-face charts.
fn build_charts(meshes: &[PolyMesh], single: &[Vec<bool>]) -> Vec<Chart> {
    let mut charts = Vec::new();
    for (mi, m) in meshes.iter().enumerate() {
        let class: Vec<usize> = (0..m.faces.len()).map(|fi| class_of(m.face_normal(fi))).collect();
        let edges = edge_faces(m);
        let mut seen = vec![false; m.faces.len()];
        for seed in 0..m.faces.len() {
            if seen[seed] {
                continue;
            }
            seen[seed] = true;
            let mut faces = vec![seed];
            if !single[mi][seed] {
                let mut i = 0;
                while i < faces.len() {
                    let f = &m.faces[faces[i]];
                    let k = f.verts.len();
                    for e in 0..k {
                        let (a, b) = (f.verts[e], f.verts[(e + 1) % k]);
                        for &g in &edges[&(a.min(b), a.max(b))] {
                            if !seen[g] && !single[mi][g] && class[g] == class[seed] {
                                seen[g] = true;
                                faces.push(g);
                            }
                        }
                    }
                    i += 1;
                }
            }
            let axis = class[seed] / 2;
            let pts: Vec<[f64; 2]> = faces
                .iter()
                .flat_map(|&fi| m.faces[fi].verts.iter().map(move |&vi| project(m.verts[vi], axis)))
                .collect();
            let rot = best_rotation(&pts);
            let (lo, hi) = bbox(&pts, rot);
            charts.push(Chart {
                mesh: mi,
                faces,
                axis,
                rot,
                lo,
                hi,
                scale: [0.0; 2],
                at: [0.0; 2],
            });
        }
    }
    charts
}

/// Shelf-pack all charts at one uniform density: the largest (bisected) at which everything fits.
fn pack(charts: &mut [Chart], size: u32, margin: u32) -> Result<(), String> {
    let side = size as f64;
    let pad = 2.0 * margin as f64;
    let px = |c: &Chart, density: f64| -> [f64; 2] {
        let e = c.extent();
        [(e[0] * density).max(2.0).ceil(), (e[1] * density).max(2.0).ceil()]
    };
    let try_pack = |density: f64| -> Option<Vec<(usize, [f64; 2], [f64; 2])>> {
        let mut order: Vec<usize> = (0..charts.len()).collect();
        order.sort_by(|&a, &b| px(&charts[b], density)[1].total_cmp(&px(&charts[a], density)[1]).then(a.cmp(&b)));
        let (mut x, mut y, mut shelf) = (0.0f64, 0.0f64, 0.0f64);
        let mut place = Vec::with_capacity(charts.len());
        for ci in order {
            let d = px(&charts[ci], density);
            let (w, h) = (d[0] + pad, d[1] + pad);
            if x + w > side {
                x = 0.0;
                y += shelf;
                shelf = 0.0;
            }
            if x + w > side || y + h > side {
                return None;
            }
            place.push((ci, [x + margin as f64, y + margin as f64], d));
            x += w;
            shelf = shelf.max(h);
        }
        Some(place)
    };
    let area: f64 = charts.iter().map(|c| c.extent()[0].max(1e-9) * c.extent()[1].max(1e-9)).sum();
    let mut hi = side / area.sqrt().max(1e-12); // never fits better than 100 % fill
    let mut lo = hi;
    let mut best = None;
    for _ in 0..80 {
        lo *= 0.8;
        if let Some(p) = try_pack(lo) {
            best = Some(p);
            break;
        }
        hi = lo;
    }
    let Some(mut best) = best else {
        return Err(format!(
            "bake_ao_tex: {} uv2 charts do not fit a {size}² atlas with margin {margin}; raise size or lower margin",
            charts.len()
        ));
    };
    for _ in 0..10 {
        let mid = 0.5 * (lo + hi);
        match try_pack(mid) {
            Some(p) => {
                best = p;
                lo = mid;
            }
            None => hi = mid,
        }
    }
    for (ci, at, d) in best {
        let c = &mut charts[ci];
        let e = c.extent();
        // Stretch to the integer texel box (keeps tiny charts at >= 2 texels a side).
        c.scale = [d[0] / e[0].max(1e-12), d[1] / e[1].max(1e-12)];
        c.at = at;
    }
    Ok(())
}

/// One covered texel: atlas index, chart, mesh, face, triangle corners (face-local), world point,
/// shading normal.
struct Texel {
    idx: usize,
    chart: u32,
    mesh: u32,
    face: u32,
    tri: [usize; 3],
    p: Vec3,
    n: Vec3,
}

/// Texel position of `(chart, face, corner)`.
type TexelOf<'a> = &'a dyn Fn(&Chart, usize, usize) -> [f64; 2];

/// Rasterise every chart triangle at texel centres (top-left fill rule). Returns the texels and
/// the per-chart count of texels already claimed by another triangle.
fn rasterise(meshes: &[PolyMesh], charts: &[Chart], size: u32, texel_of: TexelOf) -> (Vec<Texel>, Vec<usize>) {
    let side = size as usize;
    let mut owner = vec![u32::MAX; side * side];
    let mut texels = Vec::new();
    let mut dup = vec![0usize; charts.len()];
    let normals: Vec<(Vec<Vec3>, Vec<usize>)> = meshes.iter().map(corner_normals).collect();
    for (ci, c) in charts.iter().enumerate() {
        let m = &meshes[c.mesh];
        let (ns, offs) = &normals[c.mesh];
        for &fi in &c.faces {
            let f = &m.faces[fi];
            for t in m.triangulate_face_corners(fi) {
                let mut tri = t;
                let mut q = tri.map(|k| texel_of(c, fi, k));
                let area = (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[1][1] - q[0][1]) * (q[2][0] - q[0][0]);
                if area.abs() < 1e-12 {
                    continue;
                }
                if area < 0.0 {
                    tri.swap(1, 2);
                    q.swap(1, 2);
                }
                let area = area.abs();
                let x0 = (q.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min) - 0.5).floor().max(0.0) as usize;
                let x1 = ((q.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max) - 0.5).ceil() as usize).min(side - 1);
                let y0 = (q.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min) - 0.5).floor().max(0.0) as usize;
                let y1 = ((q.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max) - 0.5).ceil() as usize).min(side - 1);
                // Edge k is opposite corner k; a shared edge is walked in opposite directions by its
                // two triangles, so exactly one of them owns texel centres lying on it.
                let edge = |k: usize| (q[(k + 1) % 3], q[(k + 2) % 3]);
                let top_left: [bool; 3] = std::array::from_fn(|k| {
                    let (a, b) = edge(k);
                    let d = [b[0] - a[0], b[1] - a[1]];
                    d[1] < 0.0 || (d[1] == 0.0 && d[0] > 0.0)
                });
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        let pc = [x as f64 + 0.5, y as f64 + 0.5];
                        let mut w = [0.0f64; 3];
                        let mut inside = true;
                        for k in 0..3 {
                            let (a, b) = edge(k);
                            // Evaluate from the lexicographically smaller end so the two triangles
                            // sharing this edge get exactly opposite values (no double-claimed ties).
                            let e = if (a[0], a[1]) <= (b[0], b[1]) {
                                (b[0] - a[0]) * (pc[1] - a[1]) - (b[1] - a[1]) * (pc[0] - a[0])
                            } else {
                                -((a[0] - b[0]) * (pc[1] - b[1]) - (a[1] - b[1]) * (pc[0] - b[0]))
                            };
                            if e < 0.0 || (e == 0.0 && !top_left[k]) {
                                inside = false;
                                break;
                            }
                            w[k] = e / area;
                        }
                        if !inside {
                            continue;
                        }
                        let idx = y * side + x;
                        if owner[idx] != u32::MAX {
                            dup[ci] += 1;
                            continue;
                        }
                        owner[idx] = ci as u32;
                        let mut p = Vec3::ZERO;
                        let mut n = Vec3::ZERO;
                        for k in 0..3 {
                            p = p + m.verts[f.verts[tri[k]]] * w[k];
                            n = n + ns[offs[fi] + tri[k]] * w[k];
                        }
                        let n = if n.len_sq() > 1e-24 { n.normalized() } else { m.face_normal(fi) };
                        texels.push(Texel { idx, chart: ci as u32, mesh: c.mesh as u32, face: fi as u32, tri, p, n });
                    }
                }
            }
        }
    }
    (texels, dup)
}

/// Per face: feature edges `(a, b, k)`, `k > 0` convex, `k < 0` concave, `|k|` from the dihedral angle.
fn feature_edges(m: &PolyMesh, gain: f32) -> Vec<Vec<(Vec3, Vec3, f32)>> {
    let edges = edge_faces(m);
    let centroid = |fi: usize| {
        let f = &m.faces[fi];
        f.verts.iter().fold(Vec3::ZERO, |s, &v| s + m.verts[v]) * (1.0 / f.verts.len() as f64)
    };
    (0..m.faces.len())
        .map(|fi| {
            let f = &m.faces[fi];
            let n = m.face_normal(fi);
            let k = f.verts.len();
            let mut out = Vec::new();
            for e in 0..k {
                let (a, b) = (f.verts[e], f.verts[(e + 1) % k]);
                let list = &edges[&(a.min(b), a.max(b))];
                let Some(&g) = list.iter().find(|&&g| g != fi) else { continue };
                if list.len() != 2 {
                    continue;
                }
                let strength = (gain * (1.0 - n.dot(m.face_normal(g))) as f32).clamp(0.0, 1.0);
                if strength < 0.02 {
                    continue;
                }
                let (pa, pb) = (m.verts[a], m.verts[b]);
                let convex = n.dot(centroid(g) - (pa + pb) * 0.5) < 0.0;
                out.push((pa, pb, if convex { strength } else { -strength }));
            }
            out
        })
        .collect()
}

fn seg_dist(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let d = b - a;
    let t = ((p - a).dot(d) / d.len_sq().max(1e-24)).clamp(0.0, 1.0);
    (p - (a + d * t)).len()
}

/// 3×3 mean over covered texels of the same chart (cuts the per-texel ray noise).
fn smooth(val: &[f32], owner: &[u32], side: usize) -> Vec<f32> {
    let mut out = val.to_vec();
    for y in 0..side {
        for x in 0..side {
            let i = y * side + x;
            if owner[i] == u32::MAX {
                continue;
            }
            let (mut s, mut c) = (0.0f32, 0.0f32);
            for yy in y.saturating_sub(1)..=(y + 1).min(side - 1) {
                for xx in x.saturating_sub(1)..=(x + 1).min(side - 1) {
                    let j = yy * side + xx;
                    if owner[j] == owner[i] {
                        s += val[j];
                        c += 1.0;
                    }
                }
            }
            out[i] = s / c;
        }
    }
    out
}

/// Grow covered texels `passes` rings into the empty gutter (mean of covered 8-neighbours), then
/// fill the rest with `bg`. Returns 8-bit grey RGB.
fn dilate_to_rgb(mut val: Vec<f32>, owner: &[u32], side: usize, passes: u32, bg: f32) -> Vec<u8> {
    let mut filled: Vec<bool> = owner.iter().map(|&o| o != u32::MAX).collect();
    for _ in 0..passes {
        let mut add = Vec::new();
        for y in 0..side {
            for x in 0..side {
                let i = y * side + x;
                if filled[i] {
                    continue;
                }
                let (mut s, mut c) = (0.0f32, 0.0f32);
                for yy in y.saturating_sub(1)..=(y + 1).min(side - 1) {
                    for xx in x.saturating_sub(1)..=(x + 1).min(side - 1) {
                        let j = yy * side + xx;
                        if filled[j] {
                            s += val[j];
                            c += 1.0;
                        }
                    }
                }
                if c > 0.0 {
                    add.push((i, s / c));
                }
            }
        }
        if add.is_empty() {
            break;
        }
        for (i, v) in add {
            val[i] = v;
            filled[i] = true;
        }
    }
    let mut rgb = Vec::with_capacity(side * side * 3);
    for (v, f) in val.iter().zip(&filled) {
        let g = ((if *f { *v } else { bg }).clamp(0.0, 1.0) * 255.0).round() as u8;
        rgb.extend_from_slice(&[g, g, g]);
    }
    rgb
}

fn png_texture(name: &str, data: Vec<u8>) -> Texture {
    Texture {
        name: name.into(),
        mime: "image/png",
        data: Arc::from(data),
        // LINEAR, LINEAR_MIPMAP_LINEAR, CLAMP_TO_EDGE ×2.
        sampler: [9729, 9987, 33071, 33071],
        uri: None,
    }
}

/// Box-chart atlas of `targets` (folded charts split into single faces, once) and its texels.
fn atlas(targets: &[PolyMesh], size: u32, margin: u32, stats: &mut TexBakeStats) -> Result<(Vec<Chart>, Vec<Texel>), String> {
    let mut single: Vec<Vec<bool>> = targets.iter().map(|m| vec![false; m.faces.len()]).collect();
    let texel_of = |c: &Chart, fi: usize, k: usize| c.texel(targets[c.mesh].verts[targets[c.mesh].faces[fi].verts[k]]);
    let (charts, texels, dup) = loop {
        let mut charts = build_charts(targets, &single);
        pack(&mut charts, size, margin)?;
        let (texels, dup) = rasterise(targets, &charts, size, &texel_of);
        let folded: Vec<usize> = (0..charts.len())
            .filter(|&c| dup[c] > 4 + charts[c].faces.len() && charts[c].faces.len() > 1)
            .collect();
        if folded.is_empty() || stats.split > 0 {
            break (charts, texels, dup);
        }
        stats.split = folded.len();
        for c in folded {
            for &fi in &charts[c].faces {
                single[charts[c].mesh][fi] = true;
            }
        }
    };
    stats.charts = charts.len();
    stats.texels = texels.len();
    stats.overlap = dup.iter().sum();
    Ok((charts, texels))
}

/// Bake AO (and optionally edge wear) into a generated `uv2` atlas of `targets`. Writes every
/// face's `uv2`, and on every material `occlusion_tex` (grey PNG) and `wear_tex`; a target with
/// no material gets a default one. `occluders` cast occlusion but are not baked; `sets` as in
/// [`crate::bake::bake_ao`].
pub fn bake_ao_tex(
    targets: &mut [PolyMesh],
    occluders: &[&PolyMesh],
    sets: &[usize],
    params: &TexBakeParams,
) -> Result<TexBakeStats, String> {
    if !(16..=8192).contains(&params.size) {
        return Err(format!("bake_ao_tex: size must be in 16..=8192 (got {})", params.size));
    }
    if params.margin > 64 {
        return Err(format!("bake_ao_tex: margin must be <= 64 (got {})", params.margin));
    }
    let ao = &params.ao;
    if ao.samples == 0 || ao.samples > 4096 {
        return Err(format!("bake_ao_tex: samples must be in 1..=4096 (got {})", ao.samples));
    }
    if !ao.dist.is_finite() || ao.dist <= 0.0 {
        return Err(format!("bake_ao_tex: dist must be > 0 (got {})", ao.dist));
    }
    if !ao.strength.is_finite() || !(0.0..=1.0).contains(&ao.strength) {
        return Err(format!("bake_ao_tex: strength must be in [0, 1] (got {})", ao.strength));
    }
    if let Some(w) = &params.wear {
        if !w.edge.is_finite() || w.edge < 0.0 || !w.cavity.is_finite() || w.cavity < 0.0 {
            return Err("bake_ao_tex: edge and cavity must be >= 0".into());
        }
        if !w.width.is_finite() || w.width <= 0.0 || w.samples > 4096 {
            return Err("bake_ao_tex: width must be > 0 and wear samples <= 4096".into());
        }
    }
    let side = params.size as usize;
    let mut stats = TexBakeStats::default();
    let (charts, texels) = atlas(targets, params.size, params.margin, &mut stats)?;

    let mut owner = vec![u32::MAX; side * side];
    for t in &texels {
        owner[t.idx] = t.chart;
    }
    // Runs of texels of one set are traced together (all of them when nothing moves).
    let trace = |see_through: bool, samples: u32, dist: f64| -> Vec<f32> {
        let occ = Occluders::by_set(targets, occluders, sets, see_through);
        let set = |t: &Texel| set_of(sets, t.mesh as usize);
        texels
            .chunk_by(|a, b| set(a) == set(b))
            .flat_map(|run| {
                let jobs: Vec<(Vec3, Vec3)> = run.iter().map(|t| (t.p, t.n)).collect();
                occlusion_par(&occ[set(&run[0])], &jobs, samples, dist)
            })
            .collect()
    };
    let occl = trace(ao.see_through, ao.samples, ao.dist);
    let mut val = vec![1.0f32; side * side];
    for (t, o) in texels.iter().zip(&occl) {
        val[t.idx] = 1.0 - ao.strength * o.clamp(0.0, 1.0);
    }
    let ao_png = crate::render::encode_png_rgb(
        side,
        side,
        dilate_to_rgb(smooth(&val, &owner, side), &owner, side, params.margin, 1.0),
    );

    let wear_png = params.wear.as_ref().map(|w| {
        let cav = if w.cavity > 0.0 && w.samples > 0 {
            trace(false, w.samples, w.cavity)
        } else {
            vec![0.0; texels.len()]
        };
        let feats: Vec<_> = targets.iter().map(|m| feature_edges(m, w.edge)).collect();
        let mut val = vec![0.5f32; side * side];
        for (t, o) in texels.iter().zip(&cav) {
            let (mut convex, mut concave) = (0.0f32, 0.0f32);
            for &(a, b, k) in &feats[t.mesh as usize][t.face as usize] {
                let f = (1.0 - seg_dist(t.p, a, b) / w.width).max(0.0) as f32 * k.abs();
                if k > 0.0 {
                    convex = convex.max(f);
                } else {
                    concave = concave.max(f);
                }
            }
            // Same scale as the vertex mask: 0.5 flat, 1 worn convex edge, 0 dirty crease/cavity.
            let dark = concave.max(2.0 * o).clamp(0.0, 1.0);
            val[t.idx] = (0.5 + 0.5 * convex - 0.5 * dark).clamp(0.0, 1.0);
        }
        crate::render::encode_png_rgb(
            side,
            side,
            dilate_to_rgb(smooth(&val, &owner, side), &owner, side, params.margin, 0.5),
        )
    });

    let inv = 1.0 / params.size as f64;
    for c in &charts {
        let m = &mut targets[c.mesh];
        for &fi in &c.faces {
            let uv2 = m.faces[fi]
                .verts
                .iter()
                .map(|&vi| {
                    let t = c.texel(m.verts[vi]);
                    [(t[0] * inv) as f32, (t[1] * inv) as f32]
                })
                .collect();
            m.faces[fi].uv2 = uv2;
        }
    }
    let ao_tex = png_texture("ao", ao_png);
    let wear_tex = wear_png.map(|d| png_texture("wear", d));
    for m in targets.iter_mut() {
        if m.materials.is_empty() {
            m.materials.push(Material::default());
        }
        for mat in &mut m.materials {
            mat.occlusion_tex = Some(ao_tex.clone());
            mat.occlusion_on_uv = false;
            mat.wear_tex = wear_tex.clone();
        }
    }
    Ok(stats)
}

/// `bake_normal` parameters.
#[derive(Debug, Clone, Copy)]
pub struct NormalBakeParams {
    /// Square map side in texels.
    pub size: u32,
    /// Texels each chart is dilated past its edge.
    pub margin: u32,
    /// Rays start `cage` above the low surface (along its normal) and look `2 * cage` down:
    /// high detail up to `cage` above or below the low surface is caught.
    pub cage: f64,
    /// `true`: bake into the low parts' own `uvs` (`TEXCOORD_0`, e.g. from `unwrap()`), which must
    /// lie in `0..=1` without overlap. `false`: generate a box-chart atlas and write it as `uvs`.
    pub own_uv: bool,
}

impl Default for NormalBakeParams {
    fn default() -> Self {
        Self { size: 1024, margin: 4, cage: 0.01, own_uv: false }
    }
}

/// What a normal bake produced.
#[derive(Debug, Clone, Default)]
pub struct NormalBakeStats {
    pub charts: usize,
    /// Texels covered by some low triangle (before dilation).
    pub texels: usize,
    /// Covered texels whose ray reached the high mesh (the rest are flat).
    pub hits: usize,
    /// Texels claimed by two triangles (overlapping `uvs` with `own_uv`).
    pub overlap: usize,
    /// Atlas mode replaced `uvs` of a part whose material samples a base/emissive texture.
    pub replaced_textured_uv: bool,
}

/// High-poly triangle with its corner shading normals.
struct HiTri {
    a: Vec3,
    e1: Vec3,
    e2: Vec3,
    n: [Vec3; 3],
}

/// Interpolated shading normal of the nearest high triangle along `dir` within `max_t`.
fn hi_hit(tris: &[HiTri], bvh: &crate::bvh4::Bvh4, o: Vec3, dir: Vec3, max_t: f64) -> Option<Vec3> {
    let mut best = max_t;
    let mut out = None;
    bvh.traverse_ray_ordered(o, dir, 1e-9, &mut best, |leaf, best| {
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
            if d >= 0.0 && d < *best {
                *best = d;
                out = Some(t.n[0] * (1.0 - u - v) + t.n[1] * u + t.n[2] * v);
            }
        }
    });
    out.filter(|n| n.len_sq() > 1e-24).map(Vec3::normalized)
}

/// Bake a tangent-space normal map of `highs` onto `lows` (Blender "Selected to Active"): every
/// low texel casts a ray down its normal from `cage` above and encodes the hit high normal in the
/// low tangent frame. glTF convention (OpenGL, +Y = green points up the image), with the tangent
/// frame the GLB export writes (`TANGENT` from `uvs`). Sets `normal_tex` on every low material.
pub fn bake_normal_tex(
    lows: &mut [PolyMesh],
    highs: &[&PolyMesh],
    params: &NormalBakeParams,
) -> Result<NormalBakeStats, String> {
    if !(16..=8192).contains(&params.size) {
        return Err(format!("bake_normal: size must be in 16..=8192 (got {})", params.size));
    }
    if params.margin > 64 {
        return Err(format!("bake_normal: margin must be <= 64 (got {})", params.margin));
    }
    if !params.cage.is_finite() || params.cage <= 0.0 {
        return Err(format!("bake_normal: cage must be > 0 (got {})", params.cage));
    }
    let side = params.size as usize;
    let sz = params.size as f64;
    let mut stats = NormalBakeStats::default();
    // Texel position per (chart, face, corner). `uvs` are v-up; texel rows run top to bottom.
    let lows_ro: &[PolyMesh] = lows;
    let texel_at = |c: &Chart, fi: usize, k: usize| -> [f64; 2] {
        if params.own_uv {
            let u = lows_ro[c.mesh].faces[fi].uvs[k];
            [u[0] as f64 * sz, (1.0 - u[1] as f64) * sz]
        } else {
            c.texel(lows_ro[c.mesh].verts[lows_ro[c.mesh].faces[fi].verts[k]])
        }
    };
    let (charts, texels) = if params.own_uv {
        for m in lows_ro {
            let ok = m.faces.iter().all(|f| {
                f.uvs.len() == f.verts.len()
                    && f.uvs.iter().all(|u| (-1e-4..=1.0 + 1e-4).contains(&u[0]) && (-1e-4..=1.0 + 1e-4).contains(&u[1]))
            });
            if !ok {
                return Err("bake_normal: uv=1 needs every face's UV1 inside 0..1 (use unwrap() first, or the default uv=\"auto\")".into());
            }
        }
        // One pseudo-chart per mesh; only `mesh` and `faces` are read.
        let charts: Vec<Chart> = lows_ro
            .iter()
            .enumerate()
            .map(|(mi, m)| Chart {
                mesh: mi,
                faces: (0..m.faces.len()).collect(),
                axis: 2,
                rot: [1.0, 0.0],
                lo: [0.0; 2],
                hi: [0.0; 2],
                scale: [0.0; 2],
                at: [0.0; 2],
            })
            .collect();
        let (texels, dup) = rasterise(lows_ro, &charts, params.size, &texel_at);
        stats.charts = charts.len();
        stats.overlap = dup.iter().sum();
        (charts, texels)
    } else {
        let mut st = TexBakeStats::default();
        let r = atlas(lows_ro, params.size, params.margin, &mut st)?;
        (stats.charts, stats.overlap) = (st.charts, st.overlap);
        r
    };
    stats.texels = texels.len();

    let mut tris = Vec::new();
    for m in highs {
        let (ns, offs) = corner_normals(m);
        for fi in 0..m.faces.len() {
            let fv = &m.faces[fi].verts;
            for t in m.triangulate_face_corners(fi) {
                let a = m.verts[fv[t[0]]];
                tris.push(HiTri {
                    a,
                    e1: m.verts[fv[t[1]]] - a,
                    e2: m.verts[fv[t[2]]] - a,
                    n: t.map(|k| ns[offs[fi] + k]),
                });
            }
        }
    }
    if tris.is_empty() {
        return Err("bake_normal: the high mesh has no faces".into());
    }
    let bvh = crate::bvh4::Bvh4::build(
        tris.len(),
        |i| {
            let t = &tris[i];
            let mut b = crate::math::Aabb::empty();
            b.include(t.a);
            b.include(t.a + t.e1);
            b.include(t.a + t.e2);
            b
        },
        |i| tris[i].a * 3.0 + tris[i].e1 + tris[i].e2,
    );

    let bake_one = |t: &Texel| -> Option<Vec3> {
        let m = &lows_ro[t.mesh as usize];
        let f = &m.faces[t.face as usize];
        let c = &charts[t.chart as usize];
        let p = t.tri.map(|k| m.verts[f.verts[k]]);
        let q = t.tri.map(|k| texel_at(c, t.face as usize, k));
        let (e1, e2) = (p[1] - p[0], p[2] - p[0]);
        let (d1, d2) = ([q[1][0] - q[0][0], q[1][1] - q[0][1]], [q[2][0] - q[0][0], q[2][1] - q[0][1]]);
        let det = d1[0] * d2[1] - d2[0] * d1[1];
        if det.abs() < 1e-12 {
            return None;
        }
        let dpdx = (e1 * d2[1] - e2 * d1[1]) * (1.0 / det);
        let up = -((e2 * d1[0] - e1 * d2[0]) * (1.0 / det)); // texel rows grow downwards
        let n = t.n;
        let tan = dpdx - n * n.dot(dpdx);
        if tan.len_sq() < 1e-24 {
            return None;
        }
        let tan = tan.normalized();
        let b = n.cross(tan);
        let b = if b.dot(up) < 0.0 { -b } else { b };
        let h = hi_hit(&tris, &bvh, t.p + n * params.cage, -n, 2.0 * params.cage)?;
        let v = Vec3::new(h.dot(tan), h.dot(b), h.dot(n).max(0.0));
        (v.len_sq() > 1e-24).then(|| v.normalized())
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
    let chunk = texels.len().div_ceil(threads).max(1);
    let mut res: Vec<Option<Vec3>> = vec![None; texels.len()];
    std::thread::scope(|s| {
        for (rc, tc) in res.chunks_mut(chunk).zip(texels.chunks(chunk)) {
            let bake_one = &bake_one;
            s.spawn(move || {
                for (r, t) in rc.iter_mut().zip(tc) {
                    *r = bake_one(t);
                }
            });
        }
    });

    let mut owner = vec![u32::MAX; side * side];
    let mut ch = [vec![0.5f32; side * side], vec![0.5f32; side * side], vec![1.0f32; side * side]];
    for (t, r) in texels.iter().zip(&res) {
        owner[t.idx] = t.chart;
        let v = r.unwrap_or(Vec3::new(0.0, 0.0, 1.0));
        stats.hits += r.is_some() as usize;
        for (k, x) in [v.x, v.y, v.z].into_iter().enumerate() {
            ch[k][t.idx] = (x * 0.5 + 0.5) as f32;
        }
    }
    // shortcut: dilates each channel with the grey AO helper (3 passes over the map); fine up to 8k.
    let [r, g, b] = ch;
    let grey = |c: Vec<f32>, bg: f32| dilate_to_rgb(c, &owner, side, params.margin, bg);
    let (r, g, b) = (grey(r, 0.5), grey(g, 0.5), grey(b, 1.0));
    let mut rgb = Vec::with_capacity(side * side * 3);
    for i in 0..side * side {
        rgb.extend_from_slice(&[r[3 * i], g[3 * i], b[3 * i]]);
    }
    let tex = png_texture("normal", crate::render::encode_png_rgb(side, side, rgb));

    if !params.own_uv {
        let inv = 1.0 / sz;
        for c in &charts {
            let m = &mut lows[c.mesh];
            for &fi in &c.faces {
                let uvs = m.faces[fi]
                    .verts
                    .iter()
                    .map(|&vi| {
                        let t = c.texel(m.verts[vi]);
                        [(t[0] * inv) as f32, (1.0 - t[1] * inv) as f32]
                    })
                    .collect();
                m.faces[fi].uvs = uvs;
            }
        }
    }
    for m in lows.iter_mut() {
        if m.materials.is_empty() {
            m.materials.push(Material::default());
        }
        for mat in &mut m.materials {
            stats.replaced_textured_uv |=
                !params.own_uv && (mat.base_color_tex.is_some() || mat.emissive_tex.is_some());
            mat.normal_tex = Some(tex.clone());
        }
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::make_box;

    fn two_boxes() -> Vec<PolyMesh> {
        let a = make_box(1.0, 1.0, 1.0, 1);
        let mut b = make_box(0.3, 0.3, 0.6, 1);
        b.translate(Vec3::new(0.0, 0.0, 0.8));
        vec![a, b]
    }

    #[test]
    fn uv2_charts_do_not_overlap_and_cover_texels() {
        let mut meshes = two_boxes();
        let p = TexBakeParams { size: 128, ao: AoParams { samples: 8, ..Default::default() }, ..Default::default() };
        let st = bake_ao_tex(&mut meshes, &[], &[], &p).unwrap();
        assert_eq!(st.overlap, 0, "texels claimed twice");
        assert_eq!(st.charts, 12);
        // Every corner has uv2 inside the atlas.
        for m in &meshes {
            for f in &m.faces {
                assert_eq!(f.uv2.len(), f.verts.len());
                assert!(f.uv2.iter().all(|u| (0.0..=1.0).contains(&u[0]) && (0.0..=1.0).contains(&u[1])));
            }
        }
        // Covered texels ≈ total uv2 area (in texels): charts are rasterised without holes.
        let uv_area: f64 = meshes
            .iter()
            .flat_map(|m| m.faces.iter())
            .map(|f| {
                let u = &f.uv2;
                let mut a = 0.0f64;
                for i in 0..u.len() {
                    let (p, q) = (u[i], u[(i + 1) % u.len()]);
                    a += p[0] as f64 * q[1] as f64 - q[0] as f64 * p[1] as f64;
                }
                (a * 0.5).abs() * 128.0 * 128.0
            })
            .sum();
        let ratio = st.texels as f64 / uv_area;
        assert!((0.9..1.1).contains(&ratio), "texels {} vs uv area {uv_area:.0}", st.texels);
        assert!(uv_area > 0.3 * 128.0 * 128.0, "atlas fill too low: {uv_area:.0}");
        let ao = meshes[0].materials[0].occlusion_tex.as_ref().unwrap();
        assert_eq!(&ao.data[1..4], b"PNG");
        assert!(meshes[1].materials[0].wear_tex.is_some());
    }

    #[test]
    fn spiral_ramp_fold_is_split() {
        // A 1.5-turn spiral ramp: every face points up (+z), so it is one box chart whose top view
        // overlaps itself after a turn. The fold must be detected and split.
        let mut m = PolyMesh::new();
        let segs = 24;
        let ring = |m: &mut PolyMesh, i: usize| {
            let a = i as f64 / 16.0 * std::f64::consts::TAU;
            let z = 0.3 * i as f64 / 16.0;
            [0.5, 1.0].map(|r| m.add_vert(Vec3::new(r * a.cos(), r * a.sin(), z)))
        };
        let mut prev = ring(&mut m, 0);
        for i in 1..=segs {
            let cur = ring(&mut m, i);
            m.add_face(vec![prev[0], prev[1], cur[1], cur[0]], 1, None);
            prev = cur;
        }
        let mut meshes = vec![m];
        let p = TexBakeParams { size: 64, wear: None, ao: AoParams { samples: 4, ..Default::default() }, ..Default::default() };
        let st = bake_ao_tex(&mut meshes, &[], &[], &p).unwrap();
        assert_eq!(st.split, 1);
        assert_eq!(st.overlap, 0);
        assert_eq!(st.charts, segs);
    }

    #[test]
    fn ao_png_written_and_size_validated() {
        let mut meshes = two_boxes();
        let p = TexBakeParams { size: 128, ..Default::default() };
        bake_ao_tex(&mut meshes, &[], &[], &p).unwrap();
        assert!(meshes[0].materials[0].occlusion_tex.as_ref().unwrap().data.len() > 100);
        assert!(bake_ao_tex(&mut two_boxes(), &[], &[], &TexBakeParams { size: 8, ..Default::default() }).is_err());
    }

    fn quad(m: &mut PolyMesh, p: [Vec3; 4]) {
        let v: Vec<usize> = p.iter().map(|&q| m.add_vert(q)).collect();
        m.add_face(v, 1, None);
    }

    /// Flat unit plate at z=0 with UV1 = (x, y); high = two tilted quads: for x<0.5 z rises with x
    /// (normal leans to -x: red < 0.5), for x>0.5 z rises with y (normal leans to -y, down the
    /// image: green < 0.5 in the OpenGL/glTF convention).
    #[test]
    fn normal_bake_encodes_known_tilts_in_gltf_convention() {
        let mut low = PolyMesh::new();
        quad(&mut low, [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 0.0), Vec3::new(0.0, 1.0, 0.0)]);
        low.faces[0].uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let t = 0.3f64.tan() * 0.5; // rise over the half width: 0.3 rad tilt
        let mut high = PolyMesh::new();
        quad(&mut high, [Vec3::new(0.0, 0.0, -t / 2.0), Vec3::new(0.5, 0.0, t / 2.0), Vec3::new(0.5, 1.0, t / 2.0), Vec3::new(0.0, 1.0, -t / 2.0)]);
        quad(&mut high, [Vec3::new(0.5, 0.0, -t / 2.0), Vec3::new(1.0, 0.0, -t / 2.0), Vec3::new(1.0, 1.0, t / 2.0), Vec3::new(0.5, 1.0, t / 2.0)]);
        let mut lows = vec![low];
        let p = NormalBakeParams { size: 64, own_uv: true, cage: 0.2, ..Default::default() };
        let st = bake_normal_tex(&mut lows, &[&high], &p).unwrap();
        assert_eq!(st.overlap, 0);
        assert_eq!(st.texels, 64 * 64);
        assert!(st.hits >= 64 * 63, "hits {}", st.hits);
        let tex = lows[0].materials[0].normal_tex.as_ref().unwrap();
        let img = crate::render::png_decode::decode_png(&tex.data).unwrap();
        let px = |x: usize, y: usize| {
            let i = 4 * (y * 64 + x);
            [0, 1, 2].map(|k| img.rgba[i + k] as f64 / 255.0 * 2.0 - 1.0)
        };
        // Left half: high normal ∝ (-2t, 0, 1) → red < 0.
        let n = Vec3::new(-2.0 * t, 0.0, 1.0).normalized();
        let a = px(16, 32);
        assert!((a[0] - n.x).abs() < 0.02 && a[1].abs() < 0.02 && (a[2] - n.z).abs() < 0.02, "{a:?} vs {n:?}");
        // Right half: z rises with y, normal ∝ (0, -t, 1) → leans to -y (down the image) → green < 0.
        let n = Vec3::new(0.0, -t, 1.0).normalized();
        let b = px(48, 32);
        assert!(b[0].abs() < 0.02 && (b[1] - n.y).abs() < 0.02, "{b:?} vs {n:?}");
        // Columns follow u: the -x tilt sits in the left half of the image.
        assert!(px(2, 2)[0] < -0.1 && px(61, 2)[0].abs() < 0.02);
    }

    #[test]
    fn normal_bake_atlas_writes_uv1_and_flat_when_identical() {
        let mut lows = vec![make_box(1.0, 1.0, 0.1, 1)];
        let high = make_box(1.0, 1.0, 0.1, 1);
        let p = NormalBakeParams { size: 64, ..Default::default() };
        let st = bake_normal_tex(&mut lows, &[&high], &p).unwrap();
        assert_eq!(st.charts, 6);
        assert!(st.hits * 10 >= st.texels * 9, "{st:?}");
        assert!(lows[0].faces.iter().all(|f| f.uvs.len() == f.verts.len()));
        let img = crate::render::png_decode::decode_png(&lows[0].materials[0].normal_tex.as_ref().unwrap().data).unwrap();
        // Same surface: every texel is the flat normal (128, 128, 255).
        assert!(img.rgba.chunks(4).all(|p| p[0].abs_diff(128) <= 2 && p[1].abs_diff(128) <= 2 && p[2] >= 252));
        assert!(bake_normal_tex(&mut lows, &[&high], &NormalBakeParams { cage: 0.0, ..p }).is_err());
    }
}
