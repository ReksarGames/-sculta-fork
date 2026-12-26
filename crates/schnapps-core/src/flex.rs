//! Flexible parts: a cable, a hose or a spring whose two ends are tied to other parts. The part
//! bends along a short row of joints between its ends; the same joints pose the preview and are
//! written to the glTF file as a skin.

use crate::anim::{shortest_turn, Animation};
use crate::export_opts::patch_glb_json;
use crate::instancing::{quat_to_mat3, Trs};
use crate::math::Vec3;
use crate::mesh::PolyMesh;
use serde_json::{json, Value};
use std::collections::{BinaryHeap, HashMap};

/// Spans between joints.
const SPANS: usize = 12;
/// Slices that find the centre line of a part.
const SLICES: usize = STEP * NODES;
/// Pieces of the line while it finds its shape, and slices in each.
const NODES: usize = 2 * SPANS;
const STEP: usize = 3;
/// Rounds of [`Rig::relax`]: enough to open a sharp corner over a quarter of the length.
const ROUNDS: usize = 200;
/// Largest bend of the modelled line between two joints, in degrees: a coil needs `axis=` instead.
const MAX_BEND: f64 = 60.0;
/// A line this much longer than the distance between its ends has slack to give.
const SLACK: f64 = 1.02;
/// Smallest part of the bow that a taut cable keeps, so that it leaves its ends smoothly.
const TAUT: f64 = 0.3;

/// What the author wrote: `| flex("Body", "Lever")`.
#[derive(Debug, Clone, PartialEq)]
pub struct Flex {
    /// Parts or groups that hold the two ends.
    pub ends: [String; 2],
    /// Direction of a straight part, a spring above all; without it the line is traced along the body.
    pub axis: Option<Vec3>,
}

/// A flexible part ready to bend, measured on its mesh at rest.
#[derive(Debug, Clone)]
pub(crate) struct Rig {
    /// Parts or groups that hold the first and the last point of `line`.
    pub ends: [String; 2],
    /// Centre line at rest: `SLICES + 1` points at about equal steps, and how far along each is.
    line: Vec<Vec3>,
    at: Vec<f64>,
    length: f64,
    /// Farthest surface from the line.
    pub radius: f64,
    /// Longest piece without a vertex, as a share of the length: it stays straight.
    pub gap: f64,
}

impl Rig {
    /// `near` tells how far a point is from what holds each end.
    pub fn new(mesh: &PolyMesh, flex: &Flex, near: impl Fn(usize, Vec3) -> f64) -> Result<Self, String> {
        let raw = match flex.axis {
            Some(axis) => {
                let c = mesh.aabb().center();
                let (lo, hi) = range(mesh.verts.iter().map(|v| (*v - c).dot(axis)));
                vec![c + axis * lo, c + axis * hi]
            }
            None => trace(mesh)?,
        };
        let even: Vec<f64> = (0..=SLICES).map(|i| i as f64 / SLICES as f64).collect();
        let mut line = resample(&raw, &even);
        if !(length(&line) > 0.0) {
            return Err("it has no length".into());
        }
        let (a, b) = (line[0], line[SLICES]);
        if near(0, a) + near(1, b) > near(0, b) + near(1, a) {
            line.reverse();
        }
        let at = distances_along(&line);
        let mut rig = Self { ends: flex.ends.clone(), line, length: at[SLICES], at, radius: 0.0, gap: 0.0 };
        let turn = (0..SPANS).map(|i| tangent(&rig.line, i).dot(tangent(&rig.line, i + 1))).fold(1.0, f64::min);
        if turn < MAX_BEND.to_radians().cos() {
            return Err("its line winds too much to follow; for a spring give the direction of its length: axis=z".into());
        }
        let mut at: Vec<f64> = vec![0.0, 1.0];
        for v in &mesh.verts {
            let (u, off) = rig.along(*v);
            at.push(u);
            rig.radius = rig.radius.max(off);
        }
        at.sort_by(f64::total_cmp);
        rig.gap = at.windows(2).map(|w| w[1] - w[0]).fold(0.0, f64::max);
        Ok(rig)
    }

    /// Where along the line a point is, 0 to 1, and how far from it.
    fn along(&self, p: Vec3) -> (f64, f64) {
        let (s, off) = project(&self.line, p);
        ((s / self.length).clamp(0.0, 1.0), off)
    }

    /// The two joints that carry a point, and the share of the second one.
    fn weight(&self, p: Vec3) -> (usize, f64) {
        let s = self.along(p).0 * self.length;
        let i = (1..SPANS).filter(|&i| self.at[station(i)] <= s).count();
        let (from, to) = (self.at[station(i)], self.at[station(i + 1)]);
        (i, ((s - from) / (to - from)).clamp(0.0, 1.0))
    }

    fn joint(&self, i: usize) -> Vec3 {
        self.line[station(i)]
    }

    /// World placement of every joint when the ends have moved by `a` and `b` from rest.
    ///
    /// The line keeps its directions at both ends. What bows out is scaled until the length is the
    /// modelled one, so a slack cable never stretches; a straight part has no slack and is
    /// compressed or drawn out evenly.
    pub fn joints(&self, a: &Trs, b: &Trs) -> Vec<Trs> {
        let (p0, p1) = (self.line[0], self.line[SLICES]);
        let (t0, t1) = (tangent(&self.line, 0) * self.length, tangent(&self.line, SPANS) * self.length);
        let (q0, q1) = (a.apply_point(p0), b.apply_point(p1));
        let rotate = |q: [f64; 4], v: Vec3| v.mul_mat3(&quat_to_mat3(q));
        let curve = |u: f64, p0: Vec3, m0: Vec3, p1: Vec3, m1: Vec3| {
            let (u2, u3) = (u * u, u * u * u);
            p0 * (2.0 * u3 - 3.0 * u2 + 1.0) + m0 * (u3 - 2.0 * u2 + u) + p1 * (3.0 * u2 - 2.0 * u3) + m1 * (u3 - u2)
        };
        let (m0, m1) = (rotate(a.rotation, t0), rotate(b.rotation, t1));
        // Every point is `still + k * bow`, so the length only grows with k.
        let points: Vec<(Vec3, Vec3)> = (0..=SLICES)
            .map(|i| {
                let u = i as f64 / SLICES as f64;
                let rest = self.line[i] - curve(u, p0, t0, p1, t1);
                let still = curve(u, q0, Vec3::ZERO, q1, Vec3::ZERO);
                (still, curve(u, Vec3::ZERO, m0, Vec3::ZERO, m1) + rotate(slerp(a.rotation, b.rotation, u * u * (3.0 - 2.0 * u)), rest))
            })
            .collect();
        let bent = |k: f64| -> Vec<Vec3> { points.iter().map(|(s, d)| *s + *d * k).collect() };
        let apart = (q1 - q0).len() / self.length;
        let k = if self.length < SLACK * (p1 - p0).len() {
            apart
        } else {
            let (mut lo, mut hi) = (0.0, 1.0);
            while length(&bent(hi)) < self.length && hi < 64.0 {
                (lo, hi) = (hi, hi * 2.0);
            }
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                if length(&bent(mid)) < self.length { lo = mid } else { hi = mid }
            }
            hi.max(TAUT * apart)
        };
        let line = self.relax(&bent(k), a.rotation, b.rotation);
        (0..=SPANS)
            .map(|i| {
                let rotation = match i {
                    0 => a.rotation,
                    SPANS => b.rotation,
                    _ => {
                        let q = slerp(a.rotation, b.rotation, i as f64 / SPANS as f64);
                        let from = rotate(q, tangent(&self.line, i));
                        crate::anim::quat_mul(shortest_turn(from, direction(&line, 2 * i, 1), Vec3::Z), q)
                    }
                };
                Trs { rotation, ..Trs::from_translation(line[2 * i]) }
            })
            .collect()
    }

    /// Let a first guess of the line spring towards the bends it is modelled with, its pieces kept at
    /// their lengths: a bend that the guess has in one place spreads out. Returns `NODES + 1` points.
    fn relax(&self, guess: &[Vec3], a: [f64; 4], b: [f64; 4]) -> Vec<Vec3> {
        let grown = length(guess) / self.length;
        let shares: Vec<f64> = self.at.iter().step_by(STEP).map(|s| s / self.length).collect();
        let mut x = resample(guess, &shares);
        let rest: Vec<Vec3> = self.line.iter().step_by(STEP).copied().collect();
        let turned = |i: usize, v: Vec3| v.mul_mat3(&quat_to_mat3(slerp(a, b, i as f64 / NODES as f64))) * grown;
        let bends: Vec<Vec3> = (1..NODES).map(|i| turned(i, rest[i - 1] - rest[i] * 2.0 + rest[i + 1])).collect();
        let steps: Vec<f64> = rest.windows(2).map(|w| (w[1] - w[0]).len() * grown).collect();
        // The pieces at both ends point where the parts that hold them do.
        x[1] = x[0] + turned(0, rest[1] - rest[0]);
        x[NODES - 1] = x[NODES] + turned(NODES, rest[NODES - 1] - rest[NODES]);
        let free = |i: usize| if (2..NODES - 1).contains(&i) { 1.0 } else { 0.0 };
        for round in 0..ROUNDS {
            for n in 1..NODES {
                let i = if round % 2 == 0 { n } else { NODES - n };
                let off = x[i - 1] - x[i] * 2.0 + x[i + 1] - bends[i - 1];
                x[i] = x[i] + off * (free(i) / 3.0);
                x[i - 1] = x[i - 1] - off * (free(i - 1) / 6.0);
                x[i + 1] = x[i + 1] - off * (free(i + 1) / 6.0);
            }
            for _ in 0..4 {
                for n in 0..NODES {
                    let i = if round % 2 == 0 { n } else { NODES - 1 - n };
                    let (d, sum) = (x[i + 1] - x[i], free(i) + free(i + 1));
                    if sum > 0.0 && d.len() > 0.0 {
                        let by = d * ((1.0 - steps[i] / d.len()) / sum);
                        x[i] = x[i] + by * free(i);
                        x[i + 1] = x[i + 1] - by * free(i + 1);
                    }
                }
            }
        }
        x
    }

    /// The mesh bent by `joints`.
    pub fn bend(&self, mesh: &mut PolyMesh, joints: &[Trs]) {
        for v in &mut mesh.verts {
            let (i, w) = self.weight(*v);
            let by = |i: usize| joints[i].apply_point(*v - self.joint(i));
            *v = by(i).lerp(by(i + 1), w);
        }
    }
}

/// Point of the line where joint `i` sits.
fn station(i: usize) -> usize {
    i * SLICES / SPANS
}

/// Unit direction of the line at joint `i`.
fn tangent(line: &[Vec3], i: usize) -> Vec3 {
    direction(line, station(i), STEP)
}

/// Unit direction at point `i`, between the points `by` before and after it.
fn direction(line: &[Vec3], i: usize, by: usize) -> Vec3 {
    (line[(i + by).min(line.len() - 1)] - line[i.saturating_sub(by)]).normalized()
}

fn range(values: impl Iterator<Item = f64>) -> (f64, f64) {
    values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)))
}

fn length(line: &[Vec3]) -> f64 {
    line.windows(2).map(|w| (w[1] - w[0]).len()).sum()
}

/// How far along the line each of its points is.
fn distances_along(line: &[Vec3]) -> Vec<f64> {
    let mut sum = 0.0;
    std::iter::once(0.0).chain(line.windows(2).map(|w| { sum += (w[1] - w[0]).len(); sum })).collect()
}

/// Points of the line at these shares of its length, which must grow.
fn resample(line: &[Vec3], shares: &[f64]) -> Vec<Vec3> {
    let at = distances_along(line);
    let last = line.len() - 1;
    let mut i = 0;
    shares
        .iter()
        .map(|share| {
            let want = at[last] * share;
            while i + 1 < last && at[i + 1] < want {
                i += 1;
            }
            let step = at[i + 1] - at[i];
            line[i].lerp(line[i + 1], if step > 0.0 { ((want - at[i]) / step).clamp(0.0, 1.0) } else { 0.0 })
        })
        .collect()
}

/// Length along the line to the point of it nearest to `p`, and the distance there. The ends go on
/// straight: before the first point it is below 0.
fn project(line: &[Vec3], p: Vec3) -> (f64, f64) {
    let (mut best, mut before) = ((0.0, f64::INFINITY), 0.0);
    for (i, w) in line.windows(2).enumerate() {
        let (d, step) = (w[1] - w[0], (w[1] - w[0]).len());
        if step > 0.0 {
            let lo = if i == 0 { f64::NEG_INFINITY } else { 0.0 };
            let hi = if i + 2 == line.len() { f64::INFINITY } else { 1.0 };
            let u = ((p - w[0]).dot(d) / (step * step)).clamp(lo, hi);
            let off = (p - w[0] - d * u).len();
            if off < best.1 {
                best = (before + step * u, off);
            }
        }
        before += step;
    }
    best
}

/// Centre line of a long body: distance along its surface gives a first guess, slices across that
/// line then put it in the middle.
fn trace(mesh: &PolyMesh) -> Result<Vec<Vec3>, String> {
    let step = mesh.aabb().size().len() / SLICES as f64;
    let mut points = mesh.verts.clone();
    let mut links: Vec<Vec<(usize, f64)>> = vec![Vec::new(); points.len()];
    let mut seen = HashMap::new();
    for f in &mesh.faces {
        for (i, &a) in f.verts.iter().enumerate() {
            let b = f.verts[(i + 1) % f.verts.len()];
            if a == b || seen.insert((a.min(b), a.max(b)), ()).is_some() {
                continue;
            }
            // Long edges get points of their own: a straight piece has none between its rings.
            let (from, to) = (points[a], points[b]);
            let n = ((to - from).len() / step).ceil().max(1.0) as usize;
            let mut last = a;
            for s in 1..=n {
                let next = if s == n { b } else { points.push(from.lerp(to, s as f64 / n as f64)); links.push(Vec::new()); points.len() - 1 };
                let d = (points[next] - points[last]).len();
                links[last].push((next, d));
                links[next].push((last, d));
                last = next;
            }
        }
    }
    // The longest shell shows the line; the others are carried along.
    let mut left = vec![true; points.len()];
    let mut best: (f64, Vec<f64>) = (0.0, Vec::new());
    for v in 0..mesh.verts.len() {
        if !left[v] {
            continue;
        }
        let first = distances(&points, &links, v);
        first.iter().zip(&mut left).for_each(|(d, l)| *l &= d.is_infinite());
        let far = distances(&points, &links, farthest(&first));
        let end = far[farthest(&far)];
        if end > best.0 {
            best = (end, far);
        }
    }
    let (end, far) = best;
    if end <= 0.0 {
        return Err("it has no length".into());
    }
    let body: Vec<(Vec3, f64)> = points.into_iter().zip(far).filter(|(_, d)| d.is_finite()).collect();
    let mut at: Vec<f64> = body.iter().map(|(_, d)| *d).collect();
    let mut line = Vec::new();
    // Slices as wide as the body is thick first, so that a slanted cut does not lead astray.
    for slices in [SLICES / 4, SLICES / 2, SLICES / 2, SLICES, SLICES] {
        let (lo, hi) = range(at.iter().copied());
        let mut sums = vec![(Vec3::ZERO, 0.0); slices];
        for ((p, _), s) in body.iter().zip(&at) {
            let sum = &mut sums[(((s - lo) / (hi - lo) * slices as f64) as usize).min(slices - 1)];
            *sum = (sum.0 + *p, sum.1 + 1.0);
        }
        line = sums.into_iter().filter(|s| s.1 > 0.0).map(|(p, n)| p * (1.0 / n)).collect::<Vec<Vec3>>();
        if line.len() < 2 {
            return Err("it is not long enough to bend; give the direction of its length: axis=z".into());
        }
        // A slice holds more points on one side than on the other, so single ones waver.
        for _ in 0..4 {
            let old = line.clone();
            for i in 1..line.len() - 1 {
                line[i] = old[i] * 0.5 + (old[i - 1] + old[i + 1]) * 0.25;
            }
        }
        at = body.iter().map(|(p, _)| project(&line, *p).0).collect();
    }
    // Out to the end faces.
    let (lo, hi) = range(at.iter().copied());
    let n = line.len();
    let out = |end: usize, inner: usize, by: f64| line[end] + (line[end] - line[inner]).normalized() * by.max(0.0);
    let ends = (out(0, 1, -lo), out(n - 1, n - 2, hi - length(&line)));
    line.insert(0, ends.0);
    line.push(ends.1);
    Ok(line)
}

fn farthest(d: &[f64]) -> usize {
    (0..d.len()).filter(|&i| d[i].is_finite()).max_by(|&a, &b| d[a].total_cmp(&d[b])).unwrap_or(0)
}

/// Shortest way along the links from one point to every other.
fn distances(points: &[Vec3], links: &[Vec<(usize, f64)>], from: usize) -> Vec<f64> {
    let mut d = vec![f64::INFINITY; points.len()];
    d[from] = 0.0;
    // Lengths are not negative, so their bits sort like the numbers.
    let mut heap = BinaryHeap::from([(std::cmp::Reverse(0u64), from)]);
    while let Some((std::cmp::Reverse(bits), i)) = heap.pop() {
        let so_far = f64::from_bits(bits);
        if so_far > d[i] {
            continue;
        }
        for &(j, step) in &links[i] {
            if so_far + step < d[j] {
                d[j] = so_far + step;
                heap.push((std::cmp::Reverse(d[j].to_bits()), j));
            }
        }
    }
    d
}

/// Between two turns, the shorter way.
fn slerp(a: [f64; 4], b: [f64; 4], u: f64) -> [f64; 4] {
    let dot: f64 = (0..4).map(|i| a[i] * b[i]).sum();
    let (sign, angle) = (if dot < 0.0 { -1.0 } else { 1.0 }, dot.abs().min(1.0).acos());
    let (p, q) = if angle < 1e-6 { (1.0 - u, u) } else { (((1.0 - u) * angle).sin() / angle.sin(), (u * angle).sin() / angle.sin()) };
    [0, 1, 2, 3].map(|i| a[i] * p + b[i] * q * sign)
}

/// A rig as the file gets it.
pub(crate) struct Skin<'a> {
    pub part: &'a str,
    pub rig: &'a Rig,
    /// Origin of the part's node, in model coordinates.
    pub pivot: Vec3,
    /// Scene space as the node above the part sees it at rest, in glTF coordinates.
    pub above: Trs,
    /// Keys of every clip that moves the part: the clip, the times and the joints in scene space,
    /// relative to the motion of the node above.
    pub clips: Vec<(usize, Vec<f64>, Vec<Vec<Trs>>)>,
}

/// Write `skins` into a scene file: joints, weights and their keys.
pub(crate) fn write_skins(glb: &[u8], skins: &[Skin<'_>], yup: bool, unit: f64) -> Result<Vec<u8>, String> {
    let word = |at: usize| u32::from_le_bytes([glb[at], glb[at + 1], glb[at + 2], glb[at + 3]]) as usize;
    let mut bin = glb[28 + word(12)..].to_vec();
    let mut failed = None;
    let out = patch_glb_json(glb, |root| {
        for skin in skins {
            if let Err(e) = write_skin(root, &mut bin, skin, yup, unit) {
                failed = Some(format!("flex '{}': {e}", skin.part));
            }
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        root["buffers"][0]["byteLength"] = json!(bin.len());
    })?;
    if let Some(e) = failed {
        return Err(e);
    }
    let json_end = 20 + u32::from_le_bytes([out[12], out[13], out[14], out[15]]) as usize;
    let mut out = out[..json_end].to_vec();
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(b"BIN\0");
    out.extend(bin);
    let total = (out.len() as u32).to_le_bytes();
    out[8..12].copy_from_slice(&total);
    Ok(out)
}

fn list<'a>(root: &'a mut Value, key: &str) -> &'a mut Vec<Value> {
    if !root[key].is_array() {
        root[key] = json!([]);
    }
    root[key].as_array_mut().expect("just made")
}

fn write_skin(root: &mut Value, bin: &mut Vec<u8>, skin: &Skin<'_>, yup: bool, unit: f64) -> Result<(), String> {
    let nodes = list(root, "nodes");
    let node = nodes.iter().position(|n| n["name"] == skin.part && n["mesh"].is_u64()).ok_or("the part has no node of its own")?;
    let mesh = nodes[node]["mesh"].as_u64().unwrap_or(0) as usize;
    let shared = nodes.iter().filter(|n| n["mesh"] == mesh).count() > 1;
    let parent = nodes.iter().position(|n| n["children"].as_array().is_some_and(|c| c.iter().any(|c| c == node)));

    // Joints lie side by side, each with its own keys: then no error adds up along the chain.
    let holder = nodes.len();
    let joint = |i: usize| holder + 1 + i;
    let placed = |t: &Trs| {
        let mut n = json!({"translation": t.translation.map(|v| v as f32)});
        if t.has_rotation() {
            n["rotation"] = json!(t.rotation.map(|v| v as f32));
        }
        n
    };
    let mut rig = placed(&skin.above);
    rig["name"] = json!(format!("{}_rig", skin.part));
    rig["children"] = json!((0..=SPANS).map(joint).collect::<Vec<_>>());
    nodes.push(rig);
    for i in 0..=SPANS {
        let mut n = placed(&Trs::from_translation(skin.rig.joint(i)).to_gltf_space(yup, unit));
        n["name"] = json!(format!("{}_{i}", skin.part));
        nodes.push(n);
    }
    let skin_index = list(root, "skins").len();
    let siblings = match parent {
        Some(p) => &mut root["nodes"][p]["children"],
        None => &mut root["scenes"][0]["nodes"],
    };
    siblings.as_array_mut().ok_or("the file has no scene")?.push(json!(holder));
    let mesh = if shared {
        let copy = root["meshes"][mesh].clone();
        list(root, "meshes").push(copy);
        list(root, "meshes").len() - 1
    } else {
        mesh
    };
    root["nodes"][node]["mesh"] = json!(mesh);
    root["nodes"][node]["skin"] = json!(skin_index);

    let at = |v: &Value| v.as_u64().unwrap_or(0) as usize;
    let floats = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    for p in 0..root["meshes"][mesh]["primitives"].as_array().map_or(0, Vec::len) {
        let accessor = &root["accessors"][at(&root["meshes"][mesh]["primitives"][p]["attributes"]["POSITION"])];
        let (count, start) = (at(&accessor["count"]), at(&root["bufferViews"][at(&accessor["bufferView"])]["byteOffset"]));
        let (mut joints, mut weights) = (Vec::with_capacity(count * 4), Vec::with_capacity(count * 4));
        for v in bin[start..start + count * 12].chunks_exact(12) {
            let [x, y, z] = [0, 4, 8].map(|o| f64::from(f32::from_le_bytes([v[o], v[o + 1], v[o + 2], v[o + 3]])) / unit);
            let (i, w) = skin.rig.weight(skin.pivot + if yup { Vec3::new(x, -z, y) } else { Vec3::new(x, y, z) });
            joints.extend([i as u8, i as u8 + 1, 0, 0]);
            weights.extend([1.0 - w as f32, w as f32, 0.0, 0.0]);
        }
        let joints = push(root, bin, &joints, json!({"componentType": 5121, "count": count, "type": "VEC4"}), Some(34962));
        let weights = push(root, bin, &floats(&weights), json!({"componentType": 5126, "count": count, "type": "VEC4"}), Some(34962));
        let attributes = &mut root["meshes"][mesh]["primitives"][p]["attributes"];
        attributes["JOINTS_0"] = json!(joints);
        attributes["WEIGHTS_0"] = json!(weights);
    }
    // From the part's own coordinates into those of each joint at rest: only shifts.
    let binds: Vec<f32> = (0..=SPANS)
        .flat_map(|i| {
            let [x, y, z] = Trs::from_translation(skin.pivot - skin.rig.joint(i)).to_gltf_space(yup, unit).translation.map(|v| v as f32);
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, y, z, 1.0]
        })
        .collect();
    let binds = push(root, bin, &floats(&binds), json!({"componentType": 5126, "count": SPANS + 1, "type": "MAT4"}), None);
    list(root, "skins").push(json!({
        "name": skin.part,
        "skeleton": holder,
        "joints": (0..=SPANS).map(joint).collect::<Vec<_>>(),
        "inverseBindMatrices": binds
    }));

    for (clip, times, poses) in &skin.clips {
        let secs: Vec<f32> = times.iter().map(|t| *t as f32).collect();
        // glTF requires the range of the times.
        let input = json!({"componentType": 5126, "count": secs.len(), "type": "SCALAR", "min": [secs[0]], "max": [secs[secs.len() - 1]]});
        let input = push(root, bin, &floats(&secs), input, None);
        for i in 0..=SPANS {
            let (mut moves, mut turns) = (Vec::new(), Vec::new());
            let mut last = [0.0, 0.0, 0.0, 1.0];
            for pose in poses {
                let t = pose[i].to_gltf_space(yup, unit);
                moves.extend(t.translation.map(|v| v as f32));
                // The same turn has two signs; players expect the nearer one.
                let near: f64 = (0..4).map(|k| last[k] * t.rotation[k]).sum();
                last = if near < 0.0 { t.rotation.map(|v| -v) } else { t.rotation };
                turns.extend(last.map(|v| v as f32));
            }
            for (path, kind, data) in [("translation", "VEC3", moves), ("rotation", "VEC4", turns)] {
                let output = push(root, bin, &floats(&data), json!({"componentType": 5126, "count": secs.len(), "type": kind}), None);
                let animation = &mut root["animations"][*clip];
                let sampler = list(animation, "samplers").len();
                list(animation, "samplers").push(json!({"input": input, "output": output, "interpolation": "LINEAR"}));
                list(animation, "channels").push(json!({"sampler": sampler, "target": {"node": joint(i), "path": path}}));
            }
        }
    }
    Ok(())
}

/// Append `bytes` with a view of their own; returns the index of the accessor.
fn push(root: &mut Value, bin: &mut Vec<u8>, bytes: &[u8], mut accessor: Value, target: Option<u32>) -> usize {
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let mut view = json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": bytes.len()});
    if let Some(target) = target {
        view["target"] = json!(target);
    }
    bin.extend(bytes);
    let views = list(root, "bufferViews");
    views.push(view);
    accessor["bufferView"] = json!(views.len() - 1);
    let accessors = list(root, "accessors");
    accessors.push(accessor);
    accessors.len() - 1
}

/// Moments of a clip to write joints at: its keys, and enough between them for the bend to look smooth.
pub(crate) fn key_times(clip: &Animation) -> Vec<f64> {
    let length = clip.length();
    let steps = (length * 30.0).ceil().max(1.0) as usize;
    let mut times: Vec<f64> = (0..=steps).map(|i| length * i as f64 / steps as f64).chain(clip.moments()).collect();
    times.sort_by(f64::total_cmp);
    // Keys closer than a millisecond add nothing.
    times.dedup_by(|b, a| *b - *a < 1e-3);
    if let Some(last) = times.last_mut() {
        *last = length;
    }
    times
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rig(path: &[[f64; 3]], r: f64) -> Rig {
        let path = crate::primitives::catmull_rom_path(&path.iter().map(|p| Vec3::from_array(*p)).collect::<Vec<_>>(), 8, false);
        let mesh = crate::primitives::make_tube(&path, r, 10, false, 1).unwrap();
        let flex = Flex { ends: ["A".into(), "B".into()], axis: None };
        let (a, b) = (path[0], path[path.len() - 1]);
        let rig = Rig::new(&mesh, &flex, |end, p| (p - [a, b][end]).len()).unwrap();
        // The line runs in the middle of the tube, from one cap to the other.
        assert!((rig.line[0] - a).len() < 0.1 * r && (rig.line[SLICES] - b).len() < 0.1 * r, "{:?} {:?}", rig.line[0], rig.line[SLICES]);
        assert!((rig.length / length(&path) - 1.0).abs() < 0.01, "{} {}", rig.length, length(&path));
        assert!(rig.radius < 1.15 * r, "{}", rig.radius);
        rig
    }

    fn drawn(rig: &Rig, a: &Trs, b: &Trs) -> f64 {
        length(&rig.joints(a, b).iter().map(|t| Vec3::from_array(t.translation)).collect::<Vec<_>>())
    }

    #[test]
    fn a_slack_cable_keeps_its_length_until_it_is_taut() {
        let rig = rig(&[[0.0, 0.0, 0.0], [0.0, 0.0, -0.5], [0.5, 0.0, -0.9], [1.0, 0.0, -0.5], [1.0, 0.0, 0.0]], 0.04);
        let rest = drawn(&rig, &Trs::IDENTITY, &Trs::IDENTITY);
        let mut last = rig.joints(&Trs::IDENTITY, &Trs::IDENTITY);
        for i in 0..=60 {
            let b = Trs::from_translation(Vec3::new(-0.8 + 0.05 * f64::from(i), 0.3, 0.2));
            let (apart, now) = ((b.apply_point(rig.line[SLICES]) - rig.line[0]).len(), drawn(&rig, &Trs::IDENTITY, &b));
            if apart < 0.95 * rig.length {
                assert!((now / rest - 1.0).abs() < 0.03, "{i}: {now} != {rest}");
            } else {
                assert!(now < 1.1 * apart.max(rig.length), "{i}: {now}, ends {apart} apart");
            }
            // No joint jumps between two near poses.
            let next = rig.joints(&Trs::IDENTITY, &b);
            let jump = last.iter().zip(&next).map(|(a, b)| (Vec3::from_array(a.translation) - Vec3::from_array(b.translation)).len()).fold(0.0, f64::max);
            assert!(i == 0 || jump < 0.15, "{i}: {jump}");
            last = next;
        }
    }

    #[test]
    fn both_ends_moved_alike_move_the_part_whole() {
        let rig = rig(&[[0.0, 0.0, 0.0], [0.3, 0.1, 0.0], [0.6, 0.3, 0.3], [0.7, 0.8, 0.4]], 0.03);
        let (s, c) = 0.6_f64.sin_cos();
        let by = Trs { rotation: [s * 0.6, 0.0, s * 0.8, c], ..Trs::from_translation(Vec3::new(1.0, -2.0, 0.5)) };
        for (i, joint) in rig.joints(&by, &by).iter().enumerate() {
            let p = rig.joint(i) + Vec3::new(0.01, 0.02, -0.03);
            assert!((joint.apply_point(p - rig.joint(i)) - by.apply_point(p)).len() < 1e-6, "{i}");
        }
    }
}
