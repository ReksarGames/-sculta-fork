//! Rigid part animation: named clips of hinge turns and straight slides of whole parts and groups.
//! Tracks are baked to linear keys, so previews, checks and the glTF file play the same motion.

use crate::instancing::{quat_to_mat3, Trs};
use crate::math::Vec3;
use serde_json::{json, Value};

/// Keys per second of an eased segment: glTF has no named easing.
const EASE_RATE: f64 = 30.0;
/// The same for a segment that swings to and fro.
const SWING_RATE: f64 = 60.0;
/// Shakes per second, and their size as a share of the way the whole track goes.
const SHAKE_RATE: f64 = 10.0;
const SHAKE_SIZE: f64 = 0.04;
/// Largest turn between two keys, in degrees: a linear glTF rotation takes the shorter arc.
const MAX_TURN_STEP: f64 = 120.0;
/// Largest step, in degrees, while several turns of one part run at once: between two keys a player
/// turns about one axis, which only comes close to turns about two.
const BLEND_STEP: f64 = 5.0;
/// Largest turn, in degrees, between two moments that [`Animation::moments`] returns.
const CHECK_TURN: f64 = 10.0;
const MAX_KEYS: usize = 100_000;
/// Scale of a hidden node in the file: a physics engine cannot invert a collider of scale 0.
const HIDDEN_SCALE: f64 = 0.001;
/// Seconds by which a computed time may miss the end of its clip: `40 * 0.035` is more than `1.4`.
pub(crate) const TIME_SLACK: f64 = 1e-6;
/// Name ending of a looping clip in the file: Godot's importer reads a loop only from it, and drops it.
pub const LOOP_SUFFIX: &str = "-loop";

/// A clip name without the ending of a loop: `spin` and `spin-loop` are one clip.
pub(crate) fn base_name(name: &str) -> &str {
    name.strip_suffix(LOOP_SUFFIX).unwrap_or(name)
}

/// What a track does to its part or group, relative to the rest pose. Directions are unit vectors in scene axes.
#[derive(Debug, Clone, PartialEq)]
pub enum Motion {
    /// Degrees about this axis through the pivot (right-hand rule).
    Turn(Vec3),
    /// Model units along this direction.
    Slide(Vec3),
    /// Turns about the pivot so that this side of it keeps facing the pivot of this part or group.
    Aim(String),
    /// Drawn or not: 1 or 0 from each key on.
    Show,
}

/// Easing of a segment between two keys.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Ease {
    #[default]
    Linear,
    In,
    Out,
    InOut,
    /// Goes a tenth too far and comes back.
    Overshoot,
    /// Arrives early and swings about the end until it is still.
    Settle,
    /// Goes straight and trembles, less and less.
    Shake,
}

impl Ease {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "linear" => Ok(Self::Linear),
            "in" => Ok(Self::In),
            "out" => Ok(Self::Out),
            "in_out" => Ok(Self::InOut),
            "overshoot" => Ok(Self::Overshoot),
            "settle" => Ok(Self::Settle),
            "shake" => Ok(Self::Shake),
            _ => Err(format!("unknown ease '{name}' (linear, in, out, in_out, overshoot, settle, shake)")),
        }
    }

    fn apply(self, u: f64) -> f64 {
        match self {
            // The tremble of a shake is not a share of its segment: see [`Track::new`].
            Self::Linear | Self::Shake => u,
            Self::In => u * u,
            Self::Out => u * (2.0 - u),
            Self::InOut => u * u * (3.0 - 2.0 * u),
            Self::Overshoot => 1.0 + (u - 1.0).powi(2) * (2.70158 * (u - 1.0) + 1.70158),
            Self::Settle => 1.0 - (-6.0 * u).exp() * (1.0 - u) * (4.5 * std::f64::consts::PI * u).cos(),
        }
    }

    /// No faster than this many times the straight line.
    fn slope(self) -> f64 {
        match self {
            Self::Linear | Self::Shake => 1.0,
            Self::In | Self::Out | Self::InOut => 2.0,
            Self::Overshoot => 5.0,
            Self::Settle => 12.0,
        }
    }

    fn rate(self) -> f64 {
        match self {
            Self::Overshoot | Self::Settle | Self::Shake => SWING_RATE,
            _ => EASE_RATE,
        }
    }
}

/// One motion of one part, as linear keys `(seconds, degrees or model units)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Track {
    /// A part, or the path of a group.
    pub part: String,
    pub motion: Motion,
    keys: Vec<(f64, f64)>,
    /// Turn of an aimed part as keys `(seconds, quaternion)`: filled in for the file only.
    pub(crate) turned: Vec<(f64, [f64; 4])>,
}

impl Track {
    /// Check `keys`, `(seconds, value, ease of the segment that ends here)`, and bake easing and
    /// long turns into them.
    pub fn new(part: String, motion: Motion, keys: &[(f64, f64, Ease)]) -> Result<Self, String> {
        if let Motion::Turn(d) | Motion::Slide(d) = motion {
            if !d.is_finite() || (d.len() - 1.0).abs() > 1e-6 {
                return Err("the direction must not be zero".into());
            }
        }
        let Some(&(t, v, _)) = keys.first() else {
            return Err("keys needs at least one (seconds, value) pair".into());
        };
        if let Some((t, v, _)) = keys.iter().find(|(t, v, _)| !t.is_finite() || !v.is_finite() || *t < 0.0) {
            return Err(format!("bad key ({t}, {v}): time must be 0 or later, and both numbers finite"));
        }
        let (lo, hi) = keys.iter().fold((v, v), |(lo, hi), k| (lo.min(k.1), hi.max(k.1)));
        let mut baked = vec![(t, v)];
        for w in keys.windows(2) {
            let ((t0, v0, _), (t1, v1, ease)) = (w[0], w[1]);
            if t1 <= t0 {
                return Err(format!("keys must go forward in time, but {t1} s follows {t0} s"));
            }
            let mut steps = 1.0_f64;
            let shake = if ease == Ease::Shake { SHAKE_SIZE * (hi - lo) } else { 0.0 };
            if ease == Ease::Shake && shake == 0.0 {
                return Err("a shake is 1/25 of the way the track goes, and all its keys have one value".into());
            }
            // Whole swings, so that the shake starts and ends on the straight line.
            let swings = ((t1 - t0) * SHAKE_RATE).round().max(1.0);
            if ease != Ease::Linear && (v0 != v1 || shake > 0.0) {
                steps = ((t1 - t0) * ease.rate()).ceil().max(1.0);
            }
            if matches!(motion, Motion::Turn(_)) {
                let turned = ease.slope() * (v1 - v0).abs() + std::f64::consts::TAU * swings * shake;
                steps = steps.max((turned / MAX_TURN_STEP).ceil());
            }
            if baked.len() as f64 + steps > MAX_KEYS as f64 {
                return Err(format!("the track needs more than {MAX_KEYS} keys (too long or too many turns)"));
            }
            for s in 1..steps as usize {
                let u = s as f64 / steps;
                baked.push((t0 + (t1 - t0) * u, v0 + (v1 - v0) * ease.apply(u) + shake * (1.0 - u) * (std::f64::consts::TAU * swings * u).sin()));
            }
            baked.push((t1, v1));
        }
        // glTF stores times as f32 and wants them strictly increasing.
        if let Some(w) = baked.windows(2).find(|w| w[1].0 as f32 <= w[0].0 as f32) {
            return Err(format!("keys near {} s are too close together", w[0].0));
        }
        Ok(Self { part, motion, keys: baked, turned: Vec::new() })
    }

    /// `part` turns about its pivot so that it keeps pointing at the pivot of `at`.
    pub fn aim(part: String, at: String) -> Self {
        Self { part, motion: Motion::Aim(at), keys: vec![(0.0, 0.0)], turned: Vec::new() }
    }

    /// Degrees or model units at time `t`; the first and last keys hold outside their range.
    pub fn value(&self, t: f64) -> f64 {
        let next = self.keys.partition_point(|k| k.0 <= t);
        if next == 0 {
            return self.keys[0].1;
        }
        let (t0, v0) = self.keys[next - 1];
        match self.keys.get(next) {
            _ if self.motion == Motion::Show => v0,
            Some(&(t1, v1)) => v0 + (v1 - v0) * (t - t0) / (t1 - t0),
            None => v0,
        }
    }

    fn turns(&self) -> bool {
        matches!(self.motion, Motion::Turn(_))
    }

    /// The glTF channel it writes to; a node has one of each.
    fn path(&self) -> &'static str {
        match self.motion {
            Motion::Turn(_) | Motion::Aim(_) => "rotation",
            Motion::Slide(_) => "translation",
            Motion::Show => "scale",
        }
    }

    /// The states of a shown and hidden part after the one it starts in.
    fn switches(&self) -> impl Iterator<Item = (&'static str, f64)> + '_ {
        let start = usize::from(self.keys.len() > 1);
        self.keys[start..].iter().map(|k| (if k.1 > 0.0 { "show" } else { "hide" }, k.0))
    }

    /// Smallest and largest value, and where it ends: a key list that lost its tail shows here.
    pub fn range(&self) -> String {
        let short = |v: f64| (v * 1e4).round() / 1e4;
        let (lo, hi) = self.keys.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), k| (lo.min(k.1), hi.max(k.1)));
        let (t, v) = self.keys[self.keys.len() - 1];
        match &self.motion {
            Motion::Turn(_) => format!("turn {} {}..{} deg to {} at {} s", self.part, short(lo), short(hi), short(v), short(t)),
            Motion::Slide(_) => format!("slide {} {}..{} to {} at {} s", self.part, short(lo), short(hi), short(v), short(t)),
            Motion::Aim(at) => format!("aim {} at {at}", self.part),
            Motion::Show => self.switches().map(|(what, t)| format!("{what} {} at {} s", self.part, short(t))).collect::<Vec<_>>().join(", "),
        }
    }

    fn end(&self) -> f64 {
        self.keys[self.keys.len() - 1].0
    }
}

/// A named clip. Parts without a track stay still, or follow their parent part.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Animation {
    pub name: String,
    /// Seconds; `None` ends the clip at its last key or mark.
    pub length: Option<f64>,
    pub looped: bool,
    pub tracks: Vec<Track>,
    /// Named moments `(name, seconds)`, written to the glTF `extras`.
    pub marks: Vec<(String, f64)>,
}

impl Animation {
    pub fn length(&self) -> f64 {
        let ends = self.tracks.iter().map(Track::end).chain(self.marks.iter().map(|m| m.1));
        self.length.unwrap_or_else(|| ends.fold(0.0, f64::max))
    }

    /// This clip as a player shows it after `before` stopped at `t`: what only `before` moves stays there.
    pub fn after(mut self, before: &Animation, t: f64) -> Self {
        let held = |k: &&Track| !self.tracks.iter().any(|own| own.part == k.part && own.path() == k.path());
        let held: Vec<Track> = before.tracks.iter().filter(held).map(|k| Track { keys: vec![(0.0, k.value(t))], ..k.clone() }).collect();
        self.tracks.extend(held);
        self
    }

    /// From `t` on `part` is drawn (`on`) or not; before that it is the other way round.
    pub fn show(&mut self, part: String, t: f64, on: bool) -> Result<(), String> {
        if !(t.is_finite() && t >= 0.0) {
            return Err(format!("the time must be 0 s or later, got {t}"));
        }
        let state = |on: bool| f64::from(u8::from(on));
        match self.tracks.iter_mut().find(|k| k.part == part && k.motion == Motion::Show) {
            Some(k) if k.end() as f32 >= t as f32 => Err(format!("'{part}' already changes at {} s; write its show() and hide() in order of time", k.end())),
            Some(k) => {
                k.keys.push((t, state(on)));
                Ok(())
            }
            None => {
                let start = if t > 0.0 { vec![(0.0, state(!on))] } else { Vec::new() };
                let keys = start.into_iter().chain([(t, state(on))]).collect();
                self.tracks.push(Track { part, motion: Motion::Show, keys, turned: Vec::new() });
                Ok(())
            }
        }
    }

    /// `part` repeats what `leader` does in this clip so far, times `ratio`. With `motion` it turns
    /// or slides that way instead: a needle geared to a wheel, a screw that rises as it turns.
    pub fn follow(&mut self, part: &str, leader: &str, ratio: f64, motion: Option<Motion>) -> Result<(), String> {
        let of = |turns: bool| self.tracks.iter().filter(move |t| t.part == leader && if turns { t.turns() } else { matches!(t.motion, Motion::Slide(_)) });
        let mut led: Vec<&Track> = of(true).chain(of(false)).collect();
        let Some(first) = led.first().copied() else {
            return Err(format!("'{leader}' has no turn() or slide() above this line to follow"));
        };
        if motion.is_some() {
            // One number drives it: the turn of the leader, or its slide if it does not turn.
            led.retain(|t| t.turns() == first.turns());
            if led.iter().any(|t| t.motion != first.motion) {
                return Err(format!("'{leader}' moves along several axes; write its turns or slides about one axis to follow it"));
            }
        }
        if part == leader && motion.as_ref().is_none_or(|m| matches!(m, Motion::Turn(_)) == first.turns()) {
            return Err(format!("'{part}' follows itself; give dir= to slide as it turns, or axis= to turn as it slides"));
        }
        let new: Result<Vec<Track>, String> = led
            .into_iter()
            .map(|t| {
                let keys: Vec<_> = t.keys.iter().map(|k| (k.0, k.1 * ratio, Ease::Linear)).collect();
                Track::new(part.to_string(), motion.clone().unwrap_or_else(|| t.motion.clone()), &keys)
            })
            .collect();
        self.tracks.extend(new?);
        Ok(())
    }

    /// Motion of `part` itself at `t` (without its parents and its aim), in scene coordinates.
    /// Its scale is 1, or 0 while it is hidden.
    pub(crate) fn motion(&self, part: &str, pivot: Vec3, t: f64) -> Trs {
        let (mut rotation, mut slide, mut scale) = ([0.0, 0.0, 0.0, 1.0], Vec3::ZERO, [1.0; 3]);
        for track in self.tracks.iter().filter(|k| k.part == part) {
            let v = track.value(t);
            match track.motion {
                Motion::Aim(_) => {}
                Motion::Show => scale = [v; 3],
                // Later turns carry the earlier ones: every axis is a fixed scene axis.
                Motion::Turn(a) => {
                    let (s, c) = (v.to_radians() * 0.5).sin_cos();
                    rotation = quat_mul([a.x * s, a.y * s, a.z * s, c], rotation);
                }
                Motion::Slide(d) => slide = slide + d * v,
            }
        }
        let shift = pivot + slide - pivot.mul_mat3(&quat_to_mat3(rotation));
        Trs { rotation, scale, ..Trs::from_translation(shift) }
    }

    /// Times of the rotation keys of `part`: the keys of its turns, and more where they run at once.
    fn turn_times(&self, part: &str) -> Result<Vec<f64>, String> {
        let turns: Vec<&Track> = self.tracks.iter().filter(|t| t.part == part && t.turns()).collect();
        let mut keys: Vec<f64> = turns.iter().flat_map(|t| t.keys.iter().map(|k| k.0)).collect();
        keys.sort_by(f64::total_cmp);
        keys.dedup_by_key(|t| *t as f32);
        let mut times = vec![keys[0]];
        for w in keys.windows(2) {
            let moves: Vec<f64> = turns.iter().map(|t| (t.value(w[1]) - t.value(w[0])).abs()).filter(|d| *d > 0.0).collect();
            let steps = if moves.len() > 1 { (moves.iter().sum::<f64>() / BLEND_STEP).ceil() } else { 1.0 };
            if times.len() as f64 + steps > MAX_KEYS as f64 {
                return Err(format!("the turns of '{part}' need more than {MAX_KEYS} keys (too many degrees at once)"));
            }
            times.extend((1..steps as usize).map(|s| w[0] + (w[1] - w[0]) * s as f64 / steps));
            times.push(w[1]);
        }
        match times.windows(2).find(|w| w[1] as f32 <= w[0] as f32) {
            Some(w) => Err(format!("the turns of '{part}' near {} s are too fast", w[0])),
            None => Ok(times),
        }
    }

    /// Moments to check: every key, and more where parts turn fast, so that a part moves almost
    /// straight from one to the next.
    pub(crate) fn moments(&self) -> Vec<f64> {
        let mut keys: Vec<f64> = self.tracks.iter().flat_map(|t| t.keys.iter().map(|k| k.0)).chain([0.0, self.length()]).collect();
        keys.sort_by(f64::total_cmp);
        keys.dedup();
        let mut out = vec![0.0];
        for w in keys.windows(2) {
            let turned: f64 = self.tracks.iter().filter(|t| t.turns()).map(|t| (t.value(w[1]) - t.value(w[0])).abs()).sum();
            let steps = (turned / CHECK_TURN).ceil().max(1.0);
            out.extend((1..=steps as usize).map(|s| if s as f64 == steps { w[1] } else { w[0] + (w[1] - w[0]) * s as f64 / steps }));
        }
        out
    }

    /// One line for the eval report.
    pub fn summary(&self) -> String {
        let moves = self.tracks.iter().map(|t| match &t.motion {
            Motion::Turn(_) => format!("turn {}", t.part),
            Motion::Slide(_) => format!("slide {}", t.part),
            Motion::Aim(at) => format!("aim {} at {at}", t.part),
            Motion::Show => t.switches().map(|(what, s)| format!("{what} {} {s} s", t.part)).collect::<Vec<_>>().join(", "),
        });
        let marks = self.marks.iter().map(|(name, t)| format!("mark {name} {t} s"));
        let all: Vec<String> = moves.chain(marks).collect();
        let looped = if self.looped { ", loop" } else { "" };
        format!("anim '{}' {} s{looped}: {}", self.name, self.length(), all.join(", "))
    }

    /// The rules that need no scene.
    pub(crate) fn validate(&self) -> Result<(), String> {
        let length = self.length();
        if self.name.trim().is_empty() {
            return Err("a clip needs a name".into());
        }
        if self.tracks.iter().all(|t| matches!(t.motion, Motion::Aim(_))) {
            return Err("nothing moves; add | turn(...) or | slide(...)".into());
        }
        if !(length.is_finite() && length > 0.0) {
            return Err(format!("length must be above 0 s, got {length}"));
        }
        for t in &self.tracks {
            if t.end() > length + TIME_SLACK {
                return Err(format!("'{}' has a key at {} s, after the end of the clip ({length} s)", t.part, t.end()));
            }
            if t.turns() {
                self.turn_times(&t.part)?;
            }
            let aimed = matches!(t.motion, Motion::Aim(_));
            if aimed && self.tracks.iter().filter(|o| o.part == t.part && o.path() == t.path()).count() > 1 {
                return Err(format!("'{}' takes its turn from aim(); drop its other turn() or aim()", t.part));
            }
        }
        match self.marks.iter().find(|(_, t)| !(0.0..=length + TIME_SLACK).contains(t)) {
            Some((name, t)) => Err(format!("mark '{name}' at {t} s is outside the clip (0..{length} s)")),
            None => Ok(()),
        }
    }
}

/// The shortest turn from direction `a` to `b`. Half a turn goes about `axis`, as near as it can.
pub(crate) fn shortest_turn(a: Vec3, b: Vec3, axis: Vec3) -> [f64; 4] {
    let (a, b) = (a.normalized(), b.normalized());
    let (mut v, mut w) = (a.cross(b), 1.0 + a.dot(b));
    if w < 1e-9 {
        let side = |d: Vec3| d - a * a.dot(d);
        v = [axis, Vec3::X, Vec3::Y].map(side).into_iter().find(|s| s.len() > 1e-3).unwrap_or(Vec3::Z);
        w = 0.0;
    }
    let len = (v.len_sq() + w * w).sqrt();
    [v.x / len, v.y / len, v.z / len, w / len]
}

/// Keys of the turn `at(t)`, at `times` and as many moments between them as it takes to play it
/// within 0.02 degrees.
pub(crate) fn turn_keys(times: &[f64], at: impl Fn(f64) -> [f64; 4]) -> Vec<(f64, [f64; 4])> {
    let dot = |a: &[f64; 4], b: &[f64; 4]| (0..4).map(|i| a[i] * b[i]).sum::<f64>();
    let mut out = vec![(times[0], at(times[0]))];
    let mut todo: Vec<(f64, [f64; 4])> = times[1..].iter().rev().map(|&t| (t, at(t))).collect();
    while let Some(&(t1, q1)) = todo.last() {
        let (t0, q0) = out[out.len() - 1];
        // The same turn has two signs; players expect the nearer one.
        let q1 = if dot(&q0, &q1) < 0.0 { q1.map(|x| -x) } else { q1 };
        let (t, half) = (0.5 * (t0 + t1), [0, 1, 2, 3].map(|i| q0[i] + q1[i]));
        let q = at(t);
        // cos(0.01 degrees) = 1 - 1.5e-8: half the angle between two turns.
        if t1 - t0 > 1e-4 && dot(&q, &half).abs() < (1.0 - 1.5e-8) * dot(&half, &half).sqrt() {
            todo.push((t, q));
        } else {
            todo.pop();
            if t1 as f32 > t0 as f32 {
                out.push((t1, q1));
            }
        }
    }
    out
}

/// The turn `b`, then the turn `a`.
pub(crate) fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let (u, v) = (Vec3::new(a[0], a[1], a[2]), Vec3::new(b[0], b[1], b[2]));
    let w = v * a[3] + u * b[3] + u.cross(v);
    [w.x, w.y, w.z, a[3] * b[3] - u.dot(v)]
}

/// Two parts that a clip pushes deeper into each other than they are modelled, or drags through
/// each other as deep as they are modelled.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipHit {
    pub a: String,
    pub b: String,
    /// Seconds: when it starts, and when it is deepest (dragged furthest).
    pub from: f64,
    pub time: f64,
    /// Model units: at `time`, and at rest.
    pub depth: f64,
    pub rest: f64,
    /// Model units: how far they are dragged, if they get no deeper than at rest.
    pub drag: Option<f64>,
}

/// What [`crate::Scene::clip_hits`] found.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ClipHits {
    /// Collisions, deepest first, then dragged pairs.
    pub hits: Vec<ClipHit>,
    /// Pairs that move too far to look at every step, with the movement between two looks.
    pub coarse: Vec<(String, String, f64)>,
}

/// Binary data and its glTF descriptions, shared with the scene writer.
pub(crate) struct GltfBuffers<'a> {
    pub bin: &'a mut Vec<u8>,
    pub views: &'a mut Vec<Value>,
    pub accessors: &'a mut Vec<Value>,
    /// Views and accessors of the file before the first one in these lists.
    pub first_view: usize,
    pub first_accessor: usize,
}

impl GltfBuffers<'_> {
    fn push(&mut self, rows: usize, data: &[f32], kind: &str) -> usize {
        while self.bin.len() % 4 != 0 {
            self.bin.push(0);
        }
        self.views.push(json!({"buffer": 0, "byteOffset": self.bin.len(), "byteLength": data.len() * 4}));
        self.bin.extend(data.iter().flat_map(|v| v.to_le_bytes()));
        let mut acc = json!({"bufferView": self.first_view + self.views.len() - 1, "componentType": 5126, "count": rows, "type": kind});
        if kind == "SCALAR" {
            // Times: glTF requires their range, and they are sorted.
            acc["min"] = json!([data[0]]);
            acc["max"] = json!([data[rows - 1]]);
        }
        self.accessors.push(acc);
        self.first_accessor + self.accessors.len() - 1
    }
}

/// The glTF `animations` array. `node_of` finds the node of a part or group and its world rotation
/// at rest; keys are written on top of the rest transform of that node, so its parent, pivot, up axis
/// and unit are already in it.
pub(crate) fn write_gltf(
    clips: &[Animation],
    nodes: &[Value],
    node_of: impl Fn(&str) -> Result<(usize, [f64; 4]), String>,
    yup: bool,
    unit: f64,
    out: &mut GltfBuffers<'_>,
) -> Result<Value, String> {
    let axes = |v: Vec3| if yup { Vec3::new(v.x, v.z, -v.y) } else { v };
    let mut list = Vec::new();
    for clip in clips {
        let length = clip.length();
        let (mut channels, mut samplers) = (Vec::new(), Vec::new());
        let mut add = |node: usize, path: &str, times: &[f64], data: &[f32]| {
            let secs: Vec<f32> = times.iter().map(|t| *t as f32).collect();
            let input = out.push(secs.len(), &secs, "SCALAR");
            let output = out.push(secs.len(), data, if path == "rotation" { "VEC4" } else { "VEC3" });
            channels.push(json!({"sampler": samplers.len(), "target": {"node": node, "path": path}}));
            samplers.push(json!({"input": input, "output": output, "interpolation": if path == "scale" { "STEP" } else { "LINEAR" }}));
        };
        // The last pose is held to the end of the clip: glTF takes the length from the last key.
        let hold = |times: &mut Vec<f64>| {
            times.sort_by(f64::total_cmp);
            times.dedup_by_key(|t| *t as f32);
            if times.last().is_some_and(|t| (*t as f32) < length as f32) {
                times.push(length);
            }
        };
        for (i, track) in clip.tracks.iter().enumerate() {
            // Turns of one part share a channel, and so do its slides: written at the first of them.
            let same = |t: &&Track| t.part == track.part && t.path() == track.path();
            if clip.tracks[..i].iter().any(|t| same(&t)) {
                continue;
            }
            let fail = |e: String| format!("animation '{}': {e}", clip.name);
            let (node, world) = node_of(&track.part).map_err(fail)?;
            let rest = |key: &str, i: usize, d: f64| nodes[node][key][i].as_f64().unwrap_or(d);
            let q = [0, 1, 2, 3].map(|i| rest("rotation", i, if i == 3 { 1.0 } else { 0.0 }));
            // Scene axes in the parent's space.
            let into_parent = quat_mul(q, [-world[0], -world[1], -world[2], world[3]]);
            let turned = |[x, y, z, w]: [f64; 4]| {
                let v = axes(Vec3::new(x, y, z));
                quat_mul(quat_mul(into_parent, [v.x, v.y, v.z, w]), world).map(|x| x as f32)
            };
            match track.motion {
                Motion::Turn(_) => {
                    let mut times = clip.turn_times(&track.part).map_err(fail)?;
                    hold(&mut times);
                    let data: Vec<f32> = times.iter().flat_map(|&t| turned(clip.motion(&track.part, Vec3::ZERO, t).rotation)).collect();
                    add(node, track.path(), &times, &data);
                }
                Motion::Aim(_) => {
                    let (times, turns): (Vec<f64>, Vec<_>) = track.turned.iter().copied().unzip();
                    let data: Vec<f32> = turns.into_iter().flat_map(turned).collect();
                    add(node, track.path(), &times, &data);
                }
                Motion::Show => {
                    let mut times: Vec<f64> = track.keys.iter().map(|k| k.0).collect();
                    hold(&mut times);
                    let data: Vec<f32> = times.iter().flat_map(|&t| [0, 1, 2].map(|i| (rest("scale", i, 1.0) * track.value(t).max(HIDDEN_SCALE)) as f32)).collect();
                    add(node, track.path(), &times, &data);
                }
                Motion::Slide(_) => {
                    let slides: Vec<(&Track, Vec3)> = clip.tracks.iter().filter(same)
                        .filter_map(|t| match t.motion {
                            Motion::Slide(d) => Some((t, axes(d).mul_mat3(&quat_to_mat3(into_parent)) * unit)),
                            _ => None,
                        })
                        .collect();
                    let mut times: Vec<f64> = slides.iter().flat_map(|(t, _)| t.keys.iter().map(|k| k.0)).collect();
                    hold(&mut times);
                    let home = Vec3::new(rest("translation", 0, 0.0), rest("translation", 1, 0.0), rest("translation", 2, 0.0));
                    let data: Vec<f32> = times
                        .iter()
                        .flat_map(|&t| slides.iter().fold(home, |p, (s, d)| p + *d * s.value(t)).to_f32_array())
                        .collect();
                    add(node, track.path(), &times, &data);
                }
            }
        }
        let marks: Vec<Value> = clip.marks.iter().map(|(name, t)| json!({"name": name, "time": t})).collect();
        let name = if clip.looped { format!("{}{LOOP_SUFFIX}", base_name(&clip.name)) } else { clip.name.clone() };
        list.push(json!({
            "name": name,
            "channels": channels,
            "samplers": samplers,
            "extras": {"schnapps": {"length": length, "loop": clip.looped, "marks": marks}}
        }));
    }
    Ok(Value::Array(list))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A part under an imported, rotated group: its node carries the inverse rotation at rest.
    #[test]
    fn keys_keep_scene_axes_under_a_rotated_parent() {
        let h = std::f64::consts::FRAC_1_SQRT_2;
        // The parent is turned -90 degrees about Z, so the node's rest is +90: scene X is parent Y.
        let nodes = [json!({"name": "Lid", "translation": [1.0, 2.0, 3.0], "rotation": [0.0, 0.0, h, h]})];
        let keys = [(0.0, 0.0, Ease::Linear), (1.0, 90.0, Ease::Linear)];
        let clip = Animation {
            name: "a".into(),
            tracks: vec![
                Track::new("Lid".into(), Motion::Turn(Vec3::X), &keys).unwrap(),
                Track::new("Lid".into(), Motion::Slide(Vec3::X), &keys).unwrap(),
            ],
            ..Default::default()
        };
        let (mut bin, mut views, mut accessors) = (vec![0; 3], Vec::new(), Vec::new());
        let mut out = GltfBuffers { bin: &mut bin, views: &mut views, accessors: &mut accessors, first_view: 0, first_accessor: 0 };
        write_gltf(&[clip], &nodes, |_| Ok((0, [0.0, 0.0, 0.0, 1.0])), false, 0.1, &mut out).unwrap();
        let last = |view: usize, n: usize| -> Vec<f64> {
            let end = (views[view]["byteOffset"].as_u64().unwrap() + views[view]["byteLength"].as_u64().unwrap()) as usize;
            bin[end - n * 4..end].chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64).collect()
        };
        let near = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6);
        // +90 about Z, then +90 about scene X: scene Y goes to Z, and stays Z in the parent.
        let q = last(1, 4);
        let y = Vec3::Y.mul_mat3(&quat_to_mat3([q[0], q[1], q[2], q[3]]));
        assert!(near(&y.to_array(), &[0.0, 0.0, 1.0]), "{y:?}");
        assert!(near(&last(3, 3), &[1.0, 11.0, 3.0]), "{:?}", last(3, 3));
    }
}
