#!/usr/bin/env python3
"""Hand helper (docs/ANIMATION.md, stage 2): makes a rigged hand grip an item and writes the clip. No Blender. Needs numpy only.

    grip.py HAND.glb ITEM.glb OUT.glb [--hold wrap|pinch|card] [--flip end|face|both]
            [--clip NAME] [--like CLIP] [--scale S] [--obj DIR]
    grip.py HAND.glb ITEM.glb --clip NAME          only checks a clip that is already in HAND

The hold follows from the size of the item unless it is named. OUT is a copy of the hand with one clip more (open hand,
closing in 0.35 s, hold); the old data stays byte for byte. `--like` is a clip of the hand whose first frame places the arm.
Then the written file is played and measured. Exit code 1: the clip is there, but the check failed.

Files are in metres, glTF axes; inside this script it is millimetres in the frame of the hand bone: +X to the little
finger, +Y to the fingertips, +Z out of the back of the hand. Bones: hand.R, item.R (a child of hand.R) and index_1.R .. thumb_3.R.
A joint closes about its -X."""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

SIZE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
KIND = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
FINGERS = ("index", "middle", "ring", "pinky")
DIGITS = (*FINGERS, "thumb")
FPS = 60
# A pose is 27 numbers. Finger: spread, then the bend of its three joints. Thumb: its base bends, twists and swings
# to the side from the rest pose, then the bend of two joints. Item: place in the hand, turn from where the start laid it.
LOW = np.array([*(-8, -5, 0, 0) * 4, -38, -50, -38, -5, -8])
HIGH = np.array([*(8, 88, 105, 72) * 4, 38, 50, 42, 55, 75])
# Per hold: the bend the fingers start from, starts of the thumb, and how much the pads of the tip, middle and base bone want to touch.
HOLDS = {
    "wrap": {"start": ((40, 50, 30),) * 4, "thumb": ((0, -45, 32, 25, 30), (10, -20, 32, 30, 25), (-10, -48, 10, 35, 40)),
             "touch": {**dict.fromkeys(FINGERS, (1.2, 0.35, 0.25)), "thumb": (1.2, 0.3, 0)}, "round": True, "least": 200},
    "pinch": {"start": ((48, 42, 22), (52, 45, 24), (62, 65, 38), (66, 70, 42)), "thumb": ((0, -45, 32, 25, 25), (15, -48, 38, 15, 10), (-5, -30, 20, 30, 30)),
              "touch": {"index": (1.2, 0, 0), "middle": (1.2, 0, 0), "thumb": (1.2, 0, 0)}, "round": False, "least": 130},
    "card": {"start": ((22, 16, 20), (30, 8, 8), (36, 5, 5), (42, 8, 8)), "thumb": ((10, -48, 26, 50, 0), (0, -48, 32, 35, 10), (20, -40, 30, 30, 10)),
             "touch": {"index": (1.2, 0.35, 0), "middle": (1.2, 0.35, 0), "ring": (1.0, 0.2, 0), "thumb": (1.2, 0, 0)}, "round": False, "least": 130},
}


def turn(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat(m):
    k = np.array([[m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0], [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0, 0],
                  [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], 0],
                  [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], np.trace(m)]])
    v = np.linalg.eigh(k)[1][:, -1]
    return v if v[3] >= 0 else -v


def spin(v):
    """Rotation about the vector `v` by its length in degrees."""
    a = np.radians(np.linalg.norm(v)) / 2
    return turn((*(np.asarray(v, float) * (np.sin(a) / max(np.linalg.norm(v), 1e-12))), np.cos(a)))


def mat(t, r):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, t
    return m


def dot(u, v):
    return np.einsum("...i,...i->...", u, v)  # much faster than (u * v).sum(-1)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


class Glb:
    def __init__(self, path):
        d = open(path, "rb").read()
        n = struct.unpack("<I", d[12:16])[0]
        self.j, self.b = json.loads(d[20:20 + n]), d[28 + n:]
        self.nodes = self.j["nodes"]
        self.index = {x.get("name"): i for i, x in enumerate(self.nodes)}
        self.up = {c: i for i, x in enumerate(self.nodes) for c in x.get("children", ())}

    def acc(self, i):
        a = self.j["accessors"][i]
        v, n, t = self.j["bufferViews"][a["bufferView"]], SIZE[a["type"]], np.dtype(KIND[a["componentType"]])
        o, step = v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride", n * t.itemsize)
        rows = np.lib.stride_tricks.as_strided(np.frombuffer(self.b, "u1", offset=o), (a["count"], n * t.itemsize), (step, 1))
        return np.frombuffer(rows.tobytes(), t).reshape(a["count"], n)

    def clip(self, name):
        got = [a for a in self.j.get("animations", ()) if a["name"] == name]
        if not got:
            sys.exit(f"no clip {name} in the hand; it has: {', '.join(a['name'] for a in self.j.get('animations', ()))}")
        return got[0]

    def pose(self, clip=None, at=0.0):
        """Local matrix of every node."""
        got = {}
        a = self.clip(clip) if clip else {"channels": ()}
        for c in a["channels"]:
            s = a["samplers"][c["sampler"]]
            k, v = self.acc(s["input"])[:, 0], self.acc(s["output"]).astype(float)
            got[c["target"]["node"], c["target"]["path"]] = np.array([np.interp(at, k, x) for x in v.T])
        out = []
        for i, x in enumerate(self.nodes):
            if "matrix" in x:
                out.append(np.array(x["matrix"], float).reshape(4, 4).T)
                continue
            t, r, s = (got.get((i, k), x.get(k, d)) for k, d in (("translation", (0, 0, 0)), ("rotation", (0, 0, 0, 1)), ("scale", (1, 1, 1))))
            out.append(mat(t, turn(r) * np.array(s)))
        return out

    def world(self, local):
        out = {}

        def at(i):
            if i not in out:
                out[i] = at(self.up[i]) @ local[i] if i in self.up else local[i]
            return out[i]
        for i in range(len(self.nodes)):
            at(i)
        return out

    def triangles(self):
        """All triangles of a file without a skin, in its world space."""
        w, out = self.world(self.pose()), []
        for i, x in enumerate(self.nodes):
            for p in self.j["meshes"][x["mesh"]]["primitives"] if "mesh" in x else ():
                v = self.acc(p["attributes"]["POSITION"]) @ w[i][:3, :3].T + w[i][:3, 3]
                out.append(v[self.acc(p["indices"])[:, 0]].reshape(-1, 3, 3))
        return np.concatenate(out)


def distance(p, tri, cell=5.0):
    """Distance of points to the nearest triangle. Points are taken in cells; a cell looks only at triangles that can be the nearest."""
    out = np.empty(len(p))
    if not len(p):
        return out
    mid = tri.mean(1)
    wide = np.linalg.norm(tri - mid[:, None], axis=2).max(1)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = unit(n)
    sides = [(i, tri[:, j] - tri[:, i]) for i, j in ((0, 1), (1, 2), (2, 0))]
    sides = [(i, e, np.maximum(dot(e, e), 1e-12), np.cross(n, e)) for i, e in sides]
    _, which, count = np.unique(np.floor(p / cell).astype(int), axis=0, return_inverse=True, return_counts=True)
    for k in np.split(np.argsort(which.ravel(), kind="stable"), np.cumsum(count)[:-1]):
        c = p[k].mean(0)
        r = np.linalg.norm(p[k] - c, axis=1).max()
        far = np.linalg.norm(mid - c, axis=1)
        t = np.flatnonzero(far - wide <= far.min() + 2 * r)
        best, over = np.inf, True
        for i, e, ee, m in sides:
            q = p[k, None] - tri[None, t, i]
            u = np.clip(np.einsum("abi,bi->ab", q, e[t]) / ee[t], 0, 1)
            q2 = q - u[..., None] * e[t]
            best = np.minimum(best, dot(q2, q2))
            over = over & (np.einsum("abi,bi->ab", q, m[t]) >= 0)
        flat = np.einsum("abi,bi->ab", q, n[t]) ** 2
        out[k] = np.sqrt(np.where(over, flat, best).min(1))
    return out


def inside(p, tri):
    """True where the triangles surround the point (winding number); overlapping shells count as one body."""
    out = np.zeros(len(p), bool)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    sixth, n, tri = dot(tri[:, 0], n).astype("f4"), n.astype("f4"), tri.astype("f4")  # a . (b x c) = (corner - point) . normal
    for k in np.array_split(np.arange(len(p)), len(p) * len(tri) // 400_000 + 1):
        q = p[k].astype("f4")
        a, b, c = (tri[None, :, i] - q[:, None] for i in range(3))
        la, lb, lc = (np.sqrt(dot(v, v)) for v in (a, b, c))
        low = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb
        out[k] = np.arctan2(sixth - q @ n.T, low).sum(1) > np.pi
    return out


def signed(p, tri):
    """Distance of points to closed meshes, below 0 inside."""
    d = distance(p, tri)
    return np.where(inside(p, tri), -d, d)


def cover(tri, gap):
    """Points all over triangles, at most `gap` apart: the number of the triangle and the weights of its corners."""
    n = (np.linalg.norm(tri - tri[:, [1, 2, 0]], axis=2).max(1) / gap).astype(int) + 1
    which, weight = [], []
    for k in np.unique(n):
        u = np.array([(i, j, k - i - j) for i in range(k + 1) for j in range(k + 1 - i)]) / k
        t = np.flatnonzero(n == k)
        which.append(np.repeat(t, len(u)))
        weight.append(np.tile(u, (len(t), 1)))
    which, weight = np.concatenate(which), np.concatenate(weight)
    at = np.einsum("ni,nij->nj", weight, tri[which])
    once = np.unique(at.round(2), axis=0, return_index=True)[1]  # edges and corners are shared
    return which[once], weight[once], at[once]


class Item:
    """The outer surface of the item in millimetres, and its signed distance on a grid: the search asks for it millions of times."""

    def __init__(self, tri, room=10.0):
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n, tri = n[(n * n).sum(1) > 1e-12], tri[(n * n).sum(1) > 1e-12]
        if (tri[:, 0] * n).sum() < 0:
            tri, n = tri[:, ::-1], -n
        # triangles buried in another shell of the item are no surface: with them a point deep inside would look shallow
        out = np.zeros(len(tri), bool)
        for w in ((1, 1, 1), (8, 1, 1), (1, 8, 1), (1, 1, 8)):
            k = np.flatnonzero(~out)
            out[k] = ~inside(np.einsum("i,nij->nj", np.array(w) / sum(w), tri[k]) + unit(n[k]) * 0.05, tri)
        self.all, self.tri = tri, tri[out]
        self.low, self.high = tri.min((0, 1)), tri.max((0, 1))
        self.size = self.high - self.low
        self.lo = self.low - room
        span = self.size + 2 * room
        self.step = max(np.clip(self.size.min() / 8, 0.7, 1.5), (span.prod() / 400_000) ** (1 / 3))
        self.n = np.ceil(span / self.step).astype(int) + 1
        at = np.stack(np.meshgrid(*[np.arange(k) for k in self.n], indexing="ij"), -1).reshape(-1, 3) * self.step + self.lo
        d = distance(at, self.tri, 3 * self.step).reshape(self.n)
        side = np.zeros(self.n, int)
        side[0, 0, 0] = 1
        # no surface is nearer than `d`, so a node farther than one step shares its side with its neighbours
        while True:
            while True:
                old = side.copy()
                for ax in range(3):
                    s, o, f = (np.moveaxis(v, ax, 0) for v in (side, old, d > self.step))
                    s[1:] = np.where((s[1:] == 0) & f[:-1], s[:-1], s[1:])
                    s[:-1] = np.where((s[:-1] == 0) & f[1:], s[1:], s[:-1])
                if (old == side).all():
                    break
            left = np.flatnonzero(side == 0)
            if not len(left):
                break
            left = left[np.linspace(0, len(left) - 1, min(len(left), 400)).astype(int)]
            side.flat[left] = np.where(inside(at[left], tri), -1, 1)
        self.grid = d * side

    def __call__(self, p):
        x = (p - self.lo) / self.step
        c = np.clip(x, 0, self.n - 1.001)
        i = c.astype(int)
        f = c - i
        k = np.ravel_multi_index(i.T, self.n)
        sy, sz = self.n[1] * self.n[2], self.n[2]
        g = self.grid.ravel()
        out = 0.0
        for a in (0, 1):
            for b in (0, 1):
                w = (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1])
                q = k + a * sy + b * sz
                out = out + w * (g[q] * (1 - f[:, 2]) + g[q + 1] * f[:, 2])
        return out + np.sqrt(dot(x - c, x - c)) * self.step

    def normal(self, p):
        """Out of the surface, at every point."""
        e = np.concatenate([np.eye(3), -np.eye(3)]) * 1.5
        d = self((p[:, None] + e).reshape(-1, 3)).reshape(-1, 6)
        return unit(d[:, :3] - d[:, 3:])


class Hand:
    """The skinned hand in the frame of its hand bone, millimetres."""

    def __init__(self, glb, base):
        self.g, self.base = glb, base
        ids = {b: glb.index[b + ".R"] for b in ("hand", "item", *(f"{d}_{k}" for d in DIGITS for k in (1, 2, 3)))}
        self.ids = ids
        assert glb.up[ids["item"]] == ids["hand"], "item.R must be a child of hand.R"
        parts, at = [], 0
        for x in glb.nodes:
            skin = glb.j["skins"][x["skin"]] if "skin" in x and "mesh" in x else {"joints": ()}
            for p in glb.j["meshes"][x["mesh"]]["primitives"] if ids["hand"] in skin["joints"] else ():
                a = p["attributes"]
                w, joint = glb.acc(a["WEIGHTS_0"]).astype(float), np.array(skin["joints"])[glb.acc(a["JOINTS_0"])]
                if np.isin(joint[np.arange(len(w)), w.argmax(1)], list(ids.values())).any():  # not the other hand
                    parts.append((glb.acc(a["POSITION"]) * 1000.0, w / w.sum(1, keepdims=True), joint, glb.acc(p["indices"])[:, 0].reshape(-1, 3).astype(int) + at))
                    at += len(w)
                    bind = dict(zip(skin["joints"], glb.acc(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)))
        v, w, joint, self.tri = (np.concatenate(k) for k in zip(*parts))
        bones = np.unique(joint[w > 0])
        world = glb.world(base)
        frame = np.linalg.inv(world[ids["hand"]])
        self.count = len(v)
        self.still = {}  # bones that no pose of the digits moves: hand and forearm
        self.rows = {}
        name = {i: b for b, i in ids.items()}
        full = np.concatenate([v, np.ones((len(v), 1))], 1)
        for b in bones:
            m = bind[b].copy()
            m[:3, 3] *= 1000
            weight = np.where(joint == b, w, 0).sum(1)
            k = np.flatnonzero(weight)
            self.rows[name.get(b, b)] = (k, weight[k, None] * (full[k] @ m.T))
            f = frame @ world[b]
            f[:3, 3] *= 1000
            self.still[name.get(b, b)] = f
        main = joint[np.arange(len(v)), w.argmax(1)]
        self.main = np.array([name.get(b, "") for b in main])
        self.digit = np.array([b.split("_")[0] for b in self.main])
        rest = [mat(np.array(x.get("translation", (0, 0, 0))) * 1000, turn(x.get("rotation", (0, 0, 0, 1)))) for x in glb.nodes]
        self.rest = {b: rest[i] for b, i in ids.items()}
        bent = {b: np.degrees(2 * np.arctan2(-q[0], q[3])) for b, i in ids.items() for q in [glb.nodes[i].get("rotation", (0, 0, 0, 1))]}
        self.bent = {b: 0 if b == "thumb_1" else a for b, a in bent.items()}
        # the pad of a bone: skin on the side it closes to, in the middle of its length
        self.pad, self.radius, self.length = {}, {}, {}
        for d in DIGITS:
            for k in (1, 2, 3):
                b = f"{d}_{k}"
                m = np.flatnonzero(self.main == b)
                f = bind[ids[b]]
                q = v[m] @ f[:3, :3].T + f[:3, 3] * 1000
                self.length[b] = np.linalg.norm(self.rest[f"{d}_{k + 1}"][:3, 3]) if k < 3 else q[:, 1].max() * 0.8
                y = q[:, 1] / self.length[b]
                self.radius[b] = np.median(np.hypot(q[:, 0], q[:, 2])[(y > 0.2) & (y < 0.8)])
                near = (y > 0.3) & (y < 0.8) & (np.abs(q[:, 0]) < 0.55 * self.radius[b])
                self.pad[b] = m[near & (q[:, 2] < np.quantile(q[near, 2], 0.4))]
        p = self.skin(self.frames(np.zeros(21)))
        palm = np.flatnonzero((self.main == "hand") & (p[:, 1] > 5))
        side = np.linspace(p[palm, 0].min(), p[palm, 0].max(), 4)
        top = self.rest["middle_1"][1, 3]
        self.palm = []  # under the knuckles in three parts, and the heel on the side of the little finger
        for q in (*((p[palm, 0] >= a) & (p[palm, 0] <= b) & (p[palm, 1] > 0.6 * top) for a, b in zip(side, side[1:])), (p[palm, 0] > 0) & (p[palm, 1] < 0.45 * top)):
            q = palm[q]
            self.palm.append(q[p[q, 2] < np.quantile(p[q, 2], 0.3)])

    def frames(self, x):
        """Bones of a pose in the frame of the hand."""
        out = dict(self.still)
        for i, d in enumerate(DIGITS):
            if d == "thumb":
                bend, twist, swing, *more = x[16:21]
                f = self.rest["thumb_1"] @ mat((0, 0, 0), spin((0, 0, swing)) @ spin((-bend, 0, 0)) @ spin((0, twist, 0)))
            else:
                spread, bend, *more = x[4 * i:4 * i + 4]
                f = self.rest[d + "_1"] @ mat((0, 0, 0), spin((self.bent[d + "_1"] - bend, 0, 0)))
                f[:3, :3] = spin((0, 0, spread)) @ f[:3, :3]
            out[d + "_1"] = f
            for k, a in zip((2, 3), more):
                b = f"{d}_{k}"
                out[b] = f = f @ self.rest[b] @ mat((0, 0, 0), spin((self.bent[b] - a, 0, 0)))
        return out

    def skin(self, frames, rows=None):
        out = np.zeros((self.count, 3))
        for b, (k, v) in (rows or self.rows).items():
            out[k] += v @ frames[b][:3].T
        return out

    def sunk(self, v, q):
        """Points `q` that are in the posed skin `v`: their numbers, the nearest corner of the skin, how deep, the way out."""
        body = np.flatnonzero(self.main != "")
        k = np.flatnonzero(((q > v[body].min(0)) & (q < v[body].max(0))).all(1))
        t = v[self.tri[(self.main[self.tri] != "").any(1)]]
        n = np.zeros_like(v)
        a, b, c = (v[self.tri[:, i]] for i in range(3))
        np.add.at(n, self.tri.ravel(), np.repeat(np.cross(b - a, c - a), 3, 0))
        at = [body[(dot(v[body], v[body]) - 2 * q[p] @ v[body].T).argmin(1)] for p in np.array_split(k, len(k) // 500 + 1)]
        at, n = np.concatenate(at), unit(n)
        near = dot(q[k] - v[at], n[at]) < 1  # only points behind the nearest skin can be in it
        k, at = k[near], at[near]
        near = inside(q[k], t)
        k, at = k[near], at[near]
        # shortcut: pads that are shells of their own on the glove make this look shallower, drop buried skin as Item does if a hand needs it
        return k, at, distance(q[k], t), n[at]

    def some(self, pick):
        """`rows` for `skin` that place only these points."""
        on = np.isin(np.arange(self.count), pick)
        return {b: (k[on[k]], v[on[k]]) for b, (k, v) in self.rows.items() if on[k].any()}

    def played(self, clip, at):
        """Bones and the item as the clip in the file has them."""
        w = self.g.world(self.g.pose(clip, at))
        f = np.linalg.inv(w[self.ids["hand"]])
        out = {b: f @ w[self.ids.get(b, b)] for b in (*self.still, "item")}
        for m in out.values():
            m[:3, 3] *= 1000
        return out


def lm(fun, x, rounds):
    """Levenberg-Marquardt with a numeric Jacobian."""
    r, soft = fun(x), 1e-2
    cost = r @ r
    for _ in range(rounds):
        j = np.stack([(fun(x + e) - r) / 0.1 for e in np.eye(len(x)) * 0.1], 1)
        a, g = j.T @ j, j.T @ r
        for _ in range(7):
            new = x - np.linalg.solve(a + soft * np.diag(np.diag(a) + 1e-6), g)
            q = fun(new)
            if q @ q < cost:
                break
            soft *= 4
        else:
            return x, cost
        done = cost - q @ q < 1e-3 * cost
        x, r, cost, soft = new, q, q @ q, max(soft * 0.3, 1e-6)
        if done:
            break
    return x, cost


def choose(size):
    c, b, a = np.sort(size)
    if c > 95:
        sys.exit(f"{c:.0f} mm is too thick for one hand")
    if c <= 16 and b >= 35 and a >= 60:
        return "card"
    return "pinch" if c <= 32 and b <= 50 and a <= 70 else "wrap"


class Grip:
    def __init__(self, hand, item, hold, flip=None):
        self.flip = flip
        self.hand, self.item, self.hold, self.how = hand, item, hold, HOLDS[hold]
        use = np.flatnonzero(hand.main != "")  # a seam doubles corners
        seen = np.unique(hand.skin(hand.frames(np.zeros(21))).round(2)[use], axis=0, return_index=True)[1]
        self.use = np.sort(use[seen])
        self.need = np.unique(np.concatenate([*hand.pad.values(), *hand.palm]))
        self.long, self.wide, self.thin = np.argsort(-item.size)
        self.middle = (item.low + item.high) / 2

    def starts(self):
        """Poses to begin from: (numbers, rotation of the item, wanted place of its middle)."""
        h, item = self.hand, self.item
        for thumb in self.how["thumb"]:
            x = np.array([v for f in self.how["start"] for v in (0, *f)] + [*thumb], float)
            if self.hold == "wrap":  # the thinner the item, the more closed the fist
                x[:16] += np.array((0, 30, 40, 20) * 4) * np.clip((60 - item.size[self.wide]) / 35, 0, 1)
            v = h.skin(h.frames(x))
            pad = {d: v[h.pad[d + "_3"]].mean(0) for d in DIGITS}
            for roll in range(4):
                if self.hold == "wrap":
                    # across the palm, a little oblique as a tool lies in a fist; the thickness stands on the palm
                    along, out, deep = unit(np.array((-1, 0.4, 0))), np.array((0, 0, -1.0)), item.size[self.thin if roll % 2 == 0 else self.wide] / 2
                    skin = np.mean([v[p].mean(0) for p in h.palm[:3]], 0)
                    place = np.array((-12, h.rest["middle_1"][1, 3] - 8 - 0.45 * deep, skin[2] - deep))
                elif self.hold == "pinch":
                    tips = (pad["index"] + pad["middle"]) / 2
                    out, place = unit(tips - pad["thumb"]), (tips + pad["thumb"]) / 2
                    along = pad["index"] - pad["middle"]
                    # a longer item is held near one end, the other looks out past the index finger
                    place = place + unit(along) * max(item.size[self.long] / 2 - 16, 0)
                else:
                    # fingers flat behind it, the thumb on its face near one edge, the rest looks out past the little finger
                    out = unit(np.array((-0.3, -0.4, -0.8)))
                    along = np.array((0.63, 0.5, -0.6))
                    place = np.array((12, 53, -30)) + unit(along) * item.size[self.long] / 2
                along = unit(along - out * (along @ out))
                flat = self.hold != "wrap" and item.size[self.wide] > 1.8 * item.size[self.thin]
                if flat:  # held by its faces: the same side always looks to the player, the starts differ in the place
                    place = place + along * (roll % 2 - 0.5) * 12 + np.cross(out, along) * (roll // 2 - 0.5) * 12
                    out = out * (-1 if self.flip in ("face", "both") else 1)
                else:
                    out = (out, np.cross(along, out), -out, -np.cross(along, out))[roll]
                along = along * (-1 if self.flip in ("end", "both") else 1)
                r = np.zeros((3, 3))
                r[:, self.long], r[:, self.thin] = along, out
                r[:, self.wide] = np.cross(r[:, (self.wide + 1) % 3], r[:, (self.wide + 2) % 3])
                yield np.concatenate([x, place, (0, 0, 0)]), r, place

    def depth(self, q, who, r0):
        """Signed distance to the item. A thin card also knows its sides: a digit that went through has not come out."""
        d = self.item(q)
        if self.hold != "card":
            return d
        c = (q - self.middle) * -np.sign(r0[2, self.thin])
        c = np.where(who == "thumb", 1, -1) * c[:, self.thin]
        over = ((q > self.item.low) & (q < self.item.high))[:, [self.long, self.wide]].all(1)
        return np.where(over & (c < 0), c - self.item.size[self.thin] / 2, d)

    def residual(self, x, r0, place, start, rows, pick, tri, weight, sunk=None):
        h, item, touch = self.hand, self.item, self.how["touch"]
        f = h.frames(x)
        r = spin(x[24:27]) @ r0
        skin = h.skin(f, rows)
        q = (skin - x[21:24]) @ r + self.middle
        d = np.zeros(h.count)
        d[pick] = self.depth(q[pick], h.digit[pick], r0)
        flat = np.einsum("ni,nij->nj", weight, q[tri])
        out = [6 * np.minimum(d[pick] + 0.4, 0), 4 * np.minimum(self.depth(flat, h.digit[tri[:, 0]], r0) + 0.4, 0)]
        if sunk:  # points of the item that were in the skin leave it the short way
            p, at, need, way = sunk
            out.append(3 * np.minimum(dot((p - self.middle) @ r.T + x[21:24] - skin[at], way) - need, 0))
        normals = dict(zip(touch, item.normal(np.array([q[h.pad[n + "_3"]].mean(0) for n in touch]))))
        for n, w in touch.items():
            for k in (3, 2, 1):
                p = h.pad[f"{n}_{k}"]
                if w[3 - k]:
                    near = np.sort(d[p])[:len(p) // 3 + 1]
                    out.append(w[3 - k] * np.sqrt(8 / len(near)) * (near + 0.3))
            if self.hold == "wrap":
                out.append([6 * normals[n][self.long]])  # on the side of the item, not on its end
            # the pad, not the side of the finger, looks at the surface
            out.append([2.5 * (1 - normals[n] @ (r.T @ f[n + "_3"][:3, 2]))])
        others = [n for n in ("index", "middle") if n in touch]
        out.append([(2 if self.hold == "wrap" else 12) * (1 + normals["thumb"] @ unit(sum(normals[n] for n in others)))])
        if self.hold == "wrap":
            out.append([1.2 * max(d[p].min(), 0) for p in h.palm])
            out.append([5 * (r.T @ f["thumb_3"][:3, 1])[self.long]])  # the thumb goes round, not along
        # digits do not go through each other: bones as capsules
        line = {}
        for n in DIGITS:
            pts, rad = [], []
            for k in (1, 2, 3):
                b = f"{n}_{k}"
                s = np.linspace(0.0 if k > 1 else 0.5, 1, 5)
                pts.append(f[b][:3, 3] + np.outer(s * h.length[b], f[b][:3, 1]))
                rad.append(np.full(5, h.radius[b]))
            line[n] = np.concatenate(pts), np.concatenate(rad)
        for a, b in (("index", "middle"), ("middle", "ring"), ("ring", "pinky"), ("thumb", "index"), ("thumb", "middle"), ("thumb", "ring")):
            (p, s), (q2, t) = line[a], line[b]
            gap = np.linalg.norm(p[:, None] - q2[None], axis=2) - s[:, None] - t[None]
            out.append(np.minimum(gap.min(1) + 0.8, 0))
        # a natural hand: inside the range of the joints, end joint follows the middle one, neighbours alike
        a = x[:16].reshape(4, 4)
        out += [2 * np.minimum(x[:21] - LOW, 0), 2 * np.maximum(x[:21] - HIGH, 0), 0.15 * (a[:, 3] - 0.62 * a[:, 2]),
                0.4 * a[:, 0], 0.15 * np.diff(a[:, 1]), 0.12 * np.diff(a[:, 2]),
                0.05 * (x[16:21] - (0, -25, 15, 25, 25))]
        for i, n in enumerate(FINGERS):
            out.append((0.05 if n in touch else 0.4) * (a[i] - start[4 * i:4 * i + 4]))
        free = (0.03, 0.08, 0.08) if self.hold == "wrap" else (0.08,) * 3
        out += [np.array(free) * (x[21:24] - place), (0.25 if self.hold == "wrap" else 0.15) * x[24:27]]
        return np.concatenate([np.ravel(o) for o in out])

    def solve(self):
        h = self.hand

        def run(x, r, place, start, rounds, pick, tri, weight, sunk=None):
            also = sunk[1] if sunk else []
            args = r, place, start, h.some(np.concatenate([pick, tri.ravel(), also])), pick, tri, weight, sunk
            return (*lm(lambda q: self.residual(q, *args), x, rounds), r, place, start)
        rough = np.union1d(self.need, self.use[::4]), np.zeros((0, 3), int), np.zeros((0, 3))
        got = sorted((run(x, r, place, x.copy(), 8, *rough) for x, r, place in self.starts()), key=lambda g: g[1])
        got = sorted((run(x, r, place, start, 12, *rough) for x, _, r, place, start in got[:6]), key=lambda g: g[1])
        skin = cover(self.item.tri, 2.5)[2]
        skin = skin[np.unique((skin / 2).round(), axis=0, return_index=True)[1]]
        fine = []
        for x, _, r, place, start in got[:3]:
            # now with all skin near the item, the flat of its triangles too: an item also sinks between their corners
            v = (h.skin(h.frames(x)) - x[21:24]) @ (spin(x[24:27]) @ r) + self.middle
            tri = h.tri[(h.main[h.tri] != "").all(1)]
            which, weight, at = cover(v[tri], 4.0)
            k = self.item(at) < 6
            near = np.union1d(self.need, self.use[self.item(v[self.use]) < 6]), tri[which[k]], weight[k]
            x, cost, *_ = run(x, r, place, start, 20, *near)
            # thin edges of the item slip between the points of the skin: look from the side of the item and press them out
            for k in range(5):
                m, v = spin(x[24:27]) @ r, h.skin(h.frames(x))
                p, at, deep, way = h.sunk(v, (skin - self.middle) @ m.T + x[21:24])
                worst = deep.max(initial=0)
                fine.append((cost + 100 * max(worst - 1.5, 0), x, r, worst))
                if worst < 1.5 or k == 4:
                    break
                far = deep > 0.5
                p, at, deep, way = p[far], at[far], deep[far], way[far]
                need = dot((skin[p] - self.middle) @ m.T + x[21:24] - v[at], way) + deep - 0.5
                x, cost, *_ = run(x, r, place, start, 5, *near, (skin[p], at, need, way))
        cost, x, r, worst = min(fine, key=lambda g: g[0])
        print(f"  the best starts cost {', '.join(f'{g[1]:.0f}' for g in got)}; refined to {cost:.0f}, {worst:.1f} mm deep")
        for i, n in enumerate(DIGITS):
            print(f"  {n:6} {np.round(x[16:21] if n == 'thumb' else x[4 * i:4 * i + 4]).astype(int)}")
        r = spin(x[24:27]) @ r
        return x[:21], mat(x[21:24] - r @ self.middle, r)


def write(path, out, hand, x, item, name, hold):
    g = hand.g
    size = g.j["buffers"][0]["byteLength"]
    j, b = json.loads(json.dumps(g.j)), bytearray(g.b[:size])

    def put(rows, kind):
        rows = np.asarray(rows, "<f4")
        b.extend(b"\0" * (-len(b) % 4))
        j["bufferViews"].append({"buffer": 0, "byteOffset": len(b), "byteLength": rows.nbytes})
        b.extend(rows.tobytes())
        a = {"bufferView": len(j["bufferViews"]) - 1, "componentType": 5126, "count": len(rows), "type": kind}
        if kind == "SCALAR":
            a.update(min=[float(rows.min())], max=[float(rows.max())])
        j["accessors"].append(a)
        return len(j["accessors"]) - 1
    t = np.arange(FPS + 1) / FPS
    u = np.clip((t - 0.1) / 0.35, 0, 1)
    u = u * u * (3 - 2 * u)
    away = np.array([0, 22, 22, 12] * 4 + [22, 0, 0, 12, 12])
    opened = np.maximum(x - away, np.minimum(LOW, x))
    frames = [hand.frames(opened + (x - opened) * k) for k in u]
    times, ends = put(t, "SCALAR"), put([0, 1], "SCALAR")
    clip = {"name": name, "channels": [], "samplers": [], "extras": {"hold": hold}}

    def add(node, path_, keys, kind):
        clip["channels"].append({"sampler": len(clip["samplers"]), "target": {"node": node, "path": path_}})
        clip["samplers"].append({"input": times if len(keys) > 2 else ends, "interpolation": "LINEAR", "output": put(keys, kind)})
    moving = {hand.ids[f"{d}_{k}"]: (f"{d}_{k}", f"{d}_{k - 1}" if k > 1 else None) for d in DIGITS for k in (1, 2, 3)}
    for i in next(k["joints"] for k in g.j["skins"] if hand.ids["hand"] in k["joints"]):
        if i in moving:
            bone, above = moving[i]
            keys = [quat((np.linalg.inv(f[above]) @ f[bone] if above else f[bone])[:3, :3]) for f in frames]
            for k in range(1, len(keys)):
                keys[k] = keys[k] * (1 if keys[k] @ keys[k - 1] >= 0 else -1)
            add(i, "rotation", keys, "VEC4")
            add(i, "translation", [hand.rest[bone][:3, 3] / 1000] * 2, "VEC3")
            continue
        m = hand.base[i]
        if i == hand.ids["item"]:
            m = mat(item[:3, 3] / 1000, item[:3, :3])
        elif g.up.get(i) == hand.ids["item"]:
            m = np.eye(4)  # moving parts of the item of another clip
        add(i, "rotation", [quat(m[:3, :3])] * 2, "VEC4")
        add(i, "translation", [m[:3, 3]] * 2, "VEC3")
    j.setdefault("animations", []).append(clip)
    j["buffers"][0]["byteLength"] = len(b)
    text = json.dumps(j, separators=(",", ":"), ensure_ascii=False).encode()
    text += b" " * (-len(text) % 4)
    b += b"\0" * (-len(b) % 4)
    assert bytes(b[:size]) == g.b[:size] and j["animations"][:-1] == g.j.get("animations", []), "old data changed"
    with open(out, "wb") as f:
        f.write(struct.pack("<4sIIII", b"glTF", 2, 28 + len(text) + len(b), len(text), 0x4E4F534A) + text + struct.pack("<II", len(b), 0x004E4942) + b)


def check(path, name, item, max_depth, max_cross, obj=None):
    """Plays the clip of the written file and measures it against the real triangles. False: it does not pass."""
    g = Glb(path)
    hand = Hand(g, g.pose(name))
    clip = g.clip(name)
    end = max(g.acc(s["input"]).max() for s in clip["samplers"])
    how = HOLDS[clip.get("extras", {}).get("hold", "wrap")]
    who = hand.digit
    skin, move = {}, dict.fromkeys((*DIGITS, "hand"), 0.0)

    def local(v, m):
        return (v - m[:3, 3]) @ m[:3, :3]
    for t in np.append(np.arange(0, end, 1 / 30), end):
        f = hand.played(name, t)
        v = skin[t] = hand.skin(f)
        d = item(local(v, f["item"]))
        for n in move:
            move[n] = max(move[n], -d[who == n].min())
    place = f["item"]
    # the hold itself: skin in the item, and the item in the skin
    which, _, at = cover(v[hand.tri], 2.5)
    p, own = np.concatenate([local(v, place), local(at, place)]), np.concatenate([who, who[hand.tri[which, 0]]])
    k = np.flatnonzero(item(p) < 3)
    near = np.full(len(p), 9.0)
    near[k] = np.where(inside(p[k], item.all), -1, 1) * distance(p[k], item.tri)
    _, at, sunk, _ = hand.sunk(v, cover(item.tri, 2.5)[2] @ place[:3, :3].T + place[:3, 3])
    of = who[at]
    # digits in each other, without the roots, which share their skin
    part = np.array([b[-1:] in ("2", "3") for b in hand.main])
    tip = np.array([b[-1:] == "3" for b in hand.main])
    cross = {}
    for a in (*DIGITS, "hand"):
        t = v[hand.tri[(who[hand.tri] == a).all(1)]]
        for b in DIGITS:
            m = v[(part if a != "hand" else tip) & (who == b)] if a != b else []
            m = m[((m > t.min((0, 1))) & (m < t.max((0, 1)))).all(1)] if len(m) else m
            m = m[inside(m, t)] if len(m) else m
            if len(m):
                key = " in ".join(sorted((a, b)))
                cross[key] = max(cross.get(key, 0), distance(m, t).max())
    normal = {n: item.normal(local(v[hand.pad[n + "_3"]], place).mean(0)[None])[0] @ place[:3, :3].T for n in how["touch"]}
    thumb, fingers = normal["thumb"], unit(normal["index"] + normal["middle"])
    if how["round"]:  # from the thumb through the palm to the fingertips, about the longest axis of the item
        up = place[:3, :3][:, item.size.argmax()]
        palm = unit(np.array((0, 0, 1)) - up * up[2])
        tips = np.cross(up, palm) * np.sign(np.cross(up, palm)[1])
        hug = np.degrees(np.arctan2(fingers @ tips, fingers @ palm)) % 360 + np.degrees(np.arctan2(-thumb @ tips, thumb @ palm)) % 360
        said = f"the hand goes {hug:.0f} deg round the item"
    else:
        hug = np.degrees(np.arccos(np.clip(thumb @ fingers, -1, 1)))
        said = f"the thumb presses against the fingers at {hug:.0f} deg"
    bad = []
    print(f"{name}: played {end:.2f} s")
    print("  digit   deepest in the hold  while closing  points within 1 mm")
    for n in (*DIGITS, "hand"):
        deep = max(-near[own == n].min(), sunk[of == n].max(initial=0), 0)
        touch = int((near[:len(v)][who == n] < 1).sum())
        print(f"  {n:6} {deep:12.2f} mm {move[n]:12.2f} mm {touch:12}")
        if max(deep, move[n]) > max_depth:
            bad.append(f"{n} is {max(deep, move[n]):.1f} mm in the item (limit {max_depth})")
        if n in how["touch"] and touch < 3:
            bad.append(f"{n} does not touch")
    print(f"  {said}; digits in each other: {', '.join(f'{k} {c:.1f} mm' for k, c in cross.items()) or 'none'}")
    if not how["least"] <= hug <= 360:
        bad.append(f"{said}, not {how['least']} or more")
    bad += [f"{k} {c:.1f} mm (limit {max_cross})" for k, c in cross.items() if c > max_cross]
    if obj:
        os.makedirs(obj, exist_ok=True)
        frame = g.world(g.pose(name, end))[hand.ids["hand"]]
        things = (("hand", v, hand.tri), ("item", item.all.reshape(-1, 3) @ place[:3, :3].T + place[:3, 3], np.arange(len(item.all) * 3).reshape(-1, 3)))
        for what, vs, fs in things:
            vs = vs / 1000 @ frame[:3, :3].T + frame[:3, 3]
            with open(f"{obj}/{what}.obj", "w") as f:
                f.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in vs)
                f.writelines(f"f {x} {y} {z}\n" for x, y, z in fs + 1)
    print("  " + ("FAILED: " + "; ".join(bad) if bad else "passed"))
    return not bad


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("hand"), p.add_argument("item"), p.add_argument("out", nargs="?")
    p.add_argument("--hold", choices=HOLDS), p.add_argument("--clip"), p.add_argument("--like"), p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--flip", choices=("end", "face", "both"), help="the other end of the item forward, the other face of a flat one to the player")
    p.add_argument("--max-depth", type=float, default=2.5, help="mm of a digit in the item"), p.add_argument("--max-cross", type=float, default=3.0, help="mm of a digit in another")
    p.add_argument("--obj", help="folder for the final hold as OBJ, to look at")
    a = p.parse_args()
    began = time.time()
    item = Item(Glb(a.item).triangles() * 1000.0 * a.scale)
    name = a.clip or os.path.splitext(os.path.basename(a.item))[0] + "_grip"
    print(f"{name}: {np.round(item.size)} mm, {len(item.all)} triangles, grid {item.n} of {item.step:.1f} mm in {time.time() - began:.1f} s")
    if a.out:
        if os.path.exists(a.out) and os.path.samefile(a.out, a.hand):
            sys.exit("OUT must not be the hand itself")
        g = Glb(a.hand)
        if any(x["name"] == name for x in g.j.get("animations", ())):
            sys.exit(f"the hand already has a clip {name}")
        hold = a.hold or choose(item.size)
        hand = Hand(g, g.pose(a.like))
        print(f"  hold: {hold}")
        x, place = Grip(hand, item, hold, a.flip).solve()
        write(a.hand, a.out, hand, x, place, name, hold)
        print(f"  solved and written in {time.time() - began:.1f} s")
    ok = check(a.out or a.hand, name, item, a.max_depth, a.max_cross, a.obj)
    print(f"  {time.time() - began:.1f} s in all")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
