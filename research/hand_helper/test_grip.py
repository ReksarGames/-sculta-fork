#!/usr/bin/env python3
"""Grips three shapes with a hand made of capsules: python3 research/hand_helper/test_grip.py (about a minute)."""
import json
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from grip import DIGITS, Glb, mat, quat, spin, unit  # noqa: E402


def glb(path, nodes, meshes, skin=None, clip=None):
    """Writes a GLB. meshes: (points, triangles, bone of every point) in metres; skin: (joints, inverse bind matrices)."""
    j, b = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes, "meshes": [], "accessors": [], "bufferViews": []}, bytearray()

    def put(rows, code, kind, number):
        rows = np.ascontiguousarray(rows, code)
        j["bufferViews"].append({"buffer": 0, "byteOffset": len(b), "byteLength": rows.nbytes})
        j["accessors"].append({"bufferView": len(j["bufferViews"]) - 1, "componentType": number, "count": len(rows), "type": kind})
        b.extend(rows.tobytes() + b"\0" * (-rows.nbytes % 4))
        return len(j["accessors"]) - 1
    for v, f, bone in meshes:
        a = {"POSITION": put(v, "<f4", "VEC3", 5126)}
        if skin:
            a["JOINTS_0"] = put(np.outer(bone, (1, 0, 0, 0)), "<u2", "VEC4", 5123)
            a["WEIGHTS_0"] = put(np.outer(np.ones(len(v)), (1, 0, 0, 0)), "<f4", "VEC4", 5126)
        j["meshes"].append({"primitives": [{"attributes": a, "indices": put(f.reshape(-1, 1), "<u4", "SCALAR", 5125)}]})
    if skin:
        j["skins"] = [{"joints": skin[0], "inverseBindMatrices": put(skin[1].transpose(0, 2, 1).reshape(-1, 16), "<f4", "MAT4", 5126)}]
        j["animations"] = [{"name": "old", "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
                            "samplers": [{"input": put([[0], [1]], "<f4", "SCALAR", 5126), "output": put(np.zeros((2, 3)), "<f4", "VEC3", 5126)}]}]
    j["buffers"] = [{"byteLength": len(b)}]
    text = json.dumps(j).encode()
    text += b" " * (-len(text) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIIII", b"glTF", 2, 28 + len(text) + len(b), len(text), 0x4E4F534A) + text + struct.pack("<II", len(b), 0x004E4942) + b)


def lathe(profile, sides=16, squash=(1, 1)):
    """Closed body round Y from (radius, y) pairs, bottom to top."""
    a = np.arange(sides) * 2 * np.pi / sides
    v = np.concatenate([[(r * np.sin(t) * squash[0], y, r * np.cos(t) * squash[1]) for t in a] for r, y in profile] + [[(0, profile[0][1], 0), (0, profile[-1][1], 0)]])
    f, n, end = [], sides, len(profile) * sides
    for s in range(sides):
        k = (s + 1) % n
        f += [(end, k, s), (end + 1, end - n + s, end - n + k)]
        for i in range(0, end - n, n):
            f += [(i + s, i + k, i + n + k), (i + s, i + n + k, i + n + s)]
    return v, np.array(f)


def hand(path):
    names, up, local, body = ["hand.R", "item.R"], [None, 0], [np.eye(4), np.eye(4)], []
    slab = [(0.4, 0), (0.95, 6), *((1, y) for y in range(12, 85, 8)), (0.9, 88), (0.4, 92)]
    body.append((*lathe([(r * 42, y) for r, y in slab], 32, (1, 0.32)), 0))
    # base, length of the bones, radius
    for d, x, y, bones, r in zip(DIGITS, (-29, -8, 13, 32, -25), (88, 91, 88, 79, 20), ((42, 26, 24), (46, 29, 25), (43, 28, 24), (34, 21, 22), (46, 33, 28)), (10, 10, 10, 9, 11)):
        if d == "thumb":  # out to the side and to the front of the palm; it closes across the palm
            ahead = unit(np.array((-0.6, 0.62, -0.5)))
            back = np.array((-0.8, -0.47, 0.37))
            back = unit(back - ahead * (back @ ahead))
            base = mat((x, y, -9), np.stack([np.cross(ahead, back), ahead, back], 1))
        else:
            base = mat((x, y, 0), spin((-20, 0, 0)))
        for k, size in enumerate(bones):
            names.append(f"{d}_{k + 1}.R")
            up.append(len(names) - 2 if k else 0)
            local.append(mat((0, bones[k - 1], 0), spin((-15, 0, 0))) if k else base)
            ends = [(r * np.sin(t), -r * np.cos(t)) for t in np.radians((15, 40, 65))]
            top = size - (r if k == 2 else 0)
            rings = ends + [(r, q) for q in np.linspace(0, top, 8)] + [(a, top - b) for a, b in ends[::-1]]
            body.append((*lathe(rings), len(names) - 1))
    world = []
    for u, m in zip(up, local):
        world.append(m if u is None else world[u] @ m)
    meshes = [(np.concatenate([v @ world[i][:3, :3].T + world[i][:3, 3] for v, _, i in body]) / 1000,
               np.concatenate([f + n for (_, f, _), n in zip(body, np.cumsum([0] + [len(v) for v, _, _ in body]))]),
               np.concatenate([np.full(len(v), i) for v, _, i in body]))]
    metres = [m * np.array([[1, 1, 1, 0.001]] * 3 + [[1] * 4]) for m in world]
    nodes = [{"name": n, "translation": list(m[:3, 3] / 1000), "rotation": list(quat(m[:3, :3]))} for n, m in zip(names, local)]
    for i, u in enumerate(up):
        if u is not None:
            nodes[u].setdefault("children", []).append(i)
    nodes.append({"name": "mesh", "mesh": 0, "skin": 0})
    nodes.append({"name": "root", "children": [0, len(nodes) - 1]})
    glb(path, nodes, meshes, (list(range(len(names))), np.array([np.linalg.inv(m) for m in metres])))


def run(*args):
    r = subprocess.run([sys.executable, os.path.join(HERE, "grip.py"), *args], capture_output=True, text=True)
    print(r.stdout + r.stderr, end="")
    return r.returncode, r.stdout + r.stderr


def spoil(path, out, bone, kind, value):
    """A copy of the file where the last clip holds a bone at one value."""
    g = Glb(path)
    clip = g.j["animations"][-1]
    c = next(c for c in clip["channels"] if c["target"] == {"node": g.index[bone], "path": kind})
    a = g.j["accessors"][clip["samplers"][c["sampler"]]["output"]]
    data = np.tile(np.array(value, "<f4"), (a["count"], 1)).tobytes()
    raw = bytearray(open(path, "rb").read())
    at = len(raw) - len(g.b) + g.j["bufferViews"][a["bufferView"]]["byteOffset"]
    raw[at:at + len(data)] = data
    open(out, "wb").write(raw)


def main():
    with tempfile.TemporaryDirectory() as d:
        at = lambda name: os.path.join(d, name)  # noqa: E731
        hand(at("hand.glb"))
        before = open(at("hand.glb"), "rb").read()
        old = Glb(at("hand.glb"))
        tube = lambda r, y: lathe([(r, q) for q in np.linspace(0, y, 12)], 24)  # noqa: E731
        v, f = lathe([(1, -1), (1, 1)], 4)
        turned = v @ spin((0, 45, 0)).T * (np.sqrt(2), 1, np.sqrt(2))
        for name, (v, f), hold in (("rod", tube(20, 130), "wrap"), ("vial", tube(7, 48), "pinch"), ("plate", (turned * (43, 2, 27), f), "card")):
            glb(at(name + ".glb"), [{"mesh": 0}], [(v / 1000, f, None)])
            code, said = run(at("hand.glb"), at(name + ".glb"), at(name + "_out.glb"))
            assert code == 0, f"{name}: the check of a good hold failed"
            assert f"hold: {hold}" in said, f"{name} should be a {hold}"
            new = Glb(at(name + "_out.glb"))
            assert new.b.startswith(old.b) and new.j["animations"][0] == old.j["animations"][0] and new.j["accessors"][:len(old.j["accessors"])] == old.j["accessors"], "old data changed"
        assert open(at("hand.glb"), "rb").read() == before, "the hand itself changed"
        assert run(at("hand.glb"), at("rod.glb"), at("hand.glb"))[0], "wrote over the hand"
        # the check must see a thumb that sticks out, and an item that is not in the hand
        spoil(at("rod_out.glb"), at("thumb.glb"), "thumb_1.R", "rotation", quat(spin((0, 0, 80))))
        code, said = run(at("thumb.glb"), at("rod.glb"), "--clip", "rod_grip")
        assert code == 1 and "thumb does not touch" in said
        spoil(at("rod_out.glb"), at("away.glb"), "item.R", "translation", (0, 0.05, -0.01))
        assert run(at("away.glb"), at("rod.glb"), "--clip", "rod_grip")[0] == 1
    print("ok")


if __name__ == "__main__":
    main()
