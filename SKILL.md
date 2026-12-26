---
name: schnapps
description: Create, modify, inspect, render, and export watertight 3D polyhedral models in milliseconds using Schnapps (a ~1.7 MB native / ~0.8 MB WASM pure-Rust headless 3D modeling engine). Use whenever a task involves 3D mesh/CAD generation, mechanical parts, gears, enclosures, brackets, threads, lofts, pipes, booleans, .glb/analytic B-Rep .step/.3mf/.stl/.obj/.blend export, 4-view .png studio previews, or dimensioned .svg engineering blueprints.
---

# Schnapps — Headless 3D Modeling Skill

Schnapps is a lightweight pure-Rust headless 3D modeling engine (~1.7 MB native / ~0.8 MB WASM) built for AI agents. It evaluates a compact declarative pipe language (`Schnapps-Pipe`) into strict, watertight polyhedral solid geometry in ~5–17 ms with zero GPU required.

## Cross-engine goal planner

For a standalone CAD operation, use Schnapps directly or define a Schnapps product. For cross-engine work, request named outputs through `achieve`; a render can consume the Schnapps mesh directly. [Goal planner guide](https://github.com/wrong-nebula/sculta/blob/main/examples/goal-planner/README.md)

## 1. Choose Your Interface

### Option A — MCP Server (preferred for iterative modeling)
Connect `schnapps-mcp` (native binary) or `npx -y -p schnapps-3d schnapps-mcp` (zero-install WASM via npm):
```json
{
  "mcpServers": {
    "schnapps": {
      "command": "npx",
      "args": ["-y", "-p", "schnapps-3d", "schnapps-mcp"]
    }
  }
}
```
Exposed tools (4 tools, 900 `o200k` tokens total, Native = WASM parity; optional `--log <path>` JSONL session journal):
- `eval` — Run transactional `Schnapps-Pipe` code (`strict: true` auto-rolls back any non-manifold result) and return a delta-first spatial diff (`WT`, `NM`, `g`, `vol`, `bbox`, `size`, tags; collapses unchanged healthy parts on >2-part edits and reports `sync:` staleness when prior renders/exports are outdated). Pass `out: ["preview.png", "scene.glb"]` (plus `scene`, `size`, `view`) to build, render, and export in **1 turn**.
- `inspect` — Read scene invariants without mutating state, drill into one part (`part: "name"`), run deterministic craftsmanship lint + pairwise contact graph (`lint: true`), or load domain specs (`topic: "deform"|"curves"|"uv"|"remesh"|"scene"|"anim"`).
- `tx` — Instant copy-on-write state control: `checkpoint`, `rollback`, `undo`, `reset`.
- `export` — Export to `.glb`, `.step`, `.3mf`, `.stl`, `.obj`, `.svg`, `.png` (~2.8 ms studio render), or `.blend` (via local Blender bridge); supports `paths: [...]` batching, `scene: true` multi-part export/render, and `view: "quad|front|back|right|left|top|iso"`. PNG/`look` options: `hide: ["Lid"]` leaves parts out (inverse of `part`), `cols: 2` tiles per row; `look` contact sheets (`view: "sheet"`) use 320 px tiles (`tile:` to change).
- `check` — One text report per iteration instead of eval → export → inspect → look: eval warnings, export re-check (non-watertight GLB nodes only), tris per part vs `budget` (`"Head=3000,Grip+GripStrap=2500"`) and `target_tris` (`"13000-15000"`) with a hint where to add detail, lint counts + 5 worst, bbox, and IoU per `view` vs `ref`/`ref_crop` with the 3x3 region that misses most (`iou left 0.836 — missing top-right (+Y +Z) 2.5%`). No image unless `render: "x.png"`. `hide: ["Ref","Guide"]` leaves parts out of the IoU and image (still counted in tris/lint/export). CLI: `schnapps check m.schnapps -o m.glb --budget-file b.txt --target-tris 13000-15000 --ref sheet.png --ref-crop "x,y,w,h;..." --view "left;back" --hide A,B`.

### Option B — CLI (single-shot Unix pipes)
Use either the compiled native binary (`schnapps`) or the cross-platform npm CLI (`npx -y schnapps-3d`):
```bash
schnapps spec                                       # Print ~485-token core language reference
schnapps spec --topic deform                        # Load advanced topic: deform | curves | uv | remesh | scene | anim
schnapps spec --gbnf                                # Print GBNF grammar for constrained decoding
schnapps lint --json script.schnapps                   # Deterministic Layer A lint + contact graph

# Multi-part export/render: ALWAYS pass --scene to include ALL named parts!
# (Omitting --scene exports ONLY the last-modified part.)
# --out: .glb, .blend, .obj, .3mf, .stl, or .step
# --render: --view quad|front|back|right|left|top|iso
schnapps eval --strict --critique --scene \
  --out scene.glb \
  --render preview.png \
  --draw blueprint.svg <<'EOF'
...Schnapps-Pipe script...
EOF
```

---

## 2. Token-Efficient Modeling Workflow

Minimize round-trips and output tokens by treating `Schnapps-Pipe` as a parametric script rather than stepping one primitive per turn:

1. **Batch the whole part or assembly into 1–2 `eval` calls.** Define shared parameters as scalars (which persist across MCP `eval` calls), reuse geometry with `def name(p1, p2=default) = expr` macros and `[expr for i in range(n)]` comprehensions, and prefix temporary cutters/helpers with `_` (`_tmp = ...`) so they stay local and never pollute `scene.parts` or `scene: true` exports.
2. **Set coordinates (Z-up) and unit upfront.** Briefs in Y-up (glTF, Godot)? Put `axes("y_up")` on the first line: script numbers are then +Y up, front +Z; `look`/`render` views (`front/left/top`), `refimage(view=)`, `.glb` export (spec Y-up, `pivot("base")` = lowest Y) and `load()` follow, while op axis names stay literal (`cyl(..., axis=y)`, `align(y,min,0)`). A library of `def` macros that starts with its own `axes("z_up")` keeps working in a Y-up script: its macros run in their axes and the parts are turned (points you pass stay in the macro's axes). Numbers default to meters; for mm/in parts, start with `units("mm")` (or `schnapps eval --unit mm`) so `.3mf`/`.step` open at the right size (`.glb` scales to metres; `.stl`/`.obj` keep model units). Primitives center at `(0, 0, 0)` unless placed with `at=(x,y,z)` or `z0=Z` (`z0=` overrides Z if both are given).
3. **Skip routine checkpoints.** `eval` with `strict: true` (default) already auto-rolls back on any error or watertightness failure (`WT!=ok`, `NM>0`). Only call `tx(action="checkpoint", tag="...")` before genuinely risky or exploratory edits you may want to discard even if they succeed.
4. **Verify from the returned diff, then preview once.** Check `WT=ok NM=0`, `bbox`/`size`, `vol`, `genus`, and geometric queries (`clearance(a, b)`, `section(part, z)`) directly in the `eval` output. Preview the full assembly with `export({ path: "preview.png", scene: true })` (MCP) or `schnapps eval --scene --render preview.png ...` (CLI) — **never boolean-merge (`add`) separate scene parts just to export or preview them together**; `--scene` / `scene: true` exports all named parts with their materials intact.
5. **Clean up & export.** Remove unwanted parts with `del("name")`, then export with `--scene` (CLI) or `scene: true` (MCP) for multi-part assemblies (`.glb`, `.blend`, `.obj`, `.3mf`, `.stl`, `.step`, `.png`, `.svg`). Without `--scene` / `scene: true`, only the last-modified part exports.

---

## 3. Schnapps-Pipe Language Reference

- **Syntax:** `name = expr | op | op` (a line starting with `|`, `+` or `-` continues the one above). Assign edits back to a part, e.g. `plate = plate | cut(tool)`. A standalone mesh becomes `result` only when there are no named parts. Assign mesh lists or use `part = union([...])`.
- **Comments** start with `#` and run to the end of the line. Use `//` for floor division. Block comments (`/* */`) are unsupported.
- **Parametric helpers:**
  - Persistent scalars across MCP `eval` calls (`m = 2.0`, `h = 8.0`; rolled back by `tx`).
  - Macros: `def name(p1, p2=default) = expr`
  - List comprehensions: `[expr for i in range(n)]` (`range(stop)`, `range(start, stop)`, `range(start, stop, step)`).
  - A list of meshes acts as its boolean union wherever a mesh is expected: `[cyl(0.1, 1, at=(i, 0, 0)) for i in range(5)] | flat()`, `union([a, b, c])`, `plate | cut(_holes)` with `_holes` a list of different cutters.
  - With three placements in `inst(_part, at=..., scale=...)`, use `scale=[(1,2,3)]` for one shared XYZ scale or `scale=[(1,1,1),(2,2,2),(3,3,3)]` for three different sizes. A flat triple of unequal numbers is ambiguous.
  - Local mesh helpers: `_tmp = ...` stays local to the script and is excluded from `scene.parts` and `scene: true` exports.
  - Delete named part: `del("name")`.
- `len(xs)` counts list items or Unicode scalar values in a string. `sum(xs)` adds a list of numbers, with `sum([])` equal to zero.
- **Lists:** `xs[i]`, `xs[-1]` index; Python slices `xs[1:3]`, `xs[:-1]`, `xs[4:]`, `xs[::2]`, `xs[::-1]` (bounds clamp, as in Python).
- **Math:** `+ - * / % sqrt sin cos tan asin acos atan atan2 abs pi deg floor ceil round min max clamp pow rand(i, seed=0)`; `%` is floored as in Python (`-1 % 3` is `2`) and `rand` is a seeded hash in `[0, 1)` of whole numbers (loop index, literal seed), so `at=[(i % 3, floor(i / 3), 0) for i in range(12)]` is a grid and `at=[(rand(i, 1), rand(i, 2), 0) for i in range(n)]` a repeatable scatter.
- **Common primitive kwargs:** `at=(x,y,z)` or `at=[(x,y,z), ...]` (batch), `z0=Z`, `rot=(rx,ry,rz)`.

### Primitives
| Primitive | Notes |
|---|---|
| `box(sx, sy, sz, at=, z0=)` | Axis-aligned box |
| `cyl(r, h, segs=32, axis=x\|y\|z, at=, z0=)` | Cylinder (`axis=x`, `y`, or `z` unquoted, default `z`; `segs=6` gives hex vertices at `k*60°`) |
| `cone(r0, r1, h)` | Frustum / cone |
| `sphere(r, segs=32, rings=)` | UV sphere (`rings` = latitude bands, default `max(segs/2, 12)`; set both low for a faceted ball) |
| `icosphere(r, subdiv=1)` | Icosphere: near-equal triangles with no poles, `20 * 4^subdiv` faces (subdiv 0..5; the shape Blender calls Ico Sphere) |
| `torus(R, r, segs=32, rings=)` | Major radius `R` and tube radius `r` must satisfy `0 < r < R`. Use `segs` around the ring and `rings` around the tube (default `max(segs/2, 12)`). Try `segs=6, rings=4` for a low-poly ring. |
| `pipe(ro, ri, h)` | Hollow cylindrical tube (`segs=32`, 3..128) |
| `gear(teeth, module=1.0, h=1.0, pressure_angle=20, bore=0)` | Involute spur gear (tooth 0 on `+X`, center distance `m*(z1+z2)/2`, gear 2 rotated `180/z2` degrees for even `z2` or zero for odd `z2`). Rotate `cyl(bore, h)` with the 32-sided bore for a flush fit, or allow clearance. |
| `extrude2d([(x,y), ...], z0, z1, holes=)` | Extrude closed 2D polygon with optional inner holes |
| `revolve([(r,z), ...], segs=32, axis=z, closed=)` | Lathe profile around `axis`. Open profiles close to `r=0`. For a ring add `closed=true`. `segs` 3..128, so `segs=5` is five-sided. |
| `loft([(z, [(x,y), ...]), ...], segs=24)` | Multi-section smooth loft (`segs` 8..128; warns if clamped) |
| `thread(r0, r1, pitch, turns)` | Watertight helical screw thread |
| `arc_tube(center=(x,y,z), rx=, rz=, start=-90, end=90, r=0.08)` | Curved handle / arc sweep |
| `tube([(x,y,z), ...], r=0.08, bend=)` | Polyline pipe sweep; `r=[..]` per point, `bend=0.1` = round elbows, `smooth=N` = spline |
| `sheet([[(x,y,z), ...], ...], t=0.02)` | Thickened surface through a grid of points (cloth, canopy, curved panel); a first or last row of one repeated point closes to a pole |
| `text3d("TEXT", height=0.3, depth=0.08)` | Watertight 3D extruded vector text |
| `load("path.glb\|obj\|stl")` | Import existing `.glb`, `.obj`, or `.stl` mesh (or uploaded asset key in `schnapps-server`) |

### Operations & Selectors
- **Booleans:** `add(b, at=)`, `cut(b, at=)`, `intersect(b)` — `at=[...]` runs fast batch CSG.
- **Features:**
  - `bevel(edges, w, segs=1)` — semantic selectors: `vertical`, `top_rim`, `bottom_rim`, `outer_rim`, `sharp`, `all`, or regions `box((x0,y0,z0),(x1,y1,z1))`, `facing((x,y,z),deg=5)` (default 5°: flat faces only; pass e.g. 30 to also take rounded-bevel strips), `"mat:NAME"`, `between(a, b)` (never guess integer edge indices). A tight spot clamps only its own corners, not the whole bevel.
  - Weighted bevel: `bevel([("vertical", 0.2), ("top_rim", 0.04), (box((0,0,0),(1,1,1)), 0.01)], segs=3)` — one width per edge group in one pass.
  - `nudge(region, (dx,dy,dz), falloff=0, curve="smooth"|"linear", r=)` — move vertices like Blender G with proportional editing: `region` = `box(..)` (vertices inside), a face selector (`"mat:NAME"`, `facing(..)`, `top`) or a point `(x,y,z)` with radius `r=`; vertices within `falloff` follow by weight. Topology, UVs and vertex colours stay; add vertices first (segments, `sheet`, `max_edge=`) where the surface must bend.
  - `join(b | [b, c], weld=0)` — glue touching/overlapping parts into one mesh and node without a boolean (no triangle blow-up; materials, UVs, vertex colours kept; strict mode skips the overlap check for it). `weld=1e-5` merges coincident vertices and drops face-to-face contact faces so equal touching faces close up.
  - `shell(t, open_top=true)` — hollow solid with wall thickness `t`.
  - `subsurf(levels=1, crease=false)` — Catmull-Clark subdivision (`crease=true` preserves sharp rims).
  - `extrude(faces, d)` requires a nonzero distance. Use positive `d` to extend a face or negative `d` to cut a pocket.
  - `inset(faces, amt, depth=0)` and `extrude` accept selectors such as `top`, `bottom`, `sides` and `all`.
  - `mirror(x|y|z)` | `pattern_linear(n, step=(dx,dy,dz))` / `array(n, step=)` | `pattern_radial(n, r=, axis=z)` / `radial(n, r=, axis=z)` | `decimate(ratio=0.5, faces=)` (QEM LOD reduction preserving watertightness)
- **Transforms & Relational Placement:**
  - `move(x, y, z)` | `rot(rx, ry, rz)` (degrees) | `scale(sx, sy, sz)`
  - `knurl(r, h, n=24, pattern="diamond"|"ribs"|"rings")` grips and ribbed knobs, `rect2d(..) | perforate2d(r, pitch) | extrude2d(..)` grilles, `part | groove(path, w=, d=)` along a surface, `part | along(path, n=|step=, twist=)` copies on a path, `web(curve_a, curve_b, t, holes=)`: one operation each, no boolean per detail (`spec --topic curves`)
  - `on(base)` (rests cleanly on top of `base`) | `conform(target, offset=0, dir=(x,y,z), max_edge=0)` (shrinkwrap: a flat-built plate / hex cells hug `target`, thickness kept; `max_edge` cuts the part so it bends) | `align(x|y|z, min|center|max, val)` | `align_z0(z)`
- **Materials, State & Spatial Queries:**
  - `mat("name", color=(r,g,b[,a]), metallic=0.0, roughness=0.5, alpha=1.0, emissive=(r,g,b), emissive_strength=1.0, transmission=0.0, ior=1.5, double_sided=false, faces=)` | `color(r,g,b[,a], alpha=)`
    - `mat("wood")` with only a name (and `faces=`) reuses the latest `mat("wood", ...)` defined with arguments (in the script, on the part, or on a scene part). If none exists it makes a default grey one and warns.
    - Two definitions under one name keep that name on export (valid glTF, but Blender renames the second `name.001`). For a colour palette, pass or build a distinct name per colour: `def book(c, n) = box(1,1,1) | mat("book_" + n, color=c)` — `+` joins strings and numbers (`"tile_" + i` → `tile_0`).
    - Colors are display **sRGB** (`0..1`) and automatically converted to linear RGB in glTF `.glb` export (matching Schnapps's PNG preview).
    - Use `alpha=0.25` (or `opacity=0.25` / 4-tuple `color=(1,1,1,0.25)`) for translucent steam/smoke/tinted glass (`alphaMode: "BLEND"` in `.glb`), `transmission=0.85, ior=1.33` for refractive water/glass (`KHR_materials_transmission`) — `look`/`render` blend both, so glass and screens show what is behind, and `emissive=(1.0, 0.78, 0.45), emissive_strength=2.0` for glowing lamps/shoji/screens.
  - `del("name")` — remove a named part from the scene.
  - `section(part, z)` — returns 2D cross-section loop count & area at plane `Z`.
  - `clearance(a, b)` — returns exact minimum 3D distance between parts `a` and `b`.
- **Advanced Topics (load via `schnapps spec --topic <name>` or MCP `inspect({ topic })`):**
  - `deform`: `solidify(t, offset=-1.0, open_top=false)`, `deform("bend"|"twist"|"taper"|"curve"|"lattice", ...)` (lattice keeps the tri count; `max_edge=` to refine)
  - `curves`: `bezier([...])`, `nurbs([...])`, `sweep(profile2d, path3d, scale_end=, twist=, up=(x,y,z), frame="rmf"|"up", roll=deg)`
  - `uv` covers `smooth(angle=35)`, `flat()`, `unwrap()`, `tangents()`, `vcolor(color=(0.2,0.5,0.8))` (GLB `COLOR_0`), `decimate(ratio=)` and the bakes `bake_ao`, `bake_wear`, `bake_ao_tex(size=)` and `bake_normal(from="High", to="Low", size=1024, cage=0.01)` (normal map of a detailed part onto a medium-poly one, glTF `normalTexture`; the high part is bake-only).
  - `remesh`: `remesh(voxel_size=)`, `bisect(normal=, offset=)`
  - `anim`: moving rigid parts in the scene GLB: `anim("open", length=1.2) | turn("Lid", axis="x", keys=[(0,0),(0.8,105)], ease="out") | slide("Latch", dir="y", keys=[(0,0),(0.2,0.012)]) | mark("release", 0.2)`; linked parts with `follow()` and `aim()`, swapped ones with `hide()` and `show()`; a cable, hose or spring between two parts with `Cable = tube(...) | flex("Body", "Lever")` (a spring adds `axis=z`); livelier stops with `ease="overshoot"`, `"settle"`, `"shake"`. See the pose with `look` (`anim`, `time`), film it with `schnapps look --anim open --video open.mp4 [--orbit 40]`; `check` reports parts that collide on the way. Gaps go into `docs/ANIMATION.md`.
  - `scene` covers parent nodes (`part | group("roof/panels")`), `pivot("base")` and copies sharing one mesh (`inst(_tile, at=[(0,0,0),(2,0,0)], group="roof/panels")`). Export all copies with `--scene` / `scene: true` across `.glb`, `.blend`, `.obj`, `.3mf`, `.stl`, `.step`, `.png`, `.svg`

---

## 4. Verified Recipes

### Meshing Spur Gears (Single-Call Parametric Assembly)
```schnapps
units("mm")
m = 2.0
z1 = 12
z2 = 24
h = 8.0
cd = m * (z1 + z2) / 2

def ring(n, r, z=0) = [(r * cos(2 * pi * i / n), r * sin(2 * pi * i / n), z) for i in range(n)]

_hole = cyl(2.5, h + 4)
pinion = gear(z1, module=m, h=h, bore=3, z0=0)
  | mat("steel", color=(0.62, 0.68, 0.76), metallic=0.9, roughness=0.25)
wheel = gear(z2, module=m, h=h, bore=4, z0=0)
  | cut(_hole, at=ring(6, 13, h / 2))
  | rot(0, 0, 180 / z2)
  | move(cd, 0, 0)
  | mat("brass", color=(0.82, 0.66, 0.28), metallic=0.88, roughness=0.28)
```
Then render/export both gears together in one call — MCP: `export({ paths: ["gears.png", "gears.glb"], scene: true })`, or CLI: `schnapps eval --scene --out gears.glb --render gears.png gears.schnapps`. `_hole` stays local and does not appear in the exported scene.

### Brushed-Steel 5-Hole Mounting Flange
```schnapps
flange = box(4, 2, 0.4)
  | mat("brushed_steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)
  | cut(cyl(0.5, 1.0))
  | cut(cyl(0.25, 1.0), at=[(-1.4,-0.5,0), (-1.4,0.5,0), (1.4,-0.5,0), (1.4,0.5,0)])
section(flange, 0.0)
```

### Beveled Hollow Enclosure
```schnapps
enclosure = box(3.0, 2.0, 1.0, z0=0)
  | bevel(vertical, 0.2, segs=3)
  | shell(0.15, open_top=true)
  | mat("anodized_teal", color=(0.18, 0.56, 0.60), metallic=0.7, roughness=0.35)
```

### Helical Threaded Hex Bolt
```schnapps
_head = cyl(0.7, 0.4, segs=6, z0=0)
_shank = thread(0.32, 0.42, 0.16, 6) | align_z0(0.38)
bolt = _head | add(_shank)
  | mat("titanium", color=(0.74, 0.78, 0.84), metallic=0.92, roughness=0.22)
```

### Ceramic Mug (Shell + Arc Handle)
```schnapps
_body = cyl(0.5, 1.0, segs=32, z0=0) | shell(0.08, open_top=true)
_handle = arc_tube(center=(0.48, 0, 0.5), rx=0.26, rz=0.28, start=-85, end=85, r=0.065)
mug = _body | add(_handle)
  | mat("terracotta", color=(0.72, 0.36, 0.24), metallic=0.0, roughness=0.72)
```

---

## 5. Troubleshooting & Best Practices

- **Through-cuts:** Always make cutting cylinders/boxes taller than the target solid (e.g., cut a `0.4`-thick plate with a `1.0`-tall cylinder) to avoid grazing coplanar ambiguity.
- **Overlapping joins:** When joining two solids with `add()` (like a bolt head + thread or mug body + handle), overlap them slightly (`0.02` units) rather than kissing at an exact zero-thickness plane.
- **Bevel order:** Apply `bevel(vertical, w)` *before* `shell(t)` when hollowing an enclosure so inner and outer walls stay clean and uniform.
- **Batch multi-hole cuts:** Pass a coordinate list (or comprehension `[... for i in range(n)]`) to `cut(cyl(r, h), at=...)` instead of chaining separate `cut()` calls — it is faster and produces cleaner topology.
- **Keep scenes clean:** Prefix intermediate meshes with `_` (`_cut`, `_body`) so only final parts enter `scene.parts`, or remove stale parts with `del("name")`.
- **3D-print readiness:** Decide `render-only` vs. `print` upfront—for printable parts, start with `units("mm")`, use higher segment counts (`segs=64`) on measured bores/cylinders, and model functional mating faces/holes before aesthetic bevels.
- **Strict verification:** Never deliver a mesh that fails `--strict` (`WT=ok NM=0`). Strict mode also rejects Booleans that required shifting the tool (`SCHNAPPS_BOOLEAN_APPROXIMATE`). If you accepted a shift in permissive mode, undo the operation or restore a clean checkpoint before resuming strict work.
