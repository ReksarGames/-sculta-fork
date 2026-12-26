# Schnapps

**A headless 3D modelling engine for game-ready props, written for AI agents.** A model is a short text script. One 8.6 MB Rust binary turns it into a glTF file with moving parts, baked shading and colliders. No GPU, no 3D editor.

<p align="center">
  <img src="assets/readme/hero.gif" alt="A supply case opens: two latches flip up, the lid swings back, a canister rises" width="480" />
</p>

<p align="center">
  <em>62 lines of script: <a href="examples/animated/supply_case.schnapps">supply_case.schnapps</a>. 10,000 triangles, two clips, two colliders, baked shading.</em>
</p>

> Based on [Sculta](https://github.com/wrong-nebula/sculta) 0.5.0 by wrong-nebula and contributors. Renamed and modified by ReksarGames, December 2026. Same license, GPL-3.0-or-later. See [Credits](#credits).

## Schnapps and Sculta

Schnapps is Sculta 0.5.0 with the steps a game prop needs added on top: it has to open, look worn, and stop the player from walking through it. What Sculta does, Schnapps does the same way, and on the model measured below at the same speed.

### What each can do

| | Sculta 0.5.0 | Schnapps |
|---|:---:|:---:|
| Modelling kernel, booleans, bevels, `render`, `draw`, STEP export, `convert`, `smooth_add`, token ledger | ✅ | ✅ |
| Image textures and box UVs | ✅ | ✅ |
| Clips of moving parts: `anim()`, `turn()`, `slide()`, `follow()`, `aim()` | — | ✅ |
| Parts parented to parts: `parent()` | — | ✅ |
| Collision check of motion | one swing, `swing_clear()` | every clip, every pair of parts |
| Ambient occlusion bake: `bake_ao()`, `bake_ao_tex()` | — | ✅ |
| Edge wear mask: `bake_wear()` | — | ✅ |
| Normal map from a detailed part: `bake_normal()` | — | ✅ |
| Collision shapes for Godot: `collider()` | — | ✅ |
| Organic shapes: `blob()` | — | ✅ |
| Y-up scripts: `axes("y_up")` | — | ✅ |
| One report per iteration: `check`, with `--budget` per part | — | ✅ |
| Silhouette against a concept sheet: `check --ref` | — | ✅ |
| `look`: sheets of labelled views, poses of a clip, pictures inline over MCP | — | ✅ |
| Video of a clip: `look --video` | — | ✅ |
| npm and WASM packages, prebuilt binaries | ✅ | — |

Sculta's roadmap leaves animation and map baking to separate companion apps. Schnapps puts them into the script.

### What it costs

| On the same machine | Sculta 0.5.0 | Schnapps |
|---|---:|---:|
| CLI binary | 7.2 MB | 8.6 MB |
| MCP server binary | 7.0 MB | 8.3 MB |
| Language reference an agent reads (`spec`) | 2,035 characters | 6,883 characters |
| MCP tools and the size of their schema | 4 tools, 3,997 characters | 6 tools, 16,935 characters |
| Static supply case: evaluate and write the GLB | 20.4 ms | 20.2 ms |
| Peak memory for it | 12.7 MiB | 14.0 MiB |
| Triangles in the result | 4,760 | 4,760 |
| The same case with both clips and both colliders | — | 21 ms |
| The same with a ray-traced `bake_ao()` | — | 0.9 s |

The same model takes the same time and gives the same mesh. The price is a longer reference for the agent: 3.4 times more text in `spec` and 4.2 times more in the MCP schema.

How it was measured: both built from source with `cargo build --release` and run on an AMD Ryzen 5 7235HS under Linux on 2026-12-25. Each row of the first table is a script or a command that was run on both builds. Times are the median of 15 cold starts. The static case is the supply case without clips, colliders, bake and `parent()`, so that Sculta reads it. Sculta's own releases use a smaller build profile, which was not measured. To repeat it: [assets/readme/compare.py](assets/readme/compare.py).

### Parts that move

```
Lid = box(0.60, 0.36, 0.075, z0=0.222) | pivot(_hinge) | parent("Body")

anim("open", length=2.2)
  | turn("LatchL", axis="-x", keys=[(0.0, 0), (0.25, 135)], ease="out")
  | turn("Lid", axis="-x", keys=[(0.45, 0), (1.25, 110), (1.45, 104)], ease="in_out")
  | slide("CanMid", dir=z, keys=[(1.4, 0), (2.0, 0.07)], ease="out")
  | mark("open", 1.25)
```

<p align="center">
  <img src="assets/readme/anim.gif" alt="The open clip filmed from the side and from the front-left" width="646" />
</p>

A part turns about its pivot or slides, and everything parented to it follows. The clips are written into the GLB as ordinary glTF animations, which Godot 4 imports. `schnapps look --anim open --video open.mp4` films a clip, which is how the picture above was made.

`check` plays every clip and names the parts that run into each other. This is what it said about the first version of the case:

```
anim 'open' 2.2 s: 1 pair(s) collide, deepest first
  ...
  Hinges<->Lid: modelled 0.0007 m into each other and dragged 0.0139 along by 1.25 s
```

More in [docs/ANIMATION.md](docs/ANIMATION.md).

### Baked shading

<p align="center">
  <img src="assets/readme/bake.png" alt="The open case three times: no bake, with bake_ao, and the bake_wear mask" width="100%" />
</p>

Left to right: no bake, `bake_ao()`, and the mask of `bake_wear()`.

- **`bake_ao`** ray-traces ambient occlusion into the vertex colours. Parts that a clip moves apart do not shade each other, so the inside of the lid is not black when it opens.
- **`bake_wear`** marks convex edges and cavities in the alpha of the vertex colours. A shader in the engine turns that into chipped paint and dirt.
- **`bake_ao_tex`** writes the occlusion as a texture on a second UV set, for big props with few vertices.
- **`bake_normal`** bakes a detailed part onto a simple one as a normal map.

### One report per iteration

An agent that builds a model needs to know what is wrong with it without spending its context on pictures. `schnapps check` answers in a few lines:

```
$ schnapps check examples/animated/supply_case.schnapps
eval ok: 14 parts, 690 ms
export scene GLB: 14 nodes, all watertight
tris 10024
parts: Body 1798, Foam 1706, Lid 1632, Label 948, CanMid 892, CanRight 856, CanLeft 852, Feet 496, Handle 316, Hinges 308, LatchL 98, LatchR 98, +2 more
bbox 0.6100 x 0.4327 x 0.3150 m (min -0.3050,-0.2302,-0.0120 max 0.3050,0.2025,0.3030)
lint: INFO|SEATED x1
  [INFO|SEATED] Body<->Label: seated 0.0010 deep (<= seat tolerance 0.003); fine for a mounted part
anim 'open' 2.2 s: nothing collides
  moves: turn LatchL 0..135 deg to 135 at 0.25 s, turn LatchR 0..135 deg to 135 at 0.4 s, turn Lid 0..110 deg to 104 at 1.45 s, slide CanMid 0..0.07 to 0.07 at 2 s
anim 'close' 1.2 s: nothing collides
  moves: slide CanMid 0..0.07 to 0 at 0.3 s, turn Lid 0..104 deg to 0 at 0.85 s, turn LatchL 0..135 deg to 0 at 1 s, turn LatchR 0..135 deg to 0 at 1.05 s
```

Add `--budget "Body=2000"` for a triangle limit per part and `--ref sheet.png` for the silhouette.

### A check against the concept

<p align="center">
  <img src="assets/readme/check_ref.png" alt="Reference, model and overlay: the two-box first pass against the finished case" width="100%" />
</p>

```
$ schnapps check assets/readme/blockout.schnapps --ref sheet.png --view front
iou front 0.865 — missing top (+Z) 2.3%
```

The report gives the overlap of the two silhouettes and says where the model falls short. In the overlay red is missing and blue is extra. The reference here is the front view of the finished case, standing in for a concept drawing, and the model is a first pass made of two boxes.

### Eyes for the agent

<p align="center">
  <img src="assets/readme/sheet.png" alt="Four labelled views of the open case in one picture" width="640" />
</p>

`schnapps look` draws any view, or several in one picture, with part names, a scale bar, wireframe or a highlighted part. Over MCP the picture comes back inline, so one call shows the whole model.

```sh
schnapps look --anim open --time 2.2 --sheet "-40:26,front,left,top" --labels -o sheet.png supply_case.schnapps
```

### Physics shapes for Godot

```
collider("Body", "box")
collider("Lid", "box")
```

Each call adds a node with the suffix Godot's importer reads (`-colonly`, `-convcolonly`), so the imported scene has collision shapes without any work in the editor. The collider of a part that a clip moves is written as its child and follows it.

### Organic shapes

<p align="center">
  <img src="assets/readme/growth.png" alt="A red organic growth with thin tendrils hugging a grey housing" width="420" />
</p>

`blob()` grows a smooth shape from points, capsules and tendrils, on top of another part if you ask. `vcolor(by="noise"|"cavity"|"near")` paints it. Source: [growth.schnapps](examples/organic/growth.schnapps).

<details>
<summary><b>Everything Schnapps adds, by area</b></summary>

| Area | What it adds |
|---|---|
| Agent loop | `schnapps check` (CLI + MCP): one compact report per iteration: eval, export, watertight re-inspect, per-part triangle budget with a detail hint, lint summary, bbox, silhouette IoU per view with the miss region; `--hide`, `--render` |
| Viewing | `look` renderer (textures, sRGB/linear, any camera, outlines, AO, wire, highlight, labels, grid, scale bar, sheets), inline images over MCP, `--cols/--tile/--hide`, blended transparency, `refimage()` reference planes |
| Baking | `bake_ao` (ray-traced AO into `COLOR_0.rgb`, adaptive refinement `max_edge/tol/budget`), `bake_wear` (edge-wear / cavity mask into `COLOR_0.a`), `bake_ao_tex` (uv2 atlas + `occlusionTexture`), `bake_normal` (high-poly → low-poly tangent-space normal map, glTF `normalTexture`), `occluder()` |
| Materials & UV | `mat(texture=)` embeds PNG/JPEG, `uvbox` / `uvplanar` / `uvrect` (atlas decals, per side), name-only `mat("Name")` reuse, `vcolor(by=noise\|cavity\|near)`; textures, UVs and `COLOR_0` survive booleans |
| Modelling | weighted `bevel([(edges, w)])`, `nudge` (soft vertex move with falloff), `join` (glue without a boolean, fuses touching shells), `conform` (shrinkwrap), `lattice` without inflation, oriented `sweep(up=, frame="rmf"\|"up", roll=)`, `tube(smooth=)`, `arc_tube`, `arc()`, `extrude2d(plane=)`, `rot/scale about=` |
| Organic | `blob()` SDF growth, `noise()` |
| Selection | box / `facing` / `"mat:NAME"` face and edge selectors with list intersection |
| Animation | `anim("open") \| turn(...) \| slide(...) \| mark(...)`: rigid parts move in the exported GLB, also linked ones (`follow`, `aim`), and cables and springs bend between them (`flex`); `look --anim open --video open.mp4` films a clip; `check` names parts that collide on the way. [Details](docs/ANIMATION.md) |
| Game export | `collider()` → Godot `-colonly` / `-convcolonly` nodes, mesh `parent()`, `empty()` nodes, pivots kept on `load(parts=true)`, `rename()` |
| Language | `axes("y_up")`, slices `xs[a:b:c]`, nested comprehensions, postfix indexing, conditional and boolean expressions, `deg`, bare `x/y/z` axis literals, script-relative paths |
| Lint & budget | floating shells and overlaps located (`SEATED` for shallow ones), `--budget` triangle table, `--seat-tolerance` |

</details>

## Quick start

You need [Rust](https://rustup.rs). `ffmpeg` is needed only for `--video`.

```sh
git clone https://github.com/ReksarGames/schnapps.git
cd schnapps
cargo build --release -p schnapps-cli -p schnapps-mcp
```

The programs are `target/release/schnapps` and `target/release/schnapps-mcp`. Then:

```sh
schnapps check examples/animated/supply_case.schnapps               # the report above
schnapps look --anim open --time 2.2 -o open.png examples/animated/supply_case.schnapps
schnapps eval --strict --scene --out supply_case.glb examples/animated/supply_case.schnapps
schnapps spec                                                        # the whole language on one page
```

Drop `supply_case.glb` into a Godot 4 project: the clips `open` and `close` and both colliders are there after import.

> There are no npm or prebuilt packages of Schnapps yet. Some older pages in `docs/` still show `npx` commands from the original project: they do not work for Schnapps, build from source instead.

## Connect an agent

Point your MCP client (`.mcp.json` for Claude Code, `.cursor/mcp.json` for Cursor) at the server you built:

```json
{
  "mcpServers": {
    "schnapps": { "command": "/absolute/path/to/schnapps/target/release/schnapps-mcp" }
  }
}
```

It has six tools: `eval`, `inspect`, `tx`, `export`, `look` and `check`. An agent with a shell can use the CLI instead; [SKILL.md](SKILL.md) holds the rules for it.

## Not there yet

- **Skinned bodies.** Skeletons and skin weights of characters are not written, and import drops them. Characters still need another tool. A rigged hand that grips an item has a [helper script](docs/ANIMATION.md#stage-2-a-hand-that-grips-an-item), tried on one hand so far.
- **Free cables.** `flex()` bends a cable, a hose or a spring between two ends. It has no weight and no contact, and cannot be held in the middle.
- **Marks inside Godot.** Godot's importer ignores them. Read them from the JSON of the file.
- **Packages.** No prebuilt binaries and no npm package.

The full list, with workarounds, is at the end of [docs/ANIMATION.md](docs/ANIMATION.md#open-gaps).

## Documentation

- [Language and formats](docs/reference/language-and-formats.md), or `schnapps spec` in the terminal
- [Animation](docs/ANIMATION.md)
- [Connecting agents](docs/how-to/connect-ai-agents.md)
- [Command line](docs/reference/cli.md)
- The pictures on this page are made by [assets/readme/make.sh](assets/readme/make.sh), the comparison by [assets/readme/compare.py](assets/readme/compare.py)

## Credits

Schnapps is a derivative of **Sculta** by wrong-nebula and the Sculta contributors; the modelling kernel, the script language, the print and CAD crates, the research and the benchmarks come from there. The original README is kept in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md), and the full history of the original is in this repository. The additions listed above are by ReksarGames, written with AI coding agents.

License: [GPL-3.0-or-later](LICENSE).
