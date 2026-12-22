# Schnapps

**Headless 3D modelling engine for game-ready hard-surface props, driven by scripts and AI agents.** Pure Rust, CLI and MCP server, glTF output for Godot.

A model is a short text script. An agent writes it, `schnapps check` answers with one compact report (geometry, triangle budget, silhouette against the reference), and many agents can work in parallel without a GPU or a 3D editor.

> Based on [Sculta](https://github.com/wrong-nebula/sculta) 0.4.7 by wrong-nebula and contributors. Renamed and modified by ReksarGames, December 2026. Same license, GPL-3.0-or-later. See [Credits](#credits).

## What this version adds

| Area | What it adds |
|---|---|
| Agent loop | `schnapps check` (CLI + MCP): one compact report per iteration: eval, export, watertight re-inspect, per-part triangle budget with a detail hint, lint summary, bbox, silhouette IoU per view with the miss region; `--hide`, `--render` |
| Viewing | `look` renderer (textures, sRGB/linear, any camera, outlines, AO, wire, highlight, labels, grid, scale bar, sheets), inline images over MCP, `--cols/--tile/--hide`, blended transparency, `refimage()` reference planes |
| Baking | `bake_ao` (ray-traced AO into `COLOR_0.rgb`, adaptive refinement `max_edge/tol/budget`), `bake_wear` (edge-wear / cavity mask into `COLOR_0.a`), `bake_ao_tex` (uv2 atlas + `occlusionTexture`), `bake_normal` (high-poly → low-poly tangent-space normal map, glTF `normalTexture`), `occluder()` |
| Materials & UV | `mat(texture=)` embeds PNG/JPEG, `uvbox` / `uvplanar` / `uvrect` (atlas decals, per side), name-only `mat("Name")` reuse, `vcolor(by=noise\|cavity\|near)`; textures, UVs and `COLOR_0` survive booleans |
| Modelling | weighted `bevel([(edges, w)])`, `nudge` (soft vertex move with falloff), `join` (glue without a boolean, fuses touching shells), `conform` (shrinkwrap), `lattice` without inflation, oriented `sweep(up=, frame="rmf"\|"up", roll=)`, `tube(smooth=)`, `arc_tube`, `arc()`, `extrude2d(plane=)`, `rot/scale about=` |
| Organic | `blob()` SDF growth, `noise()` |
| Selection | box / `facing` / `"mat:NAME"` face and edge selectors with list intersection |
| Animation | `anim("open") \| turn(...) \| slide(...) \| mark(...)`: rigid parts move in the exported GLB, also linked ones (`follow`, `aim`); `look --anim open --video open.mp4` films a clip; `check` names parts that collide on the way. [Details](docs/ANIMATION.md) |
| Game export | `collider()` → Godot `-colonly` / `-convcolonly` nodes, mesh `parent()`, pivots kept on `load(parts=true)`, `rename()` |
| Language | `axes("y_up")`, slices `xs[a:b:c]`, nested comprehensions, postfix indexing, conditional and boolean expressions, `deg`, bare `x/y/z` axis literals, script-relative paths |
| Lint & budget | floating shells and overlaps located (`SEATED` for shallow ones), `--budget` triangle table, `--seat-tolerance` |

## Build

```sh
git clone https://github.com/ReksarGames/schnapps.git
cd schnapps
cargo build --release -p schnapps-cli -p schnapps-mcp
```

The programs are `target/release/schnapps` and `target/release/schnapps-mcp`. There are no npm or prebuilt packages of Schnapps: install commands in the older docs describe the original project's packaging.

## Use

```sh
schnapps spec                          # the language
schnapps check model.schnapps          # evaluate, export, validate, budget: one report
schnapps look model.schnapps -o a.png  # render any view
```

Scripts with the original `.sculta` extension still open. Language and formats: [reference](docs/reference/language-and-formats.md). Agent rules: [SKILL.md](SKILL.md).

## Next

Skinned hands and bodies: [plan and open gaps](docs/ANIMATION.md).

## Credits

Schnapps is a derivative of **Sculta** by wrong-nebula and the Sculta contributors; the modelling kernel, the script language, the print and CAD crates, the research and the benchmarks come from there. The original README is kept in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md), and the full history of the original is in this repository. The additions listed above are by ReksarGames, written with AI coding agents.

License: [GPL-3.0-or-later](LICENSE).
