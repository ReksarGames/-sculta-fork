# CLI reference (schnapps and schnapps)

Schnapps ships two command-line executables backed by the same `schnapps-lang` and `schnapps-core` crates (`v0.5.0`):

- `schnapps`: native Rust binary compiled from `crates/schnapps-cli/src/main.rs`.
- `schnapps` (alias `schnapps` inside the npm package): Node.js (`>=18.0.0`) WebAssembly wrapper at `bin/schnapps.mjs`.

## Subcommands

| Subcommand | Native `schnapps` | WASM `schnapps` | Description |
| --- | --- | --- | --- |
| `eval` | Yes | Yes | Evaluate a script from a file path or stdin (`-` or omitted), print observation, and optionally export mesh, PNG, or SVG. |
| `lint` | Yes | Yes | Evaluate a script and run deterministic Layer A craftsmanship lint + pairwise assembly contact graph. |
| `render` | Yes | Yes | Evaluate a script and render a software PNG preview (`--out preview.png` required; pass `--scene` for all parts). |
| `draw` | Yes | Yes | Evaluate a script and generate a 3-view orthographic SVG blueprint (`--out blueprint.svg` required; pass `--scene` for all parts). |
| `inspect` | Yes | No | Inspect invariants and features of a mesh or 2D profile file (`.glb`, `.gltf`, `.obj`, `.stl`, `.3mf`, `.ply`, `.off`, `.usda`, `.usdz`, `.dae`, `.amf`, `.x3d`, `.wrl`, `.fbx`, `.vox`, `.dxf`, `.svg`). |
| `convert` | Yes | No | Convert 3D/2D files and `.schnapps` scripts across 20 formats with unit scaling, axis conversion, 2D↔3D extrude/section, voxelization, ASCII/binary encoding, pivot/smoothing, and multi-part preservation (use `schnapps-cad convert` when input is `.step`/`.stp`). |
| `check` | Yes | No | One text report (≤ ~25 lines) per iteration: eval warnings, `-o` export re-read (non-watertight GLB nodes), tris per part vs `--budget "A=3000,B+C=2500"` / `--budget-file` and `--target-tris MIN-MAX` (+ hint), lint counts + 5 worst, bbox, and silhouette IoU per `--view` vs `--ref`/`--ref-crop` (same fit as `look`) with the 3x3 cell that misses most. `--hide A,B` leaves parts out of the IoU and PNG (still counted in tris/lint/export). PNG only with `--render`. Exit 1 on eval/export errors. MCP: tool `check`. |
| `spec` | Yes | Yes | Print the compiled `Schnapps-Pipe` or `Schnapps-DSL` specification, a progressive `--topic` spec, or the `--gbnf` grammar. |
| `mcp` | Separate binary (`schnapps-mcp`) | Yes (`schnapps mcp` / `schnapps-mcp`) | Start the stdio JSON-RPC 2.0 MCP server. |
| `version` / `--version` / `-V` | Yes | Yes | Print the CLI version string (`schnapps 0.5.0`). |
| `help` / `--help` / `-h` | Yes | Yes | Print usage summary. |

Run `schnapps help <subcommand>` or `schnapps <subcommand> --help` (also `-h`) for focused usage.
Use `--` before filenames that start with a dash. For example, `schnapps eval -- --help` reads a file named `--help`.
Run `schnapps spec` for the language reference.

## `eval` options

| Flag | Default | Native `schnapps` | WASM `schnapps` | Behavior |
| --- | --- | --- | --- | --- |
| `--dialect`, `-d <pipe\|compact>` | `pipe` | Yes | Yes | Select `Schnapps-Pipe` (`pipe`) or `Schnapps-DSL` (`compact`). |
| `--unit`, `-u <m\|cm\|mm\|um\|in\|ft>` | `m` | Yes | Yes | Set initial scene model unit before evaluating script. |
| `--strict` | Enabled | Yes | Yes | Enforce watertightness, zero non-manifold edges, finite vertices, and non-degenerate volume. |
| `--no-strict` | Disabled | Yes | Yes | Disable strict invariant rejection and exit code `3`. |
| `--critique` | Disabled | Yes | Yes | Append deterministic craftsmanship lint & assembly contact diagnostics. |
| `--seat-tolerance <len>` | 3 mm in the model unit | Yes | No | Interpenetration up to this depth (model units) is reported as INFO `SEATED` instead of `PART_INTERSECTION`; `0` disables. |
| `--budget` | Disabled | Yes | No | After eval, print the 25 heaviest mesh assignments (named parts and `_` locals: line, triangles) then every boolean (`cut`/`add`/`union`/`intersect`, list unions; line, input, tools incl. `at=` placements, result, growth; WARN when a result exceeds 20000) and every scene part's triangles as a GLB reader counts them (index count / 3). Printed to stderr with `--json`. |
| `--profile <general\|mechanical\|print>` | `general` | Yes | Yes (`>=0.4.8`) | Select lint threshold profile (`general`, `mechanical`, or `print`) for `lint` and `eval --critique`. |
| `--json` | Disabled | Yes | Yes | Print full `Observation` JSON to stdout instead of compact text. |
| `--pivot <origin\|center\|base>` | `origin` | Yes | Yes | Default glTF node origin for every part (`.glb`/`.blend`): geometry is written relative to the pivot and the node is translated to it, so world placement is unchanged. `base` is the bottom centre engines expect. A script `pivot(...)` statement or `part \| pivot(...)` overrides it. Part pivots disable mesh deduplication. [Group origins](language-and-formats.md#group-origins-in-scene-glbs) are independent. |
| `--smooth <deg>` | `35` | Yes | Yes | Auto-smooth angle for parts that never call `smooth()` / `flat()` (`0` = flat). A script `smooth(...)` / `flat()` statement overrides it. |
| `--scene` | Disabled | Yes | Yes | Export/render/draw ALL named parts together (`.glb`/`.blend` nodes, multi-object `.obj`/`.3mf`, multi-solid `.step`, combined `.stl`, and full-scene `.png`/`.svg`). Without `--scene`, only the last-modified part exports (a stderr `NOTE:` warns when `parts > 1`). |
| `--out`, `-o <path>` | None | Yes | Yes | Export mesh (`.glb`, `.obj`, `.stl`, `.3mf`, `.step`, `.blend` via Blender bridge). |
| `--render <path.png>` | None | Yes | Yes | Render PNG preview alongside `eval`. |
| `--view <view>` | `quad` | Yes | Yes | Camera view for `--render` / `render`: `quad`, `front`, `back`, `right`, `left`, `top`, `iso`. |
| `--size <px>` | `512` | Yes | Yes | Output PNG dimension in pixels (`quad` renders 4-view preview at `size`). |
| `--draw <path.svg>` | None | Yes | Yes | Emit 3-view orthographic SVG engineering drawing. |
| `[file\|-]` | stdin | Yes | Yes | Script file path; reads stdin when omitted or `-`. |

## `render`, `draw`, and `spec` options

### `render`

The default `quad` shows front, right, top and isometric views. When a projected bounding box is more than 8 times as wide as it is tall or vice versa, that panel switches to an alternate isometric view (`ISO-B`, `ISO-L`, then `ISO-F` in panel order). To inspect a thin edge directly, request a single view such as `--view front`.

- Native: `schnapps render [--dialect pipe|compact] [--unit m|cm|mm|um|in|ft] [--scene] [--view quad|front|back|right|left|top|iso] [--size 512] --out preview.png [file|-]`
- Native explicit camera: `schnapps render --camera frame.json --out preview.png scene.schnapps`.
- Part exclusion and compact sheets: `schnapps render --sheet "34,front,left,top" --cols 2 --hide Lid,Glass --out sheet.png scene.schnapps`; `schnapps look --view sheet --tile 256 --cols 3 --hide Lid scene.schnapps` (sheet tiles default to 320 px). In `--hide`, `*` stands for any text (`--hide "Bolt*"`). `collider()` nodes are drawn only with `--colliders` or when named by `--part`, `--focus` or `--highlight`. `--bg white` (or `grey`, `black`, `RRGGBB`) draws a flat background. A tile is a named view, an azimuth or `145:20` (azimuth:elevation). `look`, `check`, `lint` and `render` also open a `.glb`, `.gltf`, `.stl` or `.obj` directly. Transparent materials (`alpha<1`, `transmission`) are drawn blended over what is behind.
  One file describes one frame, e.g.
  `{"eye":[3,-4,2],"target":[0,0,0],"up":[0,0,1],"width":800,"height":600,"ortho_height":4}`.
  Vectors use Schnapps scene units and axes (Z up). Supply exactly one vertical projection
  parameter: `ortho_height` in scene units or `fov_y_degrees` between 0 and 180.
  Each image dimension accepts 1 through 2048 pixels. The near plane is 0.0001 times
  the eye-to-target distance. These frames can be stored in a list for a camera path.
- Several models in one picture: `schnapps look a.glb b.glb c.schnapps -o all.png` draws one labelled tile per file, each framed on its own; `schnapps look --sheet parts model.schnapps` one per part or top group. `--view "34;left"` gives every model a row of views, `--cols` and `--tile` set the layout.
- A photo or a perspective three-quarter picture as reference: `schnapps look --view 34 --ref photo.png --align fit scene.schnapps` (also in `check`) searches the camera near the view, angles and perspective, and reports the IoU with the camera it found. The other `--align` modes are orthographic at exactly the given view, also for `34` and `AZ,EL`. The search can hide an error by turning the camera: start from a view within about 30 degrees and confirm sizes on a straight view.
- Clips of `anim()` (native only): `schnapps look --anim open --time 0.4 -o pose.png scene.schnapps`; `schnapps look --anim open [--video open.mp4] [--frames DIR] [--fps 30] [--orbit 40] scene.schnapps`. `--video` needs `ffmpeg`. See [Animation](../ANIMATION.md#preview).
- WASM: `schnapps render [--dialect pipe|compact] [--unit m|cm|mm|um|in|ft] [--scene] [--view quad|front|back|right|left|top|iso] [--size 512] --out preview.png [file|-]`

### `draw`

- Native: `schnapps draw [--dialect pipe|compact] [--unit m|cm|mm|um|in|ft] [--scene] --out blueprint.svg [file|-]`
- WASM: `schnapps draw [--dialect pipe|compact] [--unit m|cm|mm|um|in|ft] [--scene] --out blueprint.svg [file|-]`

### `convert`

Convert 3D/2D assets and `.schnapps` scripts across 20 formats:
- **Import (`schnapps convert`):** `.glb`, `.gltf`, `.obj`, `.stl`, `.3mf`, `.ply`, `.off`, `.usda`, `.usdz`, `.dae`, `.amf`, `.x3d`, `.wrl`, `.fbx`, `.vox`, `.dxf` (2D extrude), `.svg` (2D extrude), `.schnapps` (script), and `.blend` (via local Blender bridge). For `.step`/`.stp` inputs, use `schnapps-cad convert`.
- **Export:** `.glb`, `.gltf`, `.obj`, `.stl` (binary or `--ascii`), `.3mf`, `.ply` (binary LE or `--ascii`), `.off`, `.usda`, `.usdz`, `.dae`, `.amf`, `.x3d`, `.wrl`, `.vox`, `.dxf` (3D `3DFACE` or 2D `--section`), `.step`/`.stp`, `.svg` (3-view blueprint or 2D `--section`), `.png`, and `.blend`/`.fbx` (via local Blender bridge).

- Positional: `schnapps convert [OPTIONS] <input> <output>`
- Multi-output single pass: `schnapps convert [OPTIONS] <input> -o a.glb,b.usdz,c.step,preview.png`
- STEP CAD input: `schnapps-cad convert [OPTIONS] <input.step> <output> | -o a.glb,b.3mf,cut.dxf`
- Options:
  - `--from <fmt>` / `--to <fmt>`: explicit format override (inferred from file extensions by default; accepts `schnapps` for scripts).
  - `--dialect <pipe|compact>`: script dialect when converting `.schnapps` inputs (default `pipe`).
  - `--from-unit <m|cm|mm|um|in|ft>` and `--to-unit` / `--unit` / `-u <m|cm|mm|um|in|ft>`: unit scaling and metadata tagging (defaults to file unit for `.glb`/`.gltf`, `.3mf`, `.usda`/`.usdz`, `.dae`, `.amf`, `.fbx`, and `.step`).
  - `--from-up <auto|y|z>` and `--to-up <auto|y|z>`: coordinate up-axis conversion (`auto` follows Y-up for glTF/GLB/USD/X3D/VRML/FBX/Blend and Z-up for CAD/mesh formats).
  - `--merge`: merge multi-part inputs into a single mesh (default preserves named parts and groups).
  - `--repair`: run topology-preserving mesh healing (`repair_mesh` — vertex welding, degenerate/duplicate cleanup, boundary T-junction splitting, non-manifold pruning, winding propagation & hole capping) on imported meshes before exporting.
  - `--ascii` / `--binary`: select ASCII or binary encoding for `.stl` and `.ply` outputs (default binary).
  - `--extrude <depth>`: extrusion height along Z when importing 2D `.dxf` or `.svg` profiles (default `1.0`, automatic hole nesting).
  - `--section <z>`: slice 3D mesh at elevation `z` and write 2D cross-section cut paths to `.dxf` (`LWPOLYLINE`) or `.svg`.
  - `--voxel-res <4..=128>`: longest-axis voxel resolution when exporting `.vox` (default `32`).
  - `--pivot <origin|center|base>` and `--smooth <deg>`: glTF/GLB/Blend/FBX node pivot and auto-smooth angle (`0` = flat).
  - `--size <px>` and `--view <quad|front|back|right|left|top|iso>`: preview options when writing `.png`.
  - `--json`: emit a machine-readable JSON conversion report to stdout.

### `spec`

- Both CLIs: `spec [--dialect pipe|compact] [--topic <deform|curves|uv|normals|remesh|scene|organic|anim|stdlib|limits>] [--gbnf]` (also accepts topic as a positional argument, e.g. `schnapps spec stdlib`).
- Preview render mode flag on `eval`/`render`/`lint`/`draw`: `--mode shaded|section|wire|scale` (`section` = mid-plane cutaway with hatched cap; `wire` = clay + full mesh edge overlay; `scale` = orthographic ruler ticks + scale bar); pass `--aa` for opt-in 2x supersampled antialiasing on PNG previews.

### `doctor`

- `schnapps doctor [--json]`: offline environment self-check reporting CLI version/platform, bundled `wasm/schnapps.wasm` status, optional `node`/`npm` versions, and `SCHNAPPS_MCP_ROOT` validation (using the same root rules as `schnapps-mcp`). Missing optional tools are informational; an invalid `SCHNAPPS_MCP_ROOT` reports an error and exits `1`.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Evaluation and all requested exports/renders succeeded. |
| `1` | Script syntax/evaluation error, export error, or file I/O error. |
| `2` | Invalid CLI argument, missing required flag value, or unknown subcommand. |
| `3` | Strict manifold/invariant check failed (`--strict` auto-rollback or `obs.ok == false`, e.g. `WT!=ok`, `NM>0`, self-intersection). |

## Lint codes

`schnapps lint`, `eval --critique`, MCP `inspect({ lint: true })` and JS `session.lint()` report these codes.
Thresholds appear in the order `general` (default), `mechanical` and `print`. Select a profile with `--profile`.

Even a clean `schnapps lint --profile print` report can miss an unsupported shelf.
Use the opt-in native Rust addon [`schnapps-print`](../../contribute/schnapps-print.md) (`cargo build --release -p schnapps-print`, separate from the `schnapps-3d` npm package) — e.g. `schnapps-print check part.schnapps` — to check overhangs, bridges, cantilevers and bed adhesion.

| Code | Severity | Reported when |
| --- | --- | --- |
| `INVALID_SOLID` | warn | The part is open or non-manifold, has inconsistent winding or non-finite vertices, or has negligible volume. Lint skips the other per-part checks. |
| `FLOATING_SHELL` | warn | A part has more disconnected bodies than expected. Lint allows one body per placement, including copies in linear and radial patterns with `union=false`. It excludes sealed cavities and exempts parts made entirely of `text3d`. The message lists the shells besides the largest (centre, size, triangles; up to 8). |
| `DEGENERATE_FACES` | warn | More than 0.5% of the part's faces are slivers (all profiles). |
| `THIN_WALL` | warn | The wall thickness estimate `2 * volume / area` is under 0.5% / 0.5% / 1% of the bounding box diagonal. |
| `EXTREME_ASPECT` | warn | The longest bounding box side divided by the shortest exceeds 45 / 25 / 20. For sheets (middle side at least 3 times the shortest), the limits are 200 / 100 / 80. |
| `RAW_BOX` | info | With `--raw-box`, the only object has 8 vertices and 6 faces. |
| `OVERLAPPING_SHELLS` | warn | Shells of one valid part, or of an instance prototype, pass through each other. |
| `SELF_INTERSECTION` | warn | Faces of one shell pass through each other. |
| `PART_INTERSECTION` | warn | Two parts interpenetrate (contact kind `INTERSECTING`). The message gives the centre and size of the overlap of their bounding boxes. |
| `SEATED` | info | Two parts interpenetrate no deeper than `--seat-tolerance` (default 3 mm), e.g. a keypad sunk into a door (contact kind `SEATED`, depth in place of the distance). Depth is the deepest vertex buried in the other part, or the thinnest side of the bounding-box overlap when no vertex is buried. |
| `GRAZING_GAP` | warn | Two parts do not touch but are closer than 0.03% / 0.05% / 0.05% of the diagonal of their joint bbox, or than `--contact-tolerance LEN` when given (contact kind `NEAR_GAP`). |
| `CONTACT_CHECK_INCOMPLETE` | warn | More than 4,096 candidate pairs need contact checks. The warning on `scene` reports how many were checked and skipped. “At least” marks a lower bound when counting stops early. With `--report-disjoint`, every pair counts and the total is exact. |
| `SCHNAPPS_BOOLEAN_APPROXIMATE` | warn | A Boolean operation in the scene history used a shifted tool. The shift distance does not bound the error in the result. Reported on `scene`. |
| `SUBSURF_SEAM_WRINKLE` | warn | Uncreased `subsurf()` created a ring of new sharp convex ridges (`>15°`) along a concave seam (e.g. after `add()`). Pass `crease=true` or `crease=20` to keep boolean seams clean. Reported on `scene`. |
| `EMPTY_SCENE` | warn | The scene has no part or instance to check. `eval --critique` omits this warning because the observation already says `parts=0`. |

## Environment variables

| Variable | Surface | Default | Effect |
| --- | --- | --- | --- |
| `BLENDER_BIN` | Native `schnapps`/`schnapps-mcp` and Node `schnapps`/`schnapps-mcp` | `blender` on `PATH` (or macOS `/Applications/Blender.app/Contents/MacOS/Blender`) | Path to local Blender binary invoked when exporting `.blend`. |
| `SCHNAPPS_BIN` | `sandbox/schnapps.py` | Auto-discovered | Explicit path to static `schnapps` binary in air-gapped Python sandboxes. |

## Native vs WASM parity matrix

| Capability | Native `schnapps` | WASM `schnapps` | Notes |
| --- | --- | --- | --- |
| `Schnapps-Pipe` and `Schnapps-DSL` evaluation | Yes | Yes | Identical `schnapps-lang` and `schnapps-core` code. |
| In-script `units("mm")` declaration | Yes | Yes | Portable across every runtime surface. |
| CLI `--unit` / `-u` flag | Yes | Yes | Sets initial unit before evaluating the script. |
| CLI `--view` single-angle PNG flag | Yes | Yes | Both CLIs support `quad`, `front`, `back`, `right`, `left`, `top`, `iso`. |
| `.glb`, `.step`, `.3mf`, `.stl`, `.obj`, `.png`, `.svg` | Yes | Yes | Identical exporters and software rasterizer. |
| `.blend` stock-Blender bridge export | Yes | Yes (Node CLI/MCP) | Uses local Blender (`BLENDER_BIN` or `blender` on `PATH`). |
| Built-in `mcp` subcommand | Separate binary (`schnapps-mcp`) | Yes (`schnapps mcp`) | Native builds separate `schnapps` and `schnapps-mcp` binaries. |
