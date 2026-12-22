# Animation: design and open gaps

Status: planned, nothing below is implemented yet. Import and export drop skeletons, skin weights, morph targets and animations.

## What already helps

- Named parts stay separate glTF nodes; `parent("Body")` makes a child node.
- `pivot(...)` puts the node origin on a hinge or a slide, and the node carries `translation` / `rotation`.
- Scene GLB export builds `nodes`, `accessors` and `bufferViews` as JSON (`write_scene_glb_bytes_with_options`, `crates/schnapps-core/src/export.rs`), so an `animations` array is an addition, not a rewrite.

## Stage 1: rigid moving parts

Doors, lids, levers, valves, buttons, drawers. Proposed syntax:

```
anim("open", length=1.2, loop=false)
  | turn("Lid", axis="x", keys=[(0, 0), (0.8, 105), (1.2, 100)], ease="out")
  | slide("Latch", dir=(1,0,0), keys=[(0, 0), (0.2, 0.012)])
  | mark("release", 0.2)
```

- `turn`: degrees about the pivot of the part; `slide`: model units along a direction; both relative to the rest pose. Children follow their parent.
- Keys become `LINEAR` samplers for `rotation` (unit quaternions) and `translation`. A turn is split so that no step reaches 180 degrees.
- `ease` is baked at 30 keys per second: glTF has no named easing.
- `mark` goes to the `extras` of the animation: glTF has no events.
- Y-up conversion and the model unit apply to keys exactly as to nodes.

Work, in order:

1. `Animation` data on the scene, kept by snapshots and part renames (`scene.rs`).
2. The statements in the language, with errors for an unknown part, unsorted keys and a missing pivot (`pipeline.rs`).
3. Samplers and channels in the GLB writer (`export.rs`); instanced parts (`EXT_mesh_gpu_instancing`) cannot be animated one by one and must be refused.
4. `check`: does a moving part pass through its neighbours? Sample the clip and report time, parts and depth.
5. `look --anim open --time 0.4`, and a sheet of several moments.
6. Import: keep animations of `load_scene()`, or warn as today.

Tests: a hinge at 90 degrees lands where geometry says, child follows parent, Y-up equals Z-up after conversion, a clip crossing its frame is reported, the file passes the glTF validator.

## Stage 2: skinned hands and bodies

A skeleton, skin weights, finger contact and inverse kinematics. This is close to a separate program. A companion tool that reads the GLB of the item, solves the grip and writes the clip into the GLB of the hand fits better than the modelling kernel. From the kernel it needs one thing: a signed distance grid of a part (`schnapps sdf part -o grid.npz`).

## Open gaps

Found while modelling items with moving parts. One row per gap: what was needed, what happened, the workaround. No project names.

| Date | Needed | Now | Workaround |
|---|---|---|---|
