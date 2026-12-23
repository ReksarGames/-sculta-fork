# Animation: rigid moving parts, plan and open gaps

Status: stage 1 (rigid parts) works, see below. Stage 2 (skinned bodies) is planned. Import still drops skeletons, skin weights, morph targets and animations.

## Stage 1: rigid moving parts

Doors, lids, levers, valves, buttons, drawers. A part or a group turns about its pivot or slides; everything under it (`parent("Lid")`) follows. Full example: [latch_box.schnapps](../examples/animated/latch_box.schnapps).

```
Body = box(0.40, 0.26, 0.16, z0=0)
Lid = box(0.40, 0.26, 0.03, z0=0.161) | pivot((0, 0.138, 0.166)) | parent("Body")
Latch = box(0.045, 0.006, 0.055, at=(0, -0.136, 0.1575)) | pivot((0, -0.136, 0.181)) | parent("Lid")
anim("open", length=1.5)
  | turn("Latch", axis="-x", keys=[(0.1, 0), (0.3, 130)], ease="out")
  | turn("Lid", axis="-x", keys=[(0.3, 0), (1.05, 112), (1.3, 105)], ease="in_out")
  | mark("release", 0.1)
```

| Statement | Meaning |
|---|---|
| `anim("name", length=, loop=false)` | A clip. `length` defaults to the last key. |
| `turn("Part", axis=, keys=[(s, deg), ...], ease=)` | Degrees about the pivot of the part or group. |
| `slide("Part", dir=, keys=[(s, dist), ...], ease=)` | Model units along a direction. |
| `follow("Part", "Leader", ratio, axis=, dir=)` | Repeats the turns and slides of another part, times `ratio`. |
| `aim("Part", at="Target")` | Turns about its pivot to keep facing the pivot of another part. |
| `hide("Part", s)`, `show("Part", s)` | From that second on the part is not drawn, or drawn; before it, the other way round. |
| `mark("name", s)` | A named moment: a sound, a contact, a state change. |

- `axis` and `dir` are `x`, `-y`, `"z"` or a vector, in scene axes at rest. The axes and directions of a child turn with its parent: a latch on an open lid slides along the lid.
- Values are relative to the modelled pose, in every clip, and hold before the first and after the last key. So a clip that closes the lid starts at the open value: `keys=[(0, 105), (0.6, 0)]`.
- A plus turn is counter-clockwise when the axis points at you. A lid hinged at the rear opens about `"-x"`, with `axes("y_up")` too. A door hinged on the left opens towards you about `"-z"`, with `axes("y_up")` about `"-y"`:

```
axes("y_up")                                           # +Y up, front +Z
Lid = box(0.4, 0.02, 0.3, at=(0, 0.21, 0)) | pivot((0, 0.2, -0.15))
anim("open") | turn("Lid", axis="-x", keys=[(0, 0), (0.8, 105)])
```

- `ease` is `linear` (default), `in`, `out` or `in_out`, applied between neighbouring keys: `u`, `u²`, `1 - (1 - u)²` and `u²(3 - 2u)`, where `u` goes from 0 to 1.
- A key may set the ease of the segment that ends at it: `keys=[(0, 0), (0.4, 90, "in"), (0.5, 80, "out"), (0.6, 90, "in")]` falls, hits and rebounds.
- One clip may move many parts; a part may both turn and slide in it.
- Several slides of one part add up. Several turns apply in statement order, each about a fixed scene axis through the pivot, as `| rot() | rot()` does to a mesh. So write the part's own spin first and the swing that carries it after. Turns about one axis add up, also where their keys overlap.

```
anim("throw")
  | turn("Knob", axis=x, keys=[(0, 0), (1, 720)])
  | turn("Knob", axis=z, keys=[(0.2, 0), (0.8, 90)], ease="in_out")
```

A group is a node of its own in the file, so it moves like a part. Name it by its full path and give it a pivot to turn about; a slide needs none. If a part has the same name, the part moves.

```
group("cab/door", ["Panel", "Knob"], pivot=(0.4, 0, 0))
anim("open") | turn("cab/door", axis=z, keys=[(0, 0), (0.8, 95)], ease="out")
```

### Linked parts

`follow()` keeps two parts in step. It copies what the leader does above that line, so write the motion of the leader first. A leader that only rides on its parent has no motion of its own to follow.

```
anim("pull")
  | slide("Drawer", dir="-y", keys=[(0, 0), (0.8, 0.30)], ease="out")
  | follow("Rail", "Drawer", 0.5)                      # the middle rail goes half as far
anim("open_valve")
  | turn("Wheel", axis=z, keys=[(0, 0), (2, 900)], ease="in_out")
  | follow("Wheel", "Wheel", 0.02 / 360, dir=z)        # and rises 20 mm a turn, as on a thread
  | follow("Needle", "Wheel", -0.3, axis=y)            # geared, about its own pivot and axis
```

With `axis=` or `dir=` one number drives the follower: the turn of the leader in degrees, or its slide if it does not turn.

`aim()` is for struts, stays and connecting rods. The part turns so that its pivot keeps facing the pivot of the target as it does at rest. The target may be a part or a group, under any parent. Both halves of a gas strut aim at each other:

```
Cylinder = ... | pivot((0.2, 0.1, 0.05)) | parent("Body")
Rod = ... | pivot((0.2, -0.1, 0.16)) | parent("Lid")
anim("open")
  | turn("Lid", axis="-x", keys=[(0, 0), (1.2, 100)], ease="in_out")
  | aim("Cylinder", at="Rod") | aim("Rod", at="Cylinder")
```

- An aimed part takes its whole turn from `aim()`; it may still slide.
- It turns the shortest way from its rest pose, relative to its parent, so it does not roll about its own length.
- The target must not move with the part that aims at it.

### Swapping parts

A red lamp core turns green, a cartridge leaves the magazine: `hide("CoreRed", 0.5) | show("CoreGreen", 0.5)`. Several of them on one part go in order of time. Everything parented to the part goes with it, and hidden parts do not collide. At rest both parts are drawn, so model the second one a little smaller inside the first. In the file it is a `STEP` channel that sets the scale of the node to 1 or, hidden, to 0.001 (a physics engine cannot use a collider of scale 0).

Bake last: `bake_ao()`, `bake_wear()` and `bake_ao_tex()` after every `anim()`. Parts that a clip moves apart then do not shade each other, so what is hidden at rest is not black when it slides out. A clip added after the bake warns: its parts keep the shade of the closed pose.

### In the GLB

- Export the scene (`--scene`): a single-part file has no animations.
- One `LINEAR` channel per node and path. Easing is baked at 30 keys a second, because glTF has no named easing. A turn is split so that no step exceeds 120 degrees. Turns of one part that run at once are blended into one channel every 5 degrees, within 0.02 degrees of the exact pose. `follow()` and `aim()` become ordinary keys too, an aim within 0.02 degrees.
- The `collider()` of a part that a clip moves is written as a child of that part, so it follows. At rest it stays in place. In a scene without clips it is a sibling, as before. Your own `parent("Lid_col-convcolonly", "Body")` wins, and so does a `turn()` or `slide()` of the collider itself. `group()` does not detach it.
- Y-up conversion and the model unit apply to keys exactly as to nodes.
- glTF has no events and no loop flag: `animations[i].extras.schnapps` holds `length`, `loop` and `marks`. Marks are nowhere else in the file.
- Godot 4 imports the clips but ignores these extras. Read them from the file's JSON (`GLTFState.json`).
- A looping clip `spin` is `spin-loop` in the file: Godot's importer reads a loop only from that ending and drops it, so the clip is `spin` there too. `anim("spin-loop")` is the same clip, and a script cannot have both.

### Preview

```sh
schnapps look --anim open --time 0.4 -o pose.png box.schnapps
schnapps look --anim open --video open.mp4 box.schnapps
schnapps look --anim open --video open.mp4 --view "left;34" --orbit 40 --fps 24 --size 384 box.schnapps
schnapps look --anim open --frames frames/ box.schnapps
schnapps look --anim unlock --time 0.5 --anim open --time 0.4 -o pose.png box.schnapps
```

- `--time` draws one pose with every other `look` option, reference comparison included. Also in the MCP `look` tool (`anim`, `time`).
- Several `--anim`, each with its `--time`, show one clip after another: the last one is played, and what only the earlier ones move stays where they stopped. The last one may be a `--video`.
- `--video` needs an installed `ffmpeg`. `--frames DIR` writes `frame_0001.png` and on without it.
- The camera of each view is held for the whole clip. It fits all poses, so nothing leaves the picture and the scale never changes. `--orbit` turns it by that many degrees from the first to the last frame, starting at `--view` towards larger azimuth.
- Frames: `length * fps`, plus one for the last pose unless the clip loops. The script is evaluated once; frames only move the parts.

### Collisions

`schnapps check` plays every clip and names the parts that get deeper into each other than they are modelled, or are dragged through each other as deep as they are modelled:

```
anim 'open' 1.5 s: 3 pair(s) collide, deepest first
  moves: turn Latch 0..130 deg to 130 at 0.3 s, turn Lid 0..112 deg to 105 at 1.3 s
  Body<->Lid: 0.0126 m deep at 0.70 s, from 0.40 s
  Body<->Hook: modelled 0.0030 m into each other, 0.0052 deep at 0.90 s, deeper from 0.55 s
  Body<->Rail: modelled 0.0025 m into each other and dragged 0.0300 along by 1.00 s
```

- **`moves`** gives the smallest, largest and last value of every motion. A key list that lost its tail shows here.
- **Step.** A pair that can touch is looked at again and again until nothing that can touch moves more than 1 mm between two looks, or a third of the wall if that is less. A fast part cannot jump over a thin one. The wall is the mean one, `2 * volume / area`.
- **Limit.** 0.5 mm deeper than at rest, or a third of the wall if that is less.
- **Depth** is measured to the nearest surface, so it is at most half of a wall that a part goes through.
- **Rest overlap.** A pair modelled into each other is reported when it gets deeper, or moves along further than it is deep. Pulling it straight out or turning it in place is fine.
- A pair gets at most 4000 looks. If that is not enough, the report says `not every step was checked`, names the pair and gives the movement between two looks.
- Parent and child are compared too. Parts that move together, colliders and consumed operands are not. Every clip is played alone from the rest pose.

## Stage 2: skinned hands and bodies

A skeleton, skin weights, finger contact and inverse kinematics. This is close to a separate program. A companion tool that reads the GLB of the item, solves the grip and writes the clip into the GLB of the hand fits better than the modelling kernel. From the kernel it needs one thing: a signed distance grid of a part (`schnapps sdf part -o grid.npz`).

## Open gaps

Found while modelling items with moving parts. One row per gap: what was needed, what happened, the workaround. No project names.

| Date | Needed | Now | Workaround |
|---|---|---|---|
| 2026-12-22 | Moving one copy of `inst()` | Refused: copies share a GPU instancing node | Make it a named part, or give the moving copies a `group=` and move that |
| 2026-12-22 | A part that bends or stretches: a cable that trails a lever, a spring that winds up | Refused: a clip moves whole parts | A chain of rigid links |
| 2026-12-22 | Marks inside Godot | Its importer ignores animation `extras` | Read `GLTFState.json` |
| 2026-12-22 | Clips of a file read by `load_scene()` | Dropped with a warning, as before | Write the clip in the script |
| 2026-12-22 | `refimage()` planes in a video | Hidden: they are placed by bounds that change with the pose | `--time` with `--ref` |
| 2026-12-22 | Checking the file with the Khronos glTF validator | Not run: it was not installed | Played back from raw bytes in the tests; imported in Godot 4.8 |
