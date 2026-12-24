#!/bin/sh
# Rebuilds the README pictures from the examples. Needs ffmpeg and Python with Pillow.
#   cargo build --release -p schnapps-cli && assets/readme/make.sh
set -eu
cd "$(dirname "$0")/../.."
S=${SCHNAPPS:-$PWD/target/release/schnapps}
OUT=$PWD/assets/readme
CASE=examples/animated/supply_case.schnapps
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT

# hero.gif: both clips, the camera turns 20 degrees and back, so the loop has no jump
"$S" look --anim open --video "$T/open.mp4" --view "-40,26" --orbit 20 --fps 24 --size 480 "$CASE"
"$S" look --anim close --video "$T/close.mp4" --view "-20,26" --orbit -20 --fps 24 --size 480 "$CASE"
ffmpeg -v error -y -i "$T/open.mp4" -i "$T/close.mp4" -filter_complex \
  "[0:v]crop=480:480:0:in_h-480,tpad=stop_mode=clone:stop_duration=1.2[a];[1:v]crop=480:480:0:in_h-480,tpad=stop_mode=clone:stop_duration=0.8[b];[a][b]concat=n=2:v=1,fps=18,split[x][y];[x]palettegen=max_colors=80:stats_mode=diff[p];[y][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" \
  "$OUT/hero.gif"

# anim.gif: the open clip from the side and from the front-left, as look --video films two views
"$S" look --anim open --video "$T/two.mp4" --view "left;34" --fps 24 --size 320 "$CASE"
ffmpeg -v error -y -i "$T/two.mp4" -filter_complex \
  "tpad=stop_mode=clone:stop_duration=1,fps=15,split[x][y];[x]palettegen=max_colors=128[p];[y][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" \
  "$OUT/anim.gif"

# bake.png: the same pose without a bake, with bake_ao, and the bake_wear mask
sed 's/^bake_ao.*$//' "$CASE" > "$T/plain.schnapps"
sed 's/^bake_ao.*$/bake_wear(show=true)/' "$CASE" > "$T/wear.schnapps"
"$S" look --anim open --time 2.2 --view "-40,26" --size 480 -o "$T/plain.png" "$T/plain.schnapps"
"$S" look --anim open --time 2.2 --view "-40,26" --size 480 -o "$T/ao.png" "$CASE"
"$S" look --anim open --time 2.2 --view "-40,26" --size 480 -o "$T/wear.png" "$T/wear.schnapps"

# check_ref.png: the front view of the finished case stands in for a concept sheet; the blockout is checked against it
"$S" look --view front --ortho --size 640 -o "$T/front.png" "$CASE"
"$S" look --anim open --time 2.2 --sheet "-40:26,front,left,top" --tile 400 --labels -o "$OUT/sheet.png" "$CASE"
"$S" look --view "-35,20" --size 560 -o "$T/growth.png" examples/organic/growth.schnapps

python3 - "$T" "$OUT" <<'PY'
import sys
from PIL import Image, ImageDraw
t, out = sys.argv[1], sys.argv[2]
bar = 22  # the info line that look draws above a single view

def body(name):
    im = Image.open(f"{t}/{name}.png").convert("RGB")
    return im.crop((0, im.height - im.width, im.width, im.height)) if im.height - im.width == bar else im

tiles = [body(n) for n in ("plain", "ao", "wear")]
w, h = tiles[0].size
sheet = Image.new("RGB", (3 * w + 16, h), "white")
for i, tile in enumerate(tiles):
    sheet.paste(tile, (i * (w + 8), 0))
sheet.save(f"{out}/bake.png", optimize=True)
body("growth").save(f"{out}/growth.png", optimize=True)

# a concept sheet has a plain background: clear the render's backdrop and its scale bar
ref = body("front")
for seed in [(x, y) for x in (0, ref.width // 2, ref.width - 1) for y in (0, ref.height // 2, ref.height - 1) if (x, y) != (ref.width // 2, ref.height // 2)]:
    if ref.getpixel(seed) != (255, 255, 255):
        ImageDraw.floodfill(ref, seed, (255, 255, 255), thresh=60)
ImageDraw.Draw(ref).rectangle((0, ref.height - 40, 200, ref.height - 1), fill="white")
ref.save(f"{t}/ref.png")
PY

"$S" check assets/readme/blockout.schnapps --ref "$T/ref.png" --view front --render "$OUT/check_ref.png"
ls -l "$OUT"
