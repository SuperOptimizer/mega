#!/bin/sh
# inkall.sh PLANDIR CKPT [--run]: whole-scroll ink from a split plan (inkall_split.sh): per band, the reserved check of its windows' box,
# then mega infer --wins/--keep on the desk GPU (gpurun -g mega, fp8, cached tuning; one gpurun a band, so others' jobs interleave),
# skipping bands already written; then the render: uw ink over the whole flat map in x crops of XC map px (chunks loaded lazily, freed
# between crops), stitched into PLANDIR/ink_max.png and ink_mean.png. Without --run: the plan and the commands only.
# Env: FLAT (flat dir), CT (level-2 CT zarr), MEGA (mega binary), UW (uw binary), WSM (mega checkout with build/reserved), UMB, XC.
set -e
D=$1; CK=$2; RUN=$3
: ${FLAT:?} ${CT:?} ${MEGA:?} ${UW:?} ${WSM:?} ${XC:=8000}
SCROLL=${SCROLL:-PHerc1667} SCAN=${SCAN:-20251217075048}
column -t "$D/bands.tsv"
dirs=""
while read i z0 z1; do
  B="$D/b$i"; dirs="$dirs${dirs:+,}$B/out"
  awk -v s="$SCROLL" -v c="$SCAN" 'NR == 1 { a = $1; b = $2; e = $3; f = $1; g = $2; h = $3 }
    { a = $1 < a ? $1 : a; b = $2 < b ? $2 : b; e = $3 < e ? $3 : e; f = $1 > f ? $1 : f; g = $2 > g ? $2 : g; h = $3 > h ? $3 : h }
    END { a = a < 0 ? 0 : a; b = b < 0 ? 0 : b; e = e < 0 ? 0 : e; print s, c, 4 * a, 4 * b, 4 * e, 4 * (f + 256), 4 * (g + 256), 4 * (h + 256) }' "$B/wins.txt" > "$B/box.txt"
  if [ -s "$B/out/ink/index.txt" ]; then echo "band $i: done"; continue; fi
  echo "band $i: $(wc -l < "$B/wins.txt") windows, box $(cut -d" " -f3- "$B/box.txt")"
  [ "$RUN" = --run ] || continue
  (cd "$WSM" && build/reserved -r -l "$D/reserved.log" "$B/box.txt")
  (cd "$WSM" && env MCUDA_DRIVER=libcuda NWC_TUNE=cached NWC_SEARCH=cached ${NWC_CACHE:+NWC_CACHE=$NWC_CACHE} sh third_party/nwc/scripts/gpurun.sh -g mega -e 3600 \
     systemd-run --user --scope -q -p MemoryMax=60G "$MEGA" infer "$CK" "$CT" "$B/out" --wins "$B/wins.txt" --keep "$B/keep.txt") > "$B/infer.log" 2>&1
  grep -E "mega infer:" "$B/infer.log"
done < "$D/bands.lst"
[ "$RUN" = --run ] || { echo "render: $UW ink $FLAT CROP --px X:X+$XC --ink $dirs --depth 2 ${UMB:+--umb $UMB}, then stitched"; exit 0; }
W=$(zstd -dc "$FLAT/map.zst" 2>/dev/null | head -c 64 | awk '{print $2; exit}')
x=0; n=0
while [ "$x" -lt "$W" ]; do
  nice -n 19 systemd-run --user --scope -q -p MemoryMax=60G "$UW" ink "$FLAT" "$D/r/c$n" --px "$x:$((x + XC))" --ink "$dirs" --depth 2 ${UMB:+--umb "$UMB"} | grep -E "touched|done"
  x=$((x + XC)); n=$((n + 1))
done
python3 - "$D" "$n" <<'PY'
import sys
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
d, n = sys.argv[1], int(sys.argv[2])
for k in ("ink_max", "ink_mean"):
    ims = [Image.open(f"{d}/r/c{i}/{k}.png") for i in range(n)]
    o = Image.new("L", (sum(i.size[0] for i in ims), ims[0].size[1]))
    x = 0
    for im in ims: o.paste(im, (x, 0)); x += im.size[0]
    o.save(f"{d}/{k}.png"); print(k, o.size)
PY
