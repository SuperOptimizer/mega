#!/bin/sh
# sheetink.sh ZARR|URL OUTDIR UMBILICUS [Z0 Z1] [mega sheetink's options]: 3D ink over a scan or a z range of it, on one GPU.
#   ZARR|URL    one level of a scan of 7 to 10 um (.../scan.zarr/0), a local array or its http(s) address
#   UMBILICUS   Y,X, or a file of points: "z y x" lines or the challenge's umbilicus json, in that level's voxels;
#               -: data/umbilicus's file for the scroll that ZARR names (its README says which scrolls)
#   VOXEL=9.362 the voxel size in um, when the name does not say (-9.362um-); MODELS=dir holds wsm3-enc.pt.zst and the ink reader
#   READER=file another ink reader of reader-v4's shape: a name in MODELS or a path. Without it, the one data/reader.txt names (now reader-v4.pth)
#   WSM=2       the winding surface model v2 (wsm2-enc.pt.zst) in place of v3
#   FAST=0      WSM's encoder and the reader in bf16; else both nets are in 8 bits, the reader taking eight sheets of a crop at a time
#   READERS=3   the mean of three readers' ranks in reader-v4's place: MODELS also holds reader-v3.pth and
#               studio-softloss-20261023-ema.safetensors; more ink is shown, some 22 s more a crop. The output is then no probability.
#               Off, and not our entry: it draws more false ink than reader-v4 when the layers are read back to front (docs/prize-data.md)
# Every crop is at most 2.5 mm a side and is worked on alone; crops meet only in the output's weighted mean (src/sheetink.c). The same command
# goes on after an interruption. OUTDIR/ink.zarr: 0 not predicted, else 1 + 254 x the ink's probability.
set -eu
[ $# -ge 3 ] || { sed -n '2,14s/^# \{0,1\}//p' "$0"; exit 2; }
D=$(cd "$(dirname "$0")" && pwd) Z=$1 O=$2 U=$3; shift 3
if [ "$U" = - ]; then   # (points in the 9 um volume's level 0)
    S=$(printf %s "$Z" | grep -o 'PHerc[0-9]\{4\}' | head -n 1) || true; U=$D/data/umbilicus/$S.txt
    [ -n "$S" ] && [ -s "$U" ] || { echo "sheetink.sh: no umbilicus here for ${S:-this scan}: give the challenge's file" >&2; exit 2; }
fi
case ${1:-} in [0-9]*) set -- --z "$@" ;; esac
V=${VOXEL:-$(printf %s "$Z" | sed -n 's/.*[-_]\([0-9][0-9.]*\)um.*/\1/p')}
[ -n "$V" ] || { echo "sheetink.sh: no voxel size in the name: set VOXEL (um)" >&2; exit 2; }
# the crop: the most that 2.5 mm holds, a multiple of 24; the step leaves the crops 96 voxels in common, as at 8.64 um (288, 192)
C=$(awk -v v="$V" 'BEGIN { c = int(2500 / v / 24) * 24; if (c > 384) c = 384; print c }')
[ "$C" -ge 216 ] || { echo "sheetink.sh: voxels of $V um: 2.5 mm hold $C of them, 216 are needed" >&2; exit 2; }
M=${MODELS:-$D/models} W=wsm${WSM:-3}-enc.pt.zst
read -r R _ < "$D/data/reader.txt"; R=${READER:-$R}; case $R in */*) ;; *) R=$M/$R ;; esac
for f in "$M/$W" "$R"; do [ -s "$f" ] || { echo "sheetink.sh: $f is missing (MODELS, READER)" >&2; exit 1; }; done
if [ "${FAST:-1}" = 1 ]; then export NWC_PREC_SET="$D/data/prec-sheetink-fp8.set"; set -- --batch 8 "$@"
else export NWC_PREC_SET="$D/data/prec-sheetink.set"; fi
if [ "${READERS:-1}" = 3 ]; then
    [ "${FAST:-1}" = 1 ] || { echo "sheetink.sh: READERS=3 needs FAST=1: the sheet finder and reader-v4 in 8 bits, as it was judged" >&2; exit 2; }
    [ "${R##*/}" = reader-v4.pth ] || { echo "sheetink.sh: READERS=3 is reader-v4, reader-v3 and Studio: not with ${R##*/}" >&2; exit 2; }
    for f in reader-v3.pth studio-softloss-20261023-ema.safetensors; do [ -s "$M/$f" ] || { echo "sheetink.sh: $M/$f is missing (MODELS)" >&2; exit 1; }; done
    set -- --average "$M/reader-v3.pth" "$M/studio-softloss-20261023-ema.safetensors" "${RANKS:-$D/data/three-ranks.txt}" "$@"
fi
# (no GPU: an error, and not days on the CPU unasked; MCUDA_BACKEND=cpu asks for it, some 25 minutes a crop)
export MCUDA_BACKEND="${MCUDA_BACKEND:-gpu}"
J=$(nproc); J=$((J > 14 ? 12 : J > 4 ? J - 2 : 2))
P=$D/build/mega; [ -e "$P" ] || [ ! -e "$D/out/mega.exe" ] || P=$D/out/mega.exe   # (out: Windows)
exec "$P" sheetink "$M/$W" "$R" "$Z" "$O" --umb "$U" --crop "$C" --step $((C - 96)) --jobs "$J" "$@"
