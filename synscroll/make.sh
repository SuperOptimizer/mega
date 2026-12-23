#!/bin/sh
# sh synscroll/make.sh KIND SEED OUTDIR [SETTING...]: one synthetic scroll. KIND: ordinary packed loose folded crushed (recipes.txt)
#   settings given here come after the recipe's and win: --nz 384 (slices), -j 8 (threads), --box Z,Y,X,S ...  SYNSCROLL: the program
set -eu
H=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 3 ] || { sed -n '2,3s/^# //p' "$0" >&2; exit 2; }
K=$1 S=$2 O=$3; shift 3
R=$(sed -n "s/^$K //p" "$H/recipes.txt")
[ -n "$R" ] || { echo "make.sh: no recipe $K" >&2; exit 2; }
mkdir -p "$O"
P=$H/../build/synscroll; [ -e "$P" ] || [ ! -e "$H/../out/synscroll.exe" ] || P=$H/../out/synscroll.exe   # (out: Windows)
# shellcheck disable=SC2086
exec "${SYNSCROLL:-$P}" "$O" --nz 64 --n 2048 --truth 1 --lattice 8 --parts 1 --shape none $R --seed "$S" "$@"
