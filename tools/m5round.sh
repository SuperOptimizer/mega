#!/bin/sh
# m5round.sh K TEACHER START [SEED]: one M5 self-training round (docs/plan-m1.md step 3).
#   1. TEACHER (a mega ft .nwc) infers every region of $MEGA_DATA/m5/regions (tools/m5regions.py) at tile 256 -> REGION/pred-m5tK;
#   2. tools/pseudo.py --pred m5tK --dens-guard 0.333: sheet-gated, class-normalised per scroll, ink fraction in [0.01, 0.15], and
#      no positive below the sheet's lower density tercile -> $MEGA_DATA/m5/rK;
#   3. mega ft from START (.nwc weights) with deg (--aug-deg 0.5, --aug-int 0.8), 6000 steps (warmup 300, lr 3e-5 cosine to 1e-6),
#      on the anchor (armA4's items: fragments 1-4, their degraded copies, p4t) plus the pseudo-labelled regions at equal total weight;
#   4. val.sh (frag5 frag6 p4h ink9) on its step 6000 -> $MEGA_DATA/val/m5rK-sSEED.txt.
# MEGA_CTPRIOR from the environment applies to the teacher, the student and the scoring alike. STEPS (6000) overrides; M5_BASE (e.g.
# wsmb) chooses the student's net from START (MEGA_BASE for the ft only: the teacher keeps its own base.txt); MEGA (build/mega) the binary; M5_G the gpurun call (e.g. "env GPURUN_OWNER=mega sh
# third_party/nwc/scripts/gpurun.sh -g 1"); PSEUDO_ARGS more tools/pseudo.py flags (--soft: the teacher's probability on the sheet).
: "${MEGA_DATA:?where our items, labels and checkpoints lie}"
set -u
K=$1 T=$2 ST=$3 SD=${4:-7}
cd "$(dirname "$0")/.." || exit 1
export NWC_TUNE=cached NWC_SEARCH=cached NWC_MCC=${MCCP:-$HOME/.local/mcc-e65fb69/mcc} NWC_CACHE=${NWC_CACHE:-$MEGA_DATA/nwc-cache} NWC_STORE_BF16=100
G="${M5_G:-sh third_party/nwc/scripts/gpurun.sh -g mega} -e 3600"
RG=$MEGA_DATA/m5/regions PD=$MEGA_DATA/m5/r$K O=$MEGA_DATA/ft/m5r$K-s$SD N=m5r$K-s$SD PY=python3
t0=$(date +%s)
for d in $RG/*/; do
  d=${d%/}; [ -f $d/vol9.zarr/.zarray ] || continue
  [ -f $d/pred-m5t$K/ink.u8.zst ] && continue
  mkdir -p $d/pred-m5t$K
  $G systemd-run --user --scope -q -p MemoryMax=40G ${MEGA:-build/mega} infer $T $d/vol9.zarr $d/pred-m5t$K 2>&1 | grep -E "^mega infer:" | sed "s|^|$(basename $d): |"
done
echo "m5 r$K: teacher $(($(date +%s) - t0)) s"; t0=$(date +%s)
if [ ! -f $PD/items.tsv ]; then
  n=$(ls -d $RG/*/vol9.zarr | wc -l); w=$(awk -v n=$n 'BEGIN { printf "%.4f", 56 / n }')   # (the anchor's weight: 8 x 1 + 12 x 4)
  systemd-run --user --scope -q -p MemoryMax=48G nice -n 19 $PY tools/pseudo.py --pred m5t$K --dens-guard 0.333 --weight $w ${PSEUDO_ARGS:-} $PD $(ls -d $RG/*/vol9.zarr | sed 's|/vol9.zarr||') > $PD.log 2>&1 || { echo "m5 r$K: pseudo failed"; tail -3 $PD.log; exit 1; }
fi
tail -1 $PD.log; echo "m5 r$K: pseudo $(($(date +%s) - t0)) s"
{ cat $MEGA_DATA/ft/items-armA4.tsv; grep -v "^#" $PD/items.tsv; } > $PD/items-all.tsv
mkdir -p $O
[ -f $O/eval-${STEPS:-6000}.nwc ] || { t0=$(date +%s)
  ${M5_G:-sh third_party/nwc/scripts/gpurun.sh -g mega} -e 25200 env ${M5_BASE:+MEGA_BASE=$M5_BASE} systemd-run --user --scope -q -p MemoryMax=48G ${MEGA:-build/mega} ft $ST $PD/items-all.tsv $O --side 192 --steps ${STEPS:-6000} --warmup 300 \
    --lr 3e-5 --min-lr 1e-6 --aug-int 0.8 --aug-deg 0.5 --ckpt-min 30 --seed $SD > $O.log 2>&1
  echo "$N: ft rc $? $(($(date +%s) - t0)) s; $(grep "^mega ft wall" $O.log | tail -1)"
  [ -f $O/ft-0000${STEPS:-6000}.nwc ] && cp $O/ft-0000${STEPS:-6000}.nwc $O/eval-${STEPS:-6000}.nwc; }
[ -f $O/eval-${STEPS:-6000}.nwc ] || exit 1
[ -f $MEGA_DATA/val/$N.txt ] || sh tools/val.sh $O/eval-${STEPS:-6000}.nwc $N "frag5 frag6 p4h ink9" > $O-eval.log 2>&1
echo "$N $(grep -E "^==|k 2:" $MEGA_DATA/val/$N.txt | paste - - | awk '{printf "%s %s  ", $2, $(NF-11)}')"
