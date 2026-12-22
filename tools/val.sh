#!/bin/sh
# val.sh CKPT NAME [ITEMS]: mega's validation harness (M0) for a dino_guided-format checkpoint, from the mega checkout on the desk:
# `mega infer` over each item (one gpurun -g mega call each, in a 60G systemd scope), then tools/fragscore.py (thin slab, k 0..4).
# ITEMS (default "frag5 frag6 p4h"): frag5 / frag6 = fragments 5-6 (DLS 7.91 um -> 9.362 um, $MEGA_DATA/frag/fragN);
# p4h = the Paris 4 held-out band's boxes (ESRF 2.4 um -> 9.362 um by M1, $MEGA_DATA/p4h/bK), pooled; ink9 = the official ink_9um
# validation-mask segments on real 9.362 um scans (tools/ink9prep.py, $MEGA_DATA/ink9/CASE): PHerc0814
# 46527 (PHerc1667's degraded boxes left out: its labels peak > 8 voxels off, tools/ink9check.py, 2026-12-14); each item's k 2
# AUC also to $MEGA_DATA/val/NAME.items.txt (the two scrolls disagree: pooled hides it).
# Predictions go to <item>/pred-NAME; the table to $MEGA_DATA/val/NAME.txt. INFER_ARGS: added to `mega infer` (e.g. "--step 0.75").
# INFER=infer2 (G4, the prize-legal pipeline): `mega infer2 CKPT SR4 ...` (SR4, required: sr4's .nwc, or dir:D)
# over the cores holding labelled surface points (tools/i2cubes.py, I2CORE = the core, default 224), the rest 0; INFER_ARGS go to infer2.
# Precision: mega infer's default (fp8 activations, data/prec-infer.set, from 2026-12-14; MEGA_INFER_PREC=bf16 for the old harness numbers).
: "${MEGA_DATA:?where our items, labels and checkpoints lie}"
set -u
export MCUDA_SASS_FALLBACKS=${MCUDA_SASS_FALLBACKS:-$MEGA_DATA/val/sass-fallbacks.log}   # (a950's audit: kernels that fell back to NVIDIA's compiler)
C=$1 N=$2 ITEMS=${3:-frag5 frag6 p4h} D=$MEGA_DATA PY=${PY:-python3}
G=${VAL_G:-sh third_party/nwc/scripts/gpurun.sh -g mega -e 2400}   # (VAL_G: another gpurun call, e.g. "env GPURUN_OWNER=mega sh third_party/nwc/scripts/gpurun.sh -g 1 -e 2400" to leave gpu0 to recon)
if [ "${INFER:-infer}" = infer2 ]; then
    case ${SR4:-} in
    "") echo "val: INFER=infer2 needs SR4 set: sr4's checkpoint (.nwc) or dir:D (infer2.c)" >&2; exit 2 ;;
    dir:*) [ -d "${SR4#dir:}" ] || { echo "val: SR4=$SR4: no such directory" >&2; exit 2; } ;;
    *) [ -s "$SR4" ] || { echo "val: SR4=$SR4: no such file, or empty" >&2; exit 2; } ;;
    esac
fi
mkdir -p $D/val
run() {   # run ITEMDIR
    [ -s "$1/pred-$N/ink.u8.zst" ] && return 0
    mkdir -p "$1/pred-$N"
    t0=$(date +%s.%N)
    for try in 1 2 3; do   # (gpurun's health preflight refuses a GPU while a process holding it sits in D state, e.g. desk disk contention:
                           # up to 3 tries, 2 min apart, each refusal logged)
        # shellcheck disable=SC2086
        if [ "${INFER:-infer}" = infer2 ]; then
            nice $PY tools/i2cubes.py "$1" "$1/pred-$N/cubes.txt" --core "${I2CORE:-224}"   # (I2CORE: --cube less 2 x --margin when INFER_ARGS change them)
            # shellcheck disable=SC2086
            o=$($G systemd-run --user --scope -q -p MemoryMax=60G build/mega infer2 "$C" "$SR4" "$1/vol9.zarr" "$1/pred-$N" --cubes "$1/pred-$N/cubes.txt" ${INFER_ARGS:-} 2>&1)
            printf "%s\n" "$o" > "$1/pred-$N/infer2.log"
        else
        o=$($G systemd-run --user --scope -q -p MemoryMax=60G build/mega infer "$C" "$1/vol9.zarr" "$1/pred-$N" ${INFER_ARGS:-} 2>&1)
        fi
        printf "%s\n" "$o" | grep -E "^mega|^gpurun: gpu"
        [ -s "$1/pred-$N/ink.u8.zst" ] && break
        printf "%s\n" "$o" | grep -q "refused by the health preflight" || break
        echo "val: $1: refused by gpurun's health preflight (try $try of 3)$([ $try -lt 3 ] && echo ", again in 2 min")"
        [ $try -lt 3 ] && sleep 120
    done
    echo "val wall: $1: infer process (gpurun wait included) $(echo "$(date +%s.%N) - $t0" | bc) s"
}
for it in $ITEMS; do
    case $it in
    frag5|frag6) run $D/frag/$it; set -- $D/frag/$it $D/frag/$it/pred-$N ;;
    p4h) set --; for b in $D/p4h/b*/; do run ${b%/}; set -- "$@" ${b%/} ${b%/}/pred-$N; done ;;
    ink9) set --; for b in $D/ink9/*/; do [ -f ${b}surf.npz ] || continue
              case $b in *pherc1667*|*pherc0139*) continue ;; esac   # (PHerc1667's labels sit > 8 voxels off its degraded boxes:
              # tools/ink9check.py; PHerc0139 w016 is two small patches of one letter each, no transform-stable signal: tools/yardcheck.py)
              run ${b%/}; set -- "$@" ${b%/} ${b%/}/pred-$N
              echo "   $(basename $b): $(nice $PY tools/fragscore.py ${b%/} ${b%/}/pred-$N --k 2 | grep -oE "AUC [0-9.]+")" >> $D/val/$N.items.txt; done ;;
    esac
    echo "== $it ($N, $([ "${INFER:-infer}" = infer2 ] && echo "infer2, prec env NWC_ACT=${NWC_ACT:-default}" || echo "prec ${NWC_PREC_SET:-${MEGA_INFER_PREC:-fp8 data/prec-infer.set}}"))" | tee -a $D/val/$N.txt
    t0=$(date +%s.%N)
    MEGA_STATUS_RUN=val-$N MEGA_STATUS_ITEM=$it MEGA_STATUS_CKPT=$C systemd-run --user --scope -q -p MemoryMax=40G nice $PY tools/fragscore.py "$@" | tee -a $D/val/$N.txt
    # (p4h's labels sit ~2.5 voxels inside the ink, along the normal (mega 2026-12-17): a second column at the measured face)
    [ $it = p4h ] && echo "  shifted +2.5: $(nice $PY tools/fragscore.py "$@" --k 2 --shift 2.5 | grep -E "k 2(\.0)?:" | sed 's/^ *//')" | tee -a $D/val/$N.txt
    echo "val wall: $it: score $(echo "$(date +%s.%N) - $t0" | bc) s"
done
