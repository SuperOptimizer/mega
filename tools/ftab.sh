#!/bin/sh
# ftab.sh: mega ft crop A/B at equal steps: side 192 (today) vs 256 vs 320, all with NWC_STORE_BF16=100, from the released
# dino_guided checkpoint on armA5's items (fragments + pseudo-labels + Paris 4 anchor), 3000 steps (warmup 300, cosine), the same
# seed; then val.sh (frag5 frag6 p4h ink9, k 2 AUC) on each arm's step 3000 at today's tile 256.
: "${MEGA_DATA:?where our items, labels and checkpoints lie}"
cd "$(dirname "$0")/.." || exit 1   # (a mega checkout on the desk with build/mega)
export NWC_TUNE=cached NWC_SEARCH=cached NWC_MCC=${MCCP:-$HOME/.local/mcc-e65fb69/mcc} NWC_CACHE=${NWC_CACHE:-$MEGA_DATA/nwc-cache} NWC_STORE_BF16=100
C=$MEGA_DATA/hf/ink_3d_dino_guided/ckpt_78k_fullsup.pth I=$MEGA_DATA/ft/items-armA5.tsv
for s in ${SIDES:-192 256}; do   # (320 dropped until low-bit gradient storage or recompute lands: 74 GB host RSS)
  O=$MEGA_DATA/ft/crop$s; mkdir -p $O
  [ -f $O/ft-00003000.nwc ] || { t0=$(date +%s)
    case $s in 320) mm=80G ;; *) mm=48G ;; esac   # (320 offloads ~30 GB a step to the host: 74 GB RSS measured)
    sh third_party/nwc/scripts/gpurun.sh -g mega -e 25200 systemd-run --user --scope -q -p MemoryMax=$mm build/mega ft $C $I $O --side $s --steps 3000 \
      --warmup 300 --lr 3e-5 --min-lr 1e-6 --aug-int 0.8 --ckpt-min 30 --seed 7 > $MEGA_DATA/ft/crop$s.log 2>&1
    echo "crop$s: ft rc $? $(($(date +%s) - t0)) s; $(grep "^mega ft wall" $MEGA_DATA/ft/crop$s.log | tail -1)"; }
  [ -f $O/ft-00003000.nwc ] && cp $O/ft-00003000.nwc $O/eval-3000.nwc && sh tools/val.sh $O/eval-3000.nwc crop$s-3000 "frag5 frag6 p4h ink9" > $MEGA_DATA/ft/crop$s-eval.log 2>&1 &&
    grep -E "^==|k 2:" $MEGA_DATA/val/crop$s-3000.txt | paste - - | cut -c1-100
done
