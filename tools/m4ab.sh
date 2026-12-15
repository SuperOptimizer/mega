#!/bin/sh
# m4ab.sh: M4's generalisation arms on the ink fine-tune, at equal steps against the A5 recipe (armA5's items, side 192, 3000 steps,
# warmup 300, lr 3e-5 cosine to 1e-6, --aug-int 0.8, NWC_STORE_BF16=100; as tools/ftab.sh's crop192, which is ctl seed 7):
#   ctl   the A5 recipe                 rc   + --aug-rc 0.5 (RandConv)       deg   + --aug-deg 0.5 (M1 degradation)
#   a4deg deg on armA4's items (no dg pseudo-labels)    degct30  deg + MEGA_CTPRIOR=30 (the branch's output x30)
#   w4deg a4deg on the WSM v2 base (tools/wsmextract.py's file: the full WSM net + a new ink head; backbone lr x0.1)
#   w4aug w4deg + ink_9um's cheap recipe pieces: --aug-inv 0.1 --aug-illum 0.3 --aug-blank 0.1 --label-smooth 0.5, MEGA_NORM=mad
#   b4deg a4deg on base wsmb (WSM v2 backbone + mega's arm B decoder + ink head)
#   v4deg b4deg on the plain DINOVOL backbone WSM v2 was fine-tuned from (scrollprize/g256_compassrope_qknorm_step_781000, by
#         tools/wsmextract.py -> dv781-enc.pt.zst; the insurance arm, optional: user 2026-12-15, only if the WSM arms keep losing on p4h/ink9)
#   b4up  b4deg + the up-res task (--upres the 19 training pairs, every 2nd step: 6000 steps, 3000 of them ink; scored on the 5
#         held-out pairs by tools/upscore.py into /data/mega/val/NAME-up.txt)
#   degct deg + MEGA_CTPRIOR=1 (resenc's CT-prior branch: the CT and its 9^3 / 25^3 box means into the logits, in ft and infer)
# each scored by val.sh (frag5 frag6 p4h ink9, k 2 AUC) at tile 256, plain and with test-time quantile matching (--qmatch to the
# training items' distribution, /data/mega/ft/qref-armA5.txt from tools/qref.py): NAME-sSEED and NAME-sSEED-qm.
# ARMS (default "ctl rc deg"), SEEDS (default "7 8"); NOQM=1: no quantile-matched scoring; M4_G: the gpurun call (val.sh: VAL_G); MEGA: the binary.
cd "$(dirname "$0")/.." || exit 1
export MCUDA_DRIVER=libcuda NWC_TUNE=cached NWC_SEARCH=cached NWC_MCC=${MCCP:-$HOME/.local/mcc-e65fb69/mcc} NWC_CACHE=/data/nwc-warm NWC_STORE_BF16=100
CDG=/data/mega/hf/ink_3d_dino_guided/ckpt_78k_fullsup.pth CW=/data/mega/wsm2/wsm2-enc.pt.zst CDV=/data/mega/hf/g256_compassrope_qknorm_step_781000/dv781-enc.pt.zst I=/data/mega/ft/items-armA5.tsv Q=/data/mega/ft/qref-armA5.txt
for sd in ${SEEDS:-7 8}; do for a in ${ARMS:-ctl rc deg}; do
  export MEGA_CTPRIOR=0
  case $a in ctl) X= ;; rc) X="--aug-rc 0.5" ;; deg) X="--aug-deg 0.5" ;; degct) X="--aug-deg 0.5" MEGA_CTPRIOR=1 ;; degct30) X="--aug-deg 0.5" MEGA_CTPRIOR=30 ;;
    a4deg|w4deg|b4deg|v4deg) X="--aug-deg 0.5" ;;
    w4aug) X="--aug-deg 0.5 --aug-inv 0.1 --aug-illum 0.3 --aug-blank 0.1 --label-smooth 0.5" ;;
    b4up) X="--aug-deg 0.5 --upres /data/mega/ft/up-train.txt --up-every 2" ;; *) echo "m4ab: unknown arm $a"; exit 2 ;; esac
  N=m4$a-s$sd O=/data/mega/ft/m4$a-s$sd I=/data/mega/ft/items-armA5.tsv
  C=$CDG ST=3000; case $a in w4deg|w4aug|b4deg) C=$CW ;; v4deg) C=$CDV ;; b4up) C=$CW ST=6000 ;; esac
  case $a in a4deg|w4deg|w4aug|b4deg|b4up|v4deg) I=/data/mega/ft/items-armA4.tsv ;; esac
  unset MEGA_BASE_SRC; case $a in b4deg|b4up) export MEGA_BASE=wsmb ;; v4deg) export MEGA_BASE=wsmb MEGA_BASE_SRC=base:dinovol ;; w4deg) export MEGA_BASE=wsm2 ;; w4aug) export MEGA_BASE=wsm2 MEGA_NORM=mad ;; *) unset MEGA_BASE ;; esac
  [ $a = w4aug ] || unset MEGA_NORM
  [ $a.$sd = ctl.7 ] && [ -f /data/mega/ft/crop192/eval-3000.nwc ] && { mkdir -p $O; [ -f $O/eval-3000.nwc ] || cp /data/mega/ft/crop192/eval-3000.nwc $O/; }
  mkdir -p $O
  [ -f $O/eval-3000.nwc ] || { t0=$(date +%s)
    ${M4_G:-sh third_party/nwc/scripts/gpurun.sh -g mega} -e 25200 systemd-run --user --scope -q -p MemoryMax=48G ${MEGA:-build/mega} ft $C $I $O --side 192 --steps $ST \
      --warmup 300 --lr 3e-5 --min-lr 1e-6 --aug-int 0.8 $X --ckpt-min 30 --seed $sd > $O.log 2>&1
    echo "$N: ft rc $? $(($(date +%s) - t0)) s; $(grep "^mega ft wall" $O.log | tail -1)"
    [ -f $O/ft-0000$ST.nwc ] && cp $O/ft-0000$ST.nwc $O/eval-3000.nwc; }
  [ -f $O/eval-3000.nwc ] || continue
  [ -f /data/mega/val/$N.txt ] || sh tools/val.sh $O/eval-3000.nwc $N "frag5 frag6 p4h ink9" > $O-eval.log 2>&1
  [ $a = b4up ] && [ ! -f /data/mega/val/$N-up.txt ] && { ${M4_G:-sh third_party/nwc/scripts/gpurun.sh -g mega} -e 7200 ${MEGA:-build/mega} upinfer $O/eval-3000.nwc /data/mega/ft/up-val.txt $O-up > $O-up.log 2>&1
    nice -n 19 /data/inksdk-venv-villa/bin/python tools/upscore.py /data/mega/ft/up-val.txt $O-up /data/mega/val/$N-up.txt > /dev/null 2>&1; tail -1 /data/mega/val/$N-up.txt; }
  [ -n "${NOQM:-}" ] || [ -f /data/mega/val/$N-qm.txt ] || INFER_ARGS="--qmatch $Q" sh tools/val.sh $O/eval-3000.nwc $N-qm "frag5 frag6 p4h ink9" > $O-evalqm.log 2>&1
  for v in $N $([ -n "${NOQM:-}" ] || echo $N-qm); do echo "$v $(grep -E "^==|k 2:" /data/mega/val/$v.txt | paste - - | awk '{printf "%s %s  ", $2, $(NF-11)}')"; done
done; done
