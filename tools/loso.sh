#!/bin/sh
# loso.sh ITEMS TAG [FOLD...]: leave-one-scroll-out (coordinator 2026-12-17), the yardstick for candidate datasets. A fold drops every
# item naming the held-out scroll (scroll:X in its sources: synthetic items name their host's, ink source's and footprints' scrolls),
# fine-tunes with a fixed cheap recipe, and tests on that scroll's real labels:
#   F1667  base a4deg-s8 (dg lineage)  -> ink9 w029 boxes (pooled fragscore k 2) + all PHerc1667 dense segitems boxes (poolbox)
#   FP4    base a4deg-s8               -> p4h (pooled fragscore k 2) + all Paris 4 dense segitems boxes
#   F0139  base a4deg-s8               -> all PHerc0139 dense segitems boxes
#   H1667  base wsm2 (never trained on ink: the honest fold) -> as F1667
# every fold also scores ink9 PHerc0814 (never trained on). Recipe: side 192, 1500 steps, warmup 150, lr 3e-5 -> 1e-6, --aug-int 0.8
# --aug-deg 0.5, seed 8. Out: /data/mega/loso/TAG-FOLD/, scores appended to /data/mega/loso/TAG.txt.
set -u
I=$1 TAG=$2; shift 2; FOLDS=${*:-F1667 FP4 F0139 H1667}
cd /data/mega/dl/mega-wsm || exit 1
export MCUDA_DRIVER=libcuda NWC_TUNE=cached NWC_SEARCH=cached NWC_CACHE=/data/nwc-warm NWC_STORE_BF16=100 MEGA_CTPRIOR=0
G="sh third_party/nwc/scripts/gpurun.sh -g mega" P=/data/inksdk-venv-villa/bin/python D=/data/mega R=/data/mega/loso
mkdir -p $R
inf() {   # inf CKPT NAME BOX
  [ -s $3/pred-$2/ink.u8.zst ] && return; mkdir -p $3/pred-$2
  for try in 1 2 3; do
    o=$($G -e 2400 systemd-run --user --scope -q -p MemoryMax=60G bwsmb17/mega infer $1 $3/vol9.zarr $3/pred-$2 2>&1)
    [ -s $3/pred-$2/ink.u8.zst ] && return
    printf "%s\n" "$o" | grep -q "refused by the health preflight" || { printf "%s\n" "$o" | tail -3; return; }
    echo "loso: $3 $2: refused (try $try of 3)"; [ $try -lt 3 ] && sleep 120
  done
}
for F in $FOLDS; do
  case $F in
    F1667|H1667) X=PHerc1667 ;; FP4) X=PHercParis4 ;; F0139) X=PHerc0139 ;; *) echo "loso: unknown fold $F"; continue ;;
  esac
  case $F in H*) C=$D/wsm2/wsm2-enc.pt.zst BS=base:wsm2 ;; *) C=$D/ft/m4a4deg-s8/eval-3000.nwc BS=base:dg ;; esac
  O=$R/$TAG-$F N=$TAG-$F; mkdir -p $O
  grep -v "scroll:$X\b" $I > $O/items.tsv
  echo "$N: $(grep -vc '^#' $I) items, $(grep -vc '^#' $O/items.tsv) after dropping scroll:$X; base $BS"
  if [ ! -f $O/ft-00001500.nwc ]; then t0=$(date +%s)
    MEGA_BASE_SRC=$BS $G -e 25200 systemd-run --user --scope -q -p MemoryMax=48G bwsmb17/mega ft $C $O/items.tsv $O --side 192 --steps 1500 \
      --warmup 150 --lr 3e-5 --min-lr 1e-6 --aug-int 0.8 --aug-deg 0.5 --ckpt-min 30 --seed 8 > $O.log 2>&1
    echo "$N: ft rc $? $(($(date +%s) - t0)) s; $(grep "^mega ft wall" $O.log | tail -1 | cut -c1-120)"
  fi
  [ -f $O/ft-00001500.nwc ] || { echo "$N: no checkpoint"; continue; }
  C2=$O/ft-00001500.nwc
  case $F in
    F1667|H1667) set --; for b in $D/ink9/pherc1667-w029-b*; do [ -f $b/surf.npz ] || continue; inf $C2 $N $b; set -- "$@" $b $b/pred-$N; done
      echo "$N w029-ink9 $(nice $P tools/fragscore.py "$@" --k 2 2>&1 | grep -oE "AUC [0-9.]+")" | tee -a $R/$TAG.txt
      PB=$(ls -d $D/seg9/pherc1667-w*-b[0-9]*) ;;
    FP4) set --; for b in $D/p4h/b*/; do b=${b%/}; inf $C2 $N $b; set -- "$@" $b $b/pred-$N; done
      echo "$N p4h $(nice $P tools/fragscore.py "$@" --k 2 2>&1 | grep -oE "AUC [0-9.]+")" | tee -a $R/$TAG.txt
      PB=$(ls -d $D/seg9/phercparis4-w*-b[0-9]*) ;;
    F0139) PB=$(ls -d $D/seg9/pherc0139-w*-b[0-9]*) ;;
  esac
  for b in $PB; do inf $C2 $N $b; done
  # shellcheck disable=SC2086
  echo "$N dense $(nice $P tools/poolbox.py $N $PB 2>&1 | tail -1)" | tee -a $R/$TAG.txt
  b=$D/ink9/pherc0814-46527; inf $C2 $N $b
  echo "$N ink9-0814 $(nice $P tools/fragscore.py $b $b/pred-$N --k 2 2>&1 | grep -oE "AUC [0-9.]+")" | tee -a $R/$TAG.txt
done
echo "LOSO $TAG DONE"
