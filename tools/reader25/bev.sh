#!/bin/sh
# bev.sh ARM [--sheet-off] (under gpurun): idea B's arm on the 12 held-out PHerc0139 boxes -> b/ho/ARM/BOX, and on w058's 741 windows -> b/w058/ARM
D=@W/b a=$1; shift; K=$(ls $D/ft/$a/ft-*.nwc | tail -1); [ -s "$K" ] || { echo "FAIL no checkpoint of $a"; exit 1; }
cd @W/mega-b || exit 1; export MCUDA_DRIVER=libcuda MEGA_BASE=dg MEGA_CTPRIOR=0 NWC_STORE_BF16=100; bad=0; echo "$a $K $*"
for b in $(cat @MEGADATA/rteach/heldout.txt); do o=$D/ho/$a/$b; [ -s $o/ink.u8.zst ] && continue; mkdir -p $o; build/mega infer $K @MEGADATA/rteach/it/$b/vol9.zarr $o --sheet $D/sheet/$b "$@" > $o/log 2>&1 < /dev/null || { echo "FAIL $b: $(tail -1 $o/log)"; bad=1; }; done
o=$D/w058/$a; mkdir -p $o; build/mega infer $K @INKQUAL/reserved-eval/sicfull/vol $o --sheet $D/ev/w058 "$@" > $o.log 2>&1 < /dev/null || { echo "FAIL w058: $(tail -1 $o.log)"; bad=1; }; tail -1 $o.log; echo "BEV $a rc $bad"; exit $bad
