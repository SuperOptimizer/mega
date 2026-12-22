#!/bin/sh
# q15.sh: idea D, seed 1, from q14.sh's banks: training -> L1..L3
cd @W || exit 1; renice -n 19 $$ > /dev/null
export GPURUN_OWNER=mega NWC_CACHE=@W/cache NWC_TUNE=0 NWC_SEARCH=0 OMP_NUM_THREADS=4; G="sh nwc/scripts/gpurun.sh -g 1"; P=@VENV/bin/python
date "+QUEUED %H:%M:%S"
$G -e 7200 sh dtrain.sh d1 1 d/banks.txt > d1.log 2>&1; r=$?; echo "TRAIN rc $r"; [ $r = 0 ] || exit 1
$P topth.py d1/step-04000.safetensors d1/d1.pth || exit 1
until grep -q "^PREP rc" prep.log; do sleep 3; done
$G -e 2400 sh dev.sh reader @MODELS/reader-v4/reader-v4.pth a2 a2/a2.pth d1 d1/d1.pth > dev.log 2>&1; echo "DEV rc $?"
$P dev.py score reader a2 d1 > dev.out 2>&1; echo "DSCORE rc $?"
$G -e 1500 sh ev1.sh d1 d1/d1.pth 288 > evd1.log 2>&1; echo "EV rc $?"; $P ev1.py d1 > evd1.out 2>&1; echo "L3 rc $?"
