#!/bin/sh
# q21b.sh (q21.sh's second half; run it after q21a.log says PREP3 DONE): idea D run 3 (F-RULES.txt): clean surfaces -> reader's maps -> admission -> found sheets -> mix -> training -> M1, M2
cd @W || exit 1; renice -n 19 $$ > /dev/null
export GPURUN_OWNER=mega NWC_CACHE=@W/cache NWC_TUNE=0 NWC_SEARCH=0 OMP_NUM_THREADS=4; G="sh nwc/scripts/gpurun.sh -g 1"; P=@VENV/bin/python R=@MODELS/reader-v4/reader-v4.pth
grep -q '^PREP3 DONE' q21a.log || { echo 'preparation not done'; exit 1; }
sed 's#e/banks.txt#f/banks.txt#' etrain.sh > ftrain.sh; mkdir -p s1 s1h; date "+QUEUED %H:%M:%S"
$G -e 3600 sh ftrain.sh s1 1 > s1.log 2>&1; r=$?; echo "TRAIN rc $r"; [ $r = 0 ] || exit 1
$P topth.py s1/step-02000.safetensors s1/s1.pth && $P half.py $R s1/s1.pth s1h/s1h.pth || exit 1
$G -e 1800 sh dev0.sh "0139-w047 0139-w053 0841-1 0841-2 0841-3" reader $R s1h s1h/s1h.pth s1 s1/s1.pth > dev0s.log 2>&1; echo "DEV rc $?"; $P dev0.py score reader a2 e1h s1h s1 > dev0s.out 2>&1; echo "M2 rc $?"
for a in s1h s1; do $G -e 1500 sh ev1.sh $a $a/$a.pth 288 > ev-$a.log 2>&1; echo "EV $a rc $?"; $P ev1.py $a > ev-$a.out 2>&1; done; echo S1DONE
