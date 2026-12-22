#!/bin/sh
# q23.sh: idea D run 4 (G-RULES.txt): f/banks.txt with B1-B4 for N1-N4, --sharp 1.5 -> t1, t1h, M1, M2. Needs bankB/bank/B1-4 (unpacked)
cd @W || exit 1; renice -n 19 $$ > /dev/null; sha256sum -c --quiet G.sha || exit 1
export GPURUN_OWNER=mega NWC_CACHE=@W/cache NWC_TUNE=0 NWC_SEARCH=0 OMP_NUM_THREADS=4; G="sh nwc/scripts/gpurun.sh -g 1"; P=@VENV/bin/python R=@MODELS/reader-v4/reader-v4.pth
mkdir -p g t1 t1h; sed 's#@SSLINK/bank/N#@W/bankB/bank/B#' f/banks.txt > g/banks.txt; [ $(grep -c "bankB/bank/B[1-4] " g/banks.txt) = 4 ] || { echo "banks"; exit 1; }; for d in $(cut -d" " -f1 g/banks.txt); do [ -s $d/flat.bin ] || { echo "missing $d"; exit 1; }; done; date "+QUEUED %H:%M:%S"
$G -e 3600 sh gtrain.sh t1 1 > t1.log 2>&1; r=$?; echo "TRAIN rc $r"; [ $r = 0 ] || exit 1
$P topth.py t1/step-02000.safetensors t1/t1.pth && $P half.py $R t1/t1.pth t1h/t1h.pth || exit 1
$G -e 1800 sh dev0.sh "0139-w047 0139-w053 0841-1 0841-2 0841-3" t1h t1h/t1h.pth t1 t1/t1.pth > dev0t.log 2>&1; echo "DEV rc $?"; $P dev0.py score reader a2 s1h t1h t1 > dev0t.out 2>&1; echo "M2 rc $?"
for a in t1h t1; do $G -e 1500 sh ev1.sh $a $a/$a.pth 288 > ev-$a.log 2>&1; echo "EV $a rc $?"; $P ev1.py $a > ev-$a.out 2>&1; done; echo T1DONE
