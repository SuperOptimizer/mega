#!/bin/sh
# q21.sh: idea D run 3 (F-RULES.txt): clean surfaces -> reader's maps -> admission -> found sheets -> mix -> training -> M1, M2
cd @W || exit 1; renice -n 19 $$ > /dev/null
export GPURUN_OWNER=mega NWC_CACHE=@W/cache NWC_TUNE=0 NWC_SEARCH=0 OMP_NUM_THREADS=4; G="sh nwc/scripts/gpurun.sh -g 1"; P=@VENV/bin/python R=@MODELS/reader-v4/reader-v4.pth
until grep -q "^BANK0DONE" bank0.log; do sleep 5; done; grep "^BAD" bank0.log && exit 1; grep -q "ORIGDONE failed 0" orig.log || { echo "chunks missing"; exit 1; }
$G -e 2400 sh teach0.sh > teach0.log 2>&1; echo "TEACH0 rc $?"
O9="0009B-064353 0009B-125754 0009B-130642 0009B-131352 0009B-131642 0009B-132115" K="$O9 0139-w034 0139-w044 0139-w048 0139-w049 0343-w047 0814-212701"
mkdir -p d0; rm -f d0/admit.tsv d0/boxes.txt; $P admit0.py $O9 0139-w034 0139-w044 0139-w048 0139-w049 0139-w047 0139-w053 0814-212701 0814-222237 0814-040153 0814-083742 0343P-003658 0841-1 0841-2 0841-3; r=$?; echo "ADMIT0 rc $r"; [ $r = 0 ] || exit 1
(cd @MEGA && build/reserved -r @W/d0/boxes.txt | tail -1) ; T=$(awk -F'\t' '$6=="IN" && $9>=.5 && $1 !~ /w047|w053|0841/ {print $1}' d0/admit.tsv); echo "admitted:" $T
sed 's#^B="@W/bank/"; D="@W/d/"#B="@W/bank0/"; D="@W/d0/"#' dbank.py > dbank0.py; $P dbank0.py flat $T || exit 1; $P found0.py keep $K || exit 1
F=; for n in $T; do [ -d bank/F-$n ] && F="$F $n"; done; $P found0.py label $F || exit 1
mkdir -p f; sed 's#^B="@W/bank/"#B="@W/bank0/"#; s#@W/d/admit.tsv#@W/d0/admit.tsv#; s#@W/e#@W/f#g' elist.py > flist.py; $P flist.py || exit 1; grep -c "/bank/[0-9FL]" f/banks.txt
sed 's#e/banks.txt#f/banks.txt#' etrain.sh > ftrain.sh; mkdir -p s1 s1h; date "+QUEUED %H:%M:%S"
$G -e 3600 sh ftrain.sh s1 1 > s1.log 2>&1; r=$?; echo "TRAIN rc $r"; [ $r = 0 ] || exit 1
$P topth.py s1/step-02000.safetensors s1/s1.pth && $P half.py $R s1/s1.pth s1h/s1h.pth || exit 1
$G -e 1800 sh dev0.sh "0139-w047 0139-w053 0841-1 0841-2 0841-3" reader $R s1h s1h/s1h.pth s1 s1/s1.pth > dev0s.log 2>&1; echo "DEV rc $?"; $P dev0.py score reader a2 e1h s1h s1 > dev0s.out 2>&1; echo "M2 rc $?"
for a in s1h s1; do $G -e 1500 sh ev1.sh $a $a/$a.pth 288 > ev-$a.log 2>&1; echo "EV $a rc $?"; $P ev1.py $a > ev-$a.out 2>&1; done; echo S1DONE
