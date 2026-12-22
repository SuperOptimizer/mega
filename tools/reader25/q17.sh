#!/bin/sh
# q17.sh: idea D run 2 (E-RULES.txt): labels of the newly admitted surfaces, the mix, training, the half average, M1 and M2
cd @W || exit 1; renice -n 19 $$ > /dev/null
export GPURUN_OWNER=mega NWC_CACHE=@W/cache NWC_TUNE=0 NWC_SEARCH=0 OMP_NUM_THREADS=4; G="sh nwc/scripts/gpurun.sh -g 1"; P=@VENV/bin/python R=@MODELS/reader-v4/reader-v4.pth
until grep -q "^ADMIT2 rc" q16.log; do sleep 3; done; grep -q "^ADMIT2 rc 0" q16.log || exit 1
for n in $(awk -F'\t' '$6=="IN" && $9>=.5 {print $1}' d/admit.tsv | grep -E "^(0343P|0814)" | sort -u); do $P dbank.py flat $n || exit 1; done
$P elist.py || exit 1; mkdir -p e1; date "+QUEUED %H:%M:%S"
cat > etrain.sh <<'Y'
#!/bin/sh
cd @W || exit 1; date "+GPUSTART %H:%M:%S"; exec @SSLINK/nwc/build/examples/cropread train @MODELS/reader-v4/reader-v4.pth e/banks.txt $1 --steps 2000 --batch 8 --lr 3e-5 --seed $2 --nval 0 --every 2000
Y
$G -e 3600 sh etrain.sh e1 1 > e1.log 2>&1; r=$?; echo "TRAIN rc $r"; [ $r = 0 ] || exit 1
$P topth.py e1/step-02000.safetensors e1/e1.pth && mkdir -p e1h && $P half.py $R e1/e1.pth e1h/e1h.pth || exit 1
$G -e 1800 sh dev.sh e1h e1h/e1h.pth e1 e1/e1.pth > deve.log 2>&1; echo "DEV rc $?"
for a in e1h e1; do $G -e 1500 sh ev1.sh $a $a/$a.pth 288 > ev-$a.log 2>&1; echo "EV $a rc $?"; $P ev1.py $a > ev-$a.out 2>&1; done
$P dev.py score reader a2 e1h e1 > deve.out 2>&1; echo "ESCORE rc $?"
