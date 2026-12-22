#!/bin/sh
# bscore.sh REF ARM...: B-RULES' two numbers: held-out PHerc0139 boxes on papyrus (ho.py), w058 hand labels (readlab.py, recto +-1.5, B-am5)
D=@W/b R=@INKQUAL/reserved-eval; export OMP_NUM_THREADS=4; P="nice -n 19 @VENV/bin/python"
sed 's#{D}/ho/{a}/{b}#@W/b/ho/{a}/{b}#' @MEGADATA/rteach/ho.py > $D/ho.py; $P $D/ho.py "$@"; g=
for a in "$@"; do $P -I $D/../cmpraw.py $D/w058/$a $D/w058/p-$a || exit 1; g="$g $a=$D/w058/p-$a"; done
$P $D/../hop.py "$@"
cd $R/sicfull && LAB=../lab1447/w058/w058-label.png $P ../sic/readlab.py $D/w058/read.jpg ../crop1/w058/seg ../crop1/out/w058/v4-full-reverse.png 2900 3860 300 4400 ../sic/vol $g 2>&1 | grep -vi warn
