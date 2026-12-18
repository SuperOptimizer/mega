#!/bin/sh
# losovast.sh ITEMS TAG [FOLD...]: tools/loso.sh's folds on vast instances (coordinator 2026-12-17: gpu1 is for training and the
# deciding val; LOSO folds go to vast, 5060 Ti, up to 3 at a time), one coord perf job a fold (tools/losojob.sh). The data comes from HF
# packs (tools/losopack.sh: run it first for ITEMS' new arrays); the token goes only as the coord secret hf (ssh stdin, mode 600).
# PAR: folds at a time (default 3). FTENV: the ft precision env on the instance (tools/losojob.sh; Q3 the default). Scores appended to /data/mega/loso/TAG.txt as loso.sh's; ends "LOSO TAG DONE". Needs the mega commit with tools/losojob.sh pushed.
set -u
I=$1 TAG=$2; shift 2; FOLDS=${*:-F1667 FP4 F0139 H1667}
V=/data/mega/loso/vast R=/data/mega/loso SHA=${SHA:-}
[ -n "$SHA" ] || { echo "losovast: SHA= the pushed mega commit"; exit 2; }
# (coord needs the full id: an abbreviated one does not fetch - jobs 756/757)
case $SHA in ????????????????????????????????????????) ;; *) git -C /data/mega/mega-dev fetch -q origin && SHA=$(git -C /data/mega/mega-dev rev-parse "$SHA^{commit}") || exit 2 ;; esac
run() {
  F=$1 W=$V/$TAG-$1; mkdir -p $W; cd $W || return
  sed 's#\t/data/mega/#\t#g' $I > items.rel.tsv; cp $V/packs.txt packs.txt
  id=$(COORD_OWNER=mega /data/coordinator/coord submit -w vast -k perf -r mega -s $SHA -v MCC=4439ef4 -S hf --disk 90 -t 7200 \
       -e FOLD=$F -e TAG=$TAG -e "FTENV=${FTENV:-}" -e NWC_TUNE=cached -e NWC_SEARCH=cached -f items.rel.tsv -f packs.txt -F r.tgz -- sh tools/losojob.sh | tail -1)
  echo "losovast: $TAG-$F job $id"
  /data/coordinator/coord wait -f $id > log 2>&1
  grep -E "^$TAG-$F (w029-ink9|p4h|dense|ink9-0814) " log | tee -a $R/$TAG.txt
  grep -q "LOSOJOB DONE" log || echo "losovast: $TAG-$F job $id failed: $(tail -3 log | tr '\n' ' ')"
}
n=0; for F in $FOLDS; do run $F & n=$((n + 1)); [ $((n % ${PAR:-3})) -eq 0 ] && wait; sleep 5; done; wait
echo "LOSO $TAG DONE"
