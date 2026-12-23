#!/bin/sh
# the reserved-region checker against hand-made boxes: exit codes and verdicts under the rule (-r) (the default) and strict (-s)
#   sh tests/reserved.sh [build/reserved]
R=${1:-build/reserved}
fail=0
t() {   # t EXPECTED_EXIT FLAGS -- BOX
    want=$1; shift; fl=$1; shift
    echo "$*" | $R $fl - > /dev/null 2>&1; got=$?
    [ $got = $want ] || { echo "FAIL ($got, want $want): $fl $*"; fail=1; }
}
t 0 "" PHerc0125 20250821151825 0 0 0 13893 100 100          # default (the rule): just below the reserved third
t 0 -r PHerc0125 20250821151825 0 0 0 13893 100 100
t 1 -r PHerc0125 20250821151825 13800 0 0 13894 100 100      # one voxel into it
t 1 -s PHerc0125 20250821151825 0 0 0 100 100 100            # strict: none of a Grand-Prize scroll
t 1 "" PHerc0125 20250821151825 13800 0 0 13894 100 100      # default: one voxel into the third
t 1 -r PHerc0125 20261202110721 0 0 0 10 10 10               # another scan of the region: whole
t 1 -r PHerc1203 20260319130212 0 0 0 10 10 10
t 1 -r PHerc0800 29990101000000 0 0 0 10 10 10               # an unknown scan of a Grand-Prize scroll
t 0 "" PHercParis4 20260411134726 0 0 0 256 256 256          # not a Grand-Prize scroll
t 0 "" PHerc0139 20250728140407 15000 0 0 15256 256 256
t 2 "" PHerc0139 20250728140407 10 0 0 5 256 256             # empty box
t 1 -r PHerc0211 20250821151803 9500 3300 2500 9900 3700 2900   # within 256 of a development box
t 0 -r PHerc0211 20250821151803 9600 3300 2500 9900 3700 2900   # beyond it
t 0 -e PHerc0211 20250821151803 8000 3300 2500 9000 3700 2900   # evaluation may read it
t 1 -e PHerc0211 20250821151803 19000 0 0 19100 100 100         # ... not the reserved third
[ $fail = 0 ] && echo "reserved: all checks pass"
exit $fail
