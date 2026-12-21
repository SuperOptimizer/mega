#!/bin/sh
# mega wsm --list on the CPU, no net run (a box of zeros: every tile is empty): a list on the box's tile grid is taken whole; one tile off it,
# or past an axis's 256 origins, and nothing is run, the message naming the first such tile and how many there are.
#   sh tests/wsmlist.sh [build/mega]
set -u
M=$(realpath "${1:-build/mega}")
export MCUDA_BACKEND=cpu
D=$(mktemp -d "${TMPDIR:-/tmp}/megawsmlist.XXXXXX") || exit 1
trap 'rm -rf "$D"' EXIT
mkdir "$D/v" && echo '{"zarr_format": 2, "shape": [40000, 384, 384], "chunks": [128, 128, 128], "dtype": "|u1", "compressor": null, "fill_value": 0, "order": "C", "filters": null, "dimension_separator": "/"}' > "$D/v/.zarray"
fail=0
t() {   # t NAME WANT_EXIT WANT_TEXT NZ LIST [OPTION...]: LIST's tiles are split by commas; - no list
    n=$1 w=$2 x=$3 nz=$4 l=$5; shift 5; rm -rf "$D/o"
    [ "$l" = - ] || { printf '%s\n' "$l" | tr ',' '\n' > "$D/l"; set -- --list "$D/l" "$@"; }
    "$M" wsm none "$D/v" "$nz" 384 384 "$D/o" "$@" > "$D/log" 2>&1; rc=$?
    if [ $rc = "$w" ] && grep -q -- "$x" "$D/log" && { [ "$w" = 0 ] || [ ! -e "$D/o" ]; }; then echo "ok    $n"; else echo "FAIL  $n (exit $rc, want $w)"; tail -n 3 "$D/log"; fail=1; fi
}
t "on the grid: every tile looked at" 0 "0 tiles run, 0 kept, 3 empty" 384 "0 0 0,96 192 0,192 96 192" --overlap 96
t "the last tile flush with the box's end" 0 "2 empty" 400 "192 0 0,208 0 0" --overlap 96
t "two of four off the grid" 2 "2 of 4 tiles .* the first 96 72 0:" 384 "0 0 0,192 0 100,96 72 0,96 96 0" --overlap 96
t "past 256 origins" 2 "1 of 2 tiles .* the first 24576 0 0:" 40000 "0 0 0,24576 0 0" --overlap 96
t "a box too long, no list" 2 "more than 256 tiles along axis 0" 40000 - --overlap 96
[ $fail = 0 ] && echo "wsmlist: all checks pass"
exit $fail
