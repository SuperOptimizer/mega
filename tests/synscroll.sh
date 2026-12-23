#!/bin/sh
# synscroll: three ordinary and three packed scrolls (32 slices of 2048 x 2048) and a folded one; CPU, about 10 minutes, 2 GB in TMPDIR.
#   the same seed gives the same bytes; the turns are in order; no pattern on a fixed grid; the turn line does not show. The two last checks must
#   also FAIL where the fault is: on the old noise, and with the rows at the turn line averaged. The folded scroll is checked for order only
#   sh tests/synscroll.sh [build/synscroll]     J=4 (threads)  PYTHON=python3 (numpy, scipy)
set -u
export SYNSCROLL; SYNSCROLL=$(realpath "${1:-build/synscroll}"); S=$(cd "$(dirname "$0")/../synscroll" && pwd); P=${PYTHON:-python3}; "$P" -c '' 2> /dev/null || P=python
D=$(mktemp -d "${TMPDIR:-/tmp}/synscroll.XXXXXX") || exit 1
trap 'rm -rf "$D"' EXIT
fail=0
make1() {   # NAME KIND SEED [SETTING...]: what the checks read is kept
    n=$1 k=$2 s=$3; shift 3; mkdir "$D/$n"
    sh "$S/make.sh" "$k" "$s" "$D/$n" --nz 32 -j "${J:-4}" "$@" > "$D/$n.log" 2>&1 || { echo "FAIL  $n was not made"; tail -n 3 "$D/$n.log"; exit 1; }
    for f in s.i32 hinge.f32 u.f32 v.f32 depth.f32; do sha256sum < "$D/$n/$f"; done > "$D/$n/rest.sum"; for f in s.i32 hinge.f32 u.f32 v.f32 depth.f32; do rm "$D/$n/$f"; done
}
t() {   # NAME WANT(0: must pass, 1: must fail) COMMAND...
    n=$1 w=$2; shift 2; "$@" > "$D/log" 2>&1; rc=$?
    if [ $rc = "$w" ] && ! grep -q Traceback "$D/log"; then echo "ok    $n"; else echo "FAIL  $n (exit $rc, want $w)"; fail=1; fi; sed 's/^/      /' "$D/log"
}
same() { for f in W.f32 turn.i32 flags.u8 dmg.u8 rest.sum $3; do cmp "$1/$f" "$2/$f" || return 1; done; }
for k in ordinary packed; do for s in 1 2 3; do make1 $k$s $k $s; done; done
make1 again ordinary 1; make1 old ordinary 1 --turnnoise 0; make1 folded folded 1
t "same seed, same bytes" 0 same "$D/ordinary1" "$D/again" ct.u8
t "the old noise changes the grey" 1 cmp -s "$D/ordinary1/ct.u8" "$D/old/ct.u8"
t "and no label" 0 same "$D/ordinary1" "$D/old" ""
t "turns in order" 0 "$P" "$S/order.py" 2048 "$D"/ordinary[123] "$D"/packed[123]
t "turns in order, folded" 0 "$P" "$S/order.py" 2560 "$D/folded"
for k in ordinary packed; do
    t "$k: no pattern on a grid" 0 "$P" "$S/grid.py" 2048 "$D"/$k[123]
    t "$k: the turn line does not show" 0 "$P" "$S/turnline.py" 2048 "$D"/$k[123]
done
t "the grid check sees the old noise" 1 "$P" "$S/grid.py" 2048 "$D/old"
t "the turn line check sees averaged rows" 1 "$P" "$S/turnline.py" --plant 2048 "$D/ordinary1"
[ $fail = 0 ] && echo "synscroll: all passed"
exit $fail
