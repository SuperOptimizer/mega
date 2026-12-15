#!/bin/sh
# m3launch.sh [N] [SAMPLES] [G] [M3_ARGS] (forlindesk2): mega M3, the real run, in one command, once the user's condition is met.
# Card: the RTX 5060 Ti 16 GB (the user's default for rented jobs; 5090s are not used). M3's step fits one since a1c5's wf/mem
# (nwc): MEGADV_CROPS=2 (the step as two exact per-crop programs, the teacher once a step) at NWC_VRAM=15000M, a 12.55 GB arena,
# ~4.36 s a step in bf16, ~4.14 s with NWC_CONV_FP8=1 (M3_LOWBIT=1 below; only once a7da's low-bit setting is accepted).
# MEGADV_CROPS=2 needs one device per process, so a run is N single-GPU instances (N, default 1). N > 1: DiLoCo-style rounds
# (tools/m3.sh with M3_H, default 100 local steps a round; tools/m3merge.sh on this desk merges each round: started here), each
# worker's schedule M3_STEPS = SAMPLES / (N G). Requeued with the same spec whenever the instance is lost (--resume,
# -t 0); checkpoints every 2 h to verditelabs/mega-ckpt/m3 (tools/m3.sh), which a requeued instance resumes from.
# Defaults: 600000 samples (the first leg), G 8 with the G8 recipe (lr and min-lr / sqrt 2, teacher momentum 0.996995, warmup 2000):
# at equal samples g8c (job 246) beat g16c on total, DINO and iBOT loss with the same prototype usage; Sinkhorn (g16sk) and
# --dino-reinit-last (g16r) were not better. Prints the job id.
set -eu
# Held (user, 2026-12-14): no M3 until 8-/4-bit steps beat bf16 at quality (a1c5 bsgemm, a7da's accepted low-bit setting);
# then M3 runs G8c in that precision. Set M3_GO=1 (and M3_LOWBIT=1 or the accepted env) only then.
[ "${M3_GO:-0}" = 1 ] || [ "${M3_NAME:-m3}" != m3 ] || { echo "m3launch: held until fast low-bit training is accepted (M3_GO=1)" >&2; exit 3; }
N=${1:-1} SAMPLES=${2:-600000} G=${3:-8} XA=${4:---lr 7.0711e-6 --min-lr 7.0711e-7 --mom0 0.996995 --mom1 0.996995 --warmup 2000} MCC=${M3_MCC:-e65fb69}
REF=${M3_REF:-main}   # (a pushed mega branch for a trial run, e.g. wf/m3d)
cd "$(dirname "$0")/.." && git fetch -q origin "$REF"
S=$(git rev-parse FETCH_HEAD) PIN=$(git rev-parse FETCH_HEAD:third_party/nwc)
# (the pinned nwc must have wf/mem's MEGADV_CROPS: without it the step needs ~29.5 GB)
git -C third_party/nwc fetch -q origin 2>/dev/null || true
git -C third_party/nwc grep -q MEGADV_CROPS "$PIN" -- examples/megadv.c ||
    { echo "m3launch: mega's nwc pin $PIN has no MEGADV_CROPS (a1c5's wf/mem): bump the pin first" >&2; exit 2; }
[ "$N" = 1 ] || git -C third_party/nwc grep -q '"--until"' "$PIN" -- examples/megadv.c ||
    { echo "m3launch: mega's nwc pin $PIN has no megadv --until (multi-instance rounds): bump the pin first" >&2; exit 2; }
LB=""; [ "${M3_LOWBIT:-0}" = 1 ] && LB="-e NWC_CONV_FP8=1"
for kv in ${M3_ENV:-}; do LB="$LB -e $kv"; done   # (M3_ENV="VAR=V ...": more env, e.g. a workaround; logged in the job spec)
NAME=${M3_NAME:-m3} H=${M3_H:-100}
DL=""; [ "$N" -gt 1 ] && DL="-e M3_H=$H -e M3_STEPS=$((SAMPLES / (N * G)))"
for i in $(seq 1 "$N"); do
    # shellcheck disable=SC2086
    /data/coordinator/coord submit -w vast -k train -r mega -s "$S" -v MCC=$MCC -g "RTX 5060 Ti" -n 1 -M 15 -R 48 -t 0 --resume -S hf -o mega-lead \
        -e M3_SAMPLES="$SAMPLES" -e M3_G="$G" -e M3_ARGS="$XA" -e NWC_VRAM=15000M -e MEGADV_CROPS=2 -e MEGADV_VERBOSE=1 $LB $DL \
        -e TRAIN_RESUME_URL=verditelabs/mega-ckpt -e M3_NAME="$NAME" -- sh tools/m3.sh
done
if [ "$N" -gt 1 ]; then
    mkdir -p /data/mega/m3merge
    setsid sh tools/m3merge.sh "$NAME" "$N" > /data/mega/m3merge/$NAME.log 2>&1 < /dev/null &
    echo "m3launch: $N workers; the merger: pid $!, log /data/mega/m3merge/$NAME.log"
fi
