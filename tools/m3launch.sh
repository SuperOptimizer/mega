#!/bin/sh
# m3launch.sh GPU [SAMPLES] [G] [M3_ARGS] (forlindesk2): mega M3, the real run, in one command, once the budget is approved.
# GPU: the card type the kernels were precompiled for (scripts/gpus in nwc: rtx5090; a card of >= 30 GB: M3's step needs ~29.5 GB,
# job 132), at the best $/sample by ad5a's comparison. The kernels compile on the instance (the coordinator makes that
# fast); a desk-precompiled cache of the step (tools/m3warm.sh) can ride along once the coordinator ships one (M3_SHIP).
# 4 GPUs, requeued with the same spec whenever the instance is lost (--resume, -t 0); checkpoints every 2 h to verditelabs/mega-ckpt/m3
# (tools/m3.sh), which a requeued instance resumes from. Defaults: 600000 samples (the first leg), G 8 with the
# G8 recipe (lr and min-lr / sqrt 2, teacher momentum 0.996995, warmup 2000): at equal samples g8c (job 246) beat g16c on total, DINO
# and iBOT loss with the same prototype usage, at about the same $/sample; Sinkhorn (g16sk) and --dino-reinit-last (g16r) were not better.
# Prints the job id.
set -eu
# Held (user, 2026-12-14): no M3 until 8-/4-bit steps beat bf16 at quality (a1c5 bsgemm, a7da's accepted low-bit setting);
# then M3 runs G8c in that precision. Set M3_GO=1 (and the low-bit env) only then.
[ "${M3_GO:-0}" = 1 ] || { echo "m3launch: held until fast low-bit training is accepted (M3_GO=1)" >&2; exit 3; }
GPU=${1:?GPU (rtx5090)} SAMPLES=${2:-600000} G=${3:-8} XA=${4:---lr 7.0711e-6 --min-lr 7.0711e-7 --mom0 0.996995 --mom1 0.996995 --warmup 2000} NG=4 MCC=5956969
case $GPU in rtx5090) NAME="RTX 5090" V=31000M ;; *) echo "m3launch: no precompile description for $GPU" >&2; exit 2 ;; esac
cd "$(dirname "$0")/.." && git fetch -q origin main
S=$(git rev-parse origin/main) PIN=$(git rev-parse origin/main:third_party/nwc | cut -c1-8)
M=/data/mega/m3warm/$MCC-$PIN-$GPU-n$NG-g$G-$V.tar.zst
# (no gate for now (ad5a, 2026-12-13): the kernels compile on the instance, fast; tools/m3warm.sh's desk-precompiled first-step cache
# rides along only once the coordinator ships it (no general ship flag yet; the user allows a few MB to tens of MB), via M3_SHIP)
[ -s "$M" ] || echo "m3launch: (no desk-precompiled cache $M: the instance compiles every kernel)" >&2
SHIP=${M3_SHIP:-}
# shellcheck disable=SC2086
exec /data/coordinator/coord submit $SHIP -w vast -k train -r mega -s "$S" -v MCC=$MCC -g "$NAME" -n $NG -M 30 -R 96 -t 0 --resume -S hf -o mega-lead \
    --why "M3 SSL step: ~29.5 GB arena (job 132), over 16 GB" \
    -e M3_SAMPLES="$SAMPLES" -e M3_G="$G" -e M3_ARGS="$XA" -e NWC_VRAM=$V -e TRAIN_RESUME_URL=verditelabs/mega-ckpt -e M3_NAME=m3 \
    -e WHY_BIG_GPU="M3 SSL step: ~29.5 GB arena (job 132), over 16 GB; kernels precompiled for $GPU x$NG" -- sh tools/m3.sh
