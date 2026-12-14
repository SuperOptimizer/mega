#!/bin/sh
# m3launch.sh GPU [SAMPLES] [G] [M3_ARGS] (forlindesk2): mega M3, the real run, in one command, once the budget is approved.
# GPU: the card type the kernels were precompiled for (scripts/gpus in nwc: rtx5090; a card of >= 30 GB: M3's step needs ~29.5 GB,
# job 132), at the best $/sample by ad5a's comparison. Refuses unless tools/m3warm.sh has precompiled and pushed this exact step
# (mcc, mega main's nwc pin, GPU, 4 GPUs, G, NWC_VRAM): the rented box then pulls the kernels and trains from its first minute.
# 4 GPUs, requeued with the same spec whenever the instance is lost (--resume, -t 0); checkpoints every 2 h to verditelabs/mega-ckpt/m3
# (tools/m3.sh), which a requeued instance resumes from. Defaults: 600000 samples (the first leg), G 16. Prints the job id.
set -eu
GPU=${1:?GPU (rtx5090)} SAMPLES=${2:-600000} G=${3:-16} XA=${4:-} NG=4 MCC=20d5995
case $GPU in rtx5090) NAME="RTX 5090" V=31000M ;; *) echo "m3launch: no precompile description for $GPU" >&2; exit 2 ;; esac
cd "$(dirname "$0")/.." && git fetch -q origin main
S=$(git rev-parse origin/main) PIN=$(git rev-parse origin/main:third_party/nwc | cut -c1-8)
M=/data/mega/m3warm/$MCC-$PIN-$GPU-n$NG-g$G-$V.ok
[ -f "$M" ] || { echo "m3launch: no warm bundle for this step ($M): run  sh tools/m3warm.sh $GPU $NG $G  first" >&2; exit 1; }
exec /data/coordinator/coord submit -w vast -k train -r mega -s "$S" -v MCC=$MCC -g "$NAME" -n $NG -M 30 -R 96 -t 0 --resume -S hf -o mega-lead \
    -e M3_SAMPLES="$SAMPLES" -e M3_G="$G" -e M3_ARGS="$XA" -e NWC_VRAM=$V -e TRAIN_RESUME_URL=verditelabs/mega-ckpt -e M3_NAME=m3 \
    -e WHY_BIG_GPU="M3 SSL step: ~29.5 GB arena (job 132), over 16 GB; kernels precompiled for $GPU x$NG" -- sh tools/m3.sh
