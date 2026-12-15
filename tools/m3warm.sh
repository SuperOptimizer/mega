#!/bin/sh
# m3warm.sh GPU NGPU G [VRAM] (forlindesk2, from a mega checkout): M3's kernels precompiled on this machine's CPU for the exact step
# the rented box will run, and pushed to Hugging Face before anything is rented, so the GPU's first minutes are training: megadv
# built here from mega main's nwc pin with M3's mcc (MCC, 20d5995), then nwc's scripts/precompile.sh runs `megadv train` dry
# (MCUDA_DRY, as GPU x NGPU: scripts/gpus/GPU.dev; NWC_DEVICES=NGPU; global batch G; NWC_VRAM=VRAM, default the card's less 1 GB)
# into a cache of its own, then packs it as /data/mega/m3warm/MCC-NWCPIN-GPU-nNGPU-gG-VRAM.tar.zst (zstd -19 --long): the small
# desk-built cache the coordinator ships straight to the instance (no Hugging Face: the user, 2026-12-13), the fallback to
# compiling there. tools/m3launch.sh requires it.
set -eu
GPU=$1 NG=$2 G=$3 MCC=${MCC:-5956969}
case $GPU in rtx5090) V=${4:-31000M} ;; rtx5060ti) V=${4:-15104M} ;; *) V=${4:?VRAM for $GPU} ;; esac
cd "$(dirname "$0")/.."
git fetch -q origin main   # (the pin read from origin/main: this checkout is left as it is)
PIN=$(git rev-parse origin/main:third_party/nwc | cut -c1-8)
W=/data/mega/m3warm/nwc-$PIN; mkdir -p /data/mega/m3warm
if [ ! -x "$W/build/examples/megadv" ] || [ "$(cat "$W/.mcc" 2>/dev/null)" != "$MCC" ]; then   # (megadv as the instance builds it)
    rm -rf "$W" && git clone -q https://github.com/SuperOptimizer/nwc "$W" && git -C "$W" checkout -q "$PIN"
    nice make -s -C "$W" -j8 MCC="$HOME/.local/mcc-$MCC/mcc" build/examples/megadv && echo "$MCC" > "$W/.mcc"
fi
INIT=/data/mega/wsm2/wsm2-enc.pt.zst   # (M3_BASE as tools/m3.sh: wsm2 default, its megadv options on; dg8 the dinovol_8um teacher)
if [ "${M3_BASE:-wsm2}" = dg8 ]; then INIT=/data/mega/hf/dinovol_8um_ps192_102126/teacher_step_640000.pt
else export MEGADV_QKNORM=1 MEGADV_ZEROPAD=1 MEGADV_NORM=zscore MEGADV_NEW_OK=${MEGADV_NEW_OK:+$MEGADV_NEW_OK,}dino_head,ibot_head; fi
K=$MCC-$PIN-$GPU-n$NG-g$G-$V-${M3_BASE:-wsm2} M=/data/mega/m3warm/$K.tar.zst C=/data/mega/m3warm/cache-$K
# (NWC_ACT bf16 as megadv train sets it; random batches - the same graph as the feed's; 2 steps: the first step's and the steady
# step's programs, the optimiser's and the EMA's included; checkpoints off)
cd "$W"
NWC_MCC="$HOME/.local/mcc-$MCC/mcc" NWC_DEVICES=$NG NWC_CKPT_DIR=$(mktemp -d) \
    sh scripts/precompile.sh -G "$GPU" -n "$NG" -m "$MCC" -V "$V" -j 8 -c "$C" -- build/examples/megadv train "$INIT" --global "$G" --steps 2 --ckpt-min 9999
tar -C "$C" --exclude='./.*' -cf - . | zstd -q -19 -T8 --long=27 -o "$M.part" && mv "$M.part" "$M"
echo "m3warm: $M, $(($(wc -c < "$M") / 1000000)) MB ($(find "$C" -type f ! -name '.*' | wc -l) files)"
