#!/bin/sh
# memtab.sh: what mega ft and mega infer hold at their peak (NWC_MEM_REPORT=2) at today's window and larger, with and
# without NWC_STORE_BF16=100, NWC_VRAM=15000M (a 16 GB card, 15 GB budget). One gpurun hold for all arms:
#   sh third_party/nwc/scripts/gpurun.sh -g mega -e 7200 sh tools/memtab.sh
# Env: SIDES (ft crops: multiples of 64), SBS (NWC_STORE_BF16 values, 0 off), TILES (infer), MEMMAX (the host scope: a crop
# that offloads needs ~74 GB at 320 - mind the desk's other jobs), L2=1 (logs to memtab-cf8), MCCP (the mcc).
# Results 2026-12-15 (5060 Ti): ft 192 10.1 GB with STORE_BF16=100 (0.93 s/step), 256 13.7 GB (1.96), 320 only by offloading
# ~30 GB/step (74 GB RSS, 6.5), 384 does not fit (18.6 GB: the stem norm backward's 5 full-res buffers); infer 256 4.4 GB,
# 384 14.7 GB, 512 does not fit.
cd "$(dirname "$0")/.." || exit 1   # (a mega checkout on forlindesk2 with build/mega)
export MCUDA_DRIVER=libcuda NWC_TUNE=cached NWC_SEARCH=cached NWC_MCC=${MCCP:-$HOME/.local/mcc-e65fb69/mcc} NWC_CACHE=/data/nwc-warm NWC_VRAM=15000M NWC_MEM_REPORT=2
C=/data/mega/hf/ink_3d_dino_guided/ckpt_78k_fullsup.pth L=/data/mega/dl/memtab${L2:+-cf8}
mkdir -p $L
for s in ${SIDES:-192 256 320 384}; do for sb in ${SBS:-0 100}; do
  n=ft-s$s-sb$sb; o=$L/$n; [ -d $o ] && for f in $o/ft-*.nwc; do [ -f "$f" ] && rm -f "$f"; done; mkdir -p $o
  t0=$(date +%s)
  if [ $sb = 0 ]; then e="env -u NWC_STORE_BF16"; else e="env NWC_STORE_BF16=$sb"; fi
  $e systemd-run --user --scope -q -p MemoryMax=${MEMMAX:-48G} /usr/bin/time -f "host maxrss %M KB" build/mega ft $C /data/mega/ft/items-frag.tsv $o --side $s --steps 20000 --warmup 500 --lr 3e-5 --min-lr 1e-6 --aug-int 0.8 --until 12 --ckpt-min 100000 > $L/$n.log 2>&1
  echo "$n: rc $? $(($(date +%s) - t0)) s"
done; done
for t in ${TILES:-256 384 512}; do
  n=inf-t$t; mkdir -p $L/$n; t0=$(date +%s)
  systemd-run --user --scope -q -p MemoryMax=48G build/mega infer $C /data/mega/frag/frag6/vol9.zarr $L/$n --tile $t --box 0 0 0 1024 716 1024 > $L/$n.log 2>&1
  echo "$n: rc $? $(($(date +%s) - t0)) s"
done
