#!/bin/sh
# bft.sh OUT STEPS SEED [mega ft options] (under gpurun): idea B's training, ink #12's recipe with the item list items-rh.tsv
O=@W/b/ft/$1 n=$2 s=$3; shift 3; mkdir -p $O; cd @W/mega-b || exit 1
export MCUDA_DRIVER=libcuda NWC_STORE_BF16=100 MEGA_CTPRIOR=0 MEGA_BASE=dg MEGA_BASE_SRC=base:dg NWC_MASTER_BF16=1 NWC_ADAMW8=1 NWC_CONV_FP8=1 NWC_PREC_SET=@W/mega-b/data/prec-ft-88888.set
exec build/mega ft @MEGADATA/ft/m4a4deg-s8/eval-3000.nwc @W/b/items-b.tsv $O --side 192 --steps $n --warmup 300 --lr 3e-5 --min-lr 1e-6 --aug-int 0.8 --aug-deg 0.5 --ckpt-min 30 --seed $s --keep @W/b/keep "$@"
