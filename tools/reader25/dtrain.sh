#!/bin/sh
# dtrain.sh OUT SEED LIST (under gpurun; a script, so gpurun makes no dry run: cropread does not stop after one)
cd @W || exit 1; mkdir -p $1; exec @SSLINK/nwc/build/examples/cropread train @MODELS/reader-v4/reader-v4.pth $3 $1 --steps 4000 --batch 8 --seed $2 --nval 0 --every 4000
