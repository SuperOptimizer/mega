#!/bin/sh
cd @W || exit 1; date "+GPUSTART %H:%M:%S"; exec nwc4/build/examples/cropread train @MODELS/reader-v4/reader-v4.pth g/banks.txt $1 --steps 2000 --batch 8 --lr 3e-5 --seed $2 --nval 0 --every 2000 --sharp 1.5
