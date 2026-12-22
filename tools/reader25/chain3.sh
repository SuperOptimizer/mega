#!/bin/sh
# chain2.sh ARM SITE a|b|c [options] (under gpurun): A-am2.txt's arms in one build (mega-t): a 288 px, b 384 px, c turn when needed -> c/ARM-SITE-MODE; ARM reader | a1 | a2 | ...
A=$1 S=$2 m=$3; shift 3; L=@INKQUAL/loss R=@INKQUAL/reserved-eval D=@W; M=$D/models-$A; mkdir -p $M $D/c
K=$D/$A/$A.pth; [ $A = reader ] && K=@MODELS/reader-v4/reader-v4.pth
ln -sfn @INKQUAL/wsm3/wsm3-enc.pt.zst $M/wsm3-enc.pt.zst; ln -sfn $K $M/reader-v4.pth
case $m in a) set -- --turn 0 "$@";; b) set -- --turn 0 --rtile 384 "$@";; c) set -- --turn 1 --turn-from 30,.05 "$@";; esac
case $S in 0358) v=$L/vol u=$L/l4/umb.json x=9.362 l=$L/l4/crops.txt;; w058) v=$R/sicfull/vol u=3360,3830 x=8.64 l=$L/l4/w192.txt;; 0211) v=$D/c/vol211 u=3730,3430 x=9.362 l=$L/l4/s168.txt;; esac
MODELS=$M VOXEL=$x exec sh $D/mega-3b/sheetink.sh $v $D/c/$A-$S-$m${TAG:-} $u --only $l --split 1 "$@"
