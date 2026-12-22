#!/bin/sh
# teach0.sh (under gpurun): teach.sh on bank0: reader-v4's own map of every surface cut from the originals, both orders -> bank0/NAME/flat.bin (vol.u8 kept: dev0 reads it)
cd @W || exit 1; X=nwc/build/examples
for d in bank0/*/; do d=${d%/}; [ -s $d/done ] && [ ! -s $d/packed ] || continue; set -- $(cat $d/dims.txt)
$X/inksdk run ink_9um@reader-v4 --models @MODELS --vol $d/vol.u8 $1 $2 $3 --dir b --float --out $d < /dev/null 2>&1 | grep -E "tiles in|rror" | tail -1
$X/cropread pack $d $d/vol.u8 $1 $2 $3 $d/mask.u8 $d/forward.f32 $d/reverse.f32 && echo ok > $d/packed; done; echo TEACH0DONE
