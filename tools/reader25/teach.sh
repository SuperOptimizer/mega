#!/bin/sh
# teach.sh: reader-v4's own map of every flat bank, both layer orders -> bank/NAME/flat.bin (under gpurun: one call for all)
cd @W || exit 1
X=nwc/build/examples
for d in bank/*/; do n=$(basename $d); [ -s $d/dims.txt ] && [ ! -s $d/packed ] || continue
    set -- $(cat $d/dims.txt)
    $X/inksdk run ink_9um@reader-v4 --models @MODELS --vol $d/vol.u8 $1 $2 $3 --dir b --float --out $d 2>&1 | grep -E "tiles in|rror" | tail -1
    [ "${MCUDA_DRY:-0}" = 1 ] && exit 0
    $X/cropread pack $d $d/vol.u8 $1 $2 $3 $d/mask.u8 $d/forward.f32 $d/reverse.f32 && echo ok > $d/packed && rm -f $d/vol.u8 $d/mean.f32 $d/valid.u8
done
echo TEACHDONE
