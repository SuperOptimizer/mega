#!/bin/sh
# flat0139.sh NAME CKPT (under gpurun): w047's flipped read of a reader -> d/ev0/NAME/0139-w047-f.f32 (the right order is dev0.sh's), for ink #7's flatshow
cd @W || exit 1; o=d/ev0/$1; mkdir -p $o/t; nwc/build/examples/inksdk run ink_9um@reader-v4 --ckpt $2 --tile 288 --vol bank0/0139-w047/vol.u8 $(cat bank0/0139-w047/dims.txt) --dir f --float --out $o/t < /dev/null 2>&1 | tail -1; [ "${MCUDA_DRY:-0}" = 1 ] || mv $o/t/forward.f32 $o/0139-w047-f.f32
