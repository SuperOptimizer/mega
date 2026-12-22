#!/bin/sh
# dev.sh NAME CKPT.pth [NAME CKPT ...] (under gpurun): the held-out surfaces, flat, 288 px, order r -> d/ev/NAME/
cd @W || exit 1
while [ $# -gt 1 ]; do o=d/ev/$1 K=$2; shift 2; mkdir -p $o/t
while read -r n d h w; do [ -s $o/$n.f32 ] && continue; nwc/build/examples/inksdk run ink_9um@reader-v4 --ckpt $K --tile 288 --vol d/ev/$n.u8 $d $h $w --dir r --float --out $o/t < /dev/null 2>&1 | tail -1; mv $o/t/reverse.f32 $o/$n.f32 || exit 1; done < d/ev/list.txt; done; echo DEVDONE
