#!/bin/sh
# dev0.sh SURFACES NAME CKPT [NAME CKPT ...] (under gpurun): dev.sh on the surfaces cut from the original scans (bank0) -> d/ev0/NAME/SURF.f32
cd @W || exit 1; L=$1; shift
while [ $# -gt 1 ]; do o=d/ev0/$1 K=$2; shift 2; mkdir -p $o/t
for n in $L; do [ -s $o/$n.f32 ] && continue; nwc/build/examples/inksdk run ink_9um@reader-v4 --ckpt $K --tile 288 --vol bank0/$n/vol.u8 $(cat bank0/$n/dims.txt) --dir r --float --out $o/t < /dev/null 2>&1 | tail -1; mv $o/t/reverse.f32 $o/$n.f32 || exit 1; done; done; echo DEV0DONE
