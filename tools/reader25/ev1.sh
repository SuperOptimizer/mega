#!/bin/sh
# ev1.sh NAME CKPT.pth TILE: the tile-level reads of one reader (under gpurun): frag6 in crops and flat, PHerc0358's found sheets both layer orders -> ev/NAME/
cd @W || exit 1
N=$1 K=$2 T=$3 X="nwc/build/examples/inksdk run ink_9um@reader-v4 --ckpt $2"; O=ev/$N; mkdir -p $O/t
q() { grep -E "crops of|tiles in|rror|annot" | tail -1; }
while read -r t d h w; do
    $X --tile $T --vol ev/f6/${t}_$d.u8 17 $h $w --dir r --float --crop 264 --cstride 132 --cfill m --out $O/t | q; [ "${MCUDA_DRY:-0}" = 1 ] && break; mv $O/t/reverse.f32 $O/f6-${t}_$d.f32
done < ev/f6/list.txt
set -- $(sed -n 2p ev/f6/list.txt); $X --vol ev/f6/0_0.u8 17 $3 $4 --dir r --float --out $O/t | q; [ "${MCUDA_DRY:-0}" = 1 ] || mv $O/t/reverse.f32 $O/f6-flat.f32
for s in siteB h87 h91; do n=$(wc -l < ev/s4/$s.n)
    for d in r f; do $X --tile $T --vol ev/s4/$s.u8 17 $((n * 264)) 264 --dir $d --float --crop 264 --cstride 264 --cfill m --out $O/t | q
        [ "${MCUDA_DRY:-0}" = 1 ] && exit 0; mv $O/t/*.f32 $O/s4-$s-$d.f32; done; done
echo EV1DONE $N
