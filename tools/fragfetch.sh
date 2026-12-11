#!/bin/sh
# fragfetch.sh DST: fragments 5 and 6 for mega's validation harness (validation only, never trained on), from dl.ash2txt.org:
# each fragment's 7.91 um scan (zarr level 0, u16 blosc) and, from its 3.24 um scan's surface_processing, the surface map
# (result.ppm: xyz + normal per label pixel, 3.24 um voxels), inklabels.png, mask.png, ir.png, and the 3.24 -> 7.91 affine.
set -eu
D=$1
U=https://dl.ash2txt.org/fragments
get() { [ -s "$2" ] || curl -sfL --retry 3 -o "$2" "$1"; }
for f in "5 Frag5/PHerc1667Cr1Fr3.volpkg PHerc1667Cr01Fr03_70keV_3.24um 70keV_7.91um_.zarr 20231121133215-to-20231130111236" \
         "6 Frag6/PHerc51Cr4Fr8.volpkg PHerc0051Cr04Fr08_53keV_3.24um 53keV_7.91um_.zarr 20231121152933-to-20231130112027"; do
    set -- $f
    n=$1 V=$U/$2 sp=$3 z=$4 tf=$5
    o=$D/frag$n
    mkdir -p "$o/vol79.zarr"
    for x in result.ppm inklabels.png mask.png ir.png; do get "$V/working/$sp/surface_processing/$x" "$o/$x"; done
    get "$V/transforms/$tf.json" "$o/affine.json"
    get "$V/volumes_zarr/$z/0/.zarray" "$o/vol79.zarr/.zarray"
    python3 -c "
import json, math
a = json.load(open('$o/vol79.zarr/.zarray')); s, c = a['shape'], a['chunks']
for i in range(math.ceil(s[0] / c[0])):
    for j in range(math.ceil(s[1] / c[1])):
        for k in range(math.ceil(s[2] / c[2])): print(f'{i}/{j}/{k}')" > "$o/chunks.txt"
    while read -r k; do [ -s "$o/vol79.zarr/$k" ] || echo "$k"; done < "$o/chunks.txt" | while read -r k; do mkdir -p "$o/vol79.zarr/${k%/*}"; echo "$k"; done |
        xargs -P 16 -I{} sh -c "curl -sfL --retry 3 -o '$o/vol79.zarr/{}' '$V/volumes_zarr/$z/0/{}' || rm -f '$o/vol79.zarr/{}'"
    echo "frag$n: $(du -sh "$o" | cut -f1)"
done
