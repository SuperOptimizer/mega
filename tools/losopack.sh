#!/bin/sh
# losopack.sh PACK ITEMS...: the data a LOSO fold on a vast instance reads (tools/losojob.sh), as a tar stream of paths relative to
# /data/mega, zstd -1, in 1900 MB parts, to the private HF dataset verditelabs/mega-data mega/loso/PACK/partNN (tools/hfput.sh: niced,
# 40 MB/s; each part deleted after its upload). The arrays of ITEMS' items, the two bases (a4deg-s8, wsm2), the tests (p4h b0-b3,
# ink9 w029 and 0814 vol9, every dense segitems box of the three scrolls) and their scorer files (tools/losobins.py -> loso/bins).
# Paths an earlier pack has (/data/mega/loso/vast/packed.txt) are left out: a later candidate's pack holds only its new items.
# Appends "mega/loso/PACK NPARTS" to /data/mega/loso/vast/packs.txt when every part is up.
set -eu
P=$1; shift; D=/data/mega V=/data/mega/loso/vast; W=$V/pack-$P; mkdir -p $W; cd $D
touch $V/packed.txt
{ for I in "$@"; do awk -F'\t' '!/^#/{for(i=2;i<=4;i++) if($i!="-" && $i!="") print $i}' "$I"; done | sed 's#^/data/mega/##'
  echo ft/m4a4deg-s8/eval-3000.nwc; echo wsm2/wsm2-enc.pt.zst; echo loso/bins
  for b in b0 b1 b2 b3; do echo p4h/$b/vol9.zarr; done
  for b in ink9/pherc1667-w029-b* ink9/pherc0814-46527; do [ -f $b/surf.npz ] && echo $b/vol9.zarr; done
  ls loso/bins/box | sed 's#\.bin$##; s#^#seg9/#; s#$#/vol9.zarr#'
} | sort -u | grep -vxF -f $V/packed.txt > $W/list.txt || true
[ -s $W/list.txt ] || { echo "losopack $P: nothing new"; exit 0; }
while read -r p; do [ -e "$p" ] || { echo "losopack $P: missing $p"; exit 1; }; done < $W/list.txt
echo "losopack $P: $(wc -l < $W/list.txt) paths, $(tr '\n' '\0' < $W/list.txt | du -scm --apparent-size --files0-from=- | tail -1 | cut -f1) MB"
nice -n 19 tar cf - -T $W/list.txt | nice -n 19 zstd -1 -T4 -q | split -b 1900M -d -a 2 - $W/part
umask 077; printf 'Authorization: Bearer %s\n' "$(cat ~/huggingface)" > $W/.hdr
n=0; for f in $(ls $W | grep '^part'); do
  ok=; for t in 1 2 3 4 5; do HF_HDR=$W/.hdr nice -n 19 sh /data/mega/dl/mega-wsm/tools/hfput.sh $W/$f mega/loso/$P/$f && { ok=1; break; }; sleep 60; done
  [ -n "$ok" ] || { rm -f $W/.hdr; echo "losopack $P: upload $f failed"; exit 1; }   # (HF's commit call fails now and then: p1 part10)
  rm -f $W/$f; n=$((n + 1)); done
rm -f $W/.hdr
cat $W/list.txt >> $V/packed.txt; echo "mega/loso/$P $n" >> $V/packs.txt; echo "losopack $P: $n parts up"
