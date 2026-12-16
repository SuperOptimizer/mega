#!/bin/sh
# l0fetch.sh CHUNKS.txt CACHEDIR: the level-0 128^3 chunks of PHerc1667 20251217075048 from the public S3 (zarr v2, raw u8), each kept as
# CACHEDIR/ink/CZ.CY.CX.u8.zst (zstd -3); absent keys (all-zero chunks) skipped; CACHEDIR/ink/index.txt rebuilt from what is there.
# Run only after build/reserved -r passed on the chunks box.
B=https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/0
mkdir -p "$2/ink"
awk -v d="$2/ink" -v b="$B" "{f=d\"/\"\$1\".\"\$2\".\"\$3\".u8.zst\"; print f, b\"/\"\$1\"/\"\$2\"/\"\$3}" "$1" | while read f u; do [ -s "$f" ] || echo "$f $u"; done |
  xargs -P 16 -n 2 sh -c "curl -sf --retry 6 --retry-all-errors -A curl/8 \"\$1\" | zstd -3 -q -c > \"\$0.part\" && [ \$(zstd -dc \"\$0.part\" | wc -c) -eq 2097152 ] && mv \"\$0.part\" \"\$0\" || rm -f \"\$0.part\""
ls "$2/ink" | sed -n "s/^\([0-9]*\)\.\([0-9]*\)\.\([0-9]*\)\.u8\.zst$/\1 \2 \3/p" | sort -n -k1,1 -k2,2 -k3,3 > "$2/ink/index.txt"
echo "fetch: $(wc -l < "$1") listed, $(wc -l < "$2/ink/index.txt") in the cache, $(du -sh "$2" | cut -f1)"
