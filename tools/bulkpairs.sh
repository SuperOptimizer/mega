#!/bin/sh
# bulkpairs.sh REGIONS.TSV OUT CKPT: builds every region of tools/regions.py's table into OUT/NAME with `mega pair` (one teacher pass a
# region, 8 up-res sub-windows). Run from the mega checkout, outside gpurun: each region's build is its own `$GPURUN` call (default
# gpurun -g mega -e 1800; inside a systemd scope capped at MEM (default 36G: a region's teacher arrays are ~14 GB), which also keeps
# gpurun from a dry run that would redo the CPU sampling), so other mega jobs on the GPU queue get in between regions; rerunning skips built regions. A background fetcher pulls the next regions' S3
# chunks (tools/pairfetch.py) while the GPU works; PAIRARGS: more `mega pair` flags (sr4's pairs: CKPT none, PAIRARGS='--nsub 24',
# GPURUN='nice -n 19', CPU only); every fixed box is checked against the reserved regions before it is built and
# both boxes after; a region's moving chunks are deleted once it is built (the fixed ones are kept: small). Times go to OUT/bulk.log.
set -u
T=$1 O=$2 C=$3 PY=${PY:-/data/inksdk-venv-villa/bin/python} GPURUN=${GPURUN:-sh third_party/nwc/scripts/gpurun.sh -g mega -e 1800} MEM=${MEM:-36G}
mkdir -p "$O"
(   # fetcher
    while IFS="$(printf '\t')" read -r n s td fu mu cz cy cx r; do
        [ -f "$O/$n/pair.json" ] && continue
        mkdir -p "$O/$n/src"
        t0=$(date +%s)
        nice -n 10 "$PY" tools/pairfetch.py "$td" "$fu" "$mu" "$cz" "$cy" "$cx" "$r" "$O/$n/src" > "$O/$n/fetch.log" 2>&1 && touch "$O/$n/src/fetched"
        echo "$n fetched $(( $(date +%s) - t0 )) s $(du -sm "$O/$n/src" | cut -f1) MB" >> "$O/bulk.log"
    done < "$T"
) &
F=$!
while IFS="$(printf '\t')" read -r n s td fu mu cz cy cx r; do
    [ -f "$O/$n/pair.json" ] && continue
    fs=$(basename "$td" | sed 's/.*_to_//')
    if ! echo "$s $fs $((cz - r / 2)) $((cy - r / 2)) $((cx - r / 2)) $((cz + r / 2)) $((cy + r / 2)) $((cx + r / 2))" | build/reserved -l "$O/boxes.log" - > /dev/null; then
        echo "$n RESERVED (fixed box): skipped" >> "$O/bulk.log"; continue
    fi
    while [ ! -f "$O/$n/src/fetched" ]; do sleep 5; kill -0 $F 2>/dev/null || [ -f "$O/$n/src/fetched" ] || break; done
    [ -f "$O/$n/src/fetched" ] || { echo "$n fetch failed" >> "$O/bulk.log"; continue; }
    t0=$(date +%s)
    if $GPURUN systemd-run --user --scope -q -p MemoryMax=$MEM build/mega pair "$td" "$O/$n/src/fixed.zarr" "$O/$n/src/moving.zarr" "$cz" "$cy" "$cx" "$r" "$O/$n" --teacher "$C" ${PAIRARGS:-} > "$O/$n/pair.log" 2>&1 \
        && build/reserved -l "$O/boxes.log" "$O/$n/boxes.txt" >> "$O/$n/pair.log" 2>&1; then
        rm -r "$O/$n/src/moving.zarr"
        echo "$n built $(( $(date +%s) - t0 )) s: $(tail -2 "$O/$n/pair.log" | head -1)" >> "$O/bulk.log"
    else
        echo "$n FAILED (see $O/$n/pair.log)" >> "$O/bulk.log"
        rm -f "$O/$n/pair.json"
    fi
done < "$T"
wait $F
echo "done $(du -sm --exclude=src "$O" | cut -f1) MB of pairs" >> "$O/bulk.log"
