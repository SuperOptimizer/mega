#!/bin/sh
# p0332tiles.sh (mega checkout on a vast instance): PHerc0332 L2 stage-1 tiles (mega wsm, wsm2-enc, --villa-in) for the tile-row ranges
# RANGES ("0,8 8,17 ..."; 55 rows in all, B exclusive). Every range lands on its own on HF verditelabs/mega-data unroll/p0332/ as
# tiles-rA-B.tar.zst.NN (2000 MiB parts) and then tiles-rA-B.done (part names and bytes), packed and uploaded beside the next range's wsm:
# a lost host costs one range, and a range whose .done is there is skipped. uw sync runs elsewhere (desk CPU).
set -u
log() { echo "p0332tiles: $(date +%H:%M:%S) $*"; }
HH=/root/.hf_hdr; R0=$(pwd); W=/root/p0332; mkdir -p $W/ct/2 /root/init
export NWC_CACHE=/root/nc NWC_PREC=auto NWC_TUNE=cached NWC_SEARCH=cached
WK=mcc-${MCC:-$(cat /root/mccd/VERSION 2>/dev/null)}; [ -f $R0/warmget.sh ] && { sh $R0/warmget.sh $WK $NWC_CACHE || true; }
T=$(date +%s)
make -s -j"$(nproc)" MB= MCC="${NWC_MCC:-/root/mcc}" build/mega > /root/build.log 2>&1 || { tail -30 /root/build.log; exit 1; }
log "built in $(( $(date +%s) - T )) s"
CK=/root/init/wsm2-enc.pt.zst
for i in 1 2 3 4 5; do [ "$(wc -c 2>/dev/null < $CK)" = 279894541 ] && break; curl -sfL -C - --retry 3 -H @$HH -o $CK https://huggingface.co/verditelabs/mega-ckpt/resolve/main/init/wsm2-enc.pt.zst || true; done
[ "$(wc -c < $CK)" = 279894541 ] || { log "checkpoint fetch failed"; exit 1; }
echo "PHerc0332 20251211183505 0 0 0 33592 15761 15761" | build/reserved -t data/reserved.tsv - || { log "reserved: refusing"; exit 1; }
U=https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2
curl -sf -o $W/ct/2/.zarray $U/.zarray || { log "no .zarray"; exit 1; }
put() {
    f=$1 P=$2 H=$HH U=https://huggingface.co R=verditelabs/mega-data
    sz=$(wc -c < "$f") oid=$(sha256sum "$f" | cut -d' ' -f1)
    j=$(curl -s -m 120 -H @"$H" -H 'Accept: application/vnd.git-lfs+json' -H 'Content-Type: application/vnd.git-lfs+json' -d "{\"operation\":\"upload\",\"transfers\":[\"basic\"],\"hash_algo\":\"sha256\",\"objects\":[{\"oid\":\"$oid\",\"size\":$sz}]}" "$U/datasets/$R.git/info/lfs/objects/batch")
    href=$(printf '%s' "$j" | grep -o '"upload":{"href":"[^"]*"' | sed 's/.*"href":"//; s/"$//')
    [ -n "$href" ] && curl -sf -m 3600 -X PUT -T "$f" "$href" -o /dev/null
    vref=$(printf '%s' "$j" | grep -o '"verify":{"href":"[^"]*"' | sed 's/.*"href":"//; s/"$//')
    [ -z "$vref" ] || curl -sf -H @"$H" -H 'Content-Type: application/vnd.git-lfs+json' -d "{\"oid\":\"$oid\",\"size\":$sz}" "$vref" -o /dev/null
    printf '%s\n%s\n' "{\"key\":\"header\",\"value\":{\"summary\":\"unroll p0332\"}}" "{\"key\":\"lfsFile\",\"value\":{\"path\":\"$P\",\"algo\":\"sha256\",\"oid\":\"$oid\",\"size\":$sz}}" | curl -sf -H @"$H" -H 'Content-Type: application/x-ndjson' --data-binary @- "$U/api/datasets/$R/commit/main" -o /dev/null && log "uploaded $P $sz"
}

have() { curl -sfL -o /dev/null -H @$HH "https://huggingface.co/datasets/verditelabs/mega-data/resolve/main/$1"; }
put3() { for t in 1 2 3; do put "$1" "$2" && return 0; log "upload $2 try $t failed"; sleep 20; done; return 1; }
ship() {   # A B: pack and upload $W/r_A_B/tiles, then the marker
    d=$W/r_$1_$2; n=tiles-r$1-$2
    tar -C $d -cf - tiles | nice -n 10 zstd -q -T0 -3 | split -b 2000m -d - $d/part. || { log "$n: packing failed"; return 1; }
    rm -rf $d/tiles; : > $d/done
    for f in $d/part.*; do
        echo "$n.tar.zst.${f##*.} $(wc -c < $f)" >> $d/done
        put3 $f unroll/p0332/$n.tar.zst.${f##*.} || { log "$n: upload failed"; return 1; }
        rm -f $f
    done
    put3 $d/done unroll/p0332/$n.done && log "$n landed"
}
bg=; bad=0
for r in $RANGES; do
    A=${r%,*} B=${r#*,}
    have unroll/p0332/tiles-r$A-$B.done && { log "rows $A..$B: on HF, skipped"; continue; }
    Z0=$(( A * 152 / 128 )); Z1=$(( (B * 153 + 256) / 128 )); [ $Z1 -gt 65 ] && Z1=65
    z=$Z0; while [ $z -le $Z1 ]; do y=0; while [ $y -lt 31 ]; do mkdir -p $W/ct/2/$z/$y; x=0; while [ $x -lt 31 ]; do echo "$z/$y/$x"; x=$((x + 1)); done; y=$((y + 1)); done; z=$((z + 1)); done > $W/keys
    T=$(date +%s)
    xargs -P 32 -I K sh -c "[ -s $W/ct/2/K ] || { curl -s --retry 5 -m 300 -o $W/ct/2/K.part -w %{http_code}\\\\n $U/K | grep -q 200 && mv $W/ct/2/K.part $W/ct/2/K || rm -f $W/ct/2/K.part; }" < $W/keys
    log "ct z chunks $Z0..$Z1: $(find $W/ct/2 -type f ! -name .zarray | wc -l) chunks held, $(( $(date +%s) - T )) s"
    T=$(date +%s); d=$W/r_${A}_$B; mkdir -p $d
    build/mega wsm $CK $W/ct/2 8398 3941 3941 $d/tiles --villa-in --zt $r > $d/wsm.log 2>&1 || { log "wsm rows $r failed"; tail -5 $d/wsm.log; bad=1; continue; }
    grep "z rows" $d/wsm.log; log "wsm rows $r in $(( $(date +%s) - T )) s"
    z=0; while [ $z -lt $(( B * 152 / 128 )) ]; do rm -rf $W/ct/2/$z; z=$((z + 1)); done
    [ -n "$bg" ] && { wait $bg || bad=1; }
    ship $A $B & bg=$!
done
[ -n "$bg" ] && { wait $bg || bad=1; }
log "all ranges: bad $bad, $(df -h /root | tail -1)"; exit $bad
