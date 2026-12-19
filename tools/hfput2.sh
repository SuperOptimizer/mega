#!/bin/sh
# hfput2.sh FILE PATH-IN-REPO HDRFILE REPO: FILE into the HF dataset REPO (LFS upload + commit; any repo, any header file: tools/hfput.sh is mega-data and /root/.hf_hdr only). HDRFILE: one
# "Authorization: Bearer ..." line (mode 600; never printed).
f=$1 p=$2 HH=$3 R=$4 U=https://huggingface.co
sz=$(wc -c < "$f") oid=$(sha256sum "$f" | cut -d' ' -f1)
j=$(curl -s -m 120 -H @$HH -H 'Accept: application/vnd.git-lfs+json' -H 'Content-Type: application/vnd.git-lfs+json' \
    -d "{\"operation\":\"upload\",\"transfers\":[\"basic\"],\"hash_algo\":\"sha256\",\"objects\":[{\"oid\":\"$oid\",\"size\":$sz}]}" \
    "$U/datasets/$R.git/info/lfs/objects/batch")
href=$(printf '%s' "$j" | grep -o '"upload":{"href":"[^"]*"' | sed 's/.*"href":"//; s/"$//' | sed 's/\\u0026/\&/g')
if [ -n "$href" ]; then
    curl -sf -m 7200 --retry 3 -X PUT -T "$f" "$href" -o /dev/null || { echo "hfput: upload failed $p"; exit 1; }
    vref=$(printf '%s' "$j" | grep -o '"verify":{"href":"[^"]*"' | sed 's/.*"href":"//; s/"$//')
    [ -z "$vref" ] || curl -sf -m 120 -H @$HH -H 'Content-Type: application/vnd.git-lfs+json' -d "{\"oid\":\"$oid\",\"size\":$sz}" "$vref" -o /dev/null || { echo "hfput: verify failed $p"; exit 1; }
fi
printf '%s\n%s\n' "{\"key\":\"header\",\"value\":{\"summary\":\"$p\"}}" "{\"key\":\"lfsFile\",\"value\":{\"path\":\"$p\",\"algo\":\"sha256\",\"oid\":\"$oid\",\"size\":$sz}}" |
    curl -sf -m 120 -H @$HH -H 'Content-Type: application/x-ndjson' --data-binary @- "$U/api/datasets/$R/commit/main" -o /dev/null || { echo "hfput: commit failed $p"; exit 1; }
echo "hfput: $p $sz bytes $(date +%H:%M)"
