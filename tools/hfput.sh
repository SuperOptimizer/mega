#!/bin/sh
# hfput.sh REPO PATH_IN_REPO FILE: one file into a private Hugging Face model repo over HF's LFS (batch, PUT, verify, commit), as
# nwc's scripts/hfcache.sh does for its bundles. The token is the header file $HF_HDR ("Authorization: Bearer ...", mode 600),
# read by curl from the file: never on a command line or in the environment.
#   hfput.sh ls REPO DIR: the paths under DIR, one a line (an HF tree listing)
#   hfput.sh rm REPO PATH: deletes PATH (a commit)
set -u
H=${HF_HDR:-/root/.hf_hdr} U=https://huggingface.co
[ -r "$H" ] || { echo "hfput: no token header ($H)" >&2; exit 1; }
if [ "$1" = ls ]; then
    curl -sf -m 60 -H @"$H" "$U/api/models/$2/tree/main/$3" | grep -o '"path":"[^"]*"' | sed 's/"path":"//; s/"$//'
    exit
fi
if [ "$1" = rm ]; then
    printf '%s\n%s\n' "{\"key\":\"header\",\"value\":{\"summary\":\"rm $3\"}}" "{\"key\":\"deletedFile\",\"value\":{\"path\":\"$3\"}}" |
        curl -sf -m 120 -H @"$H" -H 'Content-Type: application/x-ndjson' --data-binary @- "$U/api/models/$2/commit/main" -o /dev/null ||
        { echo "hfput: rm $3 failed" >&2; exit 1; }
    exit
fi
R=$1 P=$2 F=$3
sz=$(wc -c < "$F") oid=$(sha256sum "$F" | cut -d' ' -f1)
j=$(curl -s -m 120 -H @"$H" -H 'Accept: application/vnd.git-lfs+json' -H 'Content-Type: application/vnd.git-lfs+json' \
    -d "{\"operation\":\"upload\",\"transfers\":[\"basic\"],\"hash_algo\":\"sha256\",\"objects\":[{\"oid\":\"$oid\",\"size\":$sz}]}" \
    "$U/$R.git/info/lfs/objects/batch")
href=$(printf '%s' "$j" | grep -o '"upload":{"href":"[^"]*"' | sed 's/.*"href":"//; s/"$//')
if [ -n "$href" ]; then   # (no upload action: the object is there already)
    curl -sf -m 7200 --retry 3 -X PUT -T "$F" "$href" -o /dev/null || { echo "hfput: upload failed" >&2; exit 1; }
    vref=$(printf '%s' "$j" | grep -o '"verify":{"href":"[^"]*"' | sed 's/.*"href":"//; s/"$//')
    [ -z "$vref" ] || curl -sf -m 120 -H @"$H" -H 'Content-Type: application/vnd.git-lfs+json' \
        -d "{\"oid\":\"$oid\",\"size\":$sz}" "$vref" -o /dev/null || { echo "hfput: verify failed" >&2; exit 1; }
fi
printf '%s\n%s\n' "{\"key\":\"header\",\"value\":{\"summary\":\"$P\"}}" \
    "{\"key\":\"lfsFile\",\"value\":{\"path\":\"$P\",\"algo\":\"sha256\",\"oid\":\"$oid\",\"size\":$sz}}" |
    curl -sf -m 120 -H @"$H" -H 'Content-Type: application/x-ndjson' --data-binary @- "$U/api/models/$R/commit/main" -o /dev/null ||
    { echo "hfput: commit failed" >&2; exit 1; }
echo "hfput: $R/$P, $((sz / 1000000)) MB"
