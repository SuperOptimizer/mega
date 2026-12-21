#!/bin/sh
# getmodels.sh [DIR]: the two nets sheetink.sh runs, from Hugging Face into DIR (models/): reader-v4 as it is; the winding surface model v2, its
# RoPE rewritten for our encoder (tools/wsmextract.py: python3 with torch and numpy, PYTHON=, and zstd). 1.3 GB to fetch, checked by sha256.
set -eu
D=$(cd "$(dirname "$0")" && pwd) O=${1:-$D/models}; mkdir -p "$O"
get() {   # URL SHA256 FILE
    [ -s "$3" ] || { curl -fL --retry 5 -C - -o "$3.part" "https://huggingface.co/$1"; mv "$3.part" "$3"; }
    [ "$(sha256sum "$3" | cut -d' ' -f1)" = "$2" ] || { echo "getmodels.sh: $3 is not the file we tested: delete it and run this again" >&2; exit 1; }
}
get domenicor046/reader-v4/resolve/main/reader-v4.pth d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb "$O/reader-v4.pth"
if [ ! -s "$O/wsm2-enc.pt.zst" ]; then
    get scrollprize/winding_surface_model_v2/resolve/main/wsm_v2_ckpt_025000.pt c10f3599a2602764fd7ac61dd05076caa25ef7d4b5e4e6987d2603e524e3e83e "$O/wsm2.pt"
    "${PYTHON:-python3}" "$D/tools/wsmextract.py" "$O/wsm2.pt" "$O/tmp.pt.zst"
    mv "$O/tmp.pt.zst" "$O/wsm2-enc.pt.zst"; rm "$O/wsm2.pt"
fi
echo "getmodels.sh: $O has reader-v4.pth and wsm2-enc.pt.zst"
