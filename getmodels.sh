#!/bin/sh
# getmodels.sh [DIR]: the two nets sheetink.sh runs, from Hugging Face into DIR (models/): the ink reader as it is (data/reader.txt: its file,
# sha256 and address); the winding surface model v3 (WSM=2: v2), its
# RoPE rewritten for our encoder (tools/wsmextract.py: python3 with torch and numpy, PYTHON=, and zstd). 1.3 GB to fetch, checked by sha256.
set -eu
D=$(cd "$(dirname "$0")" && pwd) O=${1:-$D/models}; mkdir -p "$O"
get() {   # URL SHA256 FILE
    [ -s "$3" ] || { curl -fL --retry 5 -C - -o "$3.part" "https://huggingface.co/$1"; mv "$3.part" "$3"; }
    [ "$(sha256sum "$3" | cut -d' ' -f1)" = "$2" ] || { echo "getmodels.sh: $3 is not the file we tested: delete it and run this again" >&2; exit 1; }
}
read -r R RH RP < "$D/data/reader.txt"; get "$RP" "$RH" "$O/$R"
V=${WSM:-3}
case $V in
3) P=scrollprize/winding_surface_model_v3/resolve/main/winding_surface_model_v3.pt H=f4a8747c12cf499ead3cb25ece58ee812b20f88eb102768046b8b601c720e0d9 ;;
2) P=scrollprize/winding_surface_model_v2/resolve/main/wsm_v2_ckpt_025000.pt H=c10f3599a2602764fd7ac61dd05076caa25ef7d4b5e4e6987d2603e524e3e83e ;;
*) echo "getmodels.sh: WSM is 3 or 2" >&2; exit 2 ;;
esac
if [ ! -s "$O/wsm$V-enc.pt.zst" ]; then
    get $P $H "$O/wsm$V.pt"
    P=${PYTHON:-python3}; "$P" -c '' 2> /dev/null || P=python   # (on Windows python3 may be the Store's stub)
    "$P" "$D/tools/wsmextract.py" "$O/wsm$V.pt" "$O/tmp.pt.zst"
    mv "$O/tmp.pt.zst" "$O/wsm$V-enc.pt.zst"; rm "$O/wsm$V.pt"
fi
echo "getmodels.sh: $O has $R and wsm$V-enc.pt.zst"
