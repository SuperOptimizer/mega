#!/bin/sh
# infab.sh: mega infer window A/B with armA5-20000 (the best ink checkpoint): tile 256 (today) vs 384, same build (nwc b06b1e4),
# k 2 AUC and the infer wall per item. p4h's boxes are 328^3: under a 384 tile, so the large arm runs them at 320.
cd "$(dirname "$0")/.." || exit 1   # (a mega checkout on forlindesk2 with build/mega)
export NWC_TUNE=cached NWC_SEARCH=cached NWC_MCC=${MCCP:-$HOME/.local/mcc-e65fb69/mcc} NWC_CACHE=/data/nwc-warm NWC_MEM_REPORT=1
C=/data/mega/ft/armA5/eval-20000.nwc
INFER_ARGS="--tile 256" sh tools/val.sh $C inkw256 "frag5 frag6 p4h ink9"
INFER_ARGS="--tile 384" sh tools/val.sh $C inkw384 "frag5 frag6 ink9"
INFER_ARGS="--tile 320" sh tools/val.sh $C inkw384 "p4h"
