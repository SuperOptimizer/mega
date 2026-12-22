#!/bin/sh
# q24.sh NAME: w047's flipped read and ink #7's flatshow for a reader whose right-order read exists
cd @W || exit 1; export GPURUN_OWNER=mega NWC_CACHE=@W/cache NWC_TUNE=0 NWC_SEARCH=0 OMP_NUM_THREADS=4; sh nwc/scripts/gpurun.sh -g 1 -e 300 sh flat0139.sh $1 $1/$1.pth > flat-$1.log 2>&1; echo "FLIP rc $?"; sh flatshow.sh $1 > flatshow-$1.out 2>&1; echo "FLATSHOW rc $?"; cat flatshow-$1.out
