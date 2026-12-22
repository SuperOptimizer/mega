#!/bin/sh
# render.sh (ink lead #13): flat surface volumes (29 layers, 1 voxel a pixel and a layer) of published meshes outside every reserved region and the dev set -> @W/bank/NAME/
cd @W || exit 1
S=@INKQUAL/loss/nwc/build/examples/surfrender U=@SCANS R=@MEGADATA/rteach T=@INKQUAL/teachers
A=$U/PHerc0009B/20250521125136-8.640um-1.2m-116keV-masked.zarr/0 B=$U/PHerc0841/20250821151531-9.366um-1.2m-113keV-masked.zarr/0
C=$U/PHerc0306B/20250521133212-8.640um-1.2m-116keV-masked.zarr/0 D=$U/PHerc0343/20250521140437-8.640um-1.2m-116keV-masked.zarr/0
E=$U/PHerc0814/20250804134230-9.362um-1.2m-113keV-masked.zarr/0 F=$U/PHerc0139/20250728140407-9.362um-1.2m-113keV-masked.zarr/0
one() { n=$1 z=$2 s=$3; [ -s bank/$n/done ] && return; mkdir -p bank/$n; nice -n 19 $S render $z $s bank/$n --half 14 --threads 8 > bank/$n/log 2>&1 && grep '^surfrender: [0-9]' bank/$n/log | awk '{print $2,$3,$4}' > bank/$n/dims.txt && [ -s bank/$n/dims.txt ] && echo "$z $s" > bank/$n/done; echo "$(TZ=America/Chicago date +%T) $n $(cat bank/$n/dims.txt) $(tail -1 bank/$n/log | cut -c1-200)"; }
one 0306B-w074 $C $(ls -d $R/PHerc0306B-*)
one 0343-w047 $D $(ls -d $R/PHerc0343-*)
i=0; for s in $R/PHerc0841-*; do i=$((i+1)); one 0841-$i $B $s; done
for k in 125754 131352 131642 132115 130642 064353; do one 0009B-$k $A $(ls -d $R/PHerc0009B-20250919$k-*); done
for w in w034 w044 w049 w051 w053 w039 w048 w050 w052 w054 w056 w058; do one 0139-$w $F $T/q0139/$w/seg; done
one 0139-w047 $F $T/p0139/w047/seg
for k in 20250925212701 20250929040153 20250925222237; do one 0814-$k $E $(ls -d $R/PHerc0814-$k-*); done
echo RENDERDONE
