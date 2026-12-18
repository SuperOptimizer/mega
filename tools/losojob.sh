#!/bin/sh
# losojob.sh (a vast instance: coord perf job, -r mega -S hf): one fold of tools/loso.sh, the same recipe and tests. Env FOLD (F1667
# FP4 F0139 H1667) and TAG; shipped: items.rel.tsv (the candidate's items, paths relative to /data/mega) and packs.txt (HF packs of
# tools/losopack.sh, "PREFIX NPARTS" a line, in order). Prints loso.sh's score lines ("TAG-FOLD w029-ink9 AUC ..."), then LOSOJOB DONE.
# Scoring without Python: tools/inkauc.c (fragscore.py k 2) and tools/boxauc.c (poolbox.py) on tools/losobins.py's files.
set -u
H=${HF_TOKEN_FILE:-/root/.hf_hdr}; [ -s "$H" ] || { echo "losojob: no HF token header"; exit 1; }
U=https://huggingface.co/datasets/verditelabs/mega-data/resolve/main MD=/root/md; mkdir -p $MD r
t0=$(date +%s)
while read -r pre n; do
  k=$(echo $pre | tr / _); [ -f $MD/.$k ] && continue
  i=0; while [ $i -lt $n ]; do curl -sfL --retry 5 -H @"$H" $U/$pre/part$(printf %02d $i) || { echo "losojob: fetch $pre part $i failed" >&2; exit 9; }; i=$((i + 1)); done |
    zstd -dcq | tar -C $MD -xf - || { echo "losojob: $pre failed"; exit 1; }
  touch $MD/.$k
done < packs.txt
rm -f "$H"
echo "losojob: data in $(( $(date +%s) - t0 )) s, $(du -sh $MD | cut -f1)"
MC=$(readlink -f /root/mcc); X=$(dirname $MC)/linux-x64/ext
for c in inkauc boxauc; do $MC -std=c23 -O2 -static -I$X/include tools/$c.c -o /root/$c -L$X/lib -lzstd -lm || { echo "losojob: $c build failed"; exit 1; }; done
export NWC_STORE_BF16=100 MEGA_CTPRIOR=0
case $FOLD in F1667|H1667) X=PHerc1667 ;; FP4) X=PHercParis4 ;; F0139) X=PHerc0139 ;; *) echo "losojob: unknown fold $FOLD"; exit 1 ;; esac
case $FOLD in H*) C=$MD/wsm2/wsm2-enc.pt.zst BS=base:wsm2 ;; *) C=$MD/ft/m4a4deg-s8/eval-3000.nwc BS=base:dg ;; esac
N=$TAG-$FOLD O=/root/ft-$N; mkdir -p $O
awk -F'\t' -v OFS='\t' -v M=$MD '!/^#/{for(i=2;i<=4;i++) if($i!="-" && $i!="") $i=M "/" $i} {print}' items.rel.tsv | grep -v "scroll:$X\b" > $O/items.tsv
echo "$N: $(grep -vc '^#' items.rel.tsv) items, $(grep -vc '^#' $O/items.tsv) after dropping scroll:$X; base $BS"
t1=$(date +%s)
# FTENV: the ft precision env (Q3, the default from 2026-12-17: "NWC_MASTER_BF16=1 NWC_ADAMW8=1 NWC_CONV_FP8=1
# NWC_PREC_SET=@R/data/prec-ft-88888.set", @R = this checkout); empty: the old bf16 ft
FE=$(echo "${FTENV:-}" | sed "s#@R#$(pwd)#g"); echo "$N: ft env: ${FE:-none}"
MEGA_BASE_SRC=$BS env $FE build/mega ft $C $O/items.tsv $O --side 192 --steps 1500 --warmup 150 --lr 3e-5 --min-lr 1e-6 --aug-int 0.8 --aug-deg 0.5 \
  --ckpt-min 30 --seed 8 > r/$N-ft.log 2>&1
echo "$N: ft rc $? $(($(date +%s) - t1)) s; $(grep "^mega ft wall" r/$N-ft.log | tail -1 | cut -c1-120)"
C2=$O/ft-00001500.nwc; [ -f $C2 ] || { echo "$N: no checkpoint"; tail -5 r/$N-ft.log; tar czf r.tgz r; exit 1; }
echo "$N: checkpoint md5 $(md5sum < $C2 | cut -c1-16), $(grep -vc '^#' $O/items.tsv) item lines, $(grep -m1 'items used' r/$N-ft.log | cut -c10-80)"
inf() { mkdir -p $1/pred-$N   # (a failed infer retried once while the checkpoint is here; rc 137 = killed, usually out of memory)
  for t in 1 2; do build/mega infer $C2 $1/vol9.zarr $1/pred-$N > r/$N-inf-$(basename $1).log 2>&1; rc=$?; [ $rc -eq 0 ] && [ -s $1/pred-$N/ink.u8.zst ] && break
    echo "$N: infer $1 failed (try $t, rc $rc; $(grep MemAvailable /proc/meminfo | tr -s ' '))"; tail -2 r/$N-inf-$(basename $1).log | cut -c1-200; done
  echo "$N: pred $(basename $1) md5 $(md5sum < $1/pred-$N/ink.u8.zst | cut -c1-16)" >> r/$N-hashes.txt; }
B=$MD/loso/bins
case $FOLD in
  F1667|H1667) set --; for b in $MD/ink9/pherc1667-w029-b*; do [ -f $B/surf/$(basename $b).bin ] || continue; inf $b; set -- "$@" $B/surf/$(basename $b).bin $b/pred-$N; done
    echo "$N w029-ink9 $(/root/inkauc 2 "$@" | grep -oE "AUC [0-9.]+")"; S=pherc1667 ;;
  FP4) set --; for b in b0 b1 b2 b3; do inf $MD/p4h/$b; set -- "$@" $B/surf/p4h-$b.bin $MD/p4h/$b/pred-$N; done
    echo "$N p4h $(/root/inkauc 2 "$@" | grep -oE "AUC [0-9.]+")"; S=phercparis4 ;;
  F0139) S=pherc0139 ;;
esac
set --; for f in $(ls $B/box | grep "^$S-"); do b=$MD/seg9/${f%.bin}; inf $b; set -- "$@" $B/box/$f $b/pred-$N; done
echo "$N dense $(/root/boxauc $N "$@")"
b=$MD/ink9/pherc0814-46527; inf $b
echo "$N ink9-0814 $(/root/inkauc 2 $B/surf/pherc0814-46527.bin $b/pred-$N | grep -oE "AUC [0-9.]+")"
echo "$N: pred hashes $(cut -d' ' -f5 r/$N-hashes.txt | sort | uniq -c | awk '$1 > 1' | wc -l) duplicated of $(grep -c '' r/$N-hashes.txt); 0814 $(grep pherc0814 r/$N-hashes.txt | cut -d' ' -f5)"
echo "$N: wall $(( $(date +%s) - t0 )) s"
tar czf r.tgz r; echo "LOSOJOB DONE"
