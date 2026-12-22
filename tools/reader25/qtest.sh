#!/bin/sh
# qtest.sh: does ink survive volcomp q 1, 2, 4, 8? the 0343P surface cut from each and read by reader-v4 (384 px, as published), against the published map and the 2.4 um map
cd @W || exit 1; renice -n 19 $$ > /dev/null; export GPURUN_OWNER=mega NWC_CACHE=@W/cache NWC_TUNE=0 NWC_SEARCH=0 OMP_NUM_THREADS=4
@VENV/bin/python qtest.py || exit 1; s=$(awk -F'\t' '$1=="0343P-003658"{print $3}' orig/list.tsv); z=$(awk -F'\t' '$1=="0343P-003658"{print $2}' orig/list.tsv)
for q in 0 1 2 4 8; do v=orig/q$q-0343P/0; [ $q = 0 ] && v=$z; mkdir -p d/pv/cut-q$q-384; @INKQUAL/loss/nwc/build/examples/surfrender render $v $s d/pv/cut-q$q-384 --half 14 --threads 6 | tail -1 | cut -c1-120; done
cat > qread.sh <<'Y'
#!/bin/sh
cd @W; for q in 0 1 2 4 8; do o=d/pv/cut-q$q-384; nwc/build/examples/inksdk run ink_9um@reader-v4 --models @MODELS --float --tile 384 --dir r --vol $o/vol.u8 29 3421 2041 --out $o < /dev/null 2>&1 | grep -E "tiles in|rror" | tail -1; done
Y
sh nwc/scripts/gpurun.sh -g 1 -e 300 sh qread.sh; @VENV/bin/python pvr.py | grep -E "cut-q|pub-fwd|our-def"; echo "QTEST rc $?"
