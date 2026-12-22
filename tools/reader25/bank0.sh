#!/bin/sh
# bank0.sh: the banks' surfaces cut again from the original scans (orig/) -> bank0/NAME/{vol.u8,mask.u8,dims.txt,done}, as each scan's chunks arrive (order of orig/list.tsv)
cd @W || exit 1; S=@INKQUAL/loss/nwc/build/examples/surfrender; mkdir -p bank0
until grep -q "^total chunks" orig.log; do sleep 2; done
while read -r n z s; do v=$(basename $(dirname $z)); until grep -q "^fetched .* $(echo $v | cut -c1-24) " orig.log; do grep -q ORIGDONE orig.log && break; sleep 3; done
  [ -s bank0/$n/done ] && continue; mkdir -p bank0/$n; nice -n 19 $S render $z $s bank0/$n --half 14 --threads 6 > bank0/$n/log 2>&1 && grep '^surfrender: [0-9]' bank0/$n/log | awk '{print $2,$3,$4}' > bank0/$n/dims.txt && [ -s bank0/$n/dims.txt ] && echo "$z $s" > bank0/$n/done
  cmp -s bank/$n/dims.txt bank0/$n/dims.txt && echo "$(TZ=America/Chicago date +%T) $n $(tail -1 bank0/$n/log | cut -c1-150)" || echo "BAD $n"; done < orig/list.tsv; echo BANK0DONE
