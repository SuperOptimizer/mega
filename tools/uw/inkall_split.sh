#!/bin/sh
# inkall_split.sh PLANDIR [CAP_GB]: a whole-scroll uw ink --plan cut into z bands for mega infer --wins/--keep, one process each: the keep
# blocks by 128-voxel chunk rows (level 2), as many rows a band as keep at most CAP_GB (default 40) of sums (32^3 blocks x 8 bytes),
# so each chunk lies in one band; each band's windows: every planned window that overlaps its z range (the blend at band edges as in
# one run). Writes PLANDIR/bN/{keep,wins}.txt, PLANDIR/bands.lst and bands.tsv (band, z0, z1 level 2, blocks, windows, GB, GPU s).
D=$1; CAP=${2:-40}
rm -f "$D/bands.tsv" "$D/bands.lst"
awk -v cap="$CAP" -v d="$D" '
  NR == FNR { r = int($1 / 4); n[r]++; if (r > mz) mz = r; next }
  { w[++nw] = $1 }
  END {
    lim = cap * 1e9 / (32768 * 8); b = 0; s = 0; z0 = 0
    for (r = 0; r <= mz + 1; r++) {
      if (r > mz || (s + n[r] > lim && s > 0)) { lo[b] = z0; hi[b] = r * 128; cnt[b] = s; b++; z0 = r * 128; s = 0 }
      s += n[r]
    }
    print "band\tz0\tz1\tblocks\twindows\tGB\tgpu_s" > (d "/bands.tsv")
    for (i = 0; i < b; i++) {
      if (!cnt[i]) continue
      k = 0; for (j = 1; j <= nw; j++) if (w[j] < hi[i] && w[j] + 256 > lo[i]) k++
      printf "%d\t%d\t%d\t%d\t%d\t%.1f\t%.0f\n", i, lo[i], hi[i], cnt[i], k, cnt[i] * 32768 * 8 / 1e9, k * 0.29 + 8 >> (d "/bands.tsv")
      print i, lo[i], hi[i] > (d "/bands.lst")
    }
  }' "$D/keep.txt" "$D/wins.txt"
while read i z0 z1; do
  mkdir -p "$D/b$i"
  awk -v a="$z0" -v b="$z1" '$1 * 32 >= a && $1 * 32 < b' "$D/keep.txt" > "$D/b$i/keep.txt"
  awk -v a="$z0" -v b="$z1" '$1 < b && $1 + 256 > a' "$D/wins.txt" > "$D/b$i/wins.txt"
done < "$D/bands.lst"
column -t "$D/bands.tsv"
awk -v np="$(wc -l < "$D/wins.txt")" 'NR > 1 { w += $5; g += $7 } END { printf "total: %d windows (%d planned), %.0f s GPU = %.1f min at 0.29 s a window\n", w, np, g, g / 60 }' "$D/bands.tsv"
