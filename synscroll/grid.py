"""grid.py N DIR...: is there a pattern on a fixed grid in the grey? A real scan has none.
The step from row to row, averaged along the rows and taken against its neighbourhood, for the middle slice of each scroll (DIR/ct.u8, slices N x N);
then the same for columns. For every period of 2 to 40 rows: how much of the rows' variance the phase explains, less what chance gives.
Passes when the best period explains <= .05 and the two halves of the picture are <= .12 alike, both as means over the scrolls given
(the largest single values in ten sections of six real scrolls). Give three or more."""
import os, sys
import numpy as np


def even(v):
    return v / np.convolve(np.pad(v, 20, "reflect"), np.ones(41) / 41, "valid")


def measure(a, n):
    d = np.abs(np.diff(a, axis=0)); e = even(d.mean(1)); k = np.arange(len(e))
    share = {p: np.var([e[k % p == q].mean() for q in range(p)]) / e.var() - (p - 1) / len(e) for p in range(2, 41)}
    best = max(share, key=share.get)
    return best, share[best], np.corrcoef(even(d[:, :n].mean(1)), even(d[:, n:].mean(1)))[0, 1]


N, bad = int(sys.argv[1]), 0
R = {"rows": [], "columns": []}
for D in sys.argv[2:]:
    c = np.memmap(D + "/ct.u8", "u1", "r").reshape(-1, N, N); s = np.array(c[len(c) // 2]).astype("f4"); n = min(700, N // 2 - 80)
    s = s[N // 2 - n:N // 2 + n, N // 2 - n:N // 2 + n]
    for name, a in (("rows", s), ("columns", s.T)):
        p, v, h = measure(a, n); R[name].append((v, h)); print(f"{os.path.basename(D.rstrip('/'))}: {name}: period {p} explains {v:.3f}; halves alike {h:.3f}")
for name, v in R.items():
    m = np.mean(v, 0); ok = m[0] <= .05 and m[1] <= .12; bad |= not ok
    print(f"{name}: mean of {len(v)}: {m[0]:.3f} (at most .05), {m[1]:.3f} (at most .12): {'pass' if ok else 'FAIL'}")
sys.exit(bad)
