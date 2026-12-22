"""order.py N DIR...: are the turns in order? In slices of W (the turn as a running number, defined in the gaps too), where a label is kept:
no ground of a turn may lie apart from that turn's own piece, closed on itself (a false loop), and neighbours may differ by one turn at most.
Turns cut by the picture's rim are left out; pieces that end on the turn line (left of the middle, where the number steps by one) are rightly apart."""
import os, sys
import numpy as np
from scipy import ndimage as nd

N, bad, w8 = int(sys.argv[1]), 0, np.ones((3, 3)); H = N // 2
for D in sys.argv[2:]:
    W = np.memmap(D + "/W.f32", "f4", "r").reshape(-1, H, H); M = np.memmap(D + "/dmg.u8", "u1", "r").reshape(-1, H, H); loops = tot = jump = pairs = turns = 0
    for z in range(2, len(W), max(1, len(W) // 8)):
        w = np.array(W[z]); v = np.isfinite(w); f = np.nan_to_num(w, nan=1e6); k = np.where(v, np.rint(f), -1).astype(int); lab = (M[z] & 32) == 0
        e = nd.label(~v)[0]; o = np.unique(np.r_[e[0], e[-1], e[:, 0], e[:, -1]]); out = np.isin(e, o[o > 0]); out[[0, -1]] = True; out[:, [0, -1]] = True
        rim = np.unique(k[nd.binary_dilation(out, iterations=2) & v]); lim = min([q for q in rim if q > 5] or [k.max()]); near = nd.binary_dilation(out, iterations=2)
        for q in range(1, lim):
            l, n = nd.label(k == q, w8)
            if not n: continue
            m = np.bincount(l.ravel())[1:].argmax() + 1; ok = np.zeros(n + 1, bool); ok[np.unique(l[H // 2 - 1:H // 2 + 1, :H // 2 + 2])] = True; ok[np.unique(l[near])] = True; ok[[0, m]] = True
            x = ~ok[l] & lab; tot += ((k == q) & lab).sum(); turns += 1
            if x.any():   # still apart in a band .9 of a turn either side: a loop; else one sheet pinched thinner than this grid of 2 voxels
                L = nd.label(v & (np.abs(f - q) < .9), w8)[0]; loops += (x & (L != np.bincount(L[l == m]).argmax())).sum()
        two = v[:, 1:] & v[:, :-1] & lab[:, 1:] & lab[:, :-1]; d = np.abs(k[:, 1:] - k[:, :-1])[two]; jump += (d > 1).sum(); pairs += (d > 0).sum()   # (along rows: from row to row the number may step at the turn line)
    ok = turns > 100 and loops == 0 and jump == 0; bad |= not ok
    print(f"{os.path.basename(D.rstrip('/'))}: {turns} turns in slices; false loops {100 * loops / max(1, tot):.4f} % of the ground; neighbours over a turn apart {100 * jump / max(1, pairs):.4f} % of the steps: {'pass' if ok else 'FAIL'}")
sys.exit(bad)
