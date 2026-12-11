"""Compares mega's ink logits over a box (raw f32 N^3, `mega box`) with a published prediction zarr (u8, the same level-0 grid).

usage: python cmp_box.py MEGA.f32 N PRED_ZARR Z0 Y0 X0 [--margin M] [--png OUT.png]
The published values are read as probabilities p = v / 255. Reports, over the box less M voxels at each side (windows at the box's
edge see less context than the published whole-volume run): Pearson r of the probabilities, mean |dp|, Dice and IoU of p > 0.5,
the ink fractions, and with --png three orthogonal mid slices side by side (mega | published | CT if given with --ct).
"""
import argparse, sys
import numpy as np
import zarr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mega"), ap.add_argument("n", type=int), ap.add_argument("pred")
    ap.add_argument("z", type=int), ap.add_argument("y", type=int), ap.add_argument("x", type=int)
    ap.add_argument("--margin", type=int, default=64)
    ap.add_argument("--png"), ap.add_argument("--ct")
    a = ap.parse_args()
    N, m = a.n, a.margin
    lg = np.fromfile(a.mega, dtype=np.float32).reshape(N, N, N)
    pm = 1 / (1 + np.exp(-lg))
    pub = np.asarray(zarr.open(a.pred, mode="r")[a.z:a.z + N, a.y:a.y + N, a.x:a.x + N]).astype(np.float32) / 255
    s = (slice(m, N - m),) * 3
    x, y = pm[s].ravel(), pub[s].ravel()
    r = np.corrcoef(x, y)[0, 1]
    bx, by = x > 0.5, y > 0.5
    inter = np.logical_and(bx, by).sum()
    dice = 2 * inter / max(bx.sum() + by.sum(), 1)
    iou = inter / max(np.logical_or(bx, by).sum(), 1)
    print("box %d^3 (margin %d): r %.4f, mean |dp| %.4f, dice %.4f, iou %.4f, ink mega %.4f published %.4f; published nonzero %.3f"
          % (N, m, r, np.abs(x - y).mean(), dice, iou, bx.mean(), by.mean(), (pub[s] > 0).mean()))
    if a.png:
        from PIL import Image
        rows = []
        ct = None
        if a.ct:
            ct = np.asarray(zarr.open(a.ct, mode="r")[a.z:a.z + N, a.y:a.y + N, a.x:a.x + N]).astype(np.float32) / 255
        for ax in range(3):
            sl = [slice(None)] * 3
            sl[ax] = N // 2
            sl = tuple(sl)
            row = [pm[sl], pub[sl]] + ([ct[sl]] if ct is not None else [])
            rows.append(np.concatenate(row, axis=1))
        Image.fromarray((np.concatenate(rows, axis=0) * 255).clip(0, 255).astype(np.uint8)).save(a.png)
        print("wrote", a.png)


if __name__ == "__main__":
    sys.exit(main())
