"""regions.py TRANSFORMS_DIR R N > regions.tsv: N training regions of R^3 fixed voxels for each 9 um <- 2.4 um transform of mega's
eight real pairs. Centres are certified evaluation boxes (the registration is checked there), one near each of the z quantiles
(i + 1) / (N + 1) of the certified boxes, the one with the most certified boxes within R / 2; the region must sit inside the fixed
volume. Columns: name scroll tdir fixed_url moving_url cz cy cx R (fixed level-0 z y x)."""
import json, os, sys, urllib.request
import numpy as np
S3 = "https://vesuvius-challenge-open-data.s3.amazonaws.com"
PAIRS = [("PHerc0009B", "20250820154339_to_20250521125136"), ("PHerc0139", "20260102150214_to_20250728140407"),
         ("PHerc0343P", "20260304131111_to_20250521134555"), ("PHerc0500P2", "20250526151718_to_20250820143440"),
         ("PHerc0814", "20260309142202_to_20250804134230"), ("PHerc0841", "20260319124803_to_20250821151531"),
         ("PHerc0846A", "20260319102732_to_20250728152254"), ("PHerc1451", "20260319101107_to_20250521151225")]
root, R, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
for scroll, tname in PAIRS:
    td = os.path.join(root, scroll, "transforms", tname)
    j = json.load(open(td + "/transform.json"))
    fu, mu = (f"{S3}/{scroll}/volumes/{j[k]}.zarr/0" for k in ("fixed_volume", "moving_volume"))
    shape = json.load(urllib.request.urlopen(fu + "/.zarray"))["shape"]
    json.load(urllib.request.urlopen(mu + "/.zarray"))
    c = np.array([json.loads(l)["c"] for l in open(td + "/eval_boxes.jsonl") if json.loads(l).get("certified")])  # x y z
    ok = np.all((c[:, ::-1] >= R // 2 + 8) & (c[:, ::-1] < np.array(shape) - R // 2 - 8), 1)
    c = c[ok]
    d = np.abs(c[:, None, :] - c[None, :, :]).max(2)
    dens = (d < R / 2).sum(1)
    zs = np.sort(c[:, 2])
    for i in range(N):
        zq = zs[int((i + 1) / (N + 1) * (len(zs) - 1))]
        near = np.argsort(np.abs(c[:, 2] - zq))[:60]
        b = near[np.argmax(dens[near])]
        x, y, z = np.rint(c[b]).astype(int)
        print(f"{scroll}-r{i}\t{scroll}\t{td}\t{fu}\t{mu}\t{z}\t{y}\t{x}\t{R}")
