"""ctpred.py ITEMDIR [NAME]: the raw-CT floor for the harness: writes ITEMDIR/pred-NAME (default ct) as a `mega infer` output whose
ink probability is the item's own CT (vol9.zarr, u8, unchanged), so tools/fragscore.py / val.sh score the CT intensity itself
(the slab max along the normal, as for a model). No model, no tuning: what any model should beat."""
import json, os, subprocess, sys
import numpy as np
import zarr
d = sys.argv[1]; name = sys.argv[2] if len(sys.argv) > 2 else "ct"   # (name ctneg: 255 - CT, the other polarity)
v = zarr.open(d + "/vol9.zarr", mode="r")
od = f"{d}/pred-{name}"; os.makedirs(od, exist_ok=True)
a = np.ascontiguousarray(np.asarray(v[:]), dtype=np.uint8)
if name == "ctneg": a = np.where(a > 0, 255 - a, 0).astype(np.uint8)
subprocess.run(["zstd", "-q", "-3", "-T8", "-f", "-o", od + "/ink.u8.zst"], input=a.tobytes(), check=True)
json.dump({"origin": [0, 0, 0], "shape": list(a.shape), "note": "raw CT (tools/ctpred.py)"}, open(od + "/infer.json", "w"))
print(f"{od}: {a.shape}")
