"""losobins.py OUT: the LOSO tests as flat files for the Python-free scorers on vast instances (tools/inkauc.c, tools/boxauc.c).
OUT/surf/NAME.bin (inkauc): u64 N, f32 pos[N][3], f32 nrm[N][3], u8 ink[N] (surf.npz's) for p4h b0-b3, ink9 PHerc1667 w029 b*,
ink9 PHerc0814 46527. OUT/box/NAME.bin (boxauc): i64 shape[3], u64 N, u32 index[N] (flat z-y-x into the box), u8 ink[N], for the
irtarget voxels 255 (ink) and 1 (not ink) of every dense segitems box of PHerc1667, Paris 4 and PHerc0139 (SEG, default
/data/mega/seg9), as tools/poolbox.py reads them."""
import glob, os, sys
import numpy as np, zarr
out = sys.argv[1]; seg = sys.argv[2] if len(sys.argv) > 2 else "/data/mega/seg9"; D = "/data/mega"
os.makedirs(out + "/surf", exist_ok=True); os.makedirs(out + "/box", exist_ok=True)
surf = {f"p4h-{b}": f"{D}/p4h/{b}" for b in ("b0", "b1", "b2", "b3")}
surf.update({os.path.basename(d): d for d in sorted(glob.glob(f"{D}/ink9/pherc1667-w029-b*")) if os.path.exists(d + "/surf.npz")})
surf["pherc0814-46527"] = f"{D}/ink9/pherc0814-46527"
for n, d in surf.items():
    S = np.load(d + "/surf.npz"); N = len(S["pos"])
    with open(f"{out}/surf/{n}.bin", "wb") as f:
        np.array([N], np.uint64).tofile(f); S["pos"].astype(np.float32).tofile(f); S["nrm"].astype(np.float32).tofile(f)
        S["ink"].astype(np.uint8).tofile(f)
    print(f"surf {n}: {N} points")
for b in sorted(glob.glob(f"{seg}/pherc1667-w*-b[0-9]*") + glob.glob(f"{seg}/phercparis4-w*-b[0-9]*") + glob.glob(f"{seg}/pherc0139-w*-b[0-9]*")):
    if not os.path.isdir(b + "/irtarget.zarr"): continue
    t = zarr.open(b + "/irtarget.zarr", mode="r")[:]; f_ = t.reshape(-1); i = np.flatnonzero((f_ == 255) | (f_ == 1)).astype(np.uint32)
    with open(f"{out}/box/{os.path.basename(b)}.bin", "wb") as f:
        np.array(t.shape, np.int64).tofile(f); np.array([len(i)], np.uint64).tofile(f); i.tofile(f); (f_[i] == 255).astype(np.uint8).tofile(f)
print(f"{len(glob.glob(out + '/box/*.bin'))} boxes")
