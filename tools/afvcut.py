"""afvcut.py IN.afv OUT.npz [--reserved data/reserved.tsv] [--check build/reserved] [--margin M]: qual's AutomatedFiberVolumes traces, spatially
filtered for the 3D Ink Prize (user ruling, 2026-12-15; docs/prize-data.md): every polyline point inside a reserved region is
dropped (and every point within M voxels of one, default 3: a rasterised point reaches past its own voxel), a polyline is split where it enters one, and pieces shorter than the file's minimum length (metadata minimum_length_mm)
are dropped. The product is the training source labels:afv-qual-cut (data/allowed.tsv); the raw file is excluded.

The .afv format (read from the files: SQLite): metadata(key, value) holds JSON values - frame.vc_open_data_coordinate_space
"SCROLL/SCAN" (level-0 voxels of that open-data scan), root.coordinate_order "XYZ", root.voxel_size_mm, minimum_length_mm;
fibers(id, name, family 'H' / 'V', point_count, length, bounds, annotation JSON); blocks(fiber_id, first_segment, points BLOB):
float64 x y z triples, 257 points a block starting at point first_segment (consecutive blocks share their end point).

The reserved geometry is data/reserved.tsv's (the prize's rule, as build/reserved -r): a listed scan's z >= its reserved start; a
scan of a Grand-Prize scroll that the table does not list is taken as reserved whole. Every kept piece's bounding box is then
checked by build/reserved -r itself (one line a piece; the verdicts logged to OUT.boxes.log), and the run fails if any is reserved.

OUT.npz (compressed): pts float32 [N][3] (x y z, level-0 voxels of the scan), off int64 [P + 1] (piece p is pts[off[p]:off[p + 1]]),
hv uint8 [P] (0 H, 1 V, 2 other), fid int64 [P] (the source fibre), scan (str), voxel_mm. OUT.json: the counts removed."""
import json, os, sqlite3, subprocess, sys
import numpy as np

A = sys.argv[1:]
def opt(k, d):
    global A
    if k not in A: return d
    i = A.index(k); v = A[i + 1]; A = A[:i] + A[i + 2:]; return v
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = opt("--reserved", ROOT + "/data/reserved.tsv")
CHK = opt("--check", ROOT + "/build/reserved")
MARGIN = int(opt("--margin", "3"))   # voxels kept clear of the reserved start (a point at z labels voxels up to z + 1 + the rasteriser's radius)
IN, OUT = A[0], A[1]

db = sqlite3.connect(f"file:{IN}?mode=ro", uri=True)
meta = {k: v for k, v in db.execute("select key, value from metadata")}
frame = json.loads(meta["frame"]); root = json.loads(meta["root"])
scroll, scan = frame["vc_open_data_coordinate_space"].split("/")
assert root.get("coordinate_order", "XYZ") == "XYZ" and frame.get("vc_open_data_source_coordinate_level", 0) == 0, (root, frame)
vmm = float(root["voxel_size_mm"]); minmm = float(meta.get("minimum_length_mm", "0"))
if "minimum_length_mm" not in meta:   # (the 1 mm sets carry it only in their name: NAME_1mm_v2.afv)
    import re
    m = re.search(r"_(\d+(?:\.\d+)?)mm", os.path.basename(IN)); minmm = float(m.group(1)) if m else 0.0

zres, gp = None, set()   # (the scan's reserved z start: None = nothing reserved, 0 = the whole scan)
for ln in open(RES):
    if ln.startswith("#") or not ln.strip(): continue
    f = ln.split()
    gp.add(f[0])
    if f[0] == scroll and f[1] == scan: zres = int(f[6]) if int(f[6]) > 0 else 0
if zres is None and scroll in gp: zres = 0   # (an unlisted scan of a Grand-Prize scroll: reserved whole, as the rule's "any other scan")
print(f"afvcut: {os.path.basename(IN)}: {scroll}/{scan}, voxel {vmm * 1000:.3f} um, minimum {minmm} mm; reserved: "
      f"{'none' if zres is None else 'the whole scan' if zres == 0 else f'z >= {zres}'}", flush=True)

pts, off, hv, fid = [], [0], [], []
n_in = n_kept = f_in = f_whole = f_split = f_gone = pieces_short = 0
fam = dict(db.execute("select id, family from fibers"))
cur, buf = None, []
def flush(i, chunks):
    global n_in, n_kept, f_in, f_whole, f_split, f_gone, pieces_short
    p = np.concatenate(chunks)
    f_in += 1; n_in += len(p)
    ok = np.ones(len(p), bool) if zres is None else (p[:, 2] <= zres - 1 - MARGIN) if zres > 0 else np.zeros(len(p), bool)
    if ok.all(): runs = [(0, len(p))]
    else:
        e = np.flatnonzero(np.diff(np.concatenate(([0], ok.astype(np.int8), [0]))))
        runs = list(zip(e[0::2], e[1::2]))
    kept = 0
    for a, b in runs:
        q = p[a:b]
        if len(q) < 2 or np.linalg.norm(np.diff(q, axis=0), axis=1).sum() * vmm < minmm: pieces_short += 1; continue
        pts.append(q.astype(np.float32)); off.append(off[-1] + len(q)); hv.append({"H": 0, "V": 1}.get(fam.get(i), 2)); fid.append(i)
        kept += 1; n_kept += len(q)
    if kept == 0: f_gone += 1
    elif len(runs) == 1 and runs[0] == (0, len(p)): f_whole += 1
    else: f_split += 1
for i, fs, blob in db.execute("select fiber_id, first_segment, points from blocks order by fiber_id, first_segment"):
    q = np.frombuffer(blob, "<f8").reshape(-1, 3)
    if i != cur:
        if cur is not None: flush(cur, buf)
        cur, buf = i, [q]
    else: buf.append(q[1:] if len(q) and np.array_equal(q[0], buf[-1][-1]) else q)   # (the shared end point once)
if cur is not None: flush(cur, buf)

P = np.concatenate(pts) if pts else np.zeros((0, 3), np.float32)
# (build/reserved itself on every kept piece's bounding box: the authority)
lines = []
for k in range(len(off) - 1):
    q = P[off[k]:off[k + 1]]; lo = np.floor(q.min(0)).astype(int); hi = np.ceil(q.max(0)).astype(int) + 1
    lines.append(f"{scroll} {scan} {lo[2]} {lo[1]} {lo[0]} {hi[2]} {hi[1]} {hi[0]}")
r = subprocess.run([CHK, "-r", "-t", RES, "-l", OUT + ".boxes.log", "-"], input="\n".join(lines) + "\n", capture_output=True, text=True) if lines else None
if r is not None and r.returncode != 0:
    sys.exit(f"afvcut: build/reserved refuses a kept piece: {(r.stdout + r.stderr).strip()[-400:]}")
np.savez_compressed(OUT, pts=P, off=np.array(off, np.int64), hv=np.array(hv, np.uint8), fid=np.array(fid, np.int64), scan=f"{scroll}/{scan}",
                    voxel_mm=vmm)
st = {"in": IN, "scan": f"{scroll}/{scan}", "reserved_z_from": zres, "margin": MARGIN, "minimum_length_mm": minmm, "fibres_in": f_in, "fibres_whole": f_whole,
      "fibres_split": f_split, "fibres_removed": f_gone, "pieces_dropped_short": pieces_short, "pieces_out": len(off) - 1,
      "points_in": n_in, "points_out": n_kept, "points_removed": n_in - n_kept,
      "check": (next((l for l in reversed((r.stdout + r.stderr).splitlines()) if l.startswith("reserved:")), "?") if r is not None else "no pieces")}
json.dump(st, open(OUT + ".json", "w"), indent=1)
print("afvcut: " + json.dumps(st), flush=True)
