"""lattice.py HDIR VDIR CTARR AFVOUT PHASE.npy PZ0 UMB Z0 Y0 X0 D H W OUTDIR [VOLWARP]: how far fibre stitching gets on a box.
Graph: nodes = traced fragments (H and V, ftrace.py); edges = (a) the tracer's links (consecutive fragments of a chain), (b) H x V
crossings (an H and a V fragment within 2 voxels), (c) same-family adjacency (two fragments of one family within 2 voxels: the
next fibre of the same layer). An edge whose two ends differ by > 0.5 turn in the sync's phase is counted as suspect (a possible
bridge between two touching sheets) and kept out of the 'vetoed' graph. Coverage: papyrus voxels (CT above an Otsu threshold) within
4 voxels of a fragment of a component, by radius about the umbilicus. Breaks: every unlinked fragment end is classified by probing
6 voxels ahead along its tangent: CT gap (no papyrus ahead: crack, tear or box edge), model gap (papyrus but the family's
probability < 0.3), compressed (papyrus ahead and the local 9^3 papyrus fill > 0.7), else other (ahead is fibre-like but untraced)."""
import sys, os, subprocess, numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt, uniform_filter, binary_dilation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
a = sys.argv
HD, VD, CTA, AFV = a[1:5]; P = np.load(a[5], mmap_mode="r"); pz0 = int(a[6]); U = np.loadtxt(a[7])
Z0, Y0, X0, D, H, W = map(int, a[8:14]); out = a[14]; VW = a[15] if len(a) > 15 else "nwc/build/examples/volwarp"
os.makedirs(out, exist_ok=True); UM = 9.6e-3   # mm per voxel
def dump(arr):
    f = f"{out}/_d.u8"; subprocess.run([VW, "dump", arr, str(Z0), str(Y0), str(X0), str(D), str(H), str(W), f], check=True)
    v = np.fromfile(f, np.uint8).reshape(D, H, W); os.remove(f); return v
log = open(f"{out}/lattice.txt", "w")
def say(s): print(s, flush=True); log.write(s + "\n"); log.flush()
F = {}
for fam, d in (("h", HD), ("v", VD)):
    z = np.load(f"{d}/chains.npz"); fp, fo = z["fpts"], z["frag"]; cfr, coff = z["cfr"], z["coff"]
    fl = np.array([np.linalg.norm(np.diff(fp[fo[k]:fo[k + 1]], axis=0), axis=1).sum() for k in range(len(fo) - 1)])
    pts, off = z["pts"], z["off"]
    cl = np.array([np.linalg.norm(np.diff(pts[off[k]:off[k + 1]], axis=0), axis=1).sum() for k in range(len(off) - 1)])
    F[fam] = dict(fp=fp, fo=fo, fl=fl, cfr=cfr, coff=coff, cl=cl, pts=pts, off=off)
    q = lambda x, p: np.percentile(x, p)
    say(f"{fam.upper()}: {len(fl)} fragments, length p50 {q(fl, 50):.0f} p90 {q(fl, 90):.0f} max {fl.max():.0f} vox ({q(fl, 50) * UM:.2f} / {q(fl, 90) * UM:.2f} / {fl.max() * UM:.1f} mm); "
        f"{len(cl)} chains p50 {q(cl, 50):.0f} p90 {q(cl, 90):.0f} p99 {q(cl, 99):.0f} max {cl.max():.0f} vox ({q(cl, 50) * UM:.2f} / {q(cl, 90) * UM:.2f} / {q(cl, 99) * UM:.1f} / {cl.max() * UM:.1f} mm); "
        f"total {fl.sum() * UM / 1000:.2f} m; length in chains of >= 5 mm: {cl[cl * UM >= 5].sum() / cl.sum():.1%}")
# turns per H chain
def ang(p):
    zz = p[:, 0] + Z0; uy = np.interp(zz, U[:, 0], U[:, 1]); ux = np.interp(zz, U[:, 0], U[:, 2])
    return np.arctan2(p[:, 1] + Y0 - uy, p[:, 2] + X0 - ux), np.hypot(p[:, 1] + Y0 - uy, p[:, 2] + X0 - ux)
h = F["h"]; TU, RM = [], []
for k in range(len(h["off"]) - 1):
    t = h["pts"][h["off"][k]:h["off"][k + 1]]; th, r = ang(t); TU.append(abs(np.sum(np.diff(np.unwrap(th)))) / (2 * np.pi)); RM.append(r.mean())
TU, RM = np.array(TU), np.array(RM)
say(f"H turns per chain: p50 {np.median(TU):.3f} p90 {np.percentile(TU, 90):.3f} p99 {np.percentile(TU, 99):.3f} max {TU.max():.2f}; >= 1/4 turn {(TU >= 0.25).sum()}, >= 1/2 {(TU >= 0.5).sum()}, >= 1 {(TU >= 1).sum()}")
for r0, r1 in ((0, 200), (200, 400), (400, 700), (700, 1000)):
    m = (RM >= r0) & (RM < r1)
    if m.any(): say(f"  r {r0}-{r1} vox: {m.sum()} chains, turns p90 {np.percentile(TU[m], 90):.3f} max {TU[m].max():.2f} (box-limited: a full turn there is {2 * np.pi * (r0 + r1) / 2:.0f} vox)")
# phase at points
def phase(p):
    q = np.round((p + np.array([Z0, Y0, X0])) / 2).astype(int); q[:, 0] -= pz0; q = np.clip(q, 0, np.array(P.shape) - 1)
    v = P[q[:, 0], q[:, 1], q[:, 2]].astype(np.float32); bad = v == -32768; v /= 128; v[bad] = np.nan
    th, _ = ang(p); return v + np.mod(th, 2 * np.pi) / (2 * np.pi)   # S (hand +1, cut 0)
# nodes
fid = np.concatenate([np.repeat(np.arange(len(F[f]["fo"]) - 1) + (0 if f == "h" else len(F["h"]["fo"]) - 1), np.diff(F[f]["fo"])) for f in ("h", "v")])
allp = np.concatenate([F["h"]["fp"], F["v"]["fp"]]); nh = len(F["h"]["fo"]) - 1; NN = nh + len(F["v"]["fo"]) - 1
famn = np.r_[np.zeros(nh, int), np.ones(NN - nh, int)]
sub = np.arange(0, len(allp), 2); tp = allp[sub]; tf = fid[sub]; Sp = phase(tp)
ADJ = float(os.environ.get("ADJ", "2")); XR = float(os.environ.get("XR", "2"))   # same-family / H x V centreline distances
tree = cKDTree(tp); pr = tree.query_pairs(max(ADJ, XR), output_type="ndarray")
dd_ = np.linalg.norm(tp[pr[:, 0]] - tp[pr[:, 1]], axis=1); ff_ = famn[tf[pr[:, 0]]] != famn[tf[pr[:, 1]]]
pr = pr[np.where(ff_, dd_ <= XR, dd_ <= ADJ)]
SIDED = os.environ.get("SIDED", "0") == "1"
if SIDED:   # sheet-aware: displacement split into the radial (~ sheet normal) part and the in-sheet part
    pa, pb = tp[pr[:, 0]], tp[pr[:, 1]]
    zz_ = pa[:, 0] + Z0; uy_ = np.interp(zz_, U[:, 0], U[:, 1]); ux_ = np.interp(zz_, U[:, 0], U[:, 2])
    rad = np.stack([np.zeros(len(pa)), pa[:, 1] + Y0 - uy_, pa[:, 2] + X0 - ux_], 1); rad /= np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-6)
    dn = np.sum((pb - pa) * rad, 1)   # b's radial offset from a
    ff2 = famn[tf[pr[:, 0]]] != famn[tf[pr[:, 1]]]
    vh = np.where(famn[tf[pr[:, 0]]] == 1, -dn, dn)   # r_V - r_H for crossings
    h_, e_ = np.histogram(vh[ff2], bins=np.arange(-6, 6.5, 1)); say("crossing candidates r_V - r_H histogram (vox, -6..6): " + " ".join(f"{x}" for x in h_))
    keep = np.where(ff2, (vh > 0) & (vh <= 4.5), np.abs(dn) <= 1.5)
    say(f"sheet-aware: crossings kept {(keep & ff2).sum()} of {ff2.sum()} (V outside H by 0-4.5 vox: the recto H layer faces the umbilicus), same-family kept {(keep & ~ff2).sum()} of {(~ff2).sum()} (radial offset <= 1.5)")
    pr = pr[keep]
pr = pr[tf[pr[:, 0]] != tf[pr[:, 1]]]
e = np.stack([tf[pr[:, 0]], tf[pr[:, 1]]], 1); dS = np.abs(Sp[pr[:, 0]] - Sp[pr[:, 1]]); dS = np.abs(dS - np.round(dS) * 0) if False else dS
key = np.minimum(e[:, 0], e[:, 1]) * NN + np.maximum(e[:, 0], e[:, 1])
uk, inv = np.unique(key, return_inverse=True)
sus = np.zeros(len(uk), bool); np.maximum.at(sus, inv, np.nan_to_num(dS, nan=0) > 0.5)
ea, eb = uk // NN, uk % NN
cross = famn[ea] != famn[eb]
links = []
for f, o in (("h", 0), ("v", nh)):
    cfr, coff = F[f]["cfr"], F[f]["coff"]
    for c in range(len(coff) - 1):
        m = cfr[coff[c]:coff[c + 1]] + o
        if len(m) > 1: links.append(np.stack([m[:-1], m[1:]], 1))
links = np.concatenate(links) if links else np.zeros((0, 2), int)
say(f"radii: same-family {ADJ} vox, H x V {XR} vox (centreline to centreline)")
say(f"edges: tracer links {len(links)}, H x V crossings {cross.sum()} ({sus[cross].mean():.1%} suspect: > 0.5 turn apart in the sync's phase), same-family adjacency {(~cross).sum()} ({sus[~cross].mean():.1%} suspect)")
# crossing density per mm^2 of sheet
ct = dump(CTA).astype(np.float32)
hist, be = np.histogram(ct[ct > 0], 128); c_ = (be[:-1] + be[1:]) / 2; w1 = np.cumsum(hist); m1 = np.cumsum(hist * c_)
bt = (m1 * w1[-1] - m1[-1] * w1) ** 2 / np.maximum(w1 * (w1[-1] - w1), 1); thr = c_[np.argmax(bt[:-1])]
pap = ct > thr; del ct
edt = distance_transform_edt(pap[::2, ::2, ::2]) * 2
thick = 2 * np.median(edt[(edt > 0) & (edt >= uniform_filter(edt, 3) + 1e-6)]) if (edt > 0).any() else 4
area_mm2 = pap.sum() / thick * UM * UM
xpts = []
for i in np.nonzero(cross)[0]: pass
nx = cross.sum()
say(f"papyrus: Otsu {thr:.0f}, {pap.mean():.1%} of the box, sheet thickness ~{thick:.1f} vox -> sheet area ~{area_mm2:.0f} mm^2 (one face); "
    f"H x V crossing pairs {nx} -> {nx / area_mm2:.1f} per mm^2 of sheet; traced fibre {F['h']['fl'].sum() * UM / area_mm2:.2f} mm H and {F['v']['fl'].sum() * UM / area_mm2:.2f} mm V per mm^2")
def comps(use):
    ee = np.concatenate([links, np.stack([ea[use], eb[use]], 1)])
    g = coo_matrix((np.ones(len(ee)), (ee[:, 0], ee[:, 1])), shape=(NN, NN))
    return connected_components(g, directed=False)
Lfrag = np.r_[F["h"]["fl"], F["v"]["fl"]]
res = {}
_, Rp = ang(tp)
for tag, use in (("links + crossings only", cross), ("links + same-family adjacency only", ~cross), ("all edges", np.ones(len(uk), bool)), ("vetoed (no suspect edge)", ~sus)):
    nc, lab = connected_components(coo_matrix((np.ones(len(links) + use.sum()), (np.r_[links[:, 0], ea[use]], np.r_[links[:, 1], eb[use]])), shape=(NN, NN)), directed=False)
    tot = np.bincount(lab, Lfrag, nc); order = np.argsort(-tot)
    Sl = np.array([np.nanmedian(Sp[lab[tf] == order[0]])]) if True else 0
    spn = Sp[lab[tf] == order[0]]; spn = spn[np.isfinite(spn)]
    say(f"{tag}: {nc} components; largest holds {tot[order[0]] / tot.sum():.1%} of traced length ({tot[order[0]] * UM:.0f} mm), next {tot[order[1]] / tot.sum():.1%}, "
        f"{tot[order[2]] / tot.sum():.1%}; top 10 {tot[order[:10]].sum() / tot.sum():.1%}; largest spans sync S {np.percentile(spn, 2):.1f}..{np.percentile(spn, 98):.1f} "
        f"({np.percentile(spn, 98) - np.percentile(spn, 2):.1f} turns: >1 means it bridges sheets); radius p2..p98 {np.percentile(Rp[lab[tf] == order[0]], 2):.0f}..{np.percentile(Rp[lab[tf] == order[0]], 98):.0f} vox")
    res[tag] = (lab, order)
# coverage by radius
lab, order = res["vetoed (no suspect edge)"]
zz, yy, xx = [np.round(allp[:, i]).astype(int) for i in range(3)]
ok = (zz >= 0) & (zz < D) & (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
def near(mask_pts):
    m = np.zeros((D, H, W), bool); m[zz[ok & mask_pts], yy[ok & mask_pts], xx[ok & mask_pts]] = True
    return binary_dilation(m[::2, ::2, ::2], iterations=2)
pap2 = pap[::2, ::2, ::2]
anyc = near(np.ones(len(allp), bool)) & pap2
big = near(lab[fid] == order[0]) & pap2
top10 = near(np.isin(lab[fid], order[:10])) & pap2
gz, gy, gx = np.mgrid[0:pap2.shape[0], 0:pap2.shape[1], 0:pap2.shape[2]]
uy = np.interp(Z0 + 2 * gz, U[:, 0], U[:, 1]); ux = np.interp(Z0 + 2 * gz, U[:, 0], U[:, 2])
R = np.hypot(Y0 + 2 * gy - uy, X0 + 2 * gx - ux)
say("coverage of papyrus by radius (turn index ~ r / 20.7): r | papyrus | any fibre within 4 vox | largest component | top 10 components")
for r0 in range(0, 1000, 100):
    m = pap2 & (R >= r0) & (R < r0 + 100)
    if m.sum() < 1000: continue
    say(f"  {r0:4d}-{r0 + 100:4d} (turns {r0 / 20.7:4.0f}-{(r0 + 100) / 20.7:4.0f}): {m.sum() * 8 / 1e6:6.2f} Mvox  any {anyc[m].mean():.1%}  largest {big[m].mean():.1%}  top10 {top10[m].mean():.1%}")
# breaks: free fragment ends
pr_ = {f: dump(f"{AFV}/{f}") for f in ("h", "v")}
dens = uniform_filter(pap.astype(np.float32), 9)
cat = {"CT gap (crack / tear / box edge)": 0, "model gap (papyrus, prob < 0.3)": 0, "compressed (fill > 0.7)": 0, "other": 0}
deg = np.bincount(links.ravel(), minlength=NN); nb = np.full(NN, -1); nb[links[:, 0]] = links[:, 1]; nb[links[:, 1]] = np.where(deg[links[:, 1]] == 1, links[:, 0], nb[links[:, 1]])
ends_of = lambda k: (allp[np.searchsorted(fid, k)], allp[np.searchsorted(fid, k, side="right") - 1])
for f, o in (("h", 0), ("v", nh)):
    fp, fo = F[f]["fp"], F[f]["fo"]
    for k in range(len(fo) - 1):
        t = fp[fo[k]:fo[k + 1]]; g_ = k + o
        if len(t) < 6 or deg[g_] >= 2: continue
        probe = [0, 1]
        if deg[g_] == 1 and nb[g_] >= 0:
            a0, a1 = ends_of(nb[g_])
            d0 = min(np.linalg.norm(t[0] - a0), np.linalg.norm(t[0] - a1)); d1 = min(np.linalg.norm(t[-1] - a0), np.linalg.norm(t[-1] - a1))
            probe = [1] if d0 < d1 else [0]
        for end in probe:
            p = t[0] if end == 0 else t[-1]; q = t[min(5, len(t) - 1)] if end == 0 else t[-1 - min(5, len(t) - 1)]
            dv = p - q; dv /= max(np.linalg.norm(dv), 1e-6); x = np.round(p + 6 * dv).astype(int)
            if np.any(x < 0) or np.any(x >= (D, H, W)): cat["CT gap (crack / tear / box edge)"] += 1; continue
            if not pap[tuple(x)]: cat["CT gap (crack / tear / box edge)"] += 1
            elif pr_[f][tuple(x)] < 77: cat["model gap (papyrus, prob < 0.3)"] += 1
            elif dens[tuple(x)] > 0.7: cat["compressed (fill > 0.7)"] += 1
            else: cat["other"] += 1
tot = sum(cat.values())
say("free fragment ends (" + str(tot) + "): " + ", ".join(f"{k} {v / tot:.0%}" for k, v in cat.items()))
np.savez_compressed(f"{out}/lattice.npz", lab=lab, order=order[:50], fid_len=Lfrag, nh=nh)
# image: slice z mid, largest component gold, components 2-10 coloured, others grey-blue, uncovered papyrus dim
zc = D // 2; ctz = dump(CTA)[zc].astype(float) if False else None
f_ = f"{out}/_s.u8"; subprocess.run([VW, "dump", CTA, str(Z0 + zc), str(Y0), str(X0), "1", str(H), str(W), f_], check=True)
cs = np.fromfile(f_, np.uint8).reshape(H, W).astype(float); os.remove(f_)
lo, hi = np.percentile(cs, [1, 99.5]); g = np.clip((cs - lo) / (hi - lo), 0, 1) * 170
img = np.stack([g, g, g], -1)
pal = np.array([[255, 200, 0], [0, 200, 255], [255, 60, 200], [80, 255, 80], [255, 120, 40], [160, 120, 255], [0, 255, 200], [255, 255, 120], [200, 80, 80], [120, 200, 255]])
sel = np.abs(allp[:, 0] - zc) <= 3
rank = np.full(NN, -1); rank[order[:10]] = np.arange(10)
rr = rank[lab[fid]]
for pass_ in (0, 1):
    m = sel & ((rr < 0) if pass_ == 0 else (rr >= 0))
    yy_, xx_ = np.clip(np.round(allp[m, 1]).astype(int), 0, H - 1), np.clip(np.round(allp[m, 2]).astype(int), 0, W - 1)
    col = np.where((rr[m] < 0)[:, None], np.array([[90, 90, 150]]), pal[np.clip(rr[m], 0, 9)])
    for dy in (0, 1):
        for dx in (0, 1): img[np.clip(yy_ + dy, 0, H - 1), np.clip(xx_ + dx, 0, W - 1)] = col
from PIL import Image, ImageDraw, ImageFont
im = Image.fromarray(img.astype(np.uint8)); d = ImageDraw.Draw(im); ft = ImageFont.load_default(size=20)
d.rectangle((0, 0, W, 56), fill=(0, 0, 0))
d.text((8, 4), f"PHerc0332 z {Z0 + zc}: fibre lattice components (vetoed graph), fibres within 3 vox of the slice", fill=(255, 255, 255), font=ft)
d.text((8, 30), "gold = largest component, colours = next 9, blue-grey = all other (island) fragments", fill=(255, 255, 255), font=ft)
im.save(f"{out}/lattice_z{Z0 + zc}.png"); say(f"{out}/lattice_z{Z0 + zc}.png")
