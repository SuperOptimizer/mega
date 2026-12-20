"""photoreader.py PAIRS.json INKDIR OUTDIR [--init MODEL.pt] [--steps N] [--fold K]: a photo-domain reader (reader.CRNN, CTC)
trained on the line pairs of photoalign.py (photo ink maps at 100 um/px; lines whose core is fully read, as reader.target),
held out by papyrus (pn % 4 == fold). Reports held-out CER (greedy, plain edit distance) and the mean CTC loss per letter of
every pair (a pairing check: wrong pairs stay costly), written to OUTDIR/pairscore.json for the next photoalign round."""
import sys, os, json, argparse, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import reader, ptext
def ed(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("pairs"); ap.add_argument("inkdir"); ap.add_argument("out"); ap.add_argument("--init", default="")
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--batch", type=int, default=8); A = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("PAPYRUS_THREADS", "2"))); rng = np.random.default_rng(A.fold); os.makedirs(A.out, exist_ok=True)
    P = json.load(open(A.pairs)); imgs = {}; data = []
    for p in P:
        t = reader.target(p["tok"])
        if not t: continue
        key = (p["pn"], p["k"])
        if key not in imgs: imgs[key] = np.rot90(np.load(f"{A.inkdir}/{p['pn']}_{p['k']}.npz")["ink"], p.get("turn", 0)).astype(np.float32) / 255
        data.append((key, p, t))
    tr = [d for d in data if d[0][0] % 4 != A.fold]; te = [d for d in data if d[0][0] % 4 == A.fold]
    print(len(data), "trainable pairs:", len(tr), "train /", len(te), "held out (fold", A.fold, ")", flush=True)
    m = reader.CRNN()
    if A.init: m.load_state_dict(torch.load(A.init, map_location="cpu"))
    opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4); ctc = nn.CTCLoss(zero_infinity=True)
    def strip(d, r=None): return reader.make_strip(imgs[d[0]], d[1], 1.0, r)
    def evaluate():
        m.eval(); e = n = 0
        with torch.no_grad():
            for d in te:
                s, _ = reader.read(m, [strip(d)])[0]; ref = "".join(ptext.ALPHA[i - 1] for i in d[2]); e += ed(s, ref); n += len(ref)
        m.train(); return e / max(n, 1)
    print("held-out CER at init", round(evaluate(), 3), flush=True)
    for step in range(A.steps):
        b = [tr[i] for i in rng.integers(len(tr), size=A.batch)]; xs = [reader.augment(strip(d, rng), rng, 0.7) for d in b]
        W = max(x.shape[1] for x in xs); W += (-W) % 4; X = torch.zeros(len(xs), 1, reader.H, W)
        for i, x in enumerate(xs): X[i, 0, :, :x.shape[1]] = torch.from_numpy(x)
        lp = m(X); tl = torch.tensor([len(d[2]) for d in b]); il = torch.full((len(b),), lp.shape[0], dtype=torch.long)
        loss = ctc(lp, torch.tensor([i for d in b for i in d[2]]), il, tl); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5); opt.step()
        if step % 500 == 499: print(f"step {step + 1} loss {loss.item():.3f} held-out CER {evaluate():.3f}", flush=True)
    torch.save(m.state_dict(), f"{A.out}/fold{A.fold}.pt"); m.eval(); sc = []
    with torch.no_grad():
        for d in data:
            s = strip(d); W = s.shape[1] + (-s.shape[1]) % 4; X = torch.zeros(1, 1, reader.H, W); X[0, 0, :, :s.shape[1]] = torch.from_numpy(s)
            lp = m(X); l = nn.functional.ctc_loss(lp, torch.tensor([d[2]]), torch.tensor([lp.shape[0]]), torch.tensor([len(d[2])]), reduction="sum", zero_infinity=True)
            sc.append({"pn": d[0][0], "k": d[0][1], "x0": d[1]["x0"], "pts0": d[1]["pts"][0], "loss_per_letter": float(l) / len(d[2]), "held_out": d[0][0] % 4 == A.fold})
    json.dump(sc, open(f"{A.out}/pairscore-f{A.fold}.json", "w")); print("final held-out CER", round(evaluate(), 3))
if __name__ == "__main__": main()
