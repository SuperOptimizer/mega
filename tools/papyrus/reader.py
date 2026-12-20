"""reader.py: small CRNN + CTC line reader for Herculaneum ink renders (Paris 4 hand), used by the CER metric.
Folds hold out whole edition columns, so every known line is scored by a reader that never saw it.
  python reader.py train --fold K [--nfold 4] [--styles ds8,...] [--epochs N] [--out DIR]
Data: gt/lines.json strips from the open-data ink maps (src/od/<seg>-ink-ds8.jpg) + augmentation. CPU (torch), nice 19."""
import sys, os, json, argparse, time, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(__file__)); import ptext, synth
from scipy import ndimage as ndi
R = os.environ.get("PAPYRUS_ROOT", "papyrus"); H = 48
COLS = ["-15", "-14", "-11", "-10", "-9", "-8", "-7", "-6", "-4", "-3", "-2", "-1"]
def fold_of(col, nfold=4): return COLS.index(col) % nfold if col in COLS else -1

class CRNN(nn.Module):
    def __init__(s, nc=len(ptext.ALPHA) + 1):
        super().__init__()
        def blk(i, o, pool): return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), *( [nn.MaxPool2d(pool)] if pool else [])]
        s.cnn = nn.Sequential(*blk(1, 32, (2, 2)), *blk(32, 64, (2, 2)), *blk(64, 128, (2, 1)), *blk(128, 128, (2, 1)), *blk(128, 192, (3, 1)))
        s.rnn = nn.LSTM(192, 128, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2); s.fc = nn.Linear(256, nc)
    def forward(s, x):                       # x [B,1,48,W] -> log-probs [T,B,C], T = W/4
        f = s.cnn(x).squeeze(2).permute(0, 2, 1); f, _ = s.rnn(f); return s.fc(f).log_softmax(-1).permute(1, 0, 2)

def target(tok):
    """CTC target for a trainable line (visible core fully legible), else None"""
    st = "".join(s for _, s in tok); core = st.strip("lt")
    if not core or any(x not in "cu" for x in core): return None
    return [ptext.IDX[c] for c, s in tok if s in "cu"]

def augment(s, rng, strength=1.0):
    if rng.random() > strength: return s.astype(np.float32)
    s = s.copy()
    if rng.random() < 0.5: s = ndi.gaussian_filter(s, rng.uniform(0.3, 1.5))
    if rng.random() < 0.3: s = ndi.grey_dilation(s, size=(2, 2)) if rng.random() < 0.5 else ndi.grey_erosion(s, size=(2, 2))
    if rng.random() < 0.5: s = np.clip(s, 0, 1) ** rng.uniform(0.5, 2.0)
    if rng.random() < 0.5: s = s * rng.uniform(0.5, 1.2) + rng.uniform(-0.1, 0.2)
    if rng.random() < 0.5: s = s + rng.normal(0, rng.uniform(0.02, 0.15), s.shape)
    if rng.random() < 0.3:                                               # speckle like a noisy ink map
        s = s + (rng.random(s.shape) < rng.uniform(0.002, 0.03)) * rng.uniform(0.3, 1.0)
    if rng.random() < 0.3: s = (s > rng.uniform(0.3, 0.6)).astype(np.float32)
    return np.clip(s, 0, 1).astype(np.float32)

def make_strip(img, l, scale, rng=None):
    """the line's strip; with rng: jittered geometry (vertical offset, height, width scale)"""
    sp = l["sp"]; pts = np.array(l["pts"], np.float64); pad = 0.6
    if rng is not None:
        pts[:, 1] += rng.normal(0, 0.06) * sp; pad = rng.uniform(0.5, 0.7)
    s = ptext.strip(img, pts, l["x0"], l["x1"], sp, scale, out_h=H, pad=pad)
    if rng is not None and rng.random() < 0.7:
        w = max(16, int(s.shape[1] * rng.uniform(0.8, 1.25))); s = ndi.zoom(s, (1, w / s.shape[1]), order=1)
    return s

def styles_for(seg, styles):
    """open-data renders of a segment: ds8 (2.4 um scan, 8 level-0 px per px) and l1 (1.129 um scan, the ds8 grid x W_l1/W_ds8)"""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None; out = []
    base = f"{R}/src/od/{seg}-ink-ds8.jpg"
    for st in styles:
        p = f"{R}/src/od/{seg}-ink-{st}.jpg"
        if os.path.exists(p): out.append((st, p, 0.125 * Image.open(p).width / Image.open(base).width))
    return out

def train(A):
    torch.set_num_threads(A.threads); rng = np.random.default_rng(A.fold)
    lines = json.load(open(f"{R}/gt/lines.json")); data = []
    cache = {}
    for l in lines:
        t = target(l["tok"])
        if t is None or fold_of(l["col"], A.nfold) == A.fold: continue
        for st, p, sc in styles_for(l["seg"], A.styles.split(",")):
            if p not in cache: cache[p] = ptext.load(p)
            data.append((cache[p], sc, l, t))
    # null strips (empty target): blank papyrus below col -1 (20231016151002, left half only: the right half is score.py's null
    # test) and synthetic ink-map speckle. Without them the reader reads letters into noise (v0: 8.4 letters per blank strip).
    nb = f"{R}/src/od/20231016151002-ink-ds8.jpg"
    if nb not in cache: cache[nb] = ptext.load(nb)
    nulls = [(cache[nb], 0.125, {"pts": [[x, y], [x + 3000, y]], "x0": x, "x1": x + 3000, "sp": 2800.0}, [])
             for y in np.arange(19800, 30000, 700) for x in np.arange(2000, 13000, 1500)]
    nsyn = len(data) // 6
    print(f"fold {A.fold}: {len(data)} training strips, {len(nulls)} blank strips, {nsyn} speckle strips / epoch", flush=True)
    data_text = data; train_cols = [c for c in COLS if fold_of(c, A.nfold) != A.fold]
    m = CRNN()
    if A.init: m.load_state_dict(torch.load(f"{A.init}/fold{A.fold}.pt", map_location="cpu")); print("init", A.init, flush=True)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4); ctc = nn.CTCLoss(zero_infinity=True)
    per_ep = len(data) + min(len(nulls), len(data) // 6) + nsyn + int(A.synth * len(data))   # text + blank + speckle + synthetic
    spe = max(1, per_ep // A.batch); A.epochs = max(A.epochs, A.steps // spe + 1); steps = A.epochs * spe
    # CTC plateaus first: constant LR with light augmentation ramping up over the first 40%, cosine decay over the last 40%
    lam = lambda k: 1.0 if k < 0.6 * steps else 0.5 * (1 + np.cos(np.pi * (k - 0.6 * steps) / (0.4 * steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    t0 = time.time(); step = int(A.aug_from * steps)
    for ep in range(A.epochs):
        data = data_text + [nulls[i] for i in rng.choice(len(nulls), min(len(nulls), len(data_text) // 6), replace=False)] + [None] * nsyn + ["syn"] * int(A.synth * len(data_text))
        idx = rng.permutation(len(data)); tot = 0
        for b in range(0, len(idx) - A.batch + 1, A.batch):
            xs, ys = [], []
            for i in idx[b:b + A.batch]:
                if isinstance(data[i], str):
                    if A.glyphs and rng.random() < 0.5: a, txt = synth.strip_glyphs(rng, synth.glyph_bank(A.glyphs, train_cols), H)
                    else: a, txt = synth.strip(rng, H)
                    xs.append(augment(a, rng, 0.5)); ys.append([ptext.IDX[c] for c in txt]); continue
                if data[i] is None:                                    # speckle: random sparse blobs, empty target
                    w = int(rng.integers(250, 450)); z = (rng.random((H, w)) < rng.uniform(0.002, 0.03)).astype(np.float32)
                    z = ndi.gaussian_filter(ndi.grey_dilation(z, size=(int(rng.integers(1, 4)),) * 2), rng.uniform(0.5, 1.5)); z = z / max(z.max(), 1e-6)
                    xs.append(augment(z + rng.normal(0, 0.05, z.shape) + rng.uniform(0, 0.2), rng, 0.5)); ys.append([]); continue
                img, sc, l, t = data[i]; xs.append(augment(make_strip(img, l, sc, rng), rng, min(1.0, 0.2 + step / (0.4 * steps)))); ys.append(t)
            W = max(x.shape[1] for x in xs); W += (-W) % 4
            X = torch.zeros(len(xs), 1, H, W)
            for k, x in enumerate(xs): X[k, 0, :, :x.shape[1]] = torch.from_numpy(x)
            lp = m(X); T = lp.shape[0]
            loss = ctc(lp, torch.tensor(sum(ys, []), dtype=torch.long), torch.full((len(xs),), T, dtype=torch.long), torch.tensor([len(y) for y in ys]))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5); opt.step(); sched.step(); step += 1; tot += loss.item()
        if ep % 20 == 0 or ep == A.epochs - 1: print(f"ep {ep} loss {tot / max(1, len(idx) // A.batch):.3f} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(A.out, exist_ok=True); torch.save(m.state_dict(), f"{A.out}/fold{A.fold}.pt")

def pretrain(A):
    """synthetic-only pretraining (DCLP text without PHerc.Paris.4, font glyphs): no edition line is seen, so one model serves
    as the start of every fold"""
    torch.set_num_threads(A.threads); rng = np.random.default_rng(123)
    m = CRNN(); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4); ctc = nn.CTCLoss(zero_infinity=True)
    steps = A.steps; lam = lambda k: 1.0 if k < 0.7 * steps else 0.5 * (1 + np.cos(np.pi * (k - 0.7 * steps) / (0.3 * steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam); t0 = time.time(); tot = 0
    for step in range(steps):
        xs, ys = [], []
        for _ in range(A.batch):
            a, txt = synth.strip(rng, H); xs.append(augment(a, rng, 0.5)); ys.append([ptext.IDX[c] for c in txt])
        W = max(x.shape[1] for x in xs); W += (-W) % 4; X = torch.zeros(len(xs), 1, H, W)
        for k, x in enumerate(xs): X[k, 0, :, :x.shape[1]] = torch.from_numpy(x)
        lp = m(X); T = lp.shape[0]
        loss = ctc(lp, torch.tensor(sum(ys, []), dtype=torch.long), torch.full((len(xs),), T, dtype=torch.long), torch.tensor([len(y) for y in ys]))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5); opt.step(); sched.step(); tot += loss.item()
        if step % 200 == 199:
            print(f"step {step + 1} loss {tot / 200:.3f} {time.time() - t0:.0f}s", flush=True); tot = 0
            os.makedirs(A.out, exist_ok=True); sd = m.state_dict()
            for k in range(A.nfold): torch.save(sd, f"{A.out}/fold{k}.pt")

def load_readers(d, nfold=4):
    ms = []
    for k in range(nfold):
        m = CRNN(); m.load_state_dict(torch.load(f"{d}/fold{k}.pt", map_location="cpu")); m.eval(); ms.append(m)
    return ms

def decode(lp):
    """greedy CTC: string + per-char confidence (max prob of the emitting frame)"""
    p = lp.exp(); best = p.argmax(-1).tolist(); conf = p.max(-1).values.tolist(); s, c, prev = [], [], 0
    for k, (b, q) in enumerate(zip(best, conf)):
        if b and b != prev: s.append(ptext.ALPHA[b - 1]); c.append(q)
        prev = b
    return "".join(s), c

def read(m, strips):
    out = []
    with torch.no_grad():
        for s in strips:
            W = s.shape[1] + (-s.shape[1]) % 4; X = torch.zeros(1, 1, H, W); X[0, 0, :, :s.shape[1]] = torch.from_numpy(s)
            out.append(decode(m(X)[:, 0]))
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--nfold", type=int, default=4)
    ap.add_argument("--styles", default="ds8,l1"); ap.add_argument("--epochs", type=int, default=0); ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2); ap.add_argument("--init", default=""); ap.add_argument("--aug_from", type=float, default=0.0); ap.add_argument("--synth", type=float, default=0.5); ap.add_argument("--glyphs", default=""); ap.add_argument("--out", default=f"{R}/models/reader-v0")
    A = ap.parse_args()
    if A.cmd == "train": train(A)
    elif A.cmd == "pretrain": pretrain(A)
