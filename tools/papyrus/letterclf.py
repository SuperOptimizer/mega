"""letterclf.py: a small CNN classifying single traced letter masks (binary, any hand) into the 24 capitals, to spell real text
with other scrolls' traced letters. Trained on font-rendered letters (bookhand forms, thickened, warped) plus the Paris 4
traced masks of the glyph bank (glyphs.py: teaching shapes only; no Paris 4 shape is ever an output).
  python letterclf.py train BANK.npz OUT.pt          (reports accuracy on 20% of the Paris 4 masks held out)
  python letterclf.py apply OUT.pt LETTERS.npz OUT.npz   (adds cls, p to lettermasks.py output)"""
import sys, os, numpy as np, torch, torch.nn as nn
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import synth
S = 32
def norm(m):
    """binary mask -> S x S float, letter bbox scaled to fit (aspect kept), centred"""
    m = m > 0
    if not m.any(): return np.zeros((S, S), np.float32)
    ys, xs = np.where(m); m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32); k = (S - 4) / max(m.shape)
    z = ndi.zoom(m, k, order=1); out = np.zeros((S, S), np.float32); y0 = (S - z.shape[0]) // 2; x0 = (S - z.shape[1]) // 2
    out[y0:y0 + z.shape[0], x0:x0 + z.shape[1]] = z[:S, :S]; return out
def center_comp(lab):
    m = lab > 127; l, n = ndi.label(m, np.ones((3, 3)))
    if n == 0: return m
    c = np.array(m.shape) / 2; best = min(range(1, n + 1), key=lambda k: np.min(np.hypot(*(np.argwhere(l == k) - c).T)))
    return l == best
def font_letter(rng, ci):
    from PIL import Image, ImageDraw, ImageFont
    ch = synth.FORMS.get("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"[ci], "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"[ci]) if rng.random() < 0.85 else "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"[ci]
    f = ImageFont.truetype(synth.FONTS[rng.integers(len(synth.FONTS))], 64); im = Image.new("L", (110, 110), 0); ImageDraw.Draw(im).text((20, 5), ch, fill=255, font=f)
    a = np.asarray(im, np.float32) / 255; a = ndi.grey_dilation(a, size=(int(rng.integers(3, 9)),) * 2)
    Y, X = np.mgrid[0:110, 0:110].astype(np.float32); sh = rng.uniform(-0.25, 0.25)
    a = ndi.map_coordinates(a, [Y + rng.normal(0, 2, (1, 1)) * np.sin(X / rng.uniform(15, 40)), X + sh * (Y - 55)], order=1)
    return a > 0.5
class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Dropout(0.3), nn.Linear(512, 24))
    def forward(s, x): return s.f(x)
def aug(m, rng):
    m = ndi.rotate(m.astype(np.float32), rng.uniform(-12, 12), reshape=True, order=1) > 0.5
    if rng.random() < 0.5: m = ndi.binary_dilation(m, iterations=int(rng.integers(1, 3)))
    elif rng.random() < 0.3: m = ndi.binary_erosion(m) | (m & (rng.random(m.shape) < 0.1))
    return norm(m)
def train(bank, out):
    torch.set_num_threads(int(os.environ.get("PAPYRUS_THREADS", "2"))); rng = np.random.default_rng(0)
    b = np.load(bank); ix = np.where(b["has_lab"] > 0)[0]; P = [(center_comp(b["lab"][i]), int(b["cls"][i])) for i in ix]
    P = [p for p in P if p[0].sum() > 20]; perm = rng.permutation(len(P)); nt = len(P) // 5; test = [P[i] for i in perm[:nt]]; tr = [P[i] for i in perm[nt:]]
    m = Net(); opt = torch.optim.Adam(m.parameters(), 1e-3); ce = nn.CrossEntropyLoss()
    for step in range(3000):
        xs, ys = [], []
        for _ in range(64):
            if rng.random() < 0.4: x, y = tr[rng.integers(len(tr))]
            else: y = int(rng.integers(24)); x = font_letter(rng, y)
            xs.append(aug(x, rng)); ys.append(y)
        loss = ce(m(torch.from_numpy(np.array(xs))[:, None]), torch.tensor(ys)); opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 499:
            m.eval()
            with torch.no_grad(): pr = m(torch.from_numpy(np.array([norm(x) for x, _ in test]))[:, None]).argmax(1).numpy()
            m.train(); print(f"step {step + 1} loss {loss.item():.3f} held-out Paris 4 traced-letter acc {np.mean(pr == np.array([y for _, y in test])):.3f} (n {len(test)})", flush=True)
    torch.save(m.state_dict(), out)
def apply(model, letters, out):
    m = Net(); m.load_state_dict(torch.load(model)); m.eval(); L = dict(np.load(letters, allow_pickle=True))
    with torch.no_grad(): p = torch.softmax(m(torch.from_numpy(np.array([norm(x) for x in L["masks"]]))[:, None]), 1).numpy()
    L["cls"] = p.argmax(1); L["p"] = p.max(1); np.savez_compressed(out, **L)
    print(len(p), "letters; p>0.8:", int((L["p"] > 0.8).sum()), "per class:", " ".join(f"{'ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ'[c]}{int(((L['cls'] == c) & (L['p'] > 0.8)).sum())}" for c in range(24)))
if __name__ == "__main__":
    if sys.argv[1] == "train": train(sys.argv[2], sys.argv[3])
    else: apply(sys.argv[2], sys.argv[3], sys.argv[4])
