"""tierb.py: Tier B learned ink-map denoiser, content-agnostic.
  train BLOCKS_GLOB NULL_RENDER OUT.pt [--steps N]   clean targets = letter-mask blocks (compose.py: other scrolls' traced
      letters in random order, never Paris 4), resized to the render's 9.6 um/px; inputs = the forward model: blur (stroke
      bleed), ink gain, dropout of ink (faded / missing strokes), a sheet-switch band (a strip shifted and re-blended),
      plus REAL blank-papyrus render texture from the left half of NULL_RENDER (the null box: no letters), additive.
  nullcheck OUT_B.png NULL_RENDER TEXT_RENDER TEXT_B.png   false-ink rate on the held-out right half of the null box vs
      the raw's at the matched threshold (the raw threshold giving the same ink fraction on a text render as B > 0.5)
  apply OUT.pt RENDER OUT.png   tiled inference (the right half of the null box stays the hallucination test).
The net (a small U-Net) maps a render to a clean ink probability; it never sees Paris 4 text or any reading."""
import sys, os, glob, numpy as np, torch, torch.nn as nn, cv2
from scipy import ndimage as ndi
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
P = 128; A_STROKE = (float(os.environ.get("TIERB_STROKE_LO", 200)), float(os.environ.get("TIERB_STROKE_HI", 320)))
class UNet(nn.Module):
    def __init__(s, c=24):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        s.e1, s.e2, s.e3 = blk(1, c), blk(c, 2 * c), blk(2 * c, 4 * c); s.d2, s.d1 = blk(6 * c, 2 * c), blk(3 * c, c); s.o = nn.Conv2d(c, 1, 1)
    def forward(s, x):
        a = s.e1(x); b = s.e2(nn.functional.max_pool2d(a, 2)); c = s.e3(nn.functional.max_pool2d(b, 2))
        b = s.d2(torch.cat([b, nn.functional.interpolate(c, scale_factor=2)], 1)); a = s.d1(torch.cat([a, nn.functional.interpolate(b, scale_factor=2)], 1))
        return s.o(a)
def thin(m, um, rng):
    """re-stroke a traced letter mask at the scan's stroke width (Paris 4 renders: ~250 um; traced labels ~550 um): skeleton
    dilated to a width drawn from 200-320 um"""
    from skimage.morphology import skeletonize
    sk = skeletonize(m > 0.5); r = rng.uniform(A_STROKE[0], A_STROKE[1]) / um / 2
    return (ndi.distance_transform_edt(~sk) <= r).astype(np.float32)
def load_blocks(pattern, f=9.362 / 9.6, um=9.6, seed=0):
    B = []; rng = np.random.default_rng(seed)
    for p in sorted(glob.glob(pattern)):
        for m in np.load(p, allow_pickle=True)["masks"]:
            m = cv2.resize(m, (int(m.shape[1] * f), int(m.shape[0] * f)), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            if min(m.shape) > P + 8: B.append(thin(m, um, rng))
    return B
def distractors(shape, rng):
    """bright non-ink structure with EMPTY targets: blobs (inclusions), arcs and crack edges, fibre bundles along the axes"""
    d = np.zeros(shape, np.float32); H, W = shape; Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    for _ in range(rng.integers(0, 5)):
        k = rng.integers(3)
        if k == 0:                                                               # blob / inclusion, 0.2-1.5 mm, elongated
            cy, cx = rng.uniform(0, H), rng.uniform(0, W); a, b = rng.uniform(10, 80), rng.uniform(5, 30); th = rng.uniform(0, np.pi)
            u = ((X - cx) * np.cos(th) + (Y - cy) * np.sin(th)) / a; v = (-(X - cx) * np.sin(th) + (Y - cy) * np.cos(th)) / b
            d += np.exp(-(u * u + v * v) * 2) * rng.uniform(0.3, 1.0)
        elif k == 1:                                                             # arc / crack edge
            cy, cx, R = rng.uniform(-H, 2 * H), rng.uniform(-W, 2 * W), rng.uniform(60, 400); w = rng.uniform(2, 10)
            d += np.exp(-((np.hypot(Y - cy, X - cx) - R) / w) ** 2) * rng.uniform(0.3, 1.0)
        else:                                                                    # fibre bundle along an axis
            if rng.random() < 0.5: d += np.exp(-((Y - rng.uniform(0, H)) / rng.uniform(1.5, 6)) ** 2) * rng.uniform(0.2, 0.7)
            else: d += np.exp(-((X - rng.uniform(0, W)) / rng.uniform(1.5, 6)) ** 2) * rng.uniform(0.2, 0.7)
    return np.clip(d, 0, 1)
def forward_model(clean, bg, rng):
    x = ndi.gaussian_filter(clean, rng.uniform(0.8, 3.0))
    if rng.random() < 0.7:                                                      # patchy fading / missing strokes
        fade = ndi.gaussian_filter(rng.random(clean.shape), rng.uniform(3, 10)); fade = (fade - fade.min()) / (np.ptp(fade) + 1e-6)
        x = x * np.clip(fade * rng.uniform(1.0, 2.5) - rng.uniform(0, 0.6), 0, 1)
    if rng.random() < 0.2:                                                      # sheet switch: a band from elsewhere, shifted
        y0 = rng.integers(0, P - 20); h = rng.integers(6, 30); x[y0:y0 + h] = np.roll(x[y0:y0 + h], rng.integers(-20, 20), 1) * rng.uniform(0, 1)
    gain = rng.uniform(40, 110) / 255; dis = distractors(clean.shape, rng) * rng.uniform(25, 80) / 255
    return np.clip(bg + gain * x + dis, 0, 1).astype(np.float32)
def train(pattern, null, out, steps):
    torch.set_num_threads(int(os.environ.get("PAPYRUS_THREADS", "2"))); rng = np.random.default_rng(0)
    B = load_blocks(pattern); nr = np.asarray(Image.open(null).convert("L")).astype(np.float32) / 255; nr = nr[:, : nr.shape[1] // 2]
    valid = nr > 0.02; print(len(B), "clean blocks; null texture", nr.shape, flush=True)
    m = UNet(); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    bce = nn.BCEWithLogitsLoss()
    for step in range(steps):
        xs, ys = [], []
        for _ in range(16):
            b = B[rng.integers(len(B))]; y0, x0 = rng.integers(0, b.shape[0] - P), rng.integers(0, b.shape[1] - P); c = b[y0:y0 + P, x0:x0 + P]
            if rng.random() < 0.25: c = np.zeros_like(c)                          # blank targets: no letters out of texture
            while True:
                v0, u0 = rng.integers(0, nr.shape[0] - P), rng.integers(0, nr.shape[1] - P)
                if valid[v0:v0 + P, u0:u0 + P].mean() > 0.95: break
            bg = nr[v0:v0 + P, u0:u0 + P] * rng.uniform(0.8, 1.2) + rng.uniform(-0.05, 0.05)
            xs.append(forward_model(c, bg, rng)); ys.append((c > 0.5).astype(np.float32))
        X = torch.from_numpy(np.array(xs))[:, None]; Y = torch.from_numpy(np.array(ys))[:, None]
        X = (X - X.mean((2, 3), keepdim=True)) / (X.std((2, 3), keepdim=True) + 0.05)
        loss = bce(m(X), Y); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 250 == 249: print(f"step {step + 1} loss {loss.item():.4f}", flush=True)
    torch.save(m.state_dict(), out)
def apply(model, render, out, T=512, pad=32):
    torch.set_num_threads(int(os.environ.get("PAPYRUS_THREADS", "2"))); m = UNet(); m.load_state_dict(torch.load(model, map_location="cpu")); m.eval()
    r = np.asarray(Image.open(render).convert("L")).astype(np.float32) / 255; H, W = r.shape; o = np.zeros_like(r)
    # per-tile normalisation as in training, but with a 512 px window (training used 128 px patches: same statistics scale)
    with torch.no_grad():
        for y in range(0, H, T):
            for x in range(0, W, T):
                ya, xa, yb, xb = max(0, y - pad), max(0, x - pad), min(H, y + T + pad), min(W, x + T + pad); t = r[ya:yb, xa:xb]
                hh, ww = t.shape; ph, pw = (-hh) % 4, (-ww) % 4; t = np.pad(t, ((0, ph), (0, pw)), mode="reflect")
                X = torch.from_numpy(t)[None, None]; X = (X - X.mean()) / (X.std() + 0.05)
                p = torch.sigmoid(m(X))[0, 0, :hh, :ww].numpy(); o[y:y + T, x:x + T] = p[y - ya:y - ya + min(T, H - y), x - xa:x - xa + min(T, W - x)]
    Image.fromarray((o * 255).astype(np.uint8)).save(out)
def nullcheck(nb, nr, tr, tb):
    ld = lambda p: np.asarray(Image.open(p).convert("L")).astype(np.float32) / 255
    nb, nr, tr, tb = ld(nb), ld(nr), ld(tr), ld(tb); fr = (tb > 0.5).mean(); t = np.quantile(tr[tr > 0.02], 1 - fr)
    h = nr.shape[1] // 2; v = nr[:, h:] > 0.02
    rb, rr = float((nb[:, h:][v] > 0.5).mean()), float((nr[:, h:][v] > t).mean())
    print(f"text ink fraction (B>0.5) {fr:.4f}; matched raw threshold {t:.3f}; null held-out half false ink: B {rb:.4f}  raw {rr:.4f}  ->", "PASS" if rb <= rr else "FAIL")
if __name__ == "__main__":
    if sys.argv[1] == "nullcheck": nullcheck(*sys.argv[2:6]); sys.exit()
    if sys.argv[1] == "train": train(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 3000)
    else: apply(sys.argv[2], sys.argv[3], sys.argv[4])
