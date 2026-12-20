"""degrade.py: sanity renders for the CER metric: the open-data ds8 maps blurred / noised (CER must rise monotonically)"""
import sys, os, glob, numpy as np
from scipy import ndimage as ndi
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
R = os.environ.get("PAPYRUS_ROOT", "papyrus"); os.makedirs(f"{R}/deg", exist_ok=True)
segs = sorted(set(l.split()[0] for l in open(f"{R}/gt/colmap.tsv") if not l.startswith("#")))
arms = {"blur3": lambda a, r: ndi.gaussian_filter(a, 3), "blur6": lambda a, r: ndi.gaussian_filter(a, 6), "blur12": lambda a, r: ndi.gaussian_filter(a, 12),
        "noise": lambda a, r: a + r.normal(0, 60, a.shape), "dilate": lambda a, r: ndi.grey_dilation(ndi.gaussian_filter(a, 2), size=(9, 9)),
        "blur24": lambda a, r: ndi.gaussian_filter(a, 24), "blur40": lambda a, r: ndi.gaussian_filter(a, 40),
        "noise150": lambda a, r: a + ndi.gaussian_filter(r.normal(0, 150, a.shape), 3) * 3,
        "drop30": lambda a, r: a * (ndi.gaussian_filter(r.random(a.shape), 12) > np.quantile(ndi.gaussian_filter(r.random((512, 512)), 12), 0.3)),
        "drop60": lambda a, r: a * (ndi.gaussian_filter(r.random(a.shape), 12) > np.quantile(ndi.gaussian_filter(r.random((512, 512)), 12), 0.6))}
if len(sys.argv) > 1: arms = {k: v for k, v in arms.items() if k in sys.argv[1].split(",")}
for arm, fn in arms.items():
    with open(f"{R}/deg/{arm}.tsv", "w") as man:
        for s in segs:
            a = np.asarray(Image.open(f"{R}/src/od/{s}-ink-ds8.jpg").convert("L"), np.float32)
            b = np.clip(fn(a, np.random.default_rng(0)), 0, 255).astype(np.uint8); p = f"{R}/deg/{s}-{arm}.png"
            Image.fromarray(b).save(p); man.write(f"{s}\t{p}\t0.125\n")
    print(arm, flush=True)
with open(f"{R}/deg/ref.tsv", "w") as man:
    for s in segs: man.write(f"{s}\t{R}/src/od/{s}-ink-ds8.jpg\t0.125\n")
