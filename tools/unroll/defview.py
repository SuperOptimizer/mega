"""defview.py CTSLICE.pgm DEFDIR K BOX.txt UY UX OUT.png: one slab slice K's phase defects over the scan (half-res grid):
residues + red / - blue (dilated), label seams yellow, fractional phase as a faint hue stripe in a second panel."""
import sys, numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, zoom
ct = np.array(Image.open(sys.argv[1])).astype(np.float32)
R = np.load(f"{sys.argv[2]}/res_xy.npy", mmap_mode="r"); J = np.load(f"{sys.argv[2]}/jump_xy.npy", mmap_mode="r"); k = int(sys.argv[3])
t = open(sys.argv[4]).read().split(); oy, ox, h, w = int(t[2]) // 2, int(t[3]) // 2, int(sys.argv[8]) // 2, int(sys.argv[9]) // 2
uy, ux = float(sys.argv[5]) / 2, float(sys.argv[6]) / 2
c = ct[::2, ::2][oy:oy + h, ox:ox + w]
lo, hi = np.percentile(c[c > 0], [1, 99.5]); g = np.clip((c - lo) / (hi - lo), 0, 1) * 200
r = np.zeros((h, w), np.int8); rr = np.asarray(R[k]); r[:min(h, rr.shape[0] - oy), :min(w, rr.shape[1] - ox)] = rr[oy:oy + h, ox:ox + w]
j = np.asarray(J[k])[oy:oy + h, ox:ox + w] != 0
pos = binary_dilation(r > 0, iterations=3); neg = binary_dilation(r < 0, iterations=3); sj = binary_dilation(j, iterations=1)
img = np.stack([g, g, g], -1)
img[sj] = [255, 230, 0]; img[pos] = [255, 40, 40]; img[neg] = [60, 120, 255]
yy, xx = np.ogrid[:h, :w]; img[(np.abs(yy - (uy - oy)) < 4) & (np.abs(xx - (ux - ox)) < 4)] = [0, 255, 0]
Image.fromarray(img.astype(np.uint8)).resize((w * 2, h * 2), Image.NEAREST).save(sys.argv[7])
print("in view: residues", int((r != 0).sum()), "seam edges", int(j.sum()))
