"""degrade.py: mega's M1 realistic downscale, ESRF ~2.4 um -> a 9.362 um scan that looks like a real ESRF 8-9 um one (model fitted by
tools/degfit.py on the registered 9 / 2.4 um pairs).

  downscale(v, src_um, model, rng): v (u8 or float, z y x, src_um voxels) -> u8 at 9.362 um:
    plain resample (a box filter of the scale's width, then trilinear sampling at the 9.362 um voxel centres; what degfit calls the
    plain resample), then the anisotropic gaussian, the intensity curve, and noise with the fitted spectrum and level.
  As a script: degrade.py MODEL.json IN.zarr OUT.zarr SRC_UM [--box Z Y X DZ DY DX] [--seed S]"""
import json, sys
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter

VS = 9.362

def plain(v, src_um):
    s = VS / src_um
    w = max(int(round(s)), 1); f = uniform_filter(v.astype(np.float32), size=w, mode="nearest")
    n = np.floor((np.array(v.shape) - 1) / s).astype(int) + 1
    # (an even-width uniform_filter's output i is the mean over [i - w/2, i + w/2 - 1], centred at i - 0.5: sample it half a voxel on, so
    #  voxel k is the box around its own centre k*s + (s-1)/2; before 12-20 every plain() volume sat half a source voxel low on each axis)
    g = [np.arange(k) * s + (s - 1) / 2 + (0.5 if w % 2 == 0 else 0.0) for k in n]
    zz, yy, xx = np.meshgrid(*g, indexing="ij")
    return map_coordinates(f, [zz, yy, xx], order=1, mode="nearest")

def noise(shape, model, rng):
    P = np.array(model["noise_psd"]); NB = len(P)
    k = [np.fft.fftfreq(n) for n in shape]
    kk = np.sqrt(k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None, :] ** 2)
    amp = np.sqrt(np.interp(kk / 0.5 * NB, np.arange(NB) + 0.5, P))
    w = np.real(np.fft.ifftn(np.fft.fftn(rng.standard_normal(shape)) * amp))
    return w / w.std()

def degrade9(p, model, rng):
    m = gaussian_filter(p, (model["sigma_z"], model["sigma_xy"], model["sigma_xy"]))
    m = np.interp(m, model["curve_src"], model["curve_dst"])
    sd = np.array(model["noise_sd_by_level"])
    out = m + noise(m.shape, model, rng) * np.interp(m / model["level_bin"], np.arange(len(sd)), sd)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8) * (p > 0)

def downscale(v, src_um, model, rng):
    return degrade9(plain(v, src_um), model, rng)

if __name__ == "__main__":
    import zarr
    from numcodecs import Blosc
    model = json.load(open(sys.argv[1])); src = zarr.open(sys.argv[2], mode="r"); um = float(sys.argv[4])
    box = [0, 0, 0, *src.shape]; seed = 0
    for i, a in enumerate(sys.argv):
        if a == "--box": box = [int(x) for x in sys.argv[i + 1:i + 7]]
        if a == "--seed": seed = int(sys.argv[i + 1])
    z, y, x, dz, dy, dx = box
    out = downscale(src[z:z + dz, y:y + dy, x:x + dx], um, model, np.random.default_rng(seed))
    o = zarr.open(sys.argv[3], mode="w", shape=out.shape, chunks=(128, 128, 128), dtype="u1",
                  compressor=Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE), zarr_format=2)
    o[:] = out
    print(sys.argv[3], out.shape)
