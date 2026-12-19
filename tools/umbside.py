"""umbside.py UMB.json ORG [--scale S] [--out ZARR]: an array's umbilicus sidecar for mega2's MEGA2_UMB channels (unet2.h).
UMB.json: control_points [{x, y, z}] in a scan frame (Vesuvius umbilicus format); ORG "z,y,x": the array's voxel (0, 0, 0) in that
frame; S: frame voxels per array voxel (1: same voxel size; a 9.362 um array of a 2.4 um frame: 9.362 / 2.4). Writes ZARR.umb.txt
("z y x" per line, the array's own voxels, sorted by z; may lie outside the array) or prints it without --out."""
import json, sys

def main():
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    umb, org = a[0], [float(v) for v in a[1].split(",")]
    scale, out = 1.0, None
    if "--scale" in a: scale = float(a[a.index("--scale") + 1])
    if "--out" in a: out = a[a.index("--out") + 1]
    pts = json.load(open(umb))["control_points"]
    rows = sorted(((p["z"] - org[0]) / scale, (p["y"] - org[1]) / scale, (p["x"] - org[2]) / scale) for p in pts)
    txt = "# z y x: the umbilicus in this array's voxels (umbside.py %s org %s scale %g)\n" % (umb.split("/")[-1], a[1], scale)
    txt += "".join("%.2f %.2f %.2f\n" % r for r in rows)
    if out:
        open(out + ".umb.txt", "w").write(txt)
    else:
        sys.stdout.write(txt)

main()
