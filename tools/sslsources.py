"""sslsources.py OUT.tsv: the M2 feed's sources (`mega feed`): every u8 "-masked.zarr" volume on the open-data bucket that SSL may
read, with the pyramid level nearest 9.362 um and the level-0 z range it may read.

Excluded: the Grand Prize volumes' reserved top third (zmax = data/reserved.tsv's reserved_z0) and every other scan of those 13
scrolls (wholly reserved, as `build/reserved` says); fragments 5 and 6 (PHerc1667Cr1Fr3, PHerc51Cr4Fr8: the harness); the Paris 4
held-out band (z 50000-55000 of 20260411134726, the harness; zex); non-u8 volumes and scans coarser than 12 um (listed in comments).
Columns: name scroll scan um level lum url zyx(shape at level) chunk zmax zex0 zex1 fine flevel
  url: the volume's base (levels at url/L); zmax / zex0 / zex1: level-0 z; fine: um < 3 (then flevel, the level nearest 9.362 / 4 um, gives the up-res targets)."""
import json, re, sys, urllib.request
S3 = "https://vesuvius-challenge-open-data.s3.amazonaws.com"
SKIP_SCROLLS = {"PHerc1667Cr1Fr3", "PHerc51Cr4Fr8", "_test", "_thumbnails", "metadata"}
HOLD = {"20260411134726": (50000, 55000)}

def ls(prefix):
    out, tok = [], None
    while True:
        u = f"{S3}/?list-type=2&delimiter=/&prefix={prefix}" + (f"&continuation-token={urllib.parse.quote(tok)}" if tok else "")
        x = urllib.request.urlopen(u, timeout=60).read().decode()
        out += re.findall(r"<Prefix>([^<]+)</Prefix>", x)[1 if prefix else 0:]
        m = re.search(r"<NextContinuationToken>([^<]+)<", x)
        if not m: return [p for p in out if p != prefix]
        tok = m.group(1)

def zarray(u):
    try: return json.load(urllib.request.urlopen(u + "/.zarray", timeout=60))
    except Exception: return None

import urllib.parse
res, gp_scrolls = {}, set()
for ln in open(__file__.rsplit("/", 2)[0] + "/data/reserved.tsv"):
    if ln.startswith("#") or not ln.strip(): continue
    f = ln.split("\t")
    if int(f[6]) > 0: res[(f[0], f[1])] = int(f[6]); gp_scrolls.add(f[0])
rows, notes = [], []
for sp in ls(""):
    scroll = sp.rstrip("/")
    if scroll in SKIP_SCROLLS: continue
    for vp in ls(f"{scroll}/volumes/"):
        v = vp.rstrip("/").split("/")[-1]
        if not v.endswith(".zarr") or "vcd3d" in v: continue
        m = re.match(r"(\d{14})-([0-9.]+)um", v)
        if not m: notes.append(f"# {scroll} {v}: no scan/um in the name"); continue
        scan, um = m.group(1), float(m.group(2))
        if um > 12: notes.append(f"# {scroll} {scan}: {um:g} um (coarser than 12 um)"); continue
        if scroll in gp_scrolls and (scroll, scan) not in res: notes.append(f"# {scroll} {scan}: reserved (another scan of a Grand Prize scroll)"); continue
        url = f"{S3}/{scroll}/volumes/{v}"
        a0 = zarray(url + "/0")
        if not a0: notes.append(f"# {scroll} {scan}: no level-0 .zarray"); continue
        if a0["dtype"] not in ("|u1", "<u1", "u1"): notes.append(f"# {scroll} {scan}: dtype {a0['dtype']} (not u8)"); continue
        L = 0
        while um * 2 ** (L + 1) <= 9.362 * 1.15: L += 1
        aL = zarray(f"{url}/{L}") if L else a0
        while aL is None and L > 0: L -= 1; aL = zarray(f"{url}/{L}") if L else a0
        Lf = 0
        while um < 3 and um * 2 ** (Lf + 1) <= 9.362 / 4 * 1.15: Lf += 1
        zmax = res.get((scroll, scan), a0["shape"][0])
        zex = HOLD.get(scan, (0, 0))
        rows.append([f"{scroll}-{scan}-{um:g}um", scroll, scan, f"{um:g}", L, f"{um * 2 ** L:.4g}", url, ",".join(map(str, aL["shape"])),
                     aL["chunks"][0], zmax, zex[0], zex[1], int(um < 3), Lf])
        print(*rows[-1][:6], aL["shape"], file=sys.stderr)
with open(sys.argv[1], "w") as f:
    f.write(__doc__.replace("\n", "\n# ").join(["# ", ""]) + "\n")
    f.write("#name\tscroll\tscan\tum\tlevel\tlum\turl\tzyx\tchunk\tzmax\tzex0\tzex1\tfine\tflevel\n")
    for r in rows: f.write("\t".join(map(str, r)) + "\n")
    for n in notes: f.write(n + "\n")
print(f"{len(rows)} sources, {len(notes)} excluded", file=sys.stderr)
