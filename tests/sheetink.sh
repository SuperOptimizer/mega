#!/bin/sh
# mega sheetink on synthetic scans of round sheets and on the CPU, its nets test patterns (MEGA_INFER_FAKE): the same bytes whole, in slabs,
# killed and restarted, over HTTP and with any number of threads; a crop's ink hangs on nothing outside it.
#   sh tests/sheetink.sh [build/mega]
set -u
M=$(realpath "${1:-build/mega}")
export MCUDA_BACKEND=cpu MEGA_INFER_FAKE=1
D=$(mktemp -d "${TMPDIR:-/tmp}/megasheet.XXXXXX") || exit 1
trap 'rm -rf "$D"' EXIT
P=${PYTHON:-python3}; "$P" -c '' 2> /dev/null || P=python   # (on Windows python3 may be the Store's stub)
"$P" -I - "$M" "$D" <<'PY'
import sys, os, json, subprocess, random, threading, http.server, functools, math
M, D = sys.argv[1:3]
random.seed(7)
fails = []
def check(name, ok, why=""):
    print(("ok    " if ok else "FAIL  ") + name + (": " + why if why and not ok else ""), flush=True)
    if not ok: fails.append(name)
sh, uy, ux = [330, 420, 400], 150, 190
def value(y, x):   # sheets 14 voxels apart round (uy, ux), 6 thick, soft edges
    d = math.hypot(y + .5 - uy, x + .5 - ux) / 14; f = abs(d - round(d)) * 14
    return int(40 + 160 / (1 + math.exp((f - 3) * 2)))
plane = [bytes(value(y, x) if math.hypot(y - uy, x - ux) < 175 else 0 for x in range(sh[2])) for y in range(sh[1])]
def volume(p, hurt=None):   # hurt (z y x side): other voxels everywhere outside that crop
    os.makedirs(p)
    json.dump(dict(zarr_format=2, shape=sh, chunks=[128]*3, dtype="|u1", compressor=None, fill_value=0, order="C", filters=None, dimension_separator="/"), open(p + "/.zarray", "w"))
    rnd = random.Random(3); full = []
    for z in range(sh[0]):
        nz = rnd.randbytes(sh[1]*sh[2]).translate(bytes(v*24//256 for v in range(256)))
        full.append([bytes(a + b if a else 0 for a, b in zip(plane[y], nz[y*sh[2]:(y+1)*sh[2]])) for y in range(sh[1])])
    if hurt:
        z0, y0, x0, s = hurt
        for z in range(sh[0]):
            for y in range(sh[1]):
                n = rnd.randbytes(sh[2])
                full[z][y] = n if not (z0 <= z < z0 + s and y0 <= y < y0 + s) else n[:x0] + full[z][y][x0:x0+s] + n[x0+s:]
    for cz in range(-(-sh[0]//128)):
        for cy in range(-(-sh[1]//128)):
            for cx in range(-(-sh[2]//128)):
                b = bytearray(128**3)
                for z in range(min(128, sh[0]-cz*128)):
                    for y in range(min(128, sh[1]-cy*128)):
                        r = full[cz*128+z][cy*128+y][cx*128:cx*128+128]; o = (z*128+y)*128; b[o:o+len(r)] = r
                if any(b):
                    f = "%s/%d/%d/%d" % (p, cz, cy, cx); os.makedirs(os.path.dirname(f), exist_ok=True); open(f, "wb").write(b)
def crc32c(b, T=[]):
    if not T:
        for i in range(256):
            for _ in range(8): i = i >> 1 ^ (0x82f63b78 if i & 1 else 0)
            T.append(i)
    c = 0xffffffff
    for x in b: c = T[(c ^ x) & 255] ^ c >> 8
    return c ^ 0xffffffff
def sharded(p, q, codec=(), hurt=False):   # q: the array p as a v3 one, shards of 256^3 holding plain chunks of 64^3
    os.makedirs(q); W, w = 256, 64
    cf = dict(chunk_shape=[w]*3, codecs=[{"name": "bytes"}, *codec], index_codecs=[{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}], index_location="end")
    json.dump(dict(shape=sh, data_type="uint8", chunk_grid={"name": "regular", "configuration": {"chunk_shape": [W]*3}}, chunk_key_encoding={"name": "default", "configuration": {"separator": "/"}},
                   fill_value=0, codecs=[{"name": "sharding_indexed", "configuration": cf}], attributes={}, zarr_format=3, node_type="array"), open(q + "/zarr.json", "w"), indent=2)
    raw = {}
    for cz in range(-(-sh[0]//W)):
        for cy in range(-(-sh[1]//W)):
            for cx in range(-(-sh[2]//W)):
                body = bytearray(); ix = bytearray()
                for i in range(64):
                    g = (cz*4 + i//16, cy*4 + i//4 % 4, cx*4 + i % 4); k = tuple(e//2 for e in g); f = "%s/%d/%d/%d" % (p, *k)
                    if k not in raw: raw[k] = open(f, "rb").read() if os.path.exists(f) else None
                    b = raw[k] and b"".join(raw[k][o:o+w] for z in range(w) for y in range(w) for o in [((g[0]%2*w + z)*128 + g[1]%2*w + y)*128 + g[2]%2*w])
                    if b and any(b): ix += len(body).to_bytes(8, "little") + len(b).to_bytes(8, "little"); body += b
                    else: ix += b"\xff"*16
                if body: f = "%s/c/%d/%d/%d" % (q, cz, cy, cx); os.makedirs(os.path.dirname(f), exist_ok=True); open(f, "wb").write(body + ix + (crc32c(ix) ^ hurt).to_bytes(4, "little"))
def cmd(z, o, *a): return [M, "sheetink", "none", "none", z, o, "--umb", "%d,%d" % (uy, ux), "--minarea", "800", *a]
def run(z, o, *a, ok=True):
    r = subprocess.run(cmd(z, o, *a), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if ok and r.returncode: print(r.stdout.decode()[-1500:])
    return r
def files(o):
    d = {f: open(o + "/" + f, "rb").read() for f in ("crops.u8", "coverage.u8", "layers.u8")}
    for r, _, fs in os.walk(o + "/ink.zarr"):
        for f in fs: d[os.path.relpath(r + "/" + f, o).replace(os.sep, "/")] = open(r + "/" + f, "rb").read()
    return d
def rep(o): return [json.load(open(o + "/" + f)) for f in os.listdir(o) if f.startswith("run-")][0]
v = D + "/ct.zarr"; volume(v)
for C, G in ((224, 96), (192, 128)):
    A = ["--crop", str(C), "--step", str(G)]; t = "crop %d step %d" % (C, G); d = "%s/%d-" % (D, C)
    r = run(v, d + "w", *A, "--jobs", "6"); ref = files(d + "w"); R = rep(d + "w")
    print("      ", {k: R[k] for k in ("s", "crops_run", "no_field", "no_band", "folded", "wsm_tiles", "tiles_shared", "sheets", "chunks_written", "voxels_predicted", "sheet_core_s", "sums_peak_gb")})
    check(t + " finds sheets, no tile left", R["crops_run"] > 4 and R["sheets"] > 20 and R["voxels_predicted"] > 10**6 and b"BUG" not in r.stdout and set(ref["layers.u8"]) == {1})
    c = ref["coverage.u8"]; nc = [-(-s//128) for s in sh]
    check(t + " coverage codes", all((c[q] == 2) == ("ink.zarr/%d/%d/%d" % (q//(nc[1]*nc[2]), q//nc[2] % nc[1], q % nc[2]) in ref) for q in range(len(c))))
    run(v, d + "j", *A, "--jobs", "1"); check(t + " one sheet thread = six", files(d + "j") == ref)
    for k in (2, 0, 1): run(v, d + "s", *A, "--slab", "%d/3" % k)
    check(t + " 3 slabs = whole", files(d + "s") == ref)
    # several processes at once, one OUTDIR: slabs; z ranges; one of them killed and started again beside the others
    def go(o, *a): return subprocess.Popen(cmd(v, o, *A, *a), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    def at_once(o, parts): return [p.wait() for p in [go(o, *a) for a in parts]]
    bad = []
    for k in range(4):
        rc = at_once(d + "p%d" % k, [("--slab", "%d/3" % i) for i in range(3)])
        if any(rc) or files(d + "p%d" % k) != ref: bad.append((k, rc))
    check(t + " 3 slabs at once in one OUTDIR = whole, 4 times", not bad, str(bad))
    cut = nc[0]//2*128; rc = at_once(d + "z", [("--z", "0", str(cut)), ("--z", str(cut), str(sh[0]))])
    check(t + " 2 z ranges at once in one OUTDIR = whole", not any(rc) and files(d + "z") == ref, str(rc))
    a, b = go(d + "q", "--slab", "0/2"), go(d + "q", "--slab", "1/2")
    try: b.wait(R["s"]*.35); cutoff = False
    except subprocess.TimeoutExpired: b.kill(); b.wait(); cutoff = True
    b = go(d + "q", "--slab", "1/2"); rc = [a.wait(), b.wait()]
    check(t + " one of 2 slabs killed and started again beside the other = whole", cutoff and not any(rc) and files(d + "q") == ref, str((cutoff, rc)))
    # an OUTDIR each (cards on different machines): no chunk in two of them, together the whole
    at_once(d + "e0", [("--slab", "0/2")]); at_once(d + "e1", [("--slab", "1/2")])
    e = [{k: x for k, x in files(d + "e%d" % i).items() if k.startswith("ink.zarr/") and not k.endswith(".zarray")} for i in (0, 1)]
    check(t + " 2 slabs in an OUTDIR each: put together = whole", all(e) and not set(e[0]) & set(e[1]) and {**e[0], **e[1]} == {k: x for k, x in ref.items() if k.startswith("ink.zarr/") and not k.endswith(".zarray")})
    run(v, d + "n", *A, "--split", "0"); off = files(d + "n"); R0 = rep(d + "n"); x = [(a, b) for a, b in zip(off["crops.u8"], ref["crops.u8"]) if a != b]
    check(t + " --split 0 drops the folded crops, 1 reads them", R0["folded"] > 0 and R["folded"] < R0["folded"] and set(x) == {(5, 1)} and R["sheets"] > R0["sheets"], str((R0["folded"], R["folded"], R0["sheets"], R["sheets"], x[:3])))
    # a folded crop (it holds the umbilicus), with other voxels everywhere outside it
    o = (G, 0, G); fv = "%s/fold%d.zarr" % (D, C); volume(fv, (*o, C)); l = D + "/fold.txt"; open(l, "w").write("%d %d %d\n" % o)
    run(v, d + "f0", *A, "--only", l, "--split", "0"); run(v, d + "f1", *A, "--only", l); run(fv, d + "f2", *A, "--only", l)
    check(t + " a folded crop's ink hangs on nothing outside it", rep(d + "f0")["folded"] == 1 and rep(d + "f1")["sheets"] > 3 and files(d + "f1") == files(d + "f2"), str([(rep(d + k)["folded"], rep(d + k)["sheets"]) for k in ("f0", "f1", "f2")]))
    if C != 224: continue
    kills = 0
    for a in range(60):
        pr = subprocess.Popen(cmd(v, d + "k", *A), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try: pr.wait(R["s"] * (.15 + .1*a)); break
        except subprocess.TimeoutExpired: pr.kill(); pr.wait(); kills += 1
    check(t + " killed %d times, then = whole" % kills, kills > 1 and pr.returncode == 0 and files(d + "k") == ref)
    check(t + " another run's directory refused", run(v, d + "w", *A, "--ink", "3,1", ok=False).returncode != 0)
    class H(http.server.SimpleHTTPRequestHandler):
        n = ranged = 0
        def log_message(self, *a): pass
        def do_GET(self):
            H.n += 1
            if H.n % 7 == 3 and not self.path.endswith(".zarray") and "999999" not in self.path: return self.send_error(503)
            g = self.headers.get("Range"); f = self.translate_path(self.path)
            if not g or not os.path.isfile(f): return super().do_GET()
            a, e = g[6:].split("-"); n = os.path.getsize(f); a, e = (int(a), int(e)) if a else (n - int(e), n - 1); H.ranged += 1
            self.send_response(206); self.send_header("Content-Range", "bytes %d-%d/%d" % (a, e, n)); self.send_header("Content-Length", str(e - a + 1)); self.end_headers()
            fh = open(f, "rb"); fh.seek(a); self.wfile.write(fh.read(e - a + 1)); fh.close()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(H, directory=D)); threading.Thread(target=srv.serve_forever, daemon=True).start()
    run("http://127.0.0.1:%d/ct.zarr" % srv.server_port, d + "h", *A)
    run("http://127.0.0.1:%d/ct.zarr" % srv.server_port, d + "e", *A, "--lattice", "body"); run(v, d + "el", *A, "--lattice", "body")
    q = D + "/sh.zarr"; sharded(v, q); sharded(v, D + "/bad.zarr", hurt=True); u = "http://127.0.0.1:%d/" % srv.server_port; run(u + "sh.zarr", d + "v3", *A); srv3 = files(d + "v3") == ref and H.ranged > 50
    sharded(v, D + "/lossy.zarr", codec=[{"name": "vc-delta3d", "configuration": {"predictor": "fast", "quant": 4}}])
    rb, rl = run(u + "bad.zarr", d + "v3b", *A, ok=False), run(u + "lossy.zarr", d + "v3l", *A, ok=False); no = run(u + "none.zarr", d + "no", *A, ok=False); srv.shutdown()
    check(t + " an address with no array: refused at once", no.returncode != 0 and b"no array there" in no.stdout)
    left = [f for r_, _, fs in os.walk(d + "v3/ct-cache-0-1") for f in fs if f not in (".zarray", "url.txt") and not f.startswith("curl")]
    check(t + " a sharded copy over HTTP = local, cache emptied", srv3 and not left, str((H.ranged, left[:3])))
    check(t + " a damaged shard index, a lossy copy: refused", rb.returncode != 0 and b"damaged" in rb.stdout and rl.returncode != 0 and b"lossy" in rl.stdout)
    run(v, d + "t4", *A, "--tiles", "4"); q4 = rep(d + "t4")
    check(t + " four tiles a crop: half the tiles, most of the ink", q4["wsm_tiles"] * 2 == R["wsm_tiles"] and q4["voxels_predicted"] > .8 * R["voxels_predicted"], str((q4["wsm_tiles"], q4["voxels_predicted"], q4["sheets"])))
    run(v, d + "k0", *A, "--ink", "9,9", "--cap", "0"); run(v, d + "k1", *A, "--ink", "9,9", "--cap", "1"); run(v, d + "k2", *A, "--ink", "30,2", "--cap", "1"); k0, k1, k2 = (rep(d + "k%d" % i)["voxels_predicted"] for i in range(3))
    check(t + " half way to the next sheet is as far as ink goes", R["voxels_predicted"] < k1 < k0 and k2 < k0 * 1.5, str((R["voxels_predicted"], k1, k0, k2)))
    check(t + " body lattice: HTTP = local, other than cubic", files(d + "e") == files(d + "el") != ref and files(d + "e")["crops.u8"].count(6) > 0)
    left = [f for r_, _, fs in os.walk(d + "h/ct-cache-0-1") for f in fs if f not in (".zarray", "url.txt") and not f.startswith("curl")]
    check(t + " over HTTP = local, cache emptied", files(d + "h") == ref and not left, str(left[:3]))
    # one crop, with other voxels everywhere outside it
    o = (96, 192, 176); hv = D + "/hurt.zarr"; volume(hv, (*o, C)); l = D + "/one.txt"; open(l, "w").write("%d %d %d\n" % o)
    run(v, d + "1", *A, "--only", l, "--turn", "0"); run(hv, d + "2", *A, "--only", l, "--turn", "0"); a, b = files(d + "1"), files(d + "2")
    n = [rep(d + k)["sheets"] for k in "12"]
    X = [*A, "--only", l, "--turn-from", "0,0"]; run(v, d + "r1", *X); run(hv, d + "r2", *X); r1, r2 = files(d + "r1"), files(d + "r2")
    check(t + " turned to the fibres: the same voxels, other ink, nothing from outside the crop", r1 == r2 != a and rep(d + "r1")["voxels_predicted"] == rep(d + "1")["voxels_predicted"])
    run(v, d + "r3", *A, "--only", l, "--turn-from", "46,0"); check(t + " a crop under the limits is read as without --turn: the same bytes", files(d + "r3") == a)
    run(v, d + "ks", *A, "--only", l, "--sheets", "1", "--turn", "0"); k = d + "ks/sheets/"; ix = [q.split("\t") for q in open(k + "index.tsv")]
    check(t + " --sheets 1: the same ink, and every sheet kept with both reads", files(d + "ks") == a and len(ix) == n[0] == rep(d + "ks")["sheets"] and all(os.path.getsize(k + f) == n[0]*C*C for f in ("ink-r.u8", "ink-f.u8")) and open(k + "ink-r.u8", "rb").read() != open(k + "ink-f.u8", "rb").read())
    # --average with straight tables: the fake readers give v4 = p, v3 = 1 - p, Studio = the sheet's own CT
    tb = D + "/ranks.txt"; open(tb, "w").write("# a test\n" + "".join("%.9g %.9g %.9g\n" % ((i/255,)*3) for i in range(256)))
    V = [*A, "--average", "none", "none", tb]
    run(v, d + "v", *V); av = files(d + "v"); run(v, d + "v1", *V, "--jobs", "1"); run(v, d + "vk", *V, "--sheets", "1"); m = d + "vk/sheets/"
    u, w = open(m + "readers-r.u8", "rb").read(), open(m + "ink-r.u8", "rb").read(); nk = rep(d + "vk")["sheets"]; C2 = C*C
    good = len(u) == 3*nk*C2 and len(w) == nk*C2 and any(w); lit = 0
    for i in range(0, nk if good else 0, 5):
        a4, a3, st = (u[(3*i + j)*C2:(3*i + j + 1)*C2] for j in range(3)); q = w[i*C2:(i + 1)*C2]
        for x in range(0, C2, 7):
            if a4[x] or a3[x] or st[x]: lit += st[x] > 0; good = good and abs(q[x] - (a4[x] + a3[x] + st[x])/3) < .51 and (not (a4[x] or a3[x]) or a4[x] + a3[x] in (255, 256))
    check(t + " --average: other ink on the same chunks, the mean of the three ranks, one thread = six", good and lit > 1000 and files(d + "v1") == av == files(d + "vk") and av != ref and av["coverage.u8"] == ref["coverage.u8"], str((good, lit, nk)))
    for j in ("a", "b"): run(v if j == "a" else hv, d + "vo" + j, *V, "--only", l)
    check(t + " --average: a crop's ink hangs on nothing outside it", files(d + "voa") == files(d + "vob") and rep(d + "voa")["sheets"] > 3)
    open(tb, "w").write("0 0 0\n" * 255); check(t + " --average: a short table is refused", run(v, d + "vx", *V, ok=False).returncode != 0)
    if C == 224:   # an umbilicus file as the challenge publishes them, out of order here; one of another scan's voxels
        P = [[300, uy + 9, ux - 4], [0, uy, ux], [120, uy + 3, ux]]; J = D + "/umb.json"; T = D + "/umb.txt"; F = D + "/far.json"
        pts = lambda P: dict(control_points=[dict(x=x, y=y, z=z, score=100) for z, y, x in P], metadata=dict(z_grid_spacing=0, total_points=len(P), volume="ct.zarr", voxelsize_um=9.362))
        json.dump(pts(P), open(J, "w"), indent=1); json.dump(pts(P + [[329, 9 * uy, 9 * ux]]), open(F, "w")); open(T, "w").write("# z y x\n" + "".join("%d %d %d\n" % tuple(q) for q in P))
        run(v, d + "uj", *A, "--only", l, "--umb", J); run(v, d + "ut", *A, "--only", l, "--umb", T); bad = run(v, d + "uf", *A, "--only", l, "--umb", F, ok=False)
        check(t + " an umbilicus file: json = text = its points, in order", json.load(open(d + "uj/sheetink.json"))["umbilicus"] == sorted(P) and files(d + "uj") == files(d + "ut"))
        check(t + " an umbilicus outside the scan refused", bad.returncode != 0 and b"outside the scan" in bad.stdout)
        bad = run(v, d + "ug", *A, "--only", l, "--umb", "%d,%d" % (9 * uy, ux), ok=False); check(t + " one Y,X outside the scan refused", bad.returncode != 0 and b"outside the scan" in bad.stdout)
    check(t + " a crop's ink hangs on nothing outside it", a == b and n[0] > 3, "%s sheets; differ: %s" % (n, [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)][:5]))
    f = [(z, y, x) for z in range(3) for y in range(4) for x in range(4) if "ink.zarr/%d/%d/%d" % (z, y, x) in a]; out = 0
    for q in f:
        u = subprocess.run(["zstd", "-dc", d + "1/ink.zarr/%d/%d/%d" % q], stdout=subprocess.PIPE).stdout
        for z in range(128):
            for y in range(128):
                r_ = u[(z*128+y)*128:(z*128+y+1)*128]
                i = o[0] <= q[0]*128+z < o[0]+C and o[1] <= q[1]*128+y < o[1]+C
                lo, hi = (max(0, o[2]-q[2]*128), max(0, min(128, o[2]+C-q[2]*128))) if i else (0, 0)
                out += any(r_[:lo]) + any(r_[hi:])
    check(t + " and is written nowhere outside it", out == 0)
    if C > 192:   # a neighbour run first, 32 voxels back, whose WSM tiles this crop takes over: the ink only this crop writes is still its own
        b = (o[0] - (C - 192), o[1], o[2]); l = D + "/two.txt"; open(l, "w").write("%d %d %d\n%d %d %d\n" % (*b, *o)); S = ["--crop", str(C), "--step", "16", "--only", l]
        run(v, d + "s1", *S); run(hv, d + "s2", *S); sh1, sh2 = rep(d + "s1"), rep(d + "s2")
        def own(p):
            r = bytearray()
            for z in range(b[0] + C, o[0] + C):
                for y in range(o[1], o[1] + C):
                    for cx in range(o[2] // 128, (o[2] + C - 1) // 128 + 1):
                        q = (z % 128 * 128 + y % 128) * 128
                        r += chunk(p, z // 128, y // 128, cx)[q + max(0, o[2] - cx * 128):q + min(128, o[2] + C - cx * 128)]
            return bytes(r)
        cache = {}
        def chunk(p, *q):
            f = p + "/ink.zarr/%d/%d/%d" % q
            if f not in cache: cache[f] = subprocess.run(["zstd", "-dc", f], stdout=subprocess.PIPE).stdout if os.path.exists(f) else bytes(128**3)
            return cache[f]
        w1, w2 = own(d + "s1"), own(d + "s2")
        check(t + " with tiles reused: a crop's ink hangs on nothing outside it", sh1["tiles_shared"] == sh2["tiles_shared"] == 4 and any(w1) and w1 == w2 and files(d + "s1") != files(d + "s2"),
              str((sh1["tiles_shared"], sh2["tiles_shared"], sum(map(bool, w1)), w1 == w2)))
print("sheetink: " + ("%d checks FAILED" % len(fails) if fails else "all checks pass"))
sys.exit(bool(fails))
PY
