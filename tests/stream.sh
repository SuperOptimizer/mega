#!/bin/sh
# mega infer --stream against the in-memory path, on synthetic scans and on the CPU: whole, in slabs, a z-range, killed and restarted,
# over HTTP. The net is a test pattern (MEGA_INFER_FAKE); CKPT=file runs a real checkpoint through one comparison too.
#   sh tests/stream.sh [build/mega]
set -u
M=$(realpath "${1:-build/mega}")
X=$(realpath "${2:-build/mega-streamtest}")   # (mega with -DSTREAM_TEST: make teststream)
export MCUDA_BACKEND=cpu
D=$(mktemp -d "${TMPDIR:-/tmp}/megastream.XXXXXX") || exit 1

trap 'rm -rf "$D"' EXIT
P=${PYTHON:-python3}; "$P" -c '' 2> /dev/null || P=python   # (on Windows python3 may be the Store's stub)
"$P" -I - "$M" "$D" "${CKPT:-}" "$X" <<'PY'
import sys, os, json, subprocess, random, time, threading, http.server, functools, signal, shutil
M, D, CK, X = sys.argv[1:5]
random.seed(5)
fails = []
def check(name, ok, why=""):
    print(("ok    " if ok else "FAIL  ") + name + (": " + why if why and not ok else ""), flush=True)
    if not ok: fails.append(name)
def rel(p, d): return os.path.relpath(p, d).replace(os.sep, "/")
def volume(p, sh, ch, sep):          # a noisy cylinder in zeros; chunks all 0 not written
    os.makedirs(p)
    json.dump(dict(zarr_format=2, shape=sh, chunks=[ch]*3, dtype="|u1", compressor=None, fill_value=0, order="C", filters=None,
                   dimension_separator=sep), open(p + "/.zarray", "w"))
    cy, cx, r = sh[1]*0.42, sh[2]*0.45, min(sh[1:])*0.36
    noise = random.randbytes(1 << 20).translate(bytes(40 + v*200//255 for v in range(256)))
    for cz in range(-(-sh[0]//ch)):
        for y0 in range(-(-sh[1]//ch)):
            for x0 in range(-(-sh[2]//ch)):
                b = bytearray(ch**3); any_ = False
                for z in range(min(ch, sh[0]-cz*ch)):
                    if (cz*ch + z) % 170 > 150: continue       # empty slices too
                    for y in range(min(ch, sh[1]-y0*ch)):
                        d = r*r - (y0*ch + y - cy)**2
                        if d <= 0: continue
                        a, e = max(int(cx-d**.5), x0*ch), min(int(cx+d**.5), (x0+1)*ch, sh[2])
                        if a >= e: continue
                        k = random.randrange((1 << 20) - ch); any_ = True
                        o = (z*ch + y)*ch
                        b[o+a-x0*ch:o+e-x0*ch] = noise[k:k+e-a]
                if any_:
                    f = "%s/%d%s%d%s%d" % (p, cz, sep, y0, sep, x0)
                    os.makedirs(os.path.dirname(f), exist_ok=True)
                    open(f, "wb").write(b)
def unz(f): return subprocess.run(["zstd", "-dc", f], check=True, stdout=subprocess.PIPE).stdout
def run(ck, z, o, *a, fake=True, ok=True, env={}, M=M):
    e = dict(os.environ, **env)
    if fake: e["MEGA_INFER_FAKE"] = "1"
    r = subprocess.run([M, "infer", ck, z, o, *a], env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if ok and r.returncode: print(r.stdout.decode()[-1500:])
    return r
def ink(o, sh, z0=0, z1=None):       # the zarr as one array (unwritten: 0)
    z1 = z1 or sh[0]; out = bytearray((z1-z0)*sh[1]*sh[2])
    for r, _, fs in os.walk(o + "/ink.zarr"):
        for f in fs:
            if f.startswith("."): continue
            cz, cy, cx = map(int, rel(r + "/" + f, o + "/ink.zarr").split("/"))
            b = unz(r + "/" + f); assert len(b) == 128**3
            for z in range(max(z0, cz*128), min(z1, cz*128+128)):
                for y in range(cy*128, min(sh[1], cy*128+128)):
                    n = min(128, sh[2]-cx*128); s = ((z-cz*128)*128 + y-cy*128)*128
                    d = ((z-z0)*sh[1] + y)*sh[2] + cx*128
                    out[d:d+n] = b[s:s+n]
    return bytes(out)
def maps(o): return [open(o + "/" + f, "rb").read() for f in ("windows.u8", "coverage.u8", "layers.u8")]
def diff(a, b):
    n = sum(x != y for x, y in zip(a, b)); return "%d of %d bytes differ" % (n, len(a))
ck = D + "/ck"; open(ck, "w").write("none")
for i, (sh, ch, sep, T) in enumerate([([517, 390, 333], 128, "/", 64), ([420, 300, 410], 64, ".", 96)]):
    z, T, t = "%s/ct%d-9.362um.zarr" % (D, i), str(T), "%s %d" % ("x".join(map(str, sh)), T)
    volume(z, sh, ch, sep)
    d = "%s/%d-" % (D, i)
    run(ck, z, d + "ram", "--tile", T)
    ref = unz(d + "ram/ink.u8.zst")
    run(ck, z, d + "st", "--stream", "--tile", T)
    got = ink(d + "st", sh)
    check(t + " whole = in memory", got == ref and len(set(ref)) > 100, diff(got, ref))
    w, c, l = maps(d + "st")
    J = json.load(open(d + "st/infer.json")); g = [J["grid_" + k] for k in "zyx"]
    check(t + " layers finished, voxel size", set(l) == {1} and J["voxel_um"] == 9.362 and len(w) == len(g[0])*len(g[1])*len(g[2]))
    R = [json.load(open(d + "st/" + f)) for f in os.listdir(d + "st") if f.startswith("run-")][0]
    check(t + " windows run and skipped", (w.count(1), w.count(2), w.count(0)) == (R["windows_run"], R["windows_skipped"], 0) and w.count(2) > 0 and w.count(1) > 0)
    # coverage: from the windows that ran
    nc = [-(-s//128) for s in sh]; okc = True
    ran = [(a, b, e) for iz, a in enumerate(g[0]) for iy, b in enumerate(g[1]) for ix, e in enumerate(g[2]) if w[(iz*len(g[1])+iy)*len(g[2])+ix] == 1]
    for q in range(len(c)):
        p = (q//(nc[1]*nc[2]), q//nc[2] % nc[1], q % nc[2])
        hit = any(all(o < min((k+1)*128, s) and o + int(T) > k*128 for o, k, s in zip(r_, p, sh)) for r_ in ran)
        wr = os.path.exists(d + "st/ink.zarr/%d/%d/%d" % p)
        okc = okc and (c[q] != 0) == hit and (c[q] in (2, 3)) == wr
    check(t + " coverage codes", okc)
    for n in (2, 3):
        o = d + "sl%d" % n
        for k in reversed(range(n)): run(ck, z, o, "--stream", "--tile", T, "--slab", "%d/%d" % (k, n))
        check(t + " %d slabs = whole" % n, ink(o, sh) == ref and maps(o) == [w, c, l])
    run(ck, z, d + "zr", "--stream", "--tile", T, "--z", "130", "250")
    check(t + " z-range = whole there, nothing outside", ink(d + "zr", sh) == bytes(128*sh[1]*sh[2]) + ref[128*sh[1]*sh[2]:256*sh[1]*sh[2]] + bytes((sh[0]-256)*sh[1]*sh[2]))
    run(ck, z, d + "nz", "--stream", "--tile", T, env={"MEGA_SCANNORM": "1", "MEGA_SCANSTAT_DIR": D}); run(ck, z, d + "nr", "--tile", T, env={"MEGA_SCANNORM": "1", "MEGA_SCANSTAT_DIR": D})
    n_ = unz(d + "nr/ink.u8.zst")
    check(t + " whole-scan statistics = in memory", ink(d + "nz", sh) == n_ and n_ != ref)
    r = run(ck, z, d + "md", "--stream", "--tile", T, env={"MCUDA_DRY": "1"})
    check(t + " a dry GPU (MCUDA_DRY) writes nothing", r.returncode == 0 and os.listdir(d + "md") == [])
    check(t + " another run's directory refused", run(ck, z, d + "st", "--stream", "--tile", T, "--step", "0.5", ok=False).returncode != 0)
    # killed at random points, then finished
    o, kills = d + "rs", 0
    for a in range(60):
        pr = subprocess.Popen([M, "infer", ck, z, o, "--stream", "--tile", T], env=dict(os.environ, MEGA_INFER_FAKE="1"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try: pr.wait(0.05 + 0.02*a); break
        except subprocess.TimeoutExpired: pr.kill(); pr.wait(); kills += 1
    check(t + " killed %d times, then = whole" % kills, kills > 0 and pr.returncode == 0 and ink(o, sh) == ref and maps(o) == [w, c, l])
    # http: errors now and then; then a server that stops
    class H(http.server.SimpleHTTPRequestHandler):
        n = 0; dead = False; lists = True; freeze = 0
        def log_message(self, *a): pass
        def do_GET(self):
            if self.path.startswith("/?list-type=2"):          # (S3's listing, 40 a page)
                from urllib.parse import urlparse, parse_qs
                q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                if not H.lists: return self.send_error(404)
                ks = sorted(k for k in (rel(r_ + "/" + f, D) for r_, _, fs in os.walk(D + "/" + q["prefix"].split("/")[0]) for f in fs)
                            if k.startswith(q["prefix"]) and k > q.get("start-after", ""))
                b = ("<?xml?><ListBucketResult><IsTruncated>%s</IsTruncated>" % ("true" if len(ks) > 40 else "false") + "".join(
                     "<Contents><Key>%s</Key><Size>%d</Size></Contents>" % (k, os.path.getsize(D + "/" + k)) for k in ks[:40]) + "</ListBucketResult>").encode()
                self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
            H.n += 1
            if random.random() < 0.1: time.sleep(0.3)      # (chunks land out of order)
            if H.dead or (H.n % 7 == 3 and not self.path.endswith(".zarray") and "999999" not in self.path): return self.send_error(503)
            if H.freeze > 0 and not self.path.endswith(".zarray") and os.path.isfile(D + self.path):   # (half of it, then nothing and no end)
                H.freeze -= 1; b = open(D + self.path, "rb").read()
                self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b[:len(b)//2]); self.wfile.flush(); time.sleep(3600)
            super().do_GET()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(H, directory=D))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    u = "http://127.0.0.1:%d/%s" % (srv.server_port, os.path.basename(z))
    run(ck, u, d + "ht", "--stream", "--tile", T)
    left = [f for r, _, fs in os.walk(d + "ht/ct-cache-0-1") for f in fs if f not in (".zarray", "url.txt") and not f.startswith("curl")]
    check(t + " over HTTP with 503s = in memory, cache emptied", ink(d + "ht", sh) == ref and not left, str(left[:3]))
    H.freeze = 3; r = run(ck, u, d + "hf", "--stream", "--tile", T, env={"MEGA_FETCH_STALL": "4", "MEGA_BEAT": "1"})
    check(t + " downloads that freeze half way are asked for again", H.freeze == 0 and r.returncode == 0 and b"stood still" in r.stdout and b"WARNING: nothing has moved" in r.stdout and b"stalls " in r.stdout and ink(d + "hf", sh) == ref, str((H.freeze, r.returncode, r.stdout[-300:])))
    run(ck, u, d + "hn", "--stream", "--tile", T, env={"MEGA_SCANNORM": "1", "MEGA_SCANSTAT_DIR": d + "hn"})
    check(t + " over HTTP with whole-scan statistics = in memory", ink(d + "hn", sh) == n_)
    # a row counted as here while a chunk of it, taken by the next row, still loads: R, the first row to need a chunk that row R + 1 needs too
    N, ny = lambda a: set(range(a//ch, (a+int(T)-1)//ch + 1)), len(g[1])
    rows = [{(a, b) for a in N(g[0][q//ny]) for b in N(g[1][q % ny])} for q in range(len(g[0])*ny)]
    papyrus = lambda c_: any(os.path.exists("%s/%d%s%d%s%d" % (z, *c_[:1], sep, c_[1], sep, k)) for k in range(-(-sh[2]//ch)))
    seen, R = set(), None
    for q in range(len(rows)-1):
        if q > ny and any(papyrus(c_) for c_ in (rows[q] & rows[q+1]) - seen): R = q; break
        seen |= rows[q]
    late = {"MEGA_TEST_ROW": str(R)}
    run(ck, u, d + "l0", "--stream", "--tile", T, env=late, M=X)
    check(t + " a late chunk (row %s) is waited for" % R, ink(d + "l0", sh) == ref)
    for k in range(6):                                     # (the chunk is one second late: on a busy machine a run in five reads after it came)
        r = run(ck, u, d + "l1%d" % k, "--stream", "--tile", T, env=dict(late, MEGA_TEST_UNORDERED="1", MEGA_TEST_UNCHECKED="1"), M=X)
        saw = r.returncode == 0 and ink(d + "l1%d" % k, sh) != ref
        if saw or r.returncode: break
    check(t + " ... and without the order and the check it reads as zeros (the test sees the bug)", saw)
    r = run(ck, u, d + "l2", "--stream", "--tile", T, env=dict(late, MEGA_TEST_UNORDERED="1"), M=X, ok=False)
    check(t + " ... and without the order the check stops the run", r.returncode != 0 and b"still loading" in r.stdout)
    run(ck, u, d + "l2", "--stream", "--tile", T)
    check(t + " ... which a restart then finishes right", ink(d + "l2", sh) == ref and maps(d + "l2") == [w, c, l])
    r = run(ck, u, d + "l3", "--stream", "--tile", T, env={"MEGA_TEST_EARLYDROP": "1"}, M=X, ok=False)
    check(t + " a chunk removed too soon stops the run", r.returncode != 0 and b" is removed " in r.stdout, r.stdout.decode()[-300:])
    r = run(ck, u, d + "l4", "--stream", "--tile", T, env=dict(late, MEGA_TEST_UNORDERED="1", MEGA_TEST_UNCHECKED="1", MEGA_TEST_EARLYDROP="1"))
    check(t + " the release build has none of these switches", ink(d + "l4", sh) == ref)
    # a local copy against the source's listing
    cp = z.replace("ct", "copy"); shutil.copytree(z, cp)
    src = lambda o, *a: run(ck, cp, d + o, "--stream", "--tile", T, *a, ok=False)
    r = src("c0", "--source", u)
    check(t + " a whole copy passes --source", r.returncode == 0 and b"has the source's" in r.stdout and b"same sizes" in r.stdout, r.stdout.decode()[-300:])
    fs = sorted(os.path.join(r_, f) for r_, _, f_ in os.walk(cp) for f in f_ if not f.startswith("."))
    vic = [f for f in fs if rel(f, cp).replace("/", ".").startswith("%d." % (256//ch))][3]
    keep = open(vic, "rb").read(); os.unlink(vic)
    r = src("c1", "--source", u)
    check(t + " a copy lacking a chunk is refused", r.returncode != 0 and b"1 chunks missing" in r.stdout and not os.path.exists(d + "c1/layers.u8"), r.stdout.decode()[-300:])
    check(t + " ... not when told to go on", src("c2", "--source", u, "--allow-mismatch").returncode == 0)
    far = (256//ch)*ch - 2*int(T)                                # (no window of this range reaches the lost chunk)
    check(t + " ... nor in a z-range clear of it", src("c3", "--source", u, "--z", "0", str(min(far, 128))).returncode == 0)
    r = src("c4"); miss = (-(-sh[0]//ch))*(-(-sh[1]//ch))*(-(-sh[2]//ch)) - len(fs) + 1
    check(t + " without a source, one warning with the count", r.returncode == 0 and r.stdout.count(b"WARNING: %d of the" % miss) == 1, r.stdout.decode()[:400])
    open(vic, "wb").write(keep[:-1]); r = src("c5", "--source", u)
    check(t + " a cut-off chunk is refused", r.returncode != 0 and b"1 of another size" in r.stdout, r.stdout.decode()[-300:])
    open(vic, "wb").write(keep); H.lists = False; r = src("c6", "--source", u); H.lists = True
    check(t + " a source without a listing: the warning", r.returncode == 0 and b"gives no listing" in r.stdout)
    # a server that dies on the way: the run fails, no zeros written for what it could not read; then goes on
    H.dead = False; H.n = 0; o = d + "hd"; stop = 60
    get = H.do_GET
    def dying(self):
        if H.n > stop: H.dead = True
        get(self)
    H.do_GET = dying
    r = run(ck, u, o, "--stream", "--tile", T, ok=False, env={"MEGA_FETCH_TRIES": "3"})
    H.do_GET = get; H.dead = False
    r2 = run(ck, u, o, "--stream", "--tile", T)
    check(t + " a dying server fails the run, a restart finishes it", r.returncode != 0 and b"could not be fetched" in r.stdout and r2.returncode == 0 and ink(o, sh) == ref and maps(o) == [w, c, l])
    srv.shutdown()
    run(ck, z, d + "vc", "--stream", "--tile", T, "--volcomp", "1")
    check(t + " volcomp output reads back", run(ck, d + "vc/ink.zarr", d + "vc2", "--stream", "--tile", T).returncode == 0 and maps(d + "vc") == [w, c, l])
if CK:
    sh = [200, 170, 150]; z = D + "/ctn.zarr"; volume(z, sh, 128, "/")
    run(CK, z, D + "/nram", "--tile", "64", fake=False); run(CK, z, D + "/nst", "--stream", "--tile", "64", fake=False)
    a, b = unz(D + "/nram/ink.u8.zst"), ink(D + "/nst", sh)
    check("a real net: whole = in memory", a == b and len(set(a)) > 3, diff(a, b))
print("stream: " + ("%d checks FAILED" % len(fails) if fails else "all checks pass"))
sys.exit(bool(fails))
PY
