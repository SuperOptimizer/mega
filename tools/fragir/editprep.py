"""fragir/editprep.py FRAGDIR [--serve [--port P]]: the inputs of the IR alignment editor (tools/fragir/edit.html) for a prepped fragment, into
FRAGDIR/edit/: ct.png (the CT face: vol9 sampled along the normal over t = -2..0 on surf.npz's grid, every STEP-th canvas px; percentile
window), ir.png (the published IR, box-averaged onto the same grid), labels.png (inklabels, same grid), meta.json (grid px um, STEP,
the canvas size) and edit.html. With --serve [--port P] (default 18732; not 8765, the coordinator dashboard's): serves FRAGDIR/edit on
127.0.0.1:P (python http.server) for a browser through an ssh tunnel (ssh -L P:localhost:P to the desk, then http://localhost:P/edit.html). The editor saves points.json to FRAGDIR/edit
(PUT, after every change; earlier versions kept as points-TIME.json), which tools/fragir/applywarp.py turns into the warped IR."""
import json, os, shutil, subprocess, sys
import numpy as np
from PIL import Image
D = sys.argv[1].rstrip("/"); E = D + "/edit"; PORT = sys.argv[sys.argv.index("--port") + 1] if "--port" in sys.argv else "18732"; os.makedirs(E, exist_ok=True); H = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(D + "/prep.json")); st = P.get("pixel_step", 3); um = P.get("canvas_um", 3.24)
if not (os.path.exists(D + "/reg_ct.npy") and os.path.exists(D + "/reg_ir.npy")):
    subprocess.run([sys.executable, H + "/irface.py", D], check=True)
ct, ir = np.load(D + "/reg_ct.npy"), np.load(D + "/reg_ir.npy")
def n8(a):
    m = a > 0; lo, hi = np.percentile(a[m], [1, 99.5]) if m.any() else (0, 1)
    return (np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255 * m).astype(np.uint8)
Image.fromarray(n8(ct)).save(E + "/ct.png")
irf = np.array(Image.open(D + "/ir.png").convert("L"), np.float32)   # the whole IR (also outside the surface), on the grid
h, w = ct.shape; Hh, Ww = irf.shape[0] // st, irf.shape[1] // st
irb = irf[:Hh * st, :Ww * st].reshape(Hh, st, Ww, st).mean((1, 3)); out = np.zeros((h, w), np.float32); a, b = min(h, Hh), min(w, Ww); out[:a, :b] = irb[:a, :b]
Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(E + "/ir.png")
if os.path.exists(D + "/inklabels.png"):
    lb = np.array(Image.open(D + "/inklabels.png").convert("L"))[::st, ::st][:h, :w]; o2 = np.zeros((h, w), np.uint8); o2[:lb.shape[0], :lb.shape[1]] = lb
    Image.fromarray(o2).save(E + "/labels.png")
json.dump({"fragment": os.path.basename(D), "grid_um": st * um, "step": st, "canvas_um": um, "shape": [h, w]}, open(E + "/meta.json", "w"), indent=1)
shutil.copy(H + "/edit.html", E + "/edit.html")
print(f"{E}: {w} x {h} px at {st * um:.2f} um")
if "--serve" in sys.argv or "--port" in sys.argv:
    import http.server, time
    class H(http.server.SimpleHTTPRequestHandler):   # static files, plus PUT /points.json (the editor's save and autosave)
        def __init__(s_, *a, **k): super().__init__(*a, directory=E, **k)
        def do_PUT(s_):
            if s_.path.split("?")[0] != "/points.json": s_.send_error(403); return
            body = s_.rfile.read(int(s_.headers.get("Content-Length", 0)))
            try: json.loads(body)
            except ValueError: s_.send_error(400); return
            if os.path.exists(E + "/points.json"):   # keep the previous version, at most one a minute
                bk = E + "/points-" + time.strftime("%Y%m%d-%H%M") + ".json"
                if not os.path.exists(bk): shutil.copy(E + "/points.json", bk)
            open(E + "/points.json.tmp", "wb").write(body); os.replace(E + "/points.json.tmp", E + "/points.json")
            s_.send_response(204); s_.end_headers()
        def log_message(s_, f, *a):
            if s_.command == "PUT": super().log_message(f, *a)
    print(f"serving on 127.0.0.1:{PORT}: ssh -L {PORT}:localhost:{PORT} to the desk, then http://localhost:{PORT}/edit.html; points save to {E}/points.json", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", int(PORT)), H).serve_forever()
