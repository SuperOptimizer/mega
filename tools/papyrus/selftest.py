"""selftest.py: CPU self-test of the papyrus tools without any data: wildcard CER, Leiden token parsing, layout on a synthetic
two-column page, line strips, and a CRNN forward/decode. python3 tools/papyrus/selftest.py"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ptext, layout, edparse
# Leiden tokens: underdot = uncertain, lone dot = trace, [] = lost, {} = written, <> not written
t = edparse.tokens("κ̣αὶ ̣ ̣ [λοῦϲ] ἐμφανείη{ι}<ν>")
s = "".join(c if st == "c" else c.lower() if st == "u" else "." if st == "t" else "_" for c, st in t)
assert s == "κΑΙ..____ΕΜΦΑΝΕΙΗΙ", s
tok = [["Α", "c"], ["Β", "c"], ["?", "t"], ["?", "t"], ["Γ", "u"]]
assert ptext.cer_line("ΑΒΓ", tok)[:2] == (0, 3)             # traces absorb nothing for free here
assert ptext.cer_line("ΑΒΧΨΓ", tok)[0] == 0                 # ... and anything read inside them
assert ptext.cer_line("ΑΓ", tok)[0] == 1 and ptext.cer_line("", tok)[0] == 3
# synthetic page: two columns of 12 lines, ink bright, 19.2 um/px
rng = np.random.default_rng(0); a = np.full((4200, 8000), 0.15, np.float32)   # papyrus grey; 0 = outside the scan
for x0 in (500, 4500):
    for k in range(12):
        y = 400 + k * 330
        for x in range(x0, x0 + 3000, 160): a[y - 60:y + 60, x:x + rng.integers(60, 120)] = 1
a += rng.normal(0, 0.05, a.shape).astype(np.float32)
ink, valid = layout.binarize(a); lay = layout.measure(layout.detect(ink, valid, 19.2), ink, 19.2)
cols = [c for c in lay["columns"] if c["text"]]
assert len(cols) == 2 and all(c["n_lines"] == 12 for c in cols), [(c["n_lines"], c["text"]) for c in lay["columns"]]
assert abs(cols[0]["spacing_um"] - 330 * 19.2) < 200 and cols[0]["spacing_cv"] < 0.05
z = np.random.default_rng(1).random((3000, 4000)).astype(np.float32); ink, valid = layout.binarize(z)
assert not any(c["text"] for c in layout.measure(layout.detect(ink, valid, 19.2), ink, 19.2)["columns"])   # null: noise
st = ptext.strip(a, [[500, 400], [3500, 400]], 500, 3500, 330, 1.0, out_h=48); assert st.shape[0] == 48 and st[18:30].mean() > st[:6].mean()
try:
    import torch, reader
    m = reader.CRNN().eval(); out = reader.read(m, [st]); assert isinstance(out[0][0], str)
except ImportError:
    print("(torch not installed: reader skipped)")
print("papyrus selftest ok")
