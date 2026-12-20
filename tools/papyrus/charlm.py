"""charlm.py: interpolated Witten-Bell character n-gram LM over the 24 Greek capitals (+ line boundary), for beam search in the
reader (D4). Train on lm/dclp-*.txt; eval bits/char on the edition's fully legible lines (held out from the corpus).
  python charlm.py train CORPUS... --n 6 --out lm/wb6.pkl ;  python charlm.py eval lm/wb6.pkl"""
import sys, os, pickle, math, json, collections
A = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"; EOL = "$"; V = len(A) + 1
class WB:
    def __init__(s, n): s.n = n; s.c = [collections.defaultdict(collections.Counter) for _ in range(n)]
    def fit(s, lines):
        for ln in lines:
            t = "^" * (s.n - 1) + ln + EOL
            for i in range(s.n - 1, len(t)):
                for k in range(s.n): s.c[k][t[i - k:i]][t[i]] += 1
        s.c = [{h: (dict(cn), sum(cn.values()), len(cn)) for h, cn in ck.items()} for ck in s.c]
    def p(s, hist, ch):
        pr = 1.0 / V
        for k in range(s.n):
            h = hist[len(hist) - k:] if k else ""
            if len(h) < k: break
            e = s.c[k].get(h)
            if not e: break
            cn, tot, typ = e; lam = tot / (tot + typ); pr = lam * cn.get(ch, 0) / tot + (1 - lam) * pr
        return pr
    def logp_line(s, ln):
        t = "^" * (s.n - 1) + ln + EOL; return sum(math.log2(s.p(t[:i], t[i])) for i in range(s.n - 1, len(t)))
if __name__ == "__main__":
    if sys.argv[1] == "train":
        n = int(sys.argv[sys.argv.index("--n") + 1]); out = sys.argv[sys.argv.index("--out") + 1]
        files = [a for a in sys.argv[2:] if a.endswith(".txt")]
        lines = [l.strip() for f in files for l in open(f) if l.strip()]
        m = WB(n); m.fit(lines); pickle.dump(m, open(out, "wb")); print(n, len(lines), "lines")
    else:
        m = pickle.load(open(sys.argv[2], "rb")); ed = json.load(open(os.path.join(os.environ.get("PAPYRUS_ROOT", "papyrus"), "gt/edition.json"))); bits = chars = 0
        for col, L in ed.items():
            for n, l in L.items():
                if all(st in "cu" for _, st in l["tok"]):
                    s = "".join(c for c, _ in l["tok"]); bits -= m.logp_line(s); chars += len(s) + 1
        print(f"{sys.argv[2]}: {bits / chars:.3f} bits/char on {chars} held-out chars (uniform {math.log2(V):.2f})")
