"""edparse.py CERC_TXT OUT.json: the CErc 54 (2024) edition of PHerc.Paris.4 cols -16..-1 (pdftotext -layout) to Leiden-tagged
line tokens. Token = [CH, ST]: CH a capital Greek letter (Σ for every sigma) or '?' ; ST c (certain), u (underdot: uncertain),
t (illegible trace: a letter of unknown class), l (lost in a lacuna: not visible; CH the supplement or '?').
{} (written, deleted by editor) and ⟦⟧ (scribe's deletion) are visible ink; () and <> (editor's additions) are not.
Desk-only data: the edition is copyrighted, never commit its text or this output."""
import sys, re, json, unicodedata as ud
DOT = "\u0323"
GREEK = set("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ")
def canon(c):
    b = ud.normalize("NFD", c)[0]
    if b == "o": b = "ο"                              # Latin o typos in the edition
    u = b.upper()
    if u in ("Ϲ", "Σ") or b in "σςϲ": return "Σ"
    return u if u in GREEK else None
def tokens(s):
    s = ud.normalize("NFD", s); out = []; lost = False; ins = False; i = 0
    while i < len(s):
        ch = s[i]
        if ch == "[": lost = True
        elif ch == "]": lost = False
        elif ch in "(<": ins = True
        elif ch in ")>": ins = False
        elif ch == "±":
            m = re.match(r"±\s*(\d+)", s[i:]); out += [["?", "l"]] * int(m.group(1)); i += m.end(); continue
        elif ch == DOT:
            if out and i > 0 and canon(s[i - 1]) is None and s[i - 1] != DOT or not out or i == 0 or s[i - 1] in " [": out.append(["?", "l" if lost else "t"])
            elif not ud.combining(s[i - 1]) or True:
                if out[-1][1] == "c": out[-1][1] = "u"
        elif not ud.combining(ch) and not ins:
            g = canon(ch)
            if g: out.append([g, "l" if lost else "c"])
        i += 1
    return out
def main():
    txt = open(sys.argv[1], encoding="utf-8").read().split("\n")
    cols = {}; cur = None; n = 0; started = False
    for ln in txt:
        m = re.match(r"^\s*col\. (-\d+)\s*$", ln)
        if m: cur = m.group(1); cols[cur] = {}; n = 0; started = False; continue
        if cur is None: continue
        st = ln.strip()
        if st == "---":
            if started: cur = None
            else: started = True
            continue
        if not started or not st or st == ">" or "CRONACHE" in st or "FEDERICA" in st or re.fullmatch(r"\d+", st) or "vestigia" in st: continue
        m = re.match(r"^\s*(\d+)?\s*(_\s)?\s*(\S.*)$", ln)
        num, body = m.group(1), m.group(3)
        body = re.split(r"\s{6,}", body)[0]
        if len(re.findall(r"[A-Za-np-z]", body)) >= 2 or "«" in body or "»" in body: continue
        n += 1
        if num and int(num) != n: print(f"col {cur}: printed line {num} at counted line {n}", file=sys.stderr)
        t = tokens(body)
        if t: cols[cur][n] = {"text": body, "tok": t}
    json.dump(cols, open(sys.argv[2], "w"), ensure_ascii=False, indent=0)
    for c, L in cols.items():
        nv = sum(1 for l in L.values() for t in l["tok"] if t[1] in "cu")
        print(c, len(L), "lines", nv, "visible letters")
if __name__ == "__main__": main()
