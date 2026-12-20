"""ddbtext.py IDP_DIR OUT.json: the published Greek text of each Michigan APIS papyrus (DDbDP, papyri.info, CC BY 3.0), keyed
by APIS processing number, as line lists per text part (recto / verso / column / fragment), for aligning photos to text
(glyph labels and per-hand letter statistics; the text itself never feeds the prize model). Each line is a list of
[CHAR, STATE]: c = read, u = uncertain (underdot), l = lost (supplied or gap: a wildcard run, length = supplied letters or
the gap's extent when given, else 1)."""
import sys, os, re, json, glob, unicodedata as ud
import xml.etree.ElementTree as ET
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from dclp import canon
NS = "{http://www.tei-c.org/ns/1.0}"
def toks(e, st, out, lines):
    tag = e.tag.replace(NS, "")
    if tag == "lb":
        lines.append(out[:]); out.clear()
    elif tag == "gap":
        q = e.get("quantity"); n = int(q) if (q or "").isdigit() and e.get("unit") == "character" else 1
        out.extend([["?", "l"]] * min(n, 60))
    elif tag in ("ex", "reg", "corr", "note", "certainty", "figure", "desc", "del", "add") and False: pass
    elif tag in ("ex", "reg", "corr", "note", "certainty", "figure", "desc", "supplied", "unclear", "choice", "app", "subst"):
        if tag == "supplied":
            n = len(canon("".join(e.itertext()))); out.extend([["?", "l"]] * n)
        elif tag == "unclear":
            for ch in canon("".join(e.itertext())): out.append([ch, "u"])
        elif tag in ("choice", "app", "subst"):
            pick = {"choice": ("orig", "sic"), "app": ("lem",), "subst": ("add",)}[tag]
            kids = [k for k in e if k.tag.replace(NS, "") in pick] or list(e)[:1]
            for k in kids: toks(k, st, out, lines)
        # ex/reg/corr/note/...: not written on the papyrus
    else:
        if e.text: out.extend([[c, "c"] for c in canon(e.text)])
        for k in e: toks(k, st, out, lines)
    if e.tail: out.extend([[c, "c"] for c in canon(e.tail)])
def parts(root):
    ed = [d for d in root.iter(NS + "div") if d.get("type") == "edition"]
    if not ed: return {}
    res = {}
    tps = [d for d in ed[0].iter(NS + "div") if d.get("type") == "textpart" and not any(k.get("type") == "textpart" for k in d.iter(NS + "div") if k is not d)]
    for i, d in enumerate(tps or [ed[0]]):
        name = "/".join(x for x in (d.get("subtype"), d.get("n")) if x) or f"part{i}"
        out, lines = [], []; toks(d, None, out, lines); lines.append(out)
        res[name] = [l for l in lines if l]
    return res
def main():
    idp, outp = sys.argv[1], sys.argv[2]; R = {}
    for f in glob.glob(f"{idp}/APIS/michigan/xml/*.xml"):
        s = open(f, encoding="utf-8").read(); m = re.search(r'<idno type="TM">(\d+)', s); pn = re.search(r"michigan\.apis\.(\d+)", os.path.basename(f))
        if not (m and pn): continue
        t = int(m.group(1)); p = f"{idp}/DDbDP/{t // 1000}/{t}.xml"
        if not os.path.exists(p): continue
        try: P = parts(ET.parse(p).getroot())
        except ET.ParseError: continue
        if P: R[pn.group(1)] = {"tm": t, "parts": P}
    json.dump(R, open(outp, "w"), ensure_ascii=False); print(len(R), "texts;", sum(len(l) for r in R.values() for l in r["parts"].values()), "lines")
if __name__ == "__main__": main()
