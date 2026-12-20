"""dclp.py IDP_DCLP_DIR OUT_DIR: DCLP (papyri.info, CC BY 3.0) EpiDoc editions -> line-broken scriptio-continua capitals for the
character LM. Supplements (<supplied>) kept (editors' Greek), gaps end a run, <orig> preferred over <reg>, abbreviations
unexpanded (<ex> dropped). Writes OUT/dclp-all.txt and OUT/dclp-herc.txt (P.Herc. items), one papyrus line per text line,
blank line between texts; plus sources.tsv (file, TM id, P.Herc?, lines) for attribution.
EXCLUDED: TM 989336 = PHerc.Paris.4 itself (the CER test passages: an LM that saw them would leak the answers)."""
import sys, os, glob, re, unicodedata as ud
import xml.etree.ElementTree as ET
NS = "{http://www.tei-c.org/ns/1.0}"
EXCLUDE = {"989336"}
GREEK = set("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ")
def canon(t):
    out = []
    for ch in ud.normalize("NFD", t):
        if ud.combining(ch): continue
        u = ch.upper()
        if u in ("Ϲ", "Σ") or ch in "σςϲ": u = "Σ"
        if u in GREEK: out.append(u)
    return "".join(out)
def walk(e, buf, lines):
    tag = e.tag.replace(NS, "")
    if tag in ("lb",):
        lines.append("".join(buf)); buf.clear()
    elif tag in ("gap",):
        buf.append("|")
    elif tag in ("ex", "reg", "corr", "note", "certainty", "figure", "desc", "app") and tag != "app":
        pass
    else:
        if tag == "choice":
            kids = [k for k in e if k.tag.replace(NS, "") in ("orig", "sic")] or list(e)[:1]
            for k in kids: walk(k, buf, lines)
            if e.tail: buf.append(e.tail)
            return
        if tag == "app":
            kids = [k for k in e if k.tag.replace(NS, "") == "lem"] or list(e)[:1]
            for k in kids: walk(k, buf, lines)
            if e.tail: buf.append(e.tail)
            return
        if e.text: buf.append(e.text)
        for k in e: walk(k, buf, lines)
    if e.tail: buf.append(e.tail)
def main():
    src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    fa, fh, fs = open(f"{out}/dclp-all.txt", "w"), open(f"{out}/dclp-herc.txt", "w"), open(f"{out}/sources.tsv", "w")
    nt = nl = nc = 0
    for f in sorted(glob.glob(f"{src}/**/*.xml", recursive=True)):
        try: root = ET.parse(f).getroot()
        except ET.ParseError: continue
        if os.path.basename(f)[:-4] in EXCLUDE: continue
        raw = open(f, encoding="utf-8", errors="ignore").read(); herc = "P.Herc" in raw
        for d in root.iter(NS + "div"):
            if d.get("type") != "edition": continue
            buf, lines = [], []; walk(d, buf, lines); lines.append("".join(buf))
            L = []
            for ln in lines:
                segs = [canon(s) for s in ln.split("|")]
                L += [s for s in segs if len(s) >= 2]
            if len(L) < 2: continue
            txt = "\n".join(L) + "\n\n"; fa.write(txt)
            if herc: fh.write(txt)
            fs.write(f"{os.path.relpath(f, src)}\t{os.path.basename(f)[:-4]}\t{int(herc)}\t{len(L)}\n")
            nt += 1; nl += len(L); nc += sum(map(len, L))
    print(nt, "texts", nl, "lines", nc, "letters")
if __name__ == "__main__": main()
