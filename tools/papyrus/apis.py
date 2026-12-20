"""apis.py OUTDIR [--want 3000] [--max_pn 18000] [--delay 1.5] [--maxside 5000]: Greek papyrus photos from the University of
Michigan Library's APIS collection (public domain; attribute "University of Michigan Library, APIS") through its IIIF API,
politely (one request at a time, DELAY seconds apart, resumable). Processing numbers are visited in a fixed random order;
each record's images (apis:PN:1, :2, ...) whose material is papyrus and language Greek are saved as JPEG, longest side at most MAXSIDE
(the full image, ~20-25 px/mm, for most) with the catalogue metadata and rights statement in meta.jsonl."""
import sys, os, json, time, random, re, argparse, urllib.request, urllib.error
API = "https://quod.lib.umich.edu/cgi/i/image/api"
UA = {"User-Agent": "papyrus-corpus/0.1 (research; polite, rate-limited)"}
def get(url, tries=3):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r: return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 400): return None
            time.sleep(10 * (k + 1))
        except Exception: time.sleep(10 * (k + 1))
    return None
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--want", type=int, default=3000); ap.add_argument("--max_pn", type=int, default=18000)
    ap.add_argument("--delay", type=float, default=1.5); ap.add_argument("--maxside", type=int, default=5000); ap.add_argument("--first", default=""); A = ap.parse_args()
    os.makedirs(A.out + "/img", exist_ok=True); mp = A.out + "/meta.jsonl"; seen = set(); n = 0
    if os.path.exists(mp):
        for l in open(mp): r = json.loads(l); seen.add(r["service"]); n += r.get("file") is not None
    done_pn = A.out + "/visited.txt"; vis = set(open(done_pn).read().split()) if os.path.exists(done_pn) else set()
    order = list(range(1, A.max_pn + 1)); random.Random(0).shuffle(order)
    if A.first:                                   # e.g. the records with a published text (ddbtext.py keys): visited first
        pri = [int(x) for x in open(A.first).read().split()]; ps = set(pri); order = pri + [p for p in order if p not in ps]
    with open(mp, "a") as M, open(done_pn, "a") as V:
        for pn in order:
            if n >= A.want: break
            if str(pn) in vis: continue
            for k in range(1, 9):
                b = get(f"{API}/manifest/apis:{pn}:{k}"); time.sleep(A.delay)
                if not b or not b.lstrip().startswith(b"{"): break
                try: m = json.loads(b); c = m["sequences"][0]["canvases"][0]; c["images"][0]["resource"]["service"]["@id"]
                except (KeyError, IndexError, ValueError): continue          # an image-less or malformed record
                d = {x["field"]: x["value"] for x in c.get("metadata", []) + m.get("metadata", [])}
                rec = {"pn": pn, "k": k, "label": m.get("label"), "w": c["width"], "h": c["height"], "service": c["images"][0]["resource"]["service"]["@id"],
                       "meta": {f: d.get(f) for f in ("apis_inv", "istruct_caption_apis_image_side", "apis_mat", "apis_lang", "apis_siz", "apis_li", "apis_da", "apis_da1", "apis_da2", "apis_g", "apis_pr", "apis_cs", "apis_p")},
                       "rights": re.sub(r"<[^>]+>", " ", str(d.get("dlxs_ri", ""))).strip()[:600], "file": None}
                ok = d.get("apis_mat") == "Pap" and "Greek" in str(d.get("apis_lang")) and "public domain" in rec["rights"].lower()
                sz = re.findall(r"[\d.]+", str(d.get("apis_siz", ""))); 
                if ok and rec["service"] in seen: rec["dup"] = True; ok = False       # same image under another index
                seen.add(rec["service"])
                if ok:
                    f = min(1.0, A.maxside / max(c["width"], c["height"]))      # photos frame a ~20 cm field with ruler and colour chart:
                    w = max(64, int(c["width"] * f)); img = get(f"{rec['service']}/full/{w},/0/default.jpg"); time.sleep(A.delay)   # px/mm comes later (photoscale)
                    if img and img[:2] == b"\xff\xd8":
                        fn = f"img/{pn}_{k}.jpg"; open(f"{A.out}/{fn}", "wb").write(img); rec.update(file=fn, saved_w=w, scale=f); n += 1
                M.write(json.dumps(rec, ensure_ascii=False) + "\n"); M.flush()
            V.write(f"{pn}\n"); V.flush()
            if pn % 50 == 0: print(time.strftime("%H:%M"), "visited", len(vis), "saved", n, flush=True)
            vis.add(str(pn))
    print("saved", n)
if __name__ == "__main__": main()
