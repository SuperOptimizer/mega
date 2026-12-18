"""dvprefix.py IN.pt.zst OUT.pt.zst: a wsmextract-style file (teacher / decoder / meta) with every teacher name given the
prefix "dv." (mega distill --dv: DinoVol as a second teacher beside WSM v2, the same backbone names under dv.*)."""
import io, subprocess, sys
import torch

def main():
    src, dst = sys.argv[1], sys.argv[2]
    raw = subprocess.run(["zstd", "-dc", src], check=True, capture_output=True).stdout
    d = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    out = {"teacher": {"dv." + k: v for k, v in d["teacher"].items()}, "decoder": {}, "meta": dict(d.get("meta", {}), prefix="dv.")}
    b = io.BytesIO()
    torch.save(out, b)
    subprocess.run(["zstd", "-q", "-19", "-f", "-o", dst], input=b.getvalue(), check=True)
    print(f"{dst}: {len(out['teacher'])} tensors, prefix dv.")

if __name__ == "__main__":
    main()
