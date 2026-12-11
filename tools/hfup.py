"""hfup.py REPO DIR [PREFIX]: uploads DIR's files as they are (already compressed: .zst, .json, .txt) to the private HF dataset REPO
(created if missing) under PREFIX (default DIR's basename), 10 files a commit, resumable (a file already there with its size is
skipped), throttled to HFUP_KBPS (default 400 KB/s) so the desk's uplink keeps room. Token from ~/huggingface, never printed.
(After nwc's scripts/vast/hfrefs.py.)"""
import io, os, sys, time
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import HfApi, CommitOperationAdd
api = HfApi(token=open(os.path.expanduser("~/huggingface")).read().strip())
repo, d = sys.argv[1], sys.argv[2].rstrip("/")
pre = sys.argv[3] if len(sys.argv) > 3 else os.path.basename(d)
rate = int(os.environ.get("HFUP_KBPS", "400")) * 1024
class Slow(io.BufferedReader):
    def __init__(self, p): super().__init__(io.FileIO(p, "rb")); self.on = False; self.t0 = None; self.n = 0
    def read(self, k=-1):
        b = super().read(k if k is not None and k >= 0 else -1)
        if self.on and b:
            if self.t0 is None: self.t0 = time.time()
            self.n += len(b); ahead = self.n / rate - (time.time() - self.t0)
            if ahead > 0: time.sleep(ahead)
        return b
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
have = {f.path: f.size for f in api.list_repo_tree(repo, repo_type="dataset", recursive=True) if hasattr(f, "size")}
todo = [n for n in sorted(os.listdir(d)) if have.get(f"{pre}/{n}") != os.path.getsize(os.path.join(d, n))]
t0 = time.time(); sent = 0
for i in range(0, len(todo), 10):
    fs = [Slow(os.path.join(d, n)) for n in todo[i:i + 10]]
    ops = [CommitOperationAdd(path_in_repo=f"{pre}/{n}", path_or_fileobj=f) for n, f in zip(todo[i:i + 10], fs)]
    for f in fs: f.on = True; f.seek(0)
    for t in range(5):
        try: api.create_commit(repo, repo_type="dataset", operations=ops, commit_message=f"add {pre} {i}..{i + len(fs) - 1}"); break
        except Exception as e:
            print(f"hfup: {type(e).__name__}: {str(e)[:200]}: again in 60 s", flush=True); time.sleep(60)
            for f in fs: f.t0 = None; f.n = 0; f.seek(0)
    else: sys.exit("hfup: failed 5 times")
    sent += sum(os.path.getsize(os.path.join(d, n)) for n in todo[i:i + 10])
    print(f"hfup: {pre} {i + len(fs)}/{len(todo)} files, {sent / 1e9:.2f} GB in {(time.time() - t0) / 60:.0f} min", flush=True)
print("hfup: done")
