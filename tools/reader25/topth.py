"""topth.py STUDENT.safetensors[,MORE averaged] OUT.pth: the student's tensors in reader-v4's own checkpoint (its config and layout), so every tool that takes reader-v4.pth takes it"""
import sys,json,struct,numpy as np,torch
def load(f):
    b=open(f,"rb"); n=struct.unpack("<Q",b.read(8))[0]; h=json.loads(b.read(n)); m=np.memmap(f,np.uint8,"r",8+n); return {k:np.frombuffer(m[v["data_offsets"][0]:v["data_offsets"][1]].tobytes(),np.float32).reshape(v["shape"]) for k,v in h.items() if k!="__metadata__" and not k.endswith((".m",".v")) and v["dtype"]=="F32"}
S=[load(f) for f in sys.argv[1].split(",")]; c=torch.load("@MODELS/reader-v4/reader-v4.pth",map_location="cpu",weights_only=False); M=c["model"]; old={k:v.clone() for k,v in M.items()}; n=al=0
for k in list(M):
    s=k if k in S[0] else None
    if s is None:   # torch's second name of the same tensor (the decoder's encoder, all_modules)
        for q in S[0]:
            if q.startswith(("network.","depth_fusion.")) and q in old and old[q].shape==old[k].shape and old[k].numel()>1 and torch.equal(old[q],old[k]): s=q; al+=1; break
    if s is None: print("kept as it was:",k,tuple(M[k].shape)); continue
    M[k]=torch.from_numpy(np.mean([x[s] for x in S],0).astype(np.float32)).reshape(old[k].shape).to(old[k].dtype); n+=1
miss=[q for q in S[0] if q.startswith(("network.","depth_fusion.")) and q not in M]; assert not miss,miss[:3]
torch.save({"model":M,"config":c["config"],"step":c.get("step")},sys.argv[2]); print("tensors",n,"of",len(M),"aliases",al)
