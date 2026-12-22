"""qtest.py: 0343P's original chunks through volcomp at q (each 128^3 chunk, as our copies store them) -> orig/qN-0343P/0 as raw chunks; size kept"""
import sys,os,glob,numpy as np; sys.path.insert(0,"@MEGA/tools"); import vccodec; from multiprocessing import get_context
O="@W/orig/"; S=[l.split("\t")[1] for l in open(O+"list.tsv") if l.startswith("0343P-003658")][0]; F=[f[len(S)+1:] for f in glob.glob(S+"/*/*/*") if not f.endswith(".part")]
def one(a):
    q,f=a; x=np.fromfile(S+"/"+f,np.uint8); c=vccodec.Volcomp(q); e=c.encode(x); y=np.frombuffer(c.decode(e),np.uint8); d=f"{O}q{q}-0343P/0/"+f; os.makedirs(os.path.dirname(d),exist_ok=True); y.tofile(d); return len(e),abs(y.astype(int).ravel()-x).sum(),x.size
for q in (1,2,4,8):
    os.makedirs(f"{O}q{q}-0343P/0",exist_ok=True); open(f"{O}q{q}-0343P/0/.zarray","w").write(open(S+"/.zarray").read())
    with get_context("fork").Pool(6) as p: r=np.array(p.map(one,[(q,f) for f in F]),np.int64).sum(0)
    print("q",q,"chunks",len(F),"ratio %.1f, mean |d| %.2f"%(r[2]/r[0],r[1]/r[2]),flush=True)
