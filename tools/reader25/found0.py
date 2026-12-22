"""found0.py keep|label NAME..: the found sheets with tiles cut from the original scan (ftile.py) -> bank0/F-NAME (targets: the reader's own maps of bank0/NAME, i.e. read from the clean cut) or bank0/LF-NAME (d0/lab's 2.4 um labels). Same sheets as bank/F-NAME, same order"""
import sys,os,numpy as np; sys.path.insert(0,"@W"); import ftile; from multiprocessing import get_context
B="@W/bank/"; B0="@W/bank0/"; C=264
def geom(n,tmexpr):   # found.py's bank(), its target map replaced, returning its rows
    s=open("@W/found.py").read(); a='.reshape(h,w).astype(np.float32)\n    ix='; c='; T=np.memmap(D+"/tiles.u8",np.uint8,"r").reshape(len(ix),17,C,C)'; e='    k=len(R); O=B+"F-"+n;'; assert s.count(a)==1 and s.count(c)==1 and s.count(e)==1
    s=s.replace(a,'.reshape(h,w).astype(np.float32); tm=('+tmexpr+')\n    ix=').replace(c,"").replace(e,"    return R\n"+e).replace('if __name__=="__main__":','if False:'); m=sys.modules["foundmod"]=type(sys)("foundmod"); m.__file__="x"; exec(compile(s,"found","exec"),m.__dict__); return m.bank(n)
def tile(a): n,z,l=a; G=np.load(ftile.F+n+"/geo/%s_%s_%s.npz"%tuple(l[1:4])); t=ftile.cut(ftile.raw(z),G[l[4]+"_P"],G[l[4]+"_N"],-1); return np.concatenate([t[:1],t,t[-1:],t[-1:]]).transpose(1,2,0)
def run(kind,n):
    z=open(B0+n+"/done").read().split()[0]; ix=[l.rstrip("\n").split("\t") for l in open(B+"F-"+n+"/index.tsv")]
    ex='(lambda q:np.asarray(q[64+(d+rv)*h*w:64+(d+1+rv)*h*w]).reshape(h,w).astype(np.float32))(np.memmap("@W/bank0/"+n+"/flat.bin",np.uint8,"r"))' if kind=="keep" else 'np.fromfile("@W/d0/lab/"+n+".u8",np.uint8).reshape(h,w).astype(np.float32)*(tm>0)'
    R=geom(n,ex); assert len(R)==len(ix) and all([str(v) for v in r[0][:5]]==i[:5] for r,i in zip(R,ix)); o=B0+("F-" if kind=="keep" else "LF-")+n; os.makedirs(o,exist_ok=True); old=np.memmap(B+"F-"+n+"/flat.bin",np.uint8,"r",64,(len(ix)*C,C,20)); q=[]
    with get_context("fork").Pool(6) as p, open(o+"/flat.bin.part","wb") as f:
        f.write(np.array([0x46524331,20,len(R)*C,C,C]+[0]*11,np.int32).tobytes())
        for j,t in enumerate(p.imap(tile,[(n,z,l) for l in ix])): f.write(t.tobytes()); m=R[j][1]; q.append(np.corrcoef(t[m][:,9],old[j*C:(j+1)*C][m][:,9])[0,1])
        for r in R: f.write(r[2].tobytes())
        for r in R: f.write((r[1]*255).astype(np.uint8).tobytes())
    os.rename(o+"/flat.bin.part",o+"/flat.bin"); print(os.path.basename(o),"sheets",len(R),"ink px",sum(int((r[2]>128).sum()) for r in R),"known px",sum(int((r[2]>0).sum()) for r in R),"| centre layer against the q8 tiles: corr median %.3f min %.3f"%(np.median(q),min(q)),flush=True)
if __name__=="__main__": [run(sys.argv[1],n) for n in sys.argv[2:]]
