"""dev.py prep | score NAME...: D-RULES L1, L2 on whole held-out surfaces. prep: d/ev/SURF.u8 [29][H][W]; score: d/ev/NAME/SURF.f32"""
import sys,os,numpy as np,tifffile; from scipy.stats import rankdata
B="@W/bank/"; E="@W/d/ev0/"; S=["0139-w047","0139-w053","0841-1","0841-2","0841-3"]; dim=lambda n:tuple(map(int,open(B+n+"/dims.txt").read().split()))
def auc(p,y): r=rankdata(p); n=int(y.sum()); return (r[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
if sys.argv[1]=="prep":
    os.makedirs(E,exist_ok=True); L=open(E+"list.txt","w")
    for n in S:
        d,H,W=dim(n); a=np.memmap(B+n+"/flat.bin",np.uint8,"r",64,(H,W,d)); o=np.memmap(E+n+".u8",np.uint8,"w+",shape=(d,H,W))
        for y in range(0,H,512): o[:,y:y+512]=np.asarray(a[y:y+512]).transpose(2,0,1)
        o.flush(); print(n,d,H,W,file=L)
else:
    N=sys.argv[2:]; R={}; S=[n for n in S if all(os.path.exists(f"{E}{m}/{n}.f32") for m in N)]; S=[n for n in S if all(os.path.exists(f"{E}{m}/{n}.f32") for m in N)]
    for n in S:
        d,H,W=dim(n); ms=np.fromfile(B+n+"/mask.u8",np.uint8).reshape(H,W)[::4,::4]>0
        if n[:4]=="0139": t=tifffile.imread(f"@INKQUAL/teachers/final/b/{n}/r3.tif")[::4,::4]; k=((t==190)|(t==30))&ms; y=t[k]==190
        else: t=np.fromfile(f"@W/d/score/{n}.u8",np.uint8).reshape(H,W)[::4,::4]; k=(t>0)&ms; y=t[k]>128
        A={m:np.fromfile(f"{E}{m}/{n}.f32",np.float32).reshape(H,W)[::4,::4] for m in N}; i,j=np.where(k); u,bi=np.unique((i//128)*1000+j//128,return_inverse=True); ix=np.argsort(bi,kind="stable"); st=np.r_[0,np.cumsum(np.bincount(bi))]; g=np.random.default_rng(0); dr=[np.concatenate([ix[st[q]:st[q+1]] for q in g.integers(0,len(u),len(u))]) for _ in range(60)]; r0=None
        for m in N:
            p=A[m][k]; v=auc(p,y); b=np.array([auc(p[s],y[s]) for s in dr]); r0=(v,b) if r0 is None else r0; R[n,m]=v; print("%-10s %-8s AUC %.4f KEPT %.3f | minus %s %+.4f (95%% %+.4f..%+.4f)"%(n,m,v,(p[y]>np.percentile(p[~y],95)).mean(),N[0],v-r0[0],*np.nanpercentile(b-r0[1],[2.5,97.5])),flush=True)
    for m in N:
        for g in ("0139","0841"): print("MEAN %-8s %s %.4f"%(m,g,np.mean([R[n,m] for n in S if n[:4]==g] or [np.nan])))
