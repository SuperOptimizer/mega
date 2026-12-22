"""hop.py ARM... : ho.py's held-out PHerc0139 boxes with the sheet's depth held fixed. A net that only learns "ink sits on the sheet's inner face" beats one that does not in ho.py.
Here ink is compared only with not-ink voxels at the same depth in the sheet: WSM v3's phase in 16 bins (band >= .2), AUC per bin, weighted by the bin's ink voxels (bins with >= 30 of each). First line of numbers: phase alone (cos x band)
in ho.py's plain AUC, i.e. what depth alone earns there. b/ho/ARM/BOX as bev.sh writes them; arms' differences with a bootstrap over the boxes."""
import json,subprocess,sys,numpy as np,zarr
from scipy.stats import rankdata
from scipy.ndimage import uniform_filter
D="@MEGADATA/rteach"; S="@W/b/"; A=sys.argv[1:]; R=[]
def auc(p,y): r=rankdata(p); n=int(y.sum()); return (r[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
def tiles(b,sh):
    C=np.zeros((3,)+tuple(s//2 for s in sh),np.float32); W=np.zeros(C.shape[1:],np.float32); h=np.minimum(np.arange(96)+1,96-np.arange(96)).astype(np.float32); h=h[:,None,None]*h[None,:,None]*h[None,None,:]
    for l in open(f"{S}sheet/{b}/tiles-0.tsv"):
        v=list(map(int,l.split())); q=np.fromfile(f"{S}sheet/{b}/t{v[0]:07d}.bin",np.uint8); n=96**3; a=np.frombuffer(q[:2*n].tobytes(),np.int16).reshape(96,96,96)*(2*np.pi/2048); d=q[2*n:3*n].reshape(96,96,96)/255.
        s=tuple(slice(o//2,o//2+96) for o in v[4:7]); C[0][s]+=h*d*np.cos(a); C[1][s]+=h*d*np.sin(a); C[2][s]+=h*d; W[s]+=h
    return C/np.maximum(W,1e-6)
print("box        ink>=.2band  phase-only(plain)  phase-only(matched) | matched: "+" ".join(A))
for b in open(D+"/heldout.txt").read().split():
    t=np.asarray(zarr.open(f"{D}/it/{b}/irtarget.zarr",mode="r")[:]); v=np.asarray(zarr.open(f"{D}/it/{b}/vol9.zarr",mode="r")[:]).astype(np.float32); C=tiles(b,t.shape); up=lambda a:a.repeat(2,0).repeat(2,1).repeat(2,2)
    s=uniform_filter(v,3); y=t>=128; g=s>=np.quantile(s[y],.1); n=(t>0)&~y; m=(y|n)&g; co,si,bd=(up(c)[m] for c in C); Y=y[m]; k=bd>=.2; bi=np.where(k,(np.arctan2(si,co)/(2*np.pi)*16+16.5).astype(int)%16,-1)
    def matched(p):
        e=[];w=[]
        for i in range(16):
            j=bi==i; a=int(Y[j].sum()); z=int(j.sum())-a
            if a>=30 and z>=30: e.append(auc(p[j],Y[j])); w.append(a)
        return np.average(e,weights=w) if e else np.nan
    row=[Y[k].sum()/Y.sum(),auc(co,Y),matched(co)]+[]
    for a in A:
        d=f"{S}ho/{a}/{b}"; J=json.load(open(d+"/infer.json")); p=np.frombuffer(subprocess.run(["zstd","-dqc",d+"/ink.u8.zst"],capture_output=True,check=True).stdout,np.uint8).reshape(J["shape"]); row.append(matched(p[m]))
    R.append(row); print("%-9s"%b," ".join("%.3f"%x for x in row),"| ink by phase bin",np.bincount(bi[Y&(bi>=0)],minlength=16),flush=True)
R=np.array(R); print("MEAN     "," ".join("%.3f"%x for x in np.nanmean(R,0))); G=np.random.default_rng(0)
for i,a in enumerate(A[1:],4): d=R[:,i]-R[:,3]; q=np.percentile(np.nanmean(d[G.integers(0,len(d),(5000,len(d)))],1),[2.5,97.5]); print("%s - %s matched: %+.3f (95%% %+.3f..%+.3f), up in %d of %d"%(a,A[0],np.nanmean(d),*q,(d>0).sum(),len(d)))
