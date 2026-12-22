"""canget.py: the published 2.4 um ink maps (new_canon) of the banked segments -> d/can/NAME.tif; then their global place on our 9 um grid and per-patch shifts against the reader's 9 um map"""
import sys,os; A=sys.argv; sys.argv=["x","zzz"]; exec(open("@INKQUAL/teachers/survey.py").read().split("import sys\nS=")[0])
import numpy as np,tifffile; from scipy import ndimage as ni
D="@W/d/can/"; os.makedirs(D,exist_ok=True); K="@W/bank/"
S={"0009B-"+k:("PHerc0009B","20250919"+k) for k in "064353 125754 130642 131352 131642 132115".split()}; S["0814-212701"]=("PHerc0814","20250925212701"); S.update({"0841-%d"%i:("PHerc0841",k) for i,k in ((1,"20260220213127"),(2,"20260220214732"),(3,"20260221022814"))})
for n,(s,g) in S.items():
    f=D+n+".tif"
    if not os.path.exists(f):
        q=[x for x in ls(s+"/segments/") if g in x][0]; k=[x for x in ls(q+"ink-detection/") if "new_canon" in x][0]; open(f+".part","wb").write(urllib.request.urlopen(B+urllib.parse.quote(k),timeout=300).read()); os.rename(f+".part",f)
    c=tifffile.imread(f); c=c if c.ndim==2 else c[...,0]; d,H,W=map(int,open(K+n+"/dims.txt").read().split()); r=np.fromfile(K+n+"/reverse.f32",np.float32).reshape(H,W); o=np.fromfile(K+n+"/forward.f32",np.float32).reshape(H,W)
    sc=(c.shape[0]/H,c.shape[1]/W); a=c.astype(np.float32); a/=255 if a.max()>1.5 else 1
    # area-mean to a quarter of our grid
    h,w=H//4,W//4; ey=np.linspace(0,c.shape[0],h+1).astype(int); ex=np.linspace(0,c.shape[1],w+1).astype(int); I=np.pad(a.cumsum(0,dtype=np.float64).cumsum(1),((1,0),(1,0))); C=(I[ey[1:]][:,ex[1:]]-I[ey[:-1]][:,ex[1:]]-I[ey[1:]][:,ex[:-1]]+I[ey[:-1]][:,ex[:-1]])/np.outer(np.diff(ey),np.diff(ex)); dn=lambda x:x[:h*4,:w*4].reshape(h,4,w,4).mean((1,3)); R,O=dn(r),dn(o)
    def cc(b,m=40):
        hp=lambda v:(lambda y:y-y.mean())(ni.gaussian_filter(v,1)-ni.gaussian_filter(v,12)); x,y=hp(b),hp(C.astype(np.float32)); X=np.fft.irfft2(np.fft.rfft2(x)*np.conj(np.fft.rfft2(y)),x.shape)/np.sqrt((x*x).sum()*(y*y).sum()); X=np.roll(X,(m,m),(0,1))[:2*m+1,:2*m+1]; u=np.unravel_index(X.argmax(),X.shape); return (u[0]-m)*4,(u[1]-m)*4,X.max(),X[m,m]
    print(n,"canon",c.shape,c.dtype,"ours",(H,W),"ratio %.4f %.4f"%sc,"| shift px %d %d corr %.3f, at 0 %.3f"%cc(R),"| other order corr %.3f"%cc(O)[2],"| canon ink>.5 %.3f"%(C>.5).mean(),flush=True)
