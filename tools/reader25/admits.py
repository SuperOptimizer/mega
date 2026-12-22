"""admit.py: D-ADMIT.txt's measurements and labels -> d/lab/NAME.u8 (our grid; 0 unknown, else 1 + 254 p), d/score.tsv, d/score-boxes.txt"""
import sys,os,subprocess,numpy as np,tifffile; from PIL import Image; from scipy import ndimage as ni; Image.MAX_IMAGE_PIXELS=None
K="@W/bank/"; D="@W/d/"; os.makedirs(D+"score",exist_ok=True)
N=sys.argv[1:] or ["0009B-"+k for k in "064353 125754 130642 131352 131642 132115".split()]+["0139-w%s"%k for k in "034 044 047 048 049 053".split()]+["0814-212701","0841-1","0841-2","0841-3"]
hp=lambda v:(lambda y:y-y.mean())(ni.gaussian_filter(v,1)-ni.gaussian_filter(v,12))
def cc(x,y,m):   # x,y band-passed cells: best shift (cells) of y onto x
    X=np.fft.irfft2(np.fft.rfft2(x)*np.conj(np.fft.rfft2(y)),x.shape)/np.sqrt((x*x).sum()*(y*y).sum()+1e-9); X=np.roll(X,(m,m),(0,1))[:2*m+1,:2*m+1]; u=np.unravel_index(X.argmax(),X.shape); return u[0]-m,u[1]-m,float(X.max())
T=open(D+"score.tsv","a"); bx=open(D+"score-boxes.txt","a")
for n in N:
    d,H,W=map(int,open(K+n+"/dims.txt").read().split()); z,seg=open(K+n+"/done").read().split()[:2]; ms=np.fromfile(K+n+"/mask.u8",np.uint8).reshape(H,W)>0; r=np.fromfile(K+n+"/reverse.f32",np.float32).reshape(H,W); o=np.fromfile(K+n+"/forward.f32",np.float32).reshape(H,W)
    f=D+"can/"+n+".tif"
    if os.path.exists(f): c=tifffile.imread(f)
    else: c=np.asarray(Image.open("@INKQUAL/teachers/canon/"+n.split("-")[1]+".jpg").convert("L"))   # 0139: the published map as fetched by ink #3 (10 px a mesh cell)
    c=(c if c.ndim==2 else c[...,0]).astype(np.float32); c/=255 if c.max()>1.5 else 1
    if c.shape[0]>2*H: ey=np.linspace(0,c.shape[0],H+1).astype(int); ex=np.linspace(0,c.shape[1],W+1).astype(int); I=np.pad(c.cumsum(0,dtype=np.float64).cumsum(1),((1,0),(1,0))); c=((I[ey[1:]][:,ex[1:]]-I[ey[:-1]][:,ex[1:]]-I[ey[1:]][:,ex[:-1]]+I[ey[:-1]][:,ex[:-1]])/np.outer(np.diff(ey),np.diff(ex))).astype(np.float32); del I
    else: q=np.asarray(Image.fromarray(c).resize((c.shape[1]*2,c.shape[0]*2),Image.BILINEAR)); c=np.zeros((H,W),np.float32); h,w=min(H,q.shape[0]),min(W,q.shape[1]); c[:h,:w]=q[:h,:w]
    h,w=H//4,W//4; dn=lambda x:x[:h*4,:w*4].reshape(h,4,w,4).mean((1,3)); C,R,O=hp(dn(c)),hp(dn(r)),hp(dn(o)); a=cc(R,C,10); b=cc(O,C,10); ok=a[2]>=.35 and a[2]-b[2]>=.12 and abs(a[0])<=3 and abs(a[1])<=3
    L=np.zeros((H,W),np.uint8); np_=ng=0; c1=ni.shift(c,(a[0]*4,a[1]*4),order=1); half=lambda x:x[:H//2*2,:W//2*2].reshape(H//2,2,W//2,2).mean((1,3)); hp2=lambda v:(lambda y:y-y.mean())(ni.gaussian_filter(v,2)-ni.gaussian_filter(v,24)); c2,r2,o2=hp2(half(c1)),hp2(half(r)),hp2(half(o))
    for i in range(0,H,1024):
        for j in range(0,W,1024):
            s=np.s_[i:i+1024,j:j+1024]; g=np.s_[i//2:i//2+512,j//2:j//2+512]
            if ms[s].mean()<.3 or min(c2[g].shape)<128: continue
            np_+=1; e=cc(r2[g],c2[g],6); f_=cc(o2[g],c2[g],6)
            if not ok or e[2]<.30 or e[2]-f_[2]<.10 or max(abs(e[0]),abs(e[1]))>2: continue
            ng+=1; i0,j0=max(i-16,0),max(j-16,0); p=ni.shift(c1[i0:i+1040,j0:j+1040],(e[0]*2,e[1]*2),order=1)[i-i0:i-i0+1024,j-j0:j-j0+1024]; p=p[:L[s].shape[0],:L[s].shape[1]]
            k=((p>=.6)|((p<=.2)))&ms[s]; L[s]=np.where(k,1+np.rint(254*np.where(p>=.6,p,0)),0)
    L.tofile(D+"score/"+n+".u8"); P=np.stack([tifffile.imread(f"{seg}/{q}.tif") for q in "zyx"]); v=(P>0).all(0); lo=P[:,v].min(1).astype(int); hi=P[:,v].max(1).astype(int)+1; zz=z.split("/"); print(zz[3],zz[4].split("-")[0],*lo,*hi,file=bx,flush=True)
    row=[n,"%.3f"%a[2],"%.3f"%b[2],a[0]*4,a[1]*4,"IN" if ok else "OUT",ng,np_,"%.2f"%((L>0).sum()*8.7e-7),"%.2f"%((L>150).sum()*8.7e-7)]; print(*row,sep="\t",file=T,flush=True); print(n,"figure %s reversed %s shift %d,%d"%tuple(row[1:5]),row[5],"patches %d of %d"%(ng,np_),"labelled %s cm2, ink %s"%tuple(row[8:]),flush=True)
