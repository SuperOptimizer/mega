"""path.py SCROLL [OUT.txt]: the centre over the height: deep.py's sheet depth on every plane, then the line that stays deep (depth over the
plane's most) and moves little from plane to plane ((step / S)^2, S = 400 voxels for 512 slices), found exactly (Viterbi on a 96-voxel grid,
then the depth-weighted mean within 200 voxels). Planes where the scroll is broken open (depth < 55 % of the median) set no point: the line is
flat beyond the last. CT only."""
import sys,glob,os,numpy as np
from deep import deep,pub
from scipy import ndimage as nd
s=sys.argv[1]; C=96; A=float(os.environ.get("A","6")); S=float(os.environ.get("S","400")); FR=float(os.environ.get("FR",".55"))
Zs=[];Ds=[]
for f in sorted(glob.glob("pl/%s_*.npy"%s)):
    c="dp/"+os.path.basename(f); 
    if os.path.exists(c): D=np.load(c)
    else:
        r=deep(np.load(f)); D=r[3].astype(np.float32) if r else np.zeros((1,1),np.float32); os.makedirs("dp",exist_ok=True); np.save(c,D)
    if D.max()>0: Zs.append(int(f[-9:-4])); Ds.append(D)
mx=np.array([D.max() for D in Ds]); ok=mx>=FR*np.median(mx); i0,i1=np.flatnonzero(ok)[[0,-1]]
# the longest run round the middle: stop at the first bad plane from the middle outwards
mid=len(mx)//2; i0=mid; i1=mid
while i0>0 and ok[i0-1]: i0-=1
while i1<len(mx)-1 and ok[i1+1]: i1+=1
Zs=Zs[i0:i1+1]; Ds=Ds[i0:i1+1]; q=C//24; E=[]
for D in Ds:
    H,W=[v//q for v in D.shape]; E.append(D[:H*q,:W*q].reshape(H,q,W,q).mean((1,3))/D.max())
H,W=E[0].shape; yy,xx=np.mgrid[:H,:W]; cost=[A*(1-E[0])]; back=[]
def dt(f,w):   # exact min over sources of f + w * squared distance, one axis at a time
    n=f.shape[0]; d=(np.arange(n)[:,None]-np.arange(n)[None])**2*w; g=(d[:,:,None]+f[None]).min(1); a=(d[:,:,None]+f[None]).argmin(1); n=f.shape[1]; d=(np.arange(n)[:,None]-np.arange(n)[None])**2*w
    t=d[None]+g[:,None,:]; b=t.argmin(2); return t.min(2),a[np.arange(g.shape[0])[:,None],b],b
for i in range(1,len(E)):
    g,ay,ax=dt(cost[-1],(C/S)**2*512./(Zs[i]-Zs[i-1])); back.append((ay,ax)); cost.append(g+A*(1-E[i]))
p=[np.unravel_index(cost[-1].argmin(),cost[-1].shape)]
for ay,ax in reversed(back): y,x=p[-1]; p.append((ay[y,x],ax[y,x]))
p=p[::-1]; P=[]
for D,(y,x) in zip(Ds,p):
    Y,X=np.mgrid[:D.shape[0],:D.shape[1]]*24.+12; cy,cx=y*C+C/2,x*C+C/2; w=np.where((Y-cy)**2+(X-cx)**2<200**2,np.maximum(D/D.max()-.8*D[min(y*q+q//2,D.shape[0]-1),min(x*q+q//2,D.shape[1]-1)]/D.max(),0),0); P.append((float((Y*w).sum()/w.sum()),float((X*w).sum()/w.sum())) if w.sum()>0 else (cy,cx))
P=np.array(P); U=pub(s); off=[]
for z,(y,x),D in zip(Zs,P,Ds):
    o="%5d %5d %5d  depth %.2f of %d"%(z,y,x,D[min(int(y/24),D.shape[0]-1),min(int(x/24),D.shape[1]-1)]/D.max(),D.max())
    if U is not None: u=np.array([np.interp(z,U[:,0],U[:,i]) for i in(1,2)]); off.append(np.hypot(*(u-(y,x)))); o+="  published %d %d off %d, its depth %.2f"%(*u,off[-1],D[min(int(u[0]/24),D.shape[0]-1),min(int(u[1]/24),D.shape[1]-1)]/D.max())
    print(s,o)
if off: print(s,"off: median %d p90 %d max %d"%(np.median(off),np.percentile(off,90),max(off)))
if len(sys.argv)>2: open(sys.argv[2],"w").write("".join("%d %d %d\n"%(z,round(y),round(x)) for z,(y,x) in zip(Zs,P)))
