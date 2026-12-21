"""deep.py SCROLL..: the centre as the point the most sheets away from the outside. A path along a sheet is nearly free, a path across costs its
length (metric = the plane's structure tensor over its trace, + EPS); Dijkstra from the scroll's edge; the deepest point's neighbourhood
(depth >= 97 % of the most) gives the centre and its spread. CT only."""
import numpy as np,glob,sys,json
from scipy import ndimage as nd, sparse as sp
from scipy.sparse.csgraph import dijkstra
EPS=.03; B=6   # a cell: 6 level-2 pixels = 24 voxels
NB=[(0,1),(1,0),(1,1),(1,-1),(1,2),(2,1),(1,-2),(2,-1)]
def deep(a,sm=1.0):
    a=a.astype(np.float32); m=nd.binary_opening(nd.gaussian_filter(a,5)>60,iterations=8); l,n=nd.label(m)
    if n==0: return None
    m=l==1+np.argmax(nd.sum(m,l,range(1,n+1))); m=nd.binary_closing(np.pad(m,60),iterations=50)[60:-60,60:-60]; m=nd.binary_fill_holes(m)
    if m.sum()<60000: return None
    g=nd.gaussian_filter(a,.8); gy=nd.sobel(g,0); gx=nd.sobel(g,1); e=gx*gx+gy*gy; cap=np.percentile(e[m],90); w=np.minimum(1,cap/np.maximum(e,1))
    r=lambda x: x[:x.shape[0]//B*B,:x.shape[1]//B*B].reshape(x.shape[0]//B,B,x.shape[1]//B,B).mean((1,3))
    yy,xx,xy=[nd.gaussian_filter(r(v*w),sm) for v in(gy*gy,gx*gx,gx*gy)]; M=r(m.astype(np.float32))>.5; t=np.maximum(yy+xx,1e-3); yy,xx,xy=yy/t,xx/t,xy/t
    # contrast the tensor: t's eigenvalues (1+c)/2,(1-c)/2 -> across 1, along (1-c)
    c=np.sqrt((yy-xx)**2+4*xy**2)+1e-6; k=np.clip((c-.1)/.5,0,1); ny=(yy-xx)/c; nxy=2*xy/c   # n n^T = (I + [[ny,nxy],[nxy,-ny]])/2
    YY=k*(1+ny)/2+(1-k)*.35+EPS; XX=k*(1-ny)/2+(1-k)*.35+EPS; XY=k*nxy/2
    H,W=M.shape; I=np.arange(H*W).reshape(H,W); R=[];C=[];V=[]
    for dy,dx in NB:
        s0=(slice(0,H-dy),slice(max(0,-dx),W-max(0,dx))); s1=(slice(dy,H),slice(max(0,dx),W-max(0,-dx))); ok=M[s0]&M[s1]
        q=lambda s: YY[s]*dy*dy+XX[s]*dx*dx+2*XY[s]*dy*dx
        v=np.sqrt(np.maximum((q(s0)+q(s1))/2,1e-6)); R.append(I[s0][ok]);C.append(I[s1][ok]);V.append(v[ok])
    G=sp.csr_matrix((np.concatenate(V),(np.concatenate(R),np.concatenate(C))),shape=(H*W,H*W)); ed=I[M&~nd.binary_erosion(M)]
    D=dijkstra(G,directed=False,indices=ed,min_only=True).reshape(H,W); D[~np.isfinite(D)|~M]=0; D=nd.gaussian_filter(D,1.5); p=D>=.95*D.max(); q=np.argwhere(p)
    top=np.array(np.unravel_index(D.argmax(),D.shape)); f=B*4
    return top*f+f/2,q.mean(0)*f+f/2,np.sqrt(q.var(0).sum())*f,D
def pub(s):
    f=sorted(glob.glob("umb/%s.json"%s))
    return np.array(sorted((p["z"],p["y"],p["x"]) for p in json.load(open(f[0]))["control_points"]),float) if f else None
if __name__=="__main__":
    for s in sys.argv[1:]:
        U=pub(s); off=[]
        for f in sorted(glob.glob("pl/%s_*.npy"%s)):
            z=int(f[-9:-4]); r=deep(np.load(f))
            if r is None: print(s,z,"-"); continue
            o="%s %5d deepest %5d %5d  mean %5d %5d spread %4d depth %3d"%(s,z,*r[0],*r[1],r[2],r[3].max())
            if U is not None: u=np.array([np.interp(z,U[:,0],U[:,i]) for i in(1,2)]); d=np.hypot(*(u-r[0])); off.append(d); o+="  published %5d %5d off %4d"%(*u,d)
            print(o,flush=True)
        if off: print(s,"off: median %d p90 %d max %d"%(np.median(off),np.percentile(off,90),max(off)))
