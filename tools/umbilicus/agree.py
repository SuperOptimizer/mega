"""agree.py SCROLL FILE..: how much of the papyrus gets the right inner side from a centre. A cell's inner side is where the sheet depth from the
outside (deep.py; it follows folds) grows across the sheet; the centre's answer is the side it lies on. Per plane: the share that agree, by
file; 'best' is the best single point (24*8-voxel grid). CT only."""
import sys,glob,os,json,numpy as np
from deep import deep,pub,B
from scipy import ndimage as nd
def rd(f):
    t=open(f).read(); P=[(p["z"],p["y"],p["x"]) for p in json.loads(t)["control_points"]] if t.lstrip()[0]=="{" else [tuple(map(float,l.split("#")[0].split()[:3])) for l in t.splitlines() if l.strip() and l[0]!="#"]; return np.array(sorted(P),float)
s=sys.argv[1]; F=[rd(f) for f in sys.argv[2:]]; T=[]
for f in sorted(glob.glob("pl/%s_*.npy"%s)):
    z=int(f[-9:-4]); c="dp/"+os.path.basename(f)
    if not os.path.exists(c): continue
    D=np.load(c)
    if D.max()<12: continue
    a=np.load(f).astype(np.float32); g=nd.gaussian_filter(a,.8); gy=nd.sobel(g,0); gx=nd.sobel(g,1); e=gx*gx+gy*gy; w=np.minimum(1,2000/np.maximum(e,1))**0
    r=lambda x: x[:x.shape[0]//B*B,:x.shape[1]//B*B].reshape(x.shape[0]//B,B,x.shape[1]//B,B).mean((1,3))
    yy,xx,xy=[nd.gaussian_filter(r(v),2) for v in(gy*gy,gx*gx,gx*gy)]; t=yy+xx+1e-3; coh=np.sqrt((yy-xx)**2+4*xy**2)/t; th=.5*np.arctan2(2*xy,yy-xx); ny,nx=np.cos(th),np.sin(th)
    S=nd.gaussian_filter(D,2); dy,dx=np.gradient(S); d=dy*ny+dx*nx; ok=(D>2)&(coh>.35)&(np.abs(d)>.25)
    y,x=np.nonzero(ok); y,x=y[::3],x[::3]; sg=np.sign(d[y,x]); N=ny[y,x]*sg,nx[y,x]*sg; Y,X=y*24.+12,x*24.+12
    q=lambda u: float(np.mean((u[0]-Y)*N[0]+(u[1]-X)*N[1]>0))
    gr=[(q((i,j)),i,j) for i in np.arange(Y.min(),Y.max(),192) for j in np.arange(X.min(),X.max(),192)]; b=max(gr); v=[q([np.interp(z,U[:,0],U[:,i]) for i in(1,2)]) for U in F]; T.append(v+[b[0]])
    print(s,z,"cells",len(y)," ".join("%.3f"%k for k in v),"best %.3f at %d %d"%b)
print(s,"mean",np.round(np.mean(T,0),3))
