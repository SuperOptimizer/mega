"""found.py: idea A's change: the sheets that WSM really finds on the training surfaces, with the full-context teacher map of the published surface at their place.
found.py crops         the crops of each surface (lattice 168, side 264, >= 300 of its 4-px cells), their WSM tiles, their boxes, the umbilicus fitted to the mesh normals -> found/
found.py bank NAME     the found sheets next to the surface (within 5 voxels) -> bank/F-NAME/flat.bin (tiles one above another)"""
import sys,os,json,numpy as np,cv2,multiprocessing as mp; from PIL import Image; from scipy.spatial import cKDTree; from scipy import ndimage as ni; Image.MAX_IMAGE_PIXELS=None
B="@W/bank/"; F="@W/found/"; C,S=264,168
MAXN={"0841-1":70,"0841-2":70,"0841-3":70,"0343-w047":70,"0306B-w074":70,"0814-212701":60,"0139-w034":40,"0139-w044":40,"0139-w048":30,"0139-w049":30,"0139-w047":40,"0139-w053":40,**{"0009B-"+k:25 for k in "064353 125754 130642 131352 131642 132115".split()}}
def mesh(n):
    s=open(B+n+"/done").read().split()[1]; P=np.stack([np.asarray(Image.open(f"{s}/{c}.tif"),np.float64) for c in "zyx"]); ok=(P>0).all(0); return P,ok
def dense(n):   # the mesh at every 4th pixel (20 pixels a mesh cell), its unit normals and tangents a pixel
    P,ok=mesh(n); h,w=ok.shape; J,I=np.meshgrid(np.arange(2,(w-1)*20,4)/20,np.arange(2,(h-1)*20,4)/20); bad=ni.map_coordinates((~ok).astype(np.float32),[I,J],order=1)>0
    Q=np.stack([ni.map_coordinates(np.where(ok,p,0),[I,J],order=1) for p in P]); g=ni.binary_erosion(ok,np.ones((3,3))); du=np.stack([ni.map_coordinates(np.gradient(np.where(ok,p,0),axis=1),[I,J],order=1) for p in P])/20; dv=np.stack([ni.map_coordinates(np.gradient(np.where(ok,p,0),axis=0),[I,J],order=1) for p in P])/20
    bad|=ni.map_coordinates((~g).astype(np.float32),[I,J],order=1)>0; k=~bad; N=np.cross(du[:,k].T,dv[:,k].T); N/=np.linalg.norm(N,axis=1)[:,None]+1e-9; return Q[:,k].T,N,du[:,k].T,dv[:,k].T,np.stack([I[k]*20,J[k]*20],1)
def fit(X,N):   # the point of the (y, x) plane nearest every normal's line, twice reweighted
    n=N[:,1:]/(np.linalg.norm(N[:,1:],axis=1)[:,None]+1e-9); p=X[:,1:]; w=np.ones(len(n))
    for _ in range(10):
        A=np.eye(2)[None]-n[:,:,None]*n[:,None,:]; u=np.linalg.solve((w[:,None,None]*A).sum(0),(w[:,None]*np.einsum("nij,nj->ni",A,p)).sum(0)); d=np.linalg.norm(np.einsum("nij,nj->ni",A,u-p),axis=1); w=1/np.maximum(d,50)
    return u,np.median(d),(((u-p)*n).sum(1)>0).mean()
def crops():
    os.makedirs(F,exist_ok=True); T={}; box=open(F+"boxes.txt","w"); meta={}; rng=np.random.default_rng(1)
    for n,mx in MAXN.items():
        X,N,_,_,ij=dense(n); u,md,sg=fit(X[::7],N[::7]); u=np.array([2302.,4744.]) if n=="0009B-131642" else u; sg=((N[::7,1:]*(u-X[::7,1:])).sum(1)>0).mean(); z=open(B+n+"/done").read().split()[0]; o0=[l for l in open("@W/banks.txt") if f"/{n} " in l][0].split()[1]
        d,h,w=map(int,open(B+n+"/dims.txt").read().split()); m=np.memmap(B+n+"/flat.bin",np.uint8,"r",64); t=m[(d+(o0=="r"))*h*w:(d+1+(o0=="r"))*h*w].reshape(h,w); ink=t[np.minimum(ij[:,0].astype(int),h-1),np.minimum(ij[:,1].astype(int),w-1)]>128
        k={}; lo=(X//S).astype(int)
        for e in np.ndindex(2,2,2):
            o=(lo-np.array(e))*S; i=((X>=o+4)&(X<o+C-4)).all(1)&(o>=0).all(1); a,v=np.unique(o[i],axis=0,return_inverse=True); c=np.bincount(v.ravel(),minlength=len(a)); q=np.bincount(v.ravel(),weights=ink[i],minlength=len(a))
            for x,y,j in zip(a,c,q):
                if y>=300: k[tuple(map(int,x))]=float(j)
        L=sorted(k); W=np.array([min(k[o],400)+20 for o in L]); pick=sorted(L[i] for i in rng.choice(len(L),min(mx,len(L)),replace=False,p=W/W.sum()))
        open(F+n+".crops","w").write("".join("%d %d %d\n"%o for o in pick)); p=z.split("/"); [print(p[3],p[4].split("-")[0],*o,*(x+C for x in o),file=box) for o in pick]
        T.setdefault(z,set()).update((o[0]+a*72,o[1]+b*72,o[2]+c*72) for o in pick for a in (0,1) for b in (0,1) for c in (0,1)); meta[n]=[z,float(u[0]),float(u[1])]
        print(n,o0,"crops",len(pick),"of",len(L),"umbilicus %d,%d"%tuple(u),"median miss %.0f voxels, normals toward it %.2f"%(md,sg),flush=True)
    for i,(z,t) in enumerate(T.items()): open(F+f"wsm{i}.txt","w").write("".join("%d %d %d\n"%o for o in sorted(t))); s=json.load(open(z+("/zarr.json" if os.path.exists(z+"/zarr.json") else "/.zarray")))["shape"]; print(z,*s,file=open(F+f"wsm{i}.vol","w")); print(i,z,s,"tiles",len(t))
    json.dump(meta,open(F+"meta.json","w"))
def one(a):
    o,rows=a; G=np.load(f"{D}/geo/%d_%d_%d.npz"%o); r=[]
    q=((X>=np.array(o)-8)&(X<np.array(o)+C+8)).all(1); q=np.flatnonzero(q)
    if len(q)<100: return r
    K=cKDTree(X[q])
    for l in rows:
        m=G[l[4]+"_m"].astype(bool); P=G[l[4]+"_P"].astype(np.float64); h2=P.shape[1]; hm=m[::2,::2]; p=P[:,hm].T
        if len(p)<100: continue
        d,i=K.query(p,distance_upper_bound=9); g=np.isfinite(d); i=q[np.minimum(i,len(q)-1)]; e=p-X[i]; dn=(e*N[i]).sum(1); la=np.stack([(e*V[i]).sum(1)/((V[i]**2).sum(1)+1e-9),(e*U[i]).sum(1)/((U[i]**2).sum(1)+1e-9)],1); g&=(np.abs(dn)<=5)&(np.abs(la)<=3.5).all(1)
        if g.sum()<200: continue
        ij=np.full((2,h2,h2),np.nan,np.float32); yy,xx=np.nonzero(hm); ij[:,yy[g],xx[g]]=(IJ[i]+la)[g].T+0.0
        full=np.stack([cv2.resize(a_,(C,C),interpolation=cv2.INTER_LINEAR) for a_ in ij]); full=np.stack([ni.map_coordinates(a_,np.meshgrid(np.arange(C)/2,np.arange(C)/2,indexing="ij"),order=1,mode="nearest") for a_ in ij])
        kn=np.isfinite(full).all(0)&m; f0=np.where(kn,full,0); tv=cv2.remap(tm,f0[1],f0[0],cv2.INTER_LINEAR); tk=cv2.remap((tm>0).astype(np.float32),f0[1],f0[0],cv2.INTER_LINEAR)>.999; y=np.where(kn&tk,np.clip(np.rint(tv),1,255),0).astype(np.uint8)
        ag=float(((G[l[4]+"_N"][:,hm].T[g]*N[i][g]).sum(1)>0).mean()); r.append((l,m,y,dn[g],ag,int((y>128).sum())))
    return r
def bank(n):
    global X,N,U,V,IJ,D,tm
    X,N,U,V,IJ=dense(n); D=F+n; d,h,w=map(int,open(B+n+"/dims.txt").read().split()); rv=[l for l in open("@W/banks.txt") if f"/{n} " in l][0].split()[1]=="r"; a=np.memmap(B+n+"/flat.bin",np.uint8,"r",64); tm=np.array(a[(d+rv)*h*w:(d+1+rv)*h*w]).reshape(h,w).astype(np.float32)
    ix=[l.rstrip("\n").split("\t") for l in open(D+"/index.tsv")]; by={}; [by.setdefault(tuple(map(int,l[1:4])),[]).append(l) for l in ix]; T=np.memmap(D+"/tiles.u8",np.uint8,"r").reshape(len(ix),17,C,C)
    with mp.get_context("fork").Pool(6) as p: R=[r for q in p.imap(one,sorted(by.items()),chunksize=2) for r in q]
    k=len(R); O=B+"F-"+n; os.makedirs(O,exist_ok=True); f=open(O+"/flat.bin","wb"); f.write(np.array([0x46524331,20,k*C,C,C]+[0]*11,np.int32).tobytes()); dn=np.concatenate([r[3] for r in R])
    for r in R: t=np.asarray(T[int(r[0][0])]); f.write(np.concatenate([t[:1],t,t[-1:],t[-1:]]).transpose(1,2,0).tobytes())
    for r in R: f.write(r[2].tobytes())
    for r in R: f.write((r[1]*255).astype(np.uint8).tobytes())
    f.close(); open(O+"/index.tsv","w").write("".join("\t".join([*r[0][:5],"%.2f"%np.median(r[3]),"%.2f"%r[4],str(r[5])])+"\n" for r in R)); ag=np.array([r[4] for r in R])
    print(n,"crops",len(by),"sheets",len(ix),"kept",k,"| found minus published, voxels: median %.2f, p10 %.2f, p90 %.2f"%tuple(np.percentile(dn,[50,10,90])),"| known %.2f of the masks"%(sum((r[2]>0).sum() for r in R)/sum(r[1].sum() for r in R)),"ink px",sum(r[5] for r in R),"| found normal = mesh normal: %.2f"%ag.mean(),flush=True)
if __name__=="__main__": crops() if sys.argv[1]=="crops" else [bank(n) for n in sys.argv[2:]]
