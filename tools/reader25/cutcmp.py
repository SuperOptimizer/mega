"""cutcmp.py: 0343P-003658, five clean 256 px blocks cut again: from the original scan (S3) and the desk's stored copy, linear and cubic, on our grid and on the published one (half a pixel over); each against the published surface volume"""
import sys,os,json; sys.argv=["x","zzz"]; exec(open("@INKQUAL/teachers/survey.py").read().split("import sys\nS=")[0])
import numpy as np,urllib.error,itertools; from PIL import Image; from scipy import ndimage as ni; sys.path.insert(0,"@MEGA/tools")
P="@W/d/pv/"; L={l.split()[0]:tuple(map(int,l.split()[1:])) for l in open(P+"list.txt")}; p=np.fromfile(P+"pub.u8",np.uint8).reshape(L["pub"])[::-1][1:30]; o=np.fromfile(P+"our.u8",np.uint8).reshape(L["our"]); h,w=min(p.shape[1],o.shape[1]),min(p.shape[2],o.shape[2]); ok=(p[:,:h,:w]>0).all(0)&(o[:,:h,:w]>0).all(0)
z,seg=open("@W/bank/0343P-003658/done").read().split(); print(z,os.listdir(z)[:4]); 
for f in ("zarr.json",".zarray"):
    if os.path.exists(z+"/"+f): m=json.load(open(z+"/"+f)); print("desk copy:",{k:m.get(k) for k in ("shape","chunks","compressor","codecs","chunk_grid")})
v=[k for k in ls("PHerc0343P/volumes/") if "20250521134555" in k and "vcd3d" not in k][0]+"0/"; g=lambda k:urllib.request.urlopen(B+urllib.parse.quote(k),timeout=120).read(); M=json.loads(g(v+".zarray")); print("original:",v,{k:M[k] for k in ("shape","chunks","compressor")}); C=M["chunks"]; se=M.get("dimension_separator",".")
def S3(lo,hi):
    A=np.zeros(hi-lo,np.uint8); J=list(itertools.product(*[range(a//c,(b-1)//c+1) for a,b,c in zip(lo,hi,C)]))
    def one(i):
        try: b=g(v+se.join(map(str,i)))
        except urllib.error.HTTPError: return
        if M["compressor"]: import numcodecs; b=numcodecs.get_codec(M["compressor"]).decode(b)
        x=np.frombuffer(b,np.uint8).reshape(C); q=[(max(a,n*c),min(e,n*c+c)) for a,e,n,c in zip(lo,hi,i,C)]; A[tuple(slice(s-a,e-a) for (s,e),a in zip(q,lo))]=x[tuple(slice(s-n*c,e-n*c) for (s,e),n,c in zip(q,i,C))]
    with cf.ThreadPoolExecutor(12) as ex: list(ex.map(one,J))
    return A
def desk(lo,hi):
    import subprocess; f="@W/d/pv/dump.u8"; r=subprocess.run(["@NWC2/build/examples/volwarp","dump",z,*map(str,lo),*map(str,hi-lo),f],capture_output=True,text=True); assert r.returncode==0,r.stderr[-300:]; return np.fromfile(f,np.uint8).reshape(hi-lo)
X=np.stack([np.asarray(Image.open(f"{seg}/{c}.tif"),np.float64) for c in "zyx"]); N=np.cross(np.gradient(X,axis=2),np.gradient(X,axis=1),axis=0); N/=np.linalg.norm(N,axis=0)+1e-9
I=(np.argwhere(ok[:h//256*256,:w//256*256].reshape(h//256,256,w//256,256).all((1,3)))*256)[:5]; f=np.hypot(*np.meshgrid(np.fft.fftfreq(256),np.fft.fftfreq(256),indexing="ij")); W_=np.hanning(256)[:,None]*np.hanning(256); T={}
def band(a,b): A,B_=(np.fft.fft2((x-x.mean())*W_) for x in (a,b)); return [(abs(A[m])**2).sum() for m in BM],[(abs(B_[m])**2).sum() for m in BM],[(A[m]*np.conj(B_[m])).sum().real for m in BM]
BM=[(f>=a)&(f<a+.1) for a in (0,.1,.2,.3)]
for i,j in I:
    q=p[14,i:i+256,j:j+256].astype(np.float32); V=None; sg=None
    for name,off in (("our grid",0.),("published grid",.5)):
        Y,X_=np.meshgrid((np.arange(256)+i+off)/20,(np.arange(256)+j+off)/20,indexing="ij"); Q=np.stack([ni.map_coordinates(c,[Y,X_],order=1) for c in X]); 
        if V is None: lo=np.floor(Q.min((1,2))-12).astype(int); hi=np.ceil(Q.max((1,2))+13).astype(int); V={"original":S3(lo,hi).astype(np.float32),"desk copy":desk(lo,hi).astype(np.float32)}; print("block",i,j,"copy v original: corr %.4f, mean |d| %.2f"%(np.corrcoef(V["original"].ravel()[::7],V["desk copy"].ravel()[::7])[0,1],abs(V["original"]-V["desk copy"]).mean()),flush=True)
        for vn,vol in V.items():
            for od in (1,3): c=ni.map_coordinates(vol,Q-lo[:,None,None],order=od); T.setdefault((vn,name,od),[]).append((np.corrcoef(c.ravel(),q.ravel())[0,1],band(q,c)))
    T.setdefault(("our render","-",1),[]).append((np.corrcoef(o[14,i:i+256,j:j+256].ravel(),q.ravel())[0,1],band(q,o[14,i:i+256,j:j+256].astype(np.float32))))
for k,r in T.items(): a,b,x=(np.sum([t[1][n] for t in r],0) for n in range(3)); print("%-11s %-15s order %d: corr with published %.4f | power published / this at 0-.1 .1-.2 .2-.3 .3-.4: %s | coherence %s"%(*k,np.mean([t[0] for t in r])," ".join("%.2f"%v for v in a/b)," ".join("%.2f"%v for v in x/np.sqrt(a*b))))
