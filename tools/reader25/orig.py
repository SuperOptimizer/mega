"""orig.py: the original public chunks near every surface of the reader's banks and the sheets WSM found beside them -> @W/orig/SCAN/0 (raw zarr, only those chunks); orig/list.tsv: NAME SCAN"""
import sys,os,glob; sys.argv=["x","zzz"]; exec(open("@INKQUAL/teachers/survey.py").read().split("import sys\nS=")[0])
import numpy as np,urllib.error; from PIL import Image; Image.MAX_IMAGE_PIXELS=None
K="@W/bank/"; O="@W/orig/"; os.makedirs(O,exist_ok=True)
N=["0139-w047","0139-w053","0139-w034","0139-w044","0139-w048","0139-w049","0841-1","0841-2","0841-3","0343-w047","0814-212701","0343P-003658"]+["0009B-"+k for k in "064353 125754 130642 131352 131642 132115".split()]+["0814-222237","0814-040153","0814-083742"]
L=open(O+"list.tsv","w"); need={}
for n in N:
    z,s=open(K+n+"/done").read().split(); sc,vol=z.split("/")[3:5]; k=set(); V=np.stack([np.asarray(Image.open(f"{s}/{c}.tif"),np.float32) for c in "zyx"],-1); ok=(V>0).all(-1); e=ok[1:,1:]&ok[:-1,:-1]&ok[1:,:-1]&ok[:-1,1:]; P=[V[ok]]
    for u in np.arange(.125,1,.25):
        for v in np.arange(.125,1,.25): P.append(((1-u)*(1-v)*V[:-1,:-1]+u*(1-v)*V[1:,:-1]+(1-u)*v*V[:-1,1:]+u*v*V[1:,1:])[e])
    for f in glob.glob(f"@W/found/{n}/geo/*.npz"):
        G=np.load(f); [P.append(G[a][:,::4,::4].reshape(3,-1).T.astype(np.float32)) for a in G.files if a.endswith("_P")]
    p=np.concatenate(P); p=p[np.isfinite(p).all(1)&(p>0).all(1)]
    q=(p//8).astype(np.int64); u=np.unique(((q[:,0]<<40)|(q[:,1]<<20)|q[:,2])); q=np.stack([u>>40,(u>>20)&0xfffff,u&0xfffff],1)*8+4   # 8-voxel cells near the surface, then 17 + 4 voxels round them
    c=np.concatenate([(q+(np.array(d)-1)*21)//128 for d in np.ndindex(3,3,3)]); c=c[(c>=0).all(1)]; u=np.unique((c[:,0]<<40)|(c[:,1]<<20)|c[:,2]); k=set(zip((u>>40).tolist(),((u>>20)&0xfffff).tolist(),(u&0xfffff).tolist()))
    a=need.setdefault((sc,vol),set()); b=len(a); a|=k; print(n,sc,vol[:24],"chunks",len(k),"new",len(a)-b,flush=True); print(n,O+vol+"/0",s,sep="\t",file=L,flush=True)
print("total chunks",sum(map(len,need.values())),"GB raw %.0f"%(sum(map(len,need.values()))*2.1e-3),flush=True)
bad=0; tot=0
for (sc,vol),k in need.items():
    u=B+urllib.parse.quote(f"{sc}/volumes/{vol}/0/"); d=O+vol+"/0/"; os.makedirs(d,exist_ok=True); m=urllib.request.urlopen(u+".zarray",timeout=60).read(); J=json.loads(m); assert J["compressor"] is None and J["chunks"]==[128]*3 and J["dtype"]=="|u1",J; open(d+".zarray","wb").write(m)
    def one(c):
        f=d+"%d/%d/%d"%c
        if min(c)<0 or os.path.exists(f): return 0
        for i in range(6):
            try: b=urllib.request.urlopen(u+"%d/%d/%d"%c,timeout=120).read(); break
            except urllib.error.HTTPError as e:
                if e.code in (403,404): return 0
                import time; time.sleep(2+3*i)
            except Exception: import time; time.sleep(2+3*i)
        else: return 1
        if len(b)!=128**3: return 1
        os.makedirs(os.path.dirname(f),exist_ok=True); open(f+".part","wb").write(b); os.rename(f+".part",f); return 0
    with cf.ThreadPoolExecutor(16) as ex: r=sum(ex.map(one,sorted(k)))
    bad+=r; print("fetched",sc,vol[:24],len(k),"failed",r,flush=True)
print("ORIGDONE failed",bad)
