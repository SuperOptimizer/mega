"""get.py OUT SCROLL STEP: level 2 z planes (mean of 4) of a scan every STEP level-0 slices, by range requests on its raw chunks. CT only."""
import sys,json,os,http.client,time,threading,numpy as np
from concurrent.futures import ThreadPoolExecutor
out,s,step=sys.argv[1],sys.argv[2],int(sys.argv[3]); H="vesuvius-challenge-open-data.s3.amazonaws.com"; L=threading.local()
def get(p,r=None):
    for i in range(8):
        try:
            c=getattr(L,"c",None)
            if c is None: c=L.c=http.client.HTTPSConnection(H,timeout=60)
            c.request("GET","/"+p,headers={"Range":"bytes=%d-%d"%r} if r else {}); q=c.getresponse(); b=q.read()
            if q.status in(200,206): return b
            if q.status in(403,404): return None
        except Exception: pass
        L.c=None; time.sleep(1+i)
    raise SystemExit("failed "+p)
f=[l.rstrip("\n").split("\t") for l in open(sys.argv[4])]; v=[x[7] for x in f if x[0]==s and x[6]!="0"][0]
A=json.loads(get(v+"/2/.zarray")); n=A["shape"]; ch=A["chunks"][0]; sep=A.get("dimension_separator","."); assert A["compressor"] is None and A["dtype"]=="|u1"
os.makedirs(out,exist_ok=True)
with ThreadPoolExecutor(24) as ex:
    for z0 in range(step//2,n[0]*4-8,step):
        fn=f"{out}/{s}_{z0:05d}.npy"
        if os.path.exists(fn): continue
        z=z0//4; c=z//ch; k=min(z%ch,ch-4); I=np.zeros((n[1]+ch,n[2]+ch),np.uint8)
        def one(q):
            b=get(f"{v}/2/{c}{sep}{q[0]}{sep}{q[1]}",(k*ch*ch,(k+4)*ch*ch-1))
            if b: I[q[0]*ch:q[0]*ch+ch,q[1]*ch:q[1]*ch+ch]=np.frombuffer(b,np.uint8).reshape(4,ch,ch).mean(0)
        list(ex.map(one,[(y,x) for y in range(-(-n[1]//ch)) for x in range(-(-n[2]//ch))])); np.save(fn,I[:n[1],:n[2]])
print(s,"done",len([x for x in os.listdir(out) if x.startswith(s)]),"planes",n)
