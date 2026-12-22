"""evt.py list|abs: idea B's scoring windows on w058 (scoring only): 192^3 every 96 voxels whose middle 96^3 holds the published surface +-3 voxels in readlab's window (rows 2900..3860, columns 300..4400);
list -> b/ev/w058.list + box.txt (box voxels); abs: the tiles' table in scan voxels -> b/ev/w058/tiles-0.tsv"""
import sys,os,json,glob,numpy as np,tifffile
D="@W/b/ev/"; R="@INKQUAL/reserved-eval/"; os.makedirs(D,exist_ok=True)
if sys.argv[1]=="list":
    s=R+"crop1/w058/seg"; k=1/json.load(open(s+"/meta.json"))["scale"][0]; P=np.stack([tifffile.imread(f"{s}/{c}.tif") for c in "zyx"]).astype(np.float32)
    P=P[:,int(2900/k):int(3860/k)+2,int(300/k):int(4400/k)+2]; m=(P>0).all(0); Q=[P]
    for a in (1,2): Q.append((P+np.roll(P,-1,a))/2)
    W=set()
    for q in Q:
        for d in np.ndindex(3,3,3):
            p=q[:,m]+(np.array(d)-1)[:,None]*3; W|=set(map(tuple,np.unique(np.floor((p-48)/96).astype(int),axis=1).T.tolist()))
    W=np.array(sorted(W))*96; V=R+"sicfull/vol"; sh=json.load(open(V+"/.zarray"))["shape"]
    ok=[]
    for w in W:
        if (w<0).any() or any(w[a]+192>sh[a] for a in range(3)): continue
        c=[(z,y,x) for z in range(w[0]//128,(w[0]+191)//128+1) for y in range(w[1]//128,(w[1]+191)//128+1) for x in range(w[2]//128,(w[2]+191)//128+1)]
        ok.append(np.mean([os.path.exists(f"{V}/{a}/{b}/{e}") for a,b,e in c]))
    ok=np.array(ok); print("windows",len(W),"every chunk here",(ok==1).sum(),"none",(ok==0).sum())
    W=W[ok==1] if len(ok)==len(W) else sys.exit("edge"); o=W.min(0); n=W.max(0)-o+192
    np.savetxt(D+"w058.list",W-o,fmt="%d"); open(D+"box.txt","w").write("%d %d %d %d,%d,%d\n"%(*n,*o)); print("box",n,"at",o,"windows",len(W))
else:
    o=list(map(int,open(D+"box.txt").read().split()[3].split(","))); f=open(D+"w058/tiles-0.tsv","w"); n=0
    for t in glob.glob(D+"w058/tiles-z*.tsv"):
        for l in open(t):
            if l[0]!="#": v=list(map(int,l.split())); print(v[0],0,0,0,v[4]+o[0],v[5]+o[1],v[6]+o[2],sep="\t",file=f); n+=1
        os.rename(t,D+"w058/box-"+os.path.basename(t))
    print("tiles",n)
