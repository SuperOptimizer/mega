"""audit.py: every bank's box (level-0 voxels z y x of its scan, 14 layers + 2 beyond the mesh) through mega's build/reserved -r -> train.tsv (the submission's list), audit.log"""
import subprocess,os,numpy as np
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
B="@W/bank/"; L=[]; HO={"0306B-w074","0139-w047","0139-w053"}
for n in sorted(os.listdir(B)):
    if not os.path.exists(B+n+"/done"): continue
    z,s=open(B+n+"/done").read().split(); g=lambda c:np.asarray(Image.open(f"{s}/{c}.tif"),np.float32); Z,Y,X=g("z"),g("y"),g("x"); m=(Z>0)&(Y>0)&(X>0); p=z.split("/")
    b=[int(q[m].min())-16 for q in (Z,Y,X)]+[int(q[m].max())+17 for q in (Z,Y,X)]; L.append((p[3],p[4].split("-")[0],b,n,s))
t="".join("%s %s %s\n"%(a,c," ".join(map(str,b))) for a,c,b,_,_ in L); M="@MEGA/"
r=subprocess.run([M+"build/reserved","-t",M+"data/reserved.tsv","-d",M+"data/devset.tsv","-r","-l","@W/audit.log","-"],input=t,text=True,capture_output=True); print(r.stdout[-1500:],r.stderr,"exit",r.returncode)
open("@W/train.tsv","w").write("#scroll\tscan\tz0 y0 x0 z1 y1 x1\tbank\trole\tmesh\n"+"".join("%s\t%s\t%s\t%s\t%s\t%s\n"%(a,c," ".join(map(str,b)),n,"held-out" if n in HO else "train",s) for a,c,b,n,s in L))
