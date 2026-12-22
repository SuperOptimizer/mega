"""ev1.py NAME...: T1..T3 of RULES.txt from ev/NAME"""
import sys,os,numpy as np,cv2; from scipy.stats import rankdata
E="@W/ev/"; z=np.load("@INKQUAL/eval/frag6/lab.npz"); sup=z["sup"]>0; ink=z["ink"][sup]>0; H,W=sup.shape
def auc(a): r=rankdata(a); p=int(ink.sum()); return (r[ink].sum()-p*(p+1)/2)/(p*(len(ink)-p))
os.chdir("@INKQUAL/loss"); sys.path.insert(0,"."); from maps import stage; from score import base,nums
for N in sys.argv[1:]:
    R={}
    for l in open(E+"f6/list.txt"):
        t,d,h,w=map(int,l.split()); a=np.fromfile(f"{E}{N}/f6-{t}_{d}.f32",np.float32).reshape(h,w); M=np.load(f"{E}f6/M{t}.npy"); R[t,d]=auc((a if not t else cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP))[sup])
    print(N,"T1 frag6 crops, mean AUC %.4f |"%np.mean(list(R.values()))," ".join("%d/%+d %.3f"%(*k,v) for k,v in R.items()),"| T2 flat %.4f"%auc(np.fromfile(f"{E}{N}/f6-flat.f32",np.float32).reshape(H,W)[sup]),flush=True)
    for d in "rf":
        K=[]
        for s in ("siteB","h87","h91"):
            crops=[tuple(map(int,l.split())) for l in open(s+".crops")]; M=stage("ns4-"+s,f"{E}{N}/s4-{s}-{d}.f32",s,crops)[0]; _,i,u=base(s); r=nums(M,i,u); K.append(r["kept"]); print("   T3",s,d,{k:round(float(v),3) for k,v in r.items()},flush=True)
        print(N,"T3 0358 found sheets, order",d,"KEPT mean %.3f"%np.mean(K),flush=True)
