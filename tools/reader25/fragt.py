"""fragt.py F...: fragment F's 3D ink target (F 1..4 only) on sslink's corrected face (snap/fF/seg: the face 1 voxel below the point, air on the +normal side): the old infrared ink values on -2..0 along the normal,
"not ink" at +3..+6 (air) and -5..-4 (at most 4 voxels below the face), unknown where its lab.npz ok = 0 or the old confidence is 0 -> b/frag/fragF/{irtarget,irconf}.zarr"""
import sys,os,numpy as np,zarr,tifffile; from numcodecs import Blosc; from scipy.ndimage import gaussian_filter
for f in map(int,sys.argv[1:]):
    assert f in (1,2,3,4); D=f"@MEGADATA/frag/frag{f}"; S=f"@SSLINK/frag/snap/f{f}/"; O=f"@W/b/frag/frag{f}"; os.makedirs(O,exist_ok=True); L=np.load(S+"lab.npz"); ok=L["ok"]>0; H,W=ok.shape
    P=np.stack([tifffile.imread(S+f"seg/{c}.tif").astype(np.float32) for c in "zyx"]); r=np.load(D+"/irt.npz"); ij=r["ij"]; print(f,"grid",ok.shape,"points' extent",ij.max(0)+1,"P",P.shape); ink=np.zeros((H,W),np.float32); cf=np.zeros((H,W),bool); k=(ij[:,0]<H)&(ij[:,1]<W); ink[ij[k,0],ij[k,1]]=r["ir_ink"][k]; cf[ij[k,0],ij[k,1]]=r["conf"][k]>0
    old=np.zeros((H,W,3),np.float32); old[ij[k,0],ij[k,1]]=r["nrm"][k]; valid=(P>0).all(0); m=valid&(cf|~ok); Q=np.where(valid,P,0)
    du=np.gradient(Q,axis=2); dv=np.gradient(Q,axis=1); N=np.cross(du,dv,axis=0); w=valid.astype(np.float32); N=np.stack([gaussian_filter(np.where(valid,c,0),4) for c in N]); N/=np.linalg.norm(N,axis=0)+1e-9; s=np.sign((N*old.transpose(2,0,1)).sum(0)); a=(s[m&(old!=0).any(2)]>0).mean(); N*=1 if a>.5 else -1
    print("  normals along the old ones: %.3f"%max(a,1-a),"| known %.3f of the old confident points"%((ok&cf&valid).sum()/cf.sum()),"| lab ink v old ink: mean ir_ink on labelled %.2f, off %.2f"%(ink[(L["ink"]>0)&cf].mean(),ink[(L["ink"]==0)&cf].mean()),flush=True)
    sh=tuple(__import__("json").load(open(D+"/vol9.zarr/.zarray"))["shape"]); T=np.zeros(sh,np.uint8); C=np.zeros(sh,np.uint8); K=cf&valid; p=P[:,K]; n=N[:,K]; v=np.rint(1+254*ink[K]).astype(np.uint8); good=ok[K]
    def put(t,val,c):
        q=np.rint(p+t*n).astype(int); i=((q>=0)&(q<np.array(sh)[:,None])).all(0); g=i&c; T[tuple(q[:,g])]=val[g] if val is not None else 1; C[tuple(q[:,g])]=255
    for t in [*np.arange(3,6.01,.5),*np.arange(-5,-3.99,.5)]: put(t,None,good)
    for t in np.arange(-2,.01,.5): put(t,v,good)
    for nme,A in (("irtarget",T),("irconf",C)): z=zarr.open(f"{O}/{nme}.zarr",mode="w",shape=sh,chunks=(128,)*3,dtype="u1",compressor=Blosc(cname="zstd",clevel=5,shuffle=Blosc.BITSHUFFLE),zarr_format=2); z[:]=A
    del C
    if np.prod(sh,dtype=float)>5e9: print("  known",int((T>0).sum()),"ink",int((T>127).sum())); continue
    o=zarr.open(D+"/irtarget.zarr",mode="r")[:]; b=(T>127)&(o>0); print("  known voxels",int((T>0).sum()),"was",int((o>0).sum()),"| ink over .5",int((T>127).sum()),"was",int((o>127).sum()),"| of the new ink's voxels, known in the old target %.2f and ink there %.2f"%((b.sum()/(T>127).sum()),(o[b]>127).mean()),flush=True)
