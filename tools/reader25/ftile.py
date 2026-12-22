"""ftile.py: the found sheets' tiles cut again from any scan. cut(vol(lo,hi)->u8 box, P, N, order): 17 layers on the full pixel grid from a sheet's half-resolution P, N (found/NAME/geo). Run alone: does it reproduce bank/F-NAME's tiles from the same compressed copy?"""
import sys,subprocess,numpy as np; from scipy import ndimage as ni
C=264; F="@W/found/"; B="@W/bank/"
def dump(z):
    def g(lo,hi):
        f="@W/dump.u8"; r=subprocess.run(["@NWC2/build/examples/volwarp","dump",z,*map(str,lo),*map(str,hi-lo),f],capture_output=True,text=True); assert r.returncode==0,r.stderr[-300:]; return np.fromfile(f,np.uint8).reshape(hi-lo)
    return g
def raw(z):
    def g(lo,hi):
        A=np.zeros(hi-lo,np.uint8)
        for c in np.ndindex(*((hi-1)//128-lo//128+1)):
            c=np.array(c)+lo//128
            try: x=np.memmap(z+"/%d/%d/%d"%tuple(c),np.uint8,"r",shape=(128,)*3)
            except FileNotFoundError: continue
            q=[(max(a,n*128),min(b,n*128+128)) for a,b,n in zip(lo,hi,c)]; A[tuple(slice(s-a,e-a) for (s,e),a in zip(q,lo))]=x[tuple(slice(s-n*128,e-n*128) for (s,e),n in zip(q,c))]
        return A
    return g
def up(a,off=0.): Y=(np.arange(C)+off)/2; return np.stack([ni.map_coordinates(x,np.meshgrid(Y,Y,indexing="ij"),order=1,mode="nearest") for x in a])
def cut(vol,P,N,sign=1,off=0.):
    P,N=up(P.astype(np.float64),off),up(N.astype(np.float64),off); N/=np.linalg.norm(N,axis=0)+1e-9; lo=np.maximum(np.floor(np.nanmin(P,(1,2))-10),0).astype(int); hi=np.ceil(np.nanmax(P,(1,2))+11).astype(int); V=vol(lo,hi).astype(np.float32)
    return np.stack([np.clip(np.rint(ni.map_coordinates(V,P+N*sign*(k-8)-lo[:,None,None],order=1,mode="nearest")),0,255) for k in range(17)]).astype(np.uint8)
if __name__=="__main__":
    n=sys.argv[1]; z=open(B+n+"/done").read().split()[0]; ix=[l.split("\t") for l in open(B+"F-"+n+"/index.tsv")]; T=np.memmap(B+"F-"+n+"/flat.bin",np.uint8,"r",64,(len(ix)*C,C,20)); src=[l.rstrip("\n").split("\t") for l in open(F+n+"/index.tsv")]
    for r in (0,len(ix)//2):
        l=ix[r]; G=np.load(F+n+"/geo/%s_%s_%s.npz"%tuple(l[1:4])); print(l[:6],[k for k in G.files][:6],G[l[4]+"_P"].shape,G[l[4]+"_m"].shape) if r==0 else 0; m=G[l[4]+"_m"].astype(bool); t=np.asarray(T[r*C:(r+1)*C]).transpose(2,0,1)[1:18]
        for s in (1,-1):
            for off in (0.,-.5,.5): c=cut(dump(z),G[l[4]+"_P"],G[l[4]+"_N"],s,off); e=np.array(m)&~ni.binary_dilation(~m,iterations=4); print("sheet",r,"sign",s,"offset",off,"corr in the mask %.4f identical %.3f mean |d| %.2f"%(np.corrcoef(c[:,e][:,::5].ravel(),t[:,e][:,::5].ravel())[0,1],(c[:,e]==t[:,e]).mean(),abs(c[:,e].astype(int)-t[:,e]).mean()),flush=True)
