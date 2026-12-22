"""half.py A.pth B.pth OUT.pth: the plain average of two readers' weights (reader-v4's layout)"""
import sys,torch
a,b=(torch.load(f,map_location="cpu",weights_only=False) for f in sys.argv[1:3]); M=a["model"]; assert M.keys()==b["model"].keys(); n=0
for k in M:
    if M[k].is_floating_point(): d=(M[k]-b["model"][k]).abs().max().item(); n+=d>0; M[k]=((M[k].double()+b["model"][k].double())/2).to(M[k].dtype)
torch.save(a,sys.argv[3]); print("averaged",len(M),"tensors,",n,"differ")
