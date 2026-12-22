"""elist.py: E-RULES' mix -> e/banks.txt"""
import os
B="@W/bank/"; N="@FRAG/bank/"; A=[l.rstrip("\n").split("\t") for l in open("@W/d/admit.tsv")]; HO=("w047","w053","0841","0306B","0211","1447","0358","0846"); os.makedirs("@W/e",exist_ok=True)
A={r[0]:r for r in A}.values(); T=[r[0] for r in A if r[5]=="IN" and float(r[8])>=.5 and not any(h in r[0] for h in HO)]; K=["0009B-"+k for k in "064353 125754 130642 131352 131642 132115".split()]+["0139-w034","0139-w044","0139-w048","0139-w049","0343-w047","0814-212701"]; R=[]
def share(L,pre,t):
    L=[n for n in L if os.path.exists(B+pre+n+"/flat.bin")]; s={}; [s.setdefault(n.split("-")[0],[]).append(n) for n in L]; assert s,pre; return [(B+pre+n,t/len(s)/len(v)) for v in s.values() for n in v]
R=share(K,"",.40)+[(N+f"N{i}",.10) for i in (1,2,3,4)]+share(T,"L-",.20)+share(K,"F-",.75)+share(T,"LF-",.25)
for d,w in R: assert os.path.exists(d+"/flat.bin"),d; assert "0343-w047" in d or not any(h in os.path.basename(d) for h in HO),d
open("@W/e/banks.txt","w").write("".join("%s r %.4f train\n"%x for x in R)); print(open("@W/e/banks.txt").read(),"2.4 um:",T)
