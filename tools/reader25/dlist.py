"""dlist.py: d/banks.txt from the admitted maps (D-RULES.txt's weights); refuses any held-out or barred bank"""
import os
B="@W/bank/"; A=[l.rstrip("\n").split("\t") for l in open("@W/d/admit.tsv")]; HO={"0139-w047","0139-w053","0841-1","0841-2","0841-3","0306B-w074"}; T=[r[0] for r in A if r[5]=="IN" and float(r[8])>=.5 and r[0] not in HO]; R=[]
for pre,own in (("L-","" ),("LF-","F-")):
    ink=lambda n:max(sum(1 for _ in ()),1)
    w={}
    for n in T:
        a=float([r for r in A if r[0]==n][0][9]); w[n]=a**.5
    t=sum(w.values()); R+=[(B+pre+n,"r",.7*v/t) for n,v in w.items()]; R+=[(B+own+n,"r",.15) for n in ("0343-w047","0814-212701")]
for d,o,w in R: assert os.path.exists(d+"/flat.bin"),d; assert not any(h in d for h in HO) and not any(x in d for x in ("0211","1447","0358","0846")),d
open("@W/d/banks.txt","w").write("".join("%s %s %.4f train\n"%r for r in R)); print(open("@W/d/banks.txt").read(),"admitted for training:",T)
