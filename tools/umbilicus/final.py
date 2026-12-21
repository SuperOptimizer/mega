"""final.py: the shipped files: path.py's lines, with the points at broken or strongly flattened planes set by eye (EYE), and the correction of 0211"""
import json
EYE={"0257":{2304:(5700,4700),16640:(4150,4250),17152:(4150,4050),17664:(4000,3900)},"0268":{12032:(6950,6500),12544:(6600,6600)},
"1218":{1792:(3700,3350),2304:(3600,3400),17664:(3500,3850),18176:(3500,3750),21248:(3350,3400),21760:(2950,3350)},
"1447":{2304:(4500,3000),2816:(4800,3350),21248:(4450,4150),21760:(4250,3950),22272:(3700,4050),22784:(3700,4000)},
"1545":{1792:(3000,3900),2304:(3650,3750),2816:(3500,3800)},"0191":{}}
def rows(f): return [tuple(map(int,l.split())) for l in open(f)]
H="# PHerc%s umbilicus: z y x, level-0 voxels of the challenge's volume; linear between points, flat beyond the ends.\n# Placed from the CT alone; no ink and no model output was looked at (README.md here).\n"
for s,e in EYE.items():
    P=[(z,)+e.get(z,(y,x)) for z,y,x in rows("out/PHerc%s.txt"%s)]
    open("fin/PHerc%s.txt"%s,"w").write(H%s+("# Set by eye at z "+", ".join(map(str,e))+".\n" if e else "")+"".join("%d %d %d\n"%p for p in P))
J=sorted((p["z"],p["y"],p["x"]) for p in json.load(open("umb/PHerc0211.json"))["control_points"]); O=rows("out/PHerc0211.txt")
A=[p for p in J if p[0]<=11400 or p[0]>=17400]+[p for p in O if 11500<p[0]<17000]
open("fin/PHerc0211.txt","w").write(H%"0211"+"# The challenge's published points, but for those between z 11,400 and 17,400, which are ours: there the published line jumps\n# about 1,800 voxels in x between z 15752 and 16911, and its points at z 16052 and 16066 disagree by about 1,700.\n"+"".join("%d %d %d\n"%tuple(map(round,p)) for p in sorted(A)))
