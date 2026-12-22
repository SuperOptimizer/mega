"""stretchB.py: bankB/bank/B1-4's grey contrast doubled about 80, in place, once (header word 15 = 2 marks it): the net normalises each tile, but the trainer's grain is added in raw grey levels; now it weighs as on N1-N4 and the scans"""
import numpy as np
for f in "1234":
    m=np.memmap(f"@W/bankB/bank/B{f}/flat.bin",np.uint8,"r+"); h=m[:64].view(np.int32); assert h[0]==0x46524331
    if h[15]==2: continue
    D,H,W=map(int,h[1:4]); n=64+D*H*W; lo=hi=0
    lut=np.clip(2*(np.arange(256)-80)+80,1,255).astype(np.uint8)
    for i in range(64,n,1<<26): a=np.asarray(m[i:min(i+(1<<26),n)]); lo+=(a<41).sum(); hi+=(a>167).sum(); m[i:i+len(a)]=lut[a]
    h[15]=2; m.flush(); print("B"+f,"clipped low %.3f high %.4f"%(lo/(n-64),hi/(n-64)))
