#!/bin/sh
# flatshow.sh NAME: ink #7's share of known ink shown on 0139 w047 (CPU)
cd @W/d/ev0/$1 && @VENV/bin/python - <<'P' && nice -n 19 @VENV/bin/python @INKQUAL/tools/flatshow.py w047 w047.png w047f.png
import numpy as np; from PIL import Image
for a,b in (("0139-w047","w047"),("0139-w047-f","w047f")): Image.fromarray(np.clip(np.rint(255*np.fromfile(a+".f32",np.float32).reshape(5661,8181)),0,255).astype(np.uint8)).save(b+".png")
P
