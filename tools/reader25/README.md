# reader25: the 2.5D reader's training runs (ideas A, B and D), as run on Dec 21 2026

A record, not a tool: these are the scripts and frozen rules of the runs, byte for byte but for the paths, which are placeholders
(`@W` the work folder, `@SCANS` our stored scans, `@INKQUAL`, `@MEGADATA`, `@MODELS`, `@FRAG`, `@SSLINK`, `@MEGA`, `@NWC2`, `@VENV`): put yours in with sed.

- Trainer: `examples/cropread.c` of nwc, branch wf/sslink, 1e1938e (built on nwc c24904e, mcc 4046d51). Run 1, run 2 and run 3 of idea D used that build.
- Rules, written before each result: RULES, A-am*, B-*, D-ADMIT, D-RULES (run 1), E-RULES (run 2), F-RULES (run 3). Mixes: d-banks.txt, e-banks.txt.
- Surfaces: render.sh; canget.py (published 2.4 um ink maps), admit.py (which become labels), dbank.py / found.py (flat and found-sheet pieces), elist.py (the mix), half.py (the average with reader-v4), topth.py (a trained net in reader-v4's file layout).
- Scores: dev.py / dev0.py (whole held-out surfaces), ev1.py (frag6 crops, found sheets), chain3.sh (the whole chain).
- **Runs before 3 were cut from scan copies stored at volcomp q = 8, which lose the detail finer than about 5 voxels.** On the published surface volume reader-v4
  gives the published map exactly; on a cut from the q = 8 copy it agrees with the 2.4 um map at .32 instead of .40 (cutcmp.py). orig.py, bank0.sh, ftile.py and found0.py cut the same
  surfaces and sheets from the original public scans; run 3 uses those.
- Run 3 as run: q21a.sh (preparation), q21b.sh (training and flat checks), mix f-banks.txt, admission table f-admit.tsv (admit0.py: 15 surfaces of four scrolls; on the q = 8 copies it was 9 of two).
- Run 4: rule G-RULES.txt + G-am.txt, q23.sh, gtrain.sh (cropread's --sharp, nwc wf/reader-sharp 15e7d43), sharpness-matched fragment banks with their contrast doubled (stretchB.py).
