# mega plan: 3D Ink Detection Prize

**Deadline: 2027-01-10 23:59 PT.** It is now 2026-12-11, so we have 30 days. The submission form, the open release (code, weights,
training-data coordinates, under CC BY-NC) and the write-up are all due by then.

**Hardware:** forlindesk2 gpu1, a 16 GB RTX 5060 Ti dedicated to mega. No pods unless the user says so.

**Stack:**
- nwc only: our mcc, our SASS and mcuda. nwc is pinned as a submodule.
- Bugs and perf gaps in nwc go to their owners through the coordinator.

## Target

**Model input and output:** a 256^3 crop of a ~9 um scan in. Out: 3D ink at 9 um, plus optionally 2.4 um ink and super-resolved CT.

**Whole volumes:** run with overlapping crops and Gaussian blending.

**Sheet-local ink:** a surface/sheet head is trained alongside ink, and an ink loss that is weighted toward the sheet keeps the ink on one sheet.

## Arms (judged on held-out, non-reserved text regions)

**A. Upstream 3D ink model, fine-tuned at 9 um.** This is the fastest baseline.
- Candidates:
  - Our ink96-im1 (a 9.6 um 3D U-Net), if its lineage audit is clean.
  - Otherwise the ink3d ResEnc architecture trained at 9 um from labels distilled from ink_3d_dino_guided.
- ink_3d_dino_guided itself is a 2.4 um model. It is the 2.4 um teacher, not a 9 um starting point.

**B. DINOVOL encoder with a high-resolution U-Net decoder and up-resolution heads.**
- Encoder: dinovol_8um_ps192 (480 wide, conv stem, patch 8); allowed (decisions below).
- Decoder: nnU-Net style over the stem's stride 1/2/4/8 skips plus the tokens, back to stride 1 (9 um).
- Heads at 9 um: ink and sheet surface (surface_m7 as teacher; ATLAS-15k outside reserved regions).
- Up-resolution branch: x4 to ~2.4 um on random 64^3 sub-windows of the 9 um features (256^3 at 2.4 um). It has two heads:
  1. Super-resolved CT intensity. Self-supervised, from the registered 2.4 um scans, and 1.1 um as an extra.
  2. Ink at 2.4 um, distilled from ink_3d_dino_guided (and gambiarra) run on the 2.4 um scans.
- Fit on 16 GB:
  - bf16, nwc recompute.
  - The encoder is partly frozen at first (the first ~6 of 10 blocks); adapters if memory needs them.
  - B1-2 at 256^3.

## Labels (the pipeline comes early: labels likely matter more than the architecture)

**1. 2D ink on known segments, projected into 3D.**
- Sources: the human 2D labels plus allowed 2D teachers (ink_9um, reader-v3/v4) on published segments of non-reserved scrolls:
  Paris4, 0139, 1667, 0009B, 0500P2, 0814, 0841, MAN5.
- Splat along the segment normal into a recto band. ultra's `label` already does this; its band was +1..+3 voxels for 0343P.

**2. Fragment-IR 3D labels:** ultra samples of 0343P and 0500P2, and the DLS Paris2 fragment.

**3. 2.4 um teacher ink:** ink_3d_dino_guided run on every non-reserved 2.4 um scan, then mapped onto the 9 um grid with the published
transforms, certified boxes only. This gives dense 3D targets at 9 um and the 2.4 um ink head's targets.

**4. Pairs for super-resolved CT:**
- Real pairs: 9 um with registered 2.4 um in 8 scrolls: 0009B, 0139, 0343P, 0500P2, 0814, 0841, 0846A, 1451.
- Synthetic pairs: 2.4 um downsampled to 8-9 um with the PSF and noise measured on real 9 um scans. Used for the 2.4-only scrolls.
- Mix real and synthetic pairs; validation tracks real pairs separately.

**5. Reserved-region guard:** every training box and every derived volume is checked by `build/reserved`. That covers its source
scan's coordinates, under mega's policy: no Grand-Prize scroll at all.

## Validation (no reserved data)

**Held-out regions with text:**
- PHerc0139 w039 and a Paris4 region: ink96-im1's holdouts, F1 0.45 and 0.68.
- One segment each of 1667 and 0814, held out.

**Metrics:**
- F1 and AUC against 2D labels after rendering the 3D prediction on the segment (thin slab around the recto).
- Sheet-locality: the share of ink mass within +-2 voxels of the labelled sheet.
- Agreement with the 2.4 um teacher on real pairs.

**Legibility:** visual checks of renders, the final judge.

**Development runs on reserved regions:** allowed by the rules for inspection only. Never fed back into training.

## Benchmark (perf is judged end to end)

`mega bench` is a fixed, reproducible run on gpu1 via nwc's gpurun, with a fixed commit, NWC_TUNE=cached and a fixed seed and data
manifest. It reports:
- Training throughput in Mvox/s (input voxels) and steps/hour, at the arm's crop, batch and precision.
- Validation metrics at fixed steps (for example 500, 1000, 2000) on the held-out regions, and the time to reach a target F1.
- Full-volume inference throughput in Mvox/s (256^3 crops, 50% overlap, blending), and the wall time for one Grand-Prize-sized volume.

Batch, crop size, LR schedule and precision are perf choices too, judged by time to target quality. add1b and a950 tune against this
benchmark.

## Schedule

| dates | work |
|---|---|
| Dec 11-12 | repo, inventory, reserved checker (done) |
| Dec 12-16 | baseline: port ink_3d_dino_guided into nwc, CPU-match PyTorch, run on gpu1 over a Paris4 box, compare with the published v3-78k-fullsup prediction; ink96-im1 lineage audit; `mega bench` skeleton |
| Dec 13-18 | label pipeline: segment splats, fragment-IR samples, teacher ink on 2.4 um scans mapped to 9 um; PSF and noise measured on real 9 um |
| Dec 15-22 | arm A fine-tune at 9 um; arm B encoder + decoder (add1b's port and timing), 9 um heads |
| Dec 20-28 | arm B up-res heads (SR CT, 2.4 um ink), real + synthetic pairs; pick the arm on held-out regions |
| Dec 28-Jan 4 | final training run(s); full-volume inference on the Grand-Prize volumes for inspection; slab thickness choice |
| Jan 4-9 | release: weights, code, inference script (whole volume / z-ROI), training box list (checked), write-up; submit |
| Jan 10 | buffer |

## Decisions (user, 2026-12-11)

1. The 8-9 um DINOVOL checkpoints on scrollprize HF may be used (arm B: dinovol_8um_ps192_102126).
2. Nearly any model may be a teacher (hecate and ink_canonical_2um included). The reserved-region ban on our own training data stays
   in full.

## Status (2026-12-11)
- Baseline (arm A start): ink_3d_dino_guided ported (src/resenc.c); CPU vs PyTorch at 128^3 rel rms 2.0e-6. Paris4 2.4 um 512^3 box on
  gpu1 vs the published v3-78k-fullsup prediction: r 0.953, mean |dp| 0.019, dice 0.896 (p > 0.5).
- `mega bench` (RTX 5060 Ti, 150 W, nwc prec auto), dino_guided at 256^3 B1: train 4.25 s a step (3.95 Mvox/s, 848 steps/h);
  infer 0.46 s a window (36.5 Mvox/s of input; ~8.8 Mvox/s of blended output at 50% overlap).
- Arm B (add1b, examples/megadv.c, dinovol_8um_ps192 + decoder) at 256^3 B1: infer 1.43 s, frozen 1.98 s, last4 2.90 s, full 10.2 s
  (half host traffic: activations offloaded); +uphr 0.3 s. B2 fits for infer / frozen only.
- Pairs: `mega pair` (src/pair.c) + tools/pairfetch.py (chunks from S3) + tools/viewpair.py. First pair, PHerc0814 9.362 um <- 2.399 um
  at (6156, 2944, 2944): ct9 vs block-averaged ct2 r 0.941 (0.680 one voxel off), teacher ink 3.0% at 9 um and 2.4 um; 271 s, of
  which the teacher 261 s (512 windows over the moving crop's ~1040^3). The teacher cost is the pipeline's bottleneck: one teacher pass
  per moving scan region, shared by overlapping crops, is next.
