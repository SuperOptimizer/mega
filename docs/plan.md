# mega plan: 3D Ink Detection Prize

**Deadline: 2027-01-10 23:59 PT.** It is now 2026-12-11: 30 days. The submission, the open release (code, weights, training-data
coordinates; code MIT, weights and data CC BY-NC) and the write-up are all due by then.

**Direction (user, 2026-12-11): self-supervised first.** Paris 4 is the only ink supervision for now; the model has to generalise to
other scrolls mostly through self-supervised learning. Labels from other scrolls arrive later and must plug in without a redesign.
The upstream U-Net fine-tune (old arm A) is a baseline only.

**Hardware:** forlindesk2 gpu1 now; gpu0 joins mega once gates run on vast (ad5a); vast RTX PRO 6000 Max-Q bids for the SSL run
(interruptible, checkpoints and resume through verditelabs/mega-ckpt; data fetched on the instance from S3 / private HF, ~35-48 GB a
run, $0/TB hosts preferred). 32 desk cores for data and labels.

**Stack:** nwc only (our mcc, SASS, mcuda; pinned submodule). nwc bugs and perf gaps go to their owners through the coordinator.

**Reserved regions:** the prize's rule, applied by `build/reserved` (its default): a Grand-Prize volume's top z third, and every
other scan of those 13 scrolls, is never read. The lower two-thirds may be used for self-supervised training (user, 2026-12-11).
Every box any stage reads (SSL crops, pairs, pseudo-labels) is checked and logged per box (`build/reserved -l`); the logs ship with
the release.

## 0. Validation harness first (every later step is judged here)

1. **Fragments 5 and 6** (IR ink photographs, aligned to their surfaces). Only DLS scans exist for them (3.24 um and 7.91 um, 2023;
   no ESRF scan). Primary: the 3.24 um scan downscaled to 9.362 um by the M1 model (as for Paris 4); secondary: the real 7.91 um scan
   resampled to 9.362 um with the surface and IR ink carried over by the published 3.24 -> 7.91 affine (tools/fragfetch.sh,
   fragprep.py); the 3D prediction scored in a thin recto slab (F1, AUC, at a slab
   thickness chosen on fragment 5 and frozen). The one ground truth off Paris 4.
2. **Paris 4 held-out band:** a z band of the 2.4 um ESRF scan downscaled to 9.362 um the same way as training (M1), training kept
   128 voxels clear, scored the same way on the labelled segments' surfaces inside the band. The DLS 7.91 um scan of the same band is
   a second domain.
3. **Label-free proxies on every scroll** (no reserved regions):
   - random-head ensemble agreement: several light heads with different seeds on the frozen encoder; disagreement where they
     extrapolate;
   - text-structure statistics: ink mass within +-2 voxels of a sheet (sheet-local thin layers), connected-component sizes in the
     letter range (~0.5-4 mm), periodicity of line spacing along the sheet;
   - agreement with the 2.4 um teacher on the real 9 / 2.4 um pairs (a diagnostic, not a target).
4. **Official ink9um validation masks** (0139 w016, 0814 46527, 1667 w029; validation only, inventory section 7) join as a fourth
   item once fetched.
5. `tools/val.sh CKPT NAME`: all of the above in one fixed run (fixed boxes, seeds, slab), one table, timed. Also the throughput lines of
   `mega bench` (training Mvox/s, steps/h, full-volume inference Mvox/s).

## 1. SSL core: continued DINOVOL pretraining on all scrolls

- **Start:** dinovol_8um_ps192_102126 (v3, 165M, patch 8, conv stem). Keep its DINO + iBOT losses (EMA teacher, multi-crop).
- **Add a dense masked-reconstruction term** (a light decoder reconstructing masked voxels; OpenMind 2025: reconstruction pretraining
  transfers best to segmentation).
- **Cross-scan / cross-resolution views:** the same physical region at 9 um and at 2.4 um (and other scans of the same scroll),
  through the published transforms, as positive views (DINO across the pair; token-level iBOT on aligned tokens). Free on every
  scroll with two scans: 0009B, 0139, 0343P, 0500P2, 0814, 0841, 0846A, 1451 (the 24 pair regions are being built now).
- **Up-res pretext head:** predict the registered 2.4 um intensity (x4 grid) from the 9 um input on random 64^3 sub-windows
  (`mega pair` sub-windows; nt_slice_dyn picks the window with no recompile).
- **Data:** every scroll's non-reserved regions (ESRF scans first; DLS 2023 scans as extra views), the Grand-Prize volumes' lower two-thirds included, plus 2.4 um scans degraded to 9 um (synthetic views, the degradation model of
  step 2); crops sampled by an occupancy mask, read as zarr chunk ranges, cached on the instance disk; boxes logged.
- **Compute and budget (user, 2026-12-11):** ~$100 of vast credit covers all testing and setup (smoke runs, short scaling tests,
  harness probes); the full SSL pretraining plus final training gets ~$1,000, topped up when we are ready. Main work stays on the desk
  GPUs until then. The full run is sized from steps/h measured on a multi-GPU box (in-box data-parallel; replicas across boxes only
  with DiLoCo-style averaging through HF): e.g. an 8x5090 bid at ~$2.67/h is ~370 box-hours for $1,000, a 4x5090 at ~$1.49/h ~670,
  less preemption losses (checkpoints every 30 min to verditelabs/mega-ckpt, compressed). Budget split to fix after the scaling test:
  roughly 70% SSL, 20% ink head and self-training, 10% reserve. Throughput work (add1b): the SSL step (megadv `ssl` mode), bf16
  activations, stem recompute, attention at 32k tokens.
- **M3 recipe (user, 2026-12-11): the full model, multi-GPU.** Full encoder fine-tune, B1 of 2 x 192^3 globals + 4 x 96^3 locals per
  GPU; LR a low peak (1/10 of DINOVOL's), cosine; EMA 0.994 -> 1; the checkpoint's temperatures and KoLeo; heads cut to 16k
  prototypes; global batch 64 by accumulation. Target 1.2-1.9M samples (19-30k steps), cut short by the probe trend. Two paths:
  - **5090 boxes** (full B1 measured 2,275 ms on one 5090; needs add1b's cut to < 32 GB or a238's offload-in-DP; ~85% DP at x4,
    ~80% at x8 assumed): ~0.44 samples/s/GPU. 4x5090 (~$1.49/h): ~5.4k samples/h, ~3,600 samples/$ -> 1.9M in ~350 h / ~$525,
    1.2M in ~220 h / ~$330. 8x5090 (~$2.67/h): ~10k samples/h -> 1.9M in ~190 h / ~$500, 1.2M in ~120 h / ~$320.
  - **RTX PRO 6000 boxes** (96 GB: full B1 and B2 fit with no offload; speed to be measured by a238, assumed ~5090-class per GPU):
    ~2,000-3,600 samples/$ depending on price -> 1.9M for ~$525-950, 1.2M for ~$330-600.
  - **Calendar:** M3 has Dec 16-27 (~260 h). A 4x5090 fits 1.2M samples, not 1.9M; an 8x5090 (or two 4x boxes averaged DiLoCo-style
    through HF) fits 1.9M in ~8 days.
  - **Cap:** M3 at ~$550 of the $1,000 (the ink head, self-training and reserve keep ~$450). Pick the box by measured samples/$ once
    full-DP runs; stop on the probe trend.
  - **Precision (a7da, on vast 5090s):** fp8 / mx4 lines for the full SSL step (accept: 500-step loss block means within bf16's band,
    no collapse, >= 5% saving) and for ink inference (float-map r >= 0.999, max |dp| <= 0.05, fragment-5 scores unchanged via
    tools/fragscore.py); accepted lines re-size the cost above.
  - **Emergency fallback only:** the last-6 recipe (968 ms/step/5090, 89% DP at x4: ~13.2k samples/h on a 4x5090, 1.9M for ~$215).
- **Judged by:** a frozen-encoder light-decoder probe trained on Paris 4 for a fixed budget, scored on harness items 1-3, every
  checkpoint (about twice a day).

## 2. Ink head on the SSL encoder (Paris 4)

- Light decoder (nnU-Net style over the stem's stride 1/2/4/8 skips and the tokens) plus a sheet head. Early stages frozen, the
  upper blocks at a low LR (OpenMind: fully frozen loses 12-42 Dice).
- **Paris 4 inputs: ESRF scans, realistically downscaled** (user, 2026-12-11). The 2.4 um scan (20260411134726; 1.1 um 20260608103018
  where it covers) resampled to 9.362 um, then the M1 degradation model (PSF, noise, rings) on top, so training inputs look like real
  ESRF 8-9 um scans and not a clean average. Labels: the 8 segments' 2D labels splatted along their meshes on the 2.4 um volume
  (`mesh/*-on-20260411134726-2.4um.tifxyz`) into a recto band. Scroll 1's DLS 7.91 um scan (2023, poorer) is at most an extra SSL /
  augmentation view and one more harness domain, never the main training input. Not on the Grand Prize list (`build/reserved -r`: ok).
- **Paris 4 holdout:** z 50000-55000 of the 2.4 um volume 20260411134726 (the labelled segments span z 29438-73919 there: about a
  ninth of the labelled height), training crops kept 500 voxels (2.4 um; ~128 at 9 um) clear of it (every segment wraps the whole
  scroll, so whole-segment holdouts can't be kept apart from training).
- **Robustness:** RandConv and intensity randomisation; test-time histogram matching to a fixed reference, applied identically to
  every scroll.
- **Multi-source by design (step 4):** a loss summed over sources, each with its own weight and sampler; Paris 4 is source 0.

## 3. Self-training on unlabeled scrolls (2-3 rounds)

- EMA teacher; MIC-style masked consistency (the student sees masked crops, matches the teacher on full crops).
- Pseudo-labels gated to the sheet (sheet head), class-normalised per scroll, with ink-fraction bounds per scroll.
- A frozen Paris 4 anchor (the supervised loss stays in every round) and stop rules: a round is kept only if fragments 5-6 and the
  Paris 4 holdout do not drop and the proxies improve.
- Nothing from reserved regions; every round's weights released.

## 4. Later labels

Labels from other scrolls (2D segment labels splatted into a recto band, fragment-IR samples) enter as extra sources of step 2's
multi-source loss, with a per-source sampler; nothing else changes. Teacher ink (ink_3d_dino_guided on 2.4 um scans, mapped to
9 um: `mega pair`'s ink9 / ink2) is kept as a harness diagnostic; from M5 it may seed pseudo-labels under the same guards (decision 6).

## Baseline (old arm A)

ink_3d_dino_guided (ported, matched) and a fine-tune of it at 9 um on Paris 4 degraded inputs, scored on the harness: the bar the
SSL line has to beat.

## Milestones

| dates | milestone |
|---|---|
| Dec 11-12 | done: repo, inventory, reserved checker, dino_guided port (CPU match, Paris 4 box r 0.95), `mega bench`, `mega pair`; 24 pair regions building |
| Dec 12-14 | **M0 harness:** fragments 5-6 fetched, resampled, IR masks on the recto; Paris 4 holdout split; proxies; `mega val` on the baseline and on a frozen-DINOVOL probe |
| Dec 13-15 | **M1 realistic downscale (critical path):** ESRF 2.4 um -> 9.362 um plus PSF, noise and rings, fitted on the 24 pair regions; validated against the real ESRF 8-9 um scans of those regions by noise PSD and histogram; it makes the Paris 4 training inputs and the fragments' primary harness inputs |
| Dec 14-16 | **M2 SSL trainer** in nwc: DINO + iBOT + masked reconstruction + cross-resolution views + up-res head; data-parallel, resume from NWC_CKPT_DIR / TRAIN_RESUME_URL; box logging; smoke run on gpu1, then 1 vast instance |
| Dec 16-27 | **M3 SSL pretraining** (desk GPUs; then the full-model run on 5090 or PRO 6000 boxes, capped at ~$550); probe on the harness every ~12 h; stop or change the loss mix on the probe trend |
| Dec 19-24 | **M4 ink head v1** on an interim SSL checkpoint (Paris 4, partial freeze, randomisation, histogram matching); baseline scored alongside |
| Dec 27-Jan 3 | **M5 self-training**, rounds 1-3 (~2 days each), stop rules on the harness |
| Jan 3-6 | **M6 final model:** pick on the harness; whole-volume inference on Grand-Prize volumes for inspection only; inference throughput |
| Jan 6-9 | **M7 release:** weights of every stage, code, inference script, box logs (checked), write-up; submit by Jan 9 |
| Jan 10 | buffer |

## Decisions (user, 2026-12-11)

3. Self-supervised first; Paris 4 is the only ink supervision for now; the U-Net fine-tune is a baseline (plan above).
4. SSL may read every scroll's non-reserved regions, including the Grand-Prize volumes' lower two-thirds; the reserved top third
   (and the other scans of those scrolls) is never read. `build/reserved` defaults to this rule; `-s` keeps the old strict policy.
5. Fragments 5 and 6 are validation only.
6. Teacher ink (ink_3d_dino_guided on 2.4 um scans) is diagnostics only until M5, where it may seed pseudo-labels under the same
   guards.
7. vast spend cap: up to ~$5/h during M3 (SSL pretraining), $2.50/h otherwise (with ad5a).
8. Use add1b's nt_slice_dyn (wf/megadv) for the up-res window and compressed checkpoints (wf/zfiles). The SSL step is defined with
   add1b by Dec 14 so it can be profiled.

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
