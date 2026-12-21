# mega2: the new mega model, one 2.4 µm network for every scan (plan)

## Direction (user, 12-20 evening): r9 at 9 um leads; mega2 is a side effort
The current model (r9: the 142M ResEnc U-Net at 9.4 um, P192) is the prize entry's main line. mega2 continues only to find out why it does not learn ink. Why:
- The same 20-row recipe from a base with no ink training (wsm2) reaches frag6 k2 .65 in 3000 steps; mega2's S2 pilots stayed near chance on most items.
- A 3000-step r9 run takes 0.5-1.1 h on a 5060 Ti; a mega2 P512 run of 1000 steps cost $1.2.
- The prize volumes are 8.64-9.36 um, so mega2's 2.34 um grid is interpolated there.

**First test, replacing the 2.4 um go/no-go (user, 12-20 night): ink distilled from the 2D models.** Two reasons for the change:
- The 2.4 um teacher was already tried: armA5 (18 boxes labelled by it) against armA2, its nearest control and not a perfectly clean one, 20000 steps, one seed: frag6 k0 .633 against .628, frag5 .485 against .522.
- On PHerc0211 (a Grand Prize scroll) r9 shows no letters, rank correlation .17 with the 2D consensus, while the 2D models agree with each other at .78-.91 on the same 9 um scan. So the 3D net is the limit there, not the scan.

Apart from PHerc0139, r9's scroll rows are all 2.4 um scans degraded to 9 um; the new rows are native 9 um scans.
- **Teachers:** the published reader-v3 and reader-v4 maps. ink_9um shows almost nothing on the same sheets, and argus-v3 is not on the prize's list; neither is used.
- **Rows:** tools/readersplat.py on 15 segments with legible text (0009B 5, 0814 5, 0841 3, 0306B 1, 0343 1), boxes of 320^3; none on 0211 or 1447. Ink where both readers are over .45 (soft, 2 voxels at the inner face), not ink where both are under .30 near legible ink, disagreement ignored, air and cracks beside labelled sheet not ink. Item weight .65.
- **Arms:** r9synTod-s8's recipe with and without these rows, seeds 8 and 9, 3000 steps, all four trained afresh on one build.
- **Go, fixed before any result, all in both seeds:** (1) PHerc0211 rank correlation at least .35 and at least .10 above the same-seed control; (2) letters visible to a reader who does not know the arm; (3) frag6 and frag5 (full items, k 0) no more than .01 below the same-seed control.
- **Beside it, not in the rule:** the same score on PHerc1447 w058 and w062; panels of every arm, passed or not; which segments the rows came from.
- **Limit:** the 0211 reference is partly made of the two teachers, so (1) shows that the net copies them on an unseen scroll, not that it is right. The correlation with argus-v3 alone is reported beside it; frag6 and frag5 are the check against real ink.

The earlier rule, kept for a later run with the 2.4 um teacher as an extra source:

**Go/no-go: ink distilled from the 2.4 um scans.** Teacher: ink_3d_dino_guided ckpt_78k_fullsup on the 2.4 um scan of the eight registered pairs (`mega pair`: its probability on the 9 um grid). Student rows: the real 9 um scan of the same place. 48 regions of 256^3, 6 a scroll; frag5, frag6 and the development set out. Registration residual in the evaluation box at each region (48 boxes, one a region): p50 .4-1.4 um, p90 at most 2.2 um in any scroll, against a 9 um voxel.

Fixed on 12-20, before any result of these runs:
- **Arms:** r9's recipe with and without the teacher rows, seeds 8 and 9; same init, steps, crop, learning rate, inference precision and scoring.
- **Score:** the full-item harness (never the s2eval subset): surface AUC at k 0, matched on CT brightness and papyrus-edge depth.
- **Go:** frag6 up by at least .02 over the same-seed control in both seeds, and in neither seed frag5 or the development score down by more than .01.
- **Development score:** the segments of data/devset.tsv have **no ink labels**. The reference is the consensus of three public 2D models (reader-v4, reader-v3, argus-v3): the mean of their within-papyrus ranks over 8 px cells, positive the top 10%, negative the bottom 50%. It measures agreement with those models, not truth, so it can only veto. The prediction is the mean within 1.5 voxels of the CT's inner face. PHerc0211 in the first pass; PHerc1447 (w058 + w060 + w062, one group) only if frag6 and 0211 pass.
- **Reported beside it, not in the rule:** raw k0 / k2, p4h and the ink9 items; the rank correlation with the consensus and its shifted-map null; a blind look for letter shapes; the change split by scrolls the teacher trained on (0009B 0139 0500P2 0814 0841) and not (0343P 0846A 1451).
- The teacher's maps are looked at before any training: on its own training scrolls they may be memorised labels.

## Context
**Why change the model.**
- The current mega ink model (resenc, base r9synTod-s8) works at 8/9 µm. There, ink is 1–2 voxels thick, and coarse tokens risk averaging it away.
- The upstream DinoVol and winding (WSM v2) models hold about 2 weeks of 4×H100 training at 8 µm. We want that knowledge distilled into a smaller, faster network.

**The user's design.**
- **One input resolution, 2.4 µm.** No multi-resolution machinery in the network itself.
- **8/9 µm data is super-resolved to 2.4 µm** before it goes in.
- The network trains on all our 2.4 µm data.
- **Windows:**
  - up to about 1024³ at 2.4 µm, which is about 256³ at 8/9 µm, the 3D Ink Prize's maximum;
  - 1024³ trains on an RTX 6000 Pro, 512³ on 5090s and 5060 Tis;
  - inference runs on any of them.

**User decisions (12-18):**
- **All in on mega2:** it is the Jan 10 prize model, and the ink effort moves onto it.
- **S1 distillation replaces the held M3 pretraining.**
- **Credit:** the user will top up; RTX 6000 Pro rentals are OK within the caps.

**The outcome:** mega2, run as 9 µm → sr4 → mega2, is submitted. r9synTod-s8 is kept frozen only as a fallback, in case mega2 can't beat it by Jan 4.

## The model
**Input path:**
- 2.4 µm scans go in as u8.
- 8/9 µm scans go through **sr4**, our own 4× super-resolution net, first. scrollsr is only 2×.

**Network:** a hybrid U-Net, ufsm's proven shape with no view tokens.

| Level | Grid at P1024 | Width (start) | Ops |
|---|---|---|---|
| 0 | 1024³ | 16 | 2× conv3 + GN + SiLU; full resolution, so thin ink lives here and in the skips |
| 1 | 512³ | 32 | convs |
| 2 | 256³ | 64 | convs |
| 3 | 128³ | 96 | convs |
| 4 | 64³ | 128 | convs |
| 5 | 32³ | 384 | global attention, 32k tokens: QK-norm, SwiGLU, 3D RoPE in voxel units, zero-init. This is where distillation happens |

- **Attention:** flash-style; its backward recomputes the probabilities.
- **Optional:** multi-scale deformable attention from level 5 into levels 2–3, so context can sample fine points.
- **Heads, all at full resolution, 1³ convs:** ink logit, sheet/recto, surface normal and winding-phase heads, and an embedding head for distillation.
- **Memory**, ported from ufsm's desk mode (78.5 B per voxel):
  - MX-fp4 or fp8 activation storage;
  - level 0–1 recompute;
  - level-0 slab streaming, which processes level 0 in slabs so it never sits whole in memory.

  Targets: P512 ≤ 12 GB (5060 Ti), P1024 ≤ 90 GB (RTX 6000 Pro). Inference at 56 B per voxel runs in tiles on 16 GB cards.

## Stages
**S0, sr4: 9 µm → 2.4 µm super-resolution.**
- **Pairs:** real 2.4 µm crops degraded by `data/degmodel-v1.json` (tools/degrade.py, degvol.py), plus the 24 registered bulk pair regions (pairfetch.py, bulkpairs.sh).
- **Net:** the scrollsr U-Net shape at 4×, in nwc (extend examples/nets/scrollsr.c), reusing its streaming Hann-tiled `upscale` mode.
- **Accept:** on held-out pairs it beats trilinear and 2×scrollsr² on PSNR and on the sheet-edge profile, and passes the downstream gate in S3.

**S1, distillation plus SSL: the new pretraining.** This supersedes the held M3 DinoVol continued pretraining. For each 2.4 µm crop, from non-reserved data only (allowed.tsv; tools/reserved -r on every box):
- **Three views:**
  - (a) the real 2.4 µm crop;
  - (b) the crop degraded to 8 µm;
  - (c) sr4 applied to (b).
- **Teachers,** frozen, on view (b) at 8 µm:
  - DinoVol dinovol_8um_ps192, already ported (nwc examples/nets/dinovol*.c);
  - WSM v2 (mega src/resenc.c, `wsm`).
- **Losses:**
  - the student's level-5 tokens on (a) and (c) match the teacher's features after a learned projection, since the grids line up: 32³ at P1024 is 24³ teacher tokens at 192³×8 µm, resampled;
  - the student's sheet, normal and phase heads match WSM's outputs, upsampled;
  - consistency between the (a) and (c) outputs;
  - masked reconstruction at level 0 for the fine structure the teachers can't see.
- **Schedule:** P512 on desk gpu1 and vast 5090s, then a P1024 phase on RTX 6000 Pro.

**S2, ink fine-tune.**
- **Paris 4:** its labels are native 2.4 µm.
- **Existing ink items** (items-synTo, seg9 strips, synthetic ink) go in at 9 µm, passed through sr4.
- **Recipe:** the same as the current base's: crush and the other augmentations, RandConv, per-source sampler, 8-bit fine-tune.
- **Teacher (user 12-19):** the public 2.5D ink models distilled through a volumetric pseudo-label teacher (section "S2 teacher" below).
- **Normalisation:** whole-scan (section "Normalisation" below).

**S3, evaluation.**
- The current harness (frag5, frag6, p4h, 0814, w029 ink9) runs at 9 µm → sr4 → mega2, at k 2 AUC, against r9synTod-s8.
- Winding: sheetcmp2 against WSM on the 0332 box.
- An optional joint sr4 + mega2 fine-tune comes last.

**S4, small and fast.** Narrower students distilled from the S2 model, put on the winding-loop speed path (8-bit by the precision rules).

## Normalisation: whole-scan statistics (user 12-19)
The next S1 phase (P1024, bank3, and any P512 rerun on bank2), S2 and mega2 inference all use one per-scan mapping. Per-crop
z-scores (distill's dnorm, unet2_norm) remain only behind the old flag, for Phase A checkpoints and the r9synTod line.
- **Statistics:** computed once per source scan, on the CPU, by tools/bankstat.py.
  - **Level:** the pyramid level nearest 37.45 µm (4 × 9.362). That is level 4 of a 2.4 µm scan and level 2 of a 9.362 µm scan, so training and inference scans are measured at the same physical resolution.
  - **Sampling:** mid-planes of every chunk at that level. Each chunk's level-0 box goes through build/reserved -r, and a reserved chunk is never read. Paris 4's p4h box and harness band are skipped.
  - **Values:** Otsu t over the voxels > 0, then the papyrus voxels' (> t) mu and sd.
  - **View c:** the same histogram mapped through M1's intensity curve gives mu_d and sd_d, since view c is a degraded 9 µm view.
- **Mapping:** x = (u8 − mu) / sd, using the stats of the scan the voxels come from.
  - **Training:** view a uses mu/sd; view c uses mu_d/sd_d.
  - **Inference:** the u8 is sr4's output for a 9 µm scan (sr4 keeps its input's intensity scale), and the stats are that 9 µm scan's own, from the same tool.
- **Mode 3 (MEGA_NORMMAP=1, 12-20):** s1r was trained on per-view z-scores (voxels > 0), where papyrus sits at mean .757, sd .635 and air near -1; S2 fed it the papyrus z-score (papyrus 0 / 1, air near -3.3). Mode 3 is the same whole-scan papyrus statistics through one fixed affine, x = .635 z + .757 (medians over 124 bank views). `mega ft2` writes m2.meta.norm 3; `mega infer2` follows the checkpoint.
- **Storage:** the table goes beside each bank index (HF mega-distill d2/bank3/scanstat.tsv, d2/bank2/scanstat.tsv). `mega distill --scanstat TSV` refuses a bank source that has no row. The S2 items and the infer2 harness items get ZARR.wscan.txt sidecars (`bankstat.py --item`) from their source scan's row: native 2.4 µm and real 9 µm items take mu/sd, and items degraded from a 2.4 µm scan take mu_d/sd_d. `mega ft2` uses them under MEGA_WSCAN=1 and refuses an INIT checkpoint of the other mode. `mega infer2` uses them automatically for a checkpoint whose m2.meta.norm is 1.
- **Teachers:** they keep their own input conventions (wsm_norm, mad_norm). Only the student's input changes.
- **Records:** every checkpoint records its norm mode (m2.meta), and train and inference must match per model (rule 12-19).

## S2 teacher: volumetric pseudo-labels from the public 2.5D ink models (user 12-19)
**Goal:** distil every public ink model into mega2's 3D ink head through a soft volumetric teacher. Lead #9 owns the design. The ink agent (a6da78f57ede5fa23) owns the surface render, depth-offset and splat tooling.

1. **Surfaces / local frames:**
   - from the sheet, normal and phase heads of WSM v2 (and later mega2): phase iso-surfaces, one per sheet (a mesh per wrap); or
   - with no segmentation, local normal-aligned patches around sample points (p, n from the normal head).

   Surface quality per point: the sheet-head confidence, the normal's local coherence, and the phase-gradient magnitude. Low means a sheet switch or compressed wraps.
2. **Render** 33-layer stacks at depth offsets d ∈ {−4..+4} (9 µm voxels; step 1 to start, step 2 if the pilot shows a smooth profile). This reuses the ink agent's surfrender shift mode (inkqual `shifts`).
3. **Run the public models:** Reader v3/v4, Studio and gambiarra; Hecate and TimeSformer only in their own domain (the scrolls and fragments they were trained on). No Qualzz20 models. Each 2D prediction at offset d is splatted to 3D at x = p + d·n (trilinear, weight-accumulated) on the 9.362 µm grid, then upsampled to 2.4 µm for mega2 the way 9 µm labels are.
4. **Calibrate and combine:**
   - each model is Platt-calibrated, then weighted by its k2 AUC on the Paris 4 native 3D labels and frag6, into one soft teacher volume T;
   - a confidence volume C = (model agreement: 1 − the weighted std across models) × surface quality;
   - voxels off every rendered surface get no teacher (C = 0).
5. **S2 loss:**
   - teacher term: C-weighted BCE of mega2's ink head to T, over all non-reserved data (tools/reserved -r on every box, prize filter);
   - real-label term: real 3D labels (Paris 4 native, synthetic ink) sharpen depth.

   The real-label weight is kept high enough that the teacher's depth blur cannot dominate.

**Compute:**
- **Measured (inkqual job 1300, one 5060 Ti class card at ~$0.11/h, 33-layer stacks):**
  - a 4441 × 4097 px sheet (16 cm² at 9.362 µm) takes 20 s per offset each for Reader v3 and v4, and 548 s per offset for Studio;
  - render 9 s.
- **Per cm² and 9 offsets:** Readers ~23 s, Studio ~310 s, render ~5 s, so ~340 s ≈ $0.010 per cm². Studio is 90% of it, and Studio at step 2 offsets halves it.
- **Per region:**

  | Region | Area (est.) | GPU h | $ |
  |---|---|---|---|
  | Paris 4 box (pilot) | ~10 cm² | ~1 | ~$0.1 |
  | 1756p sandwich-v5 pilot | ~50–100 cm² | ~5–10 | ~$0.5–1 |
  | one full scroll (all wraps, ~1500–3000 cm²) | | ~140–280 | ~$15–30 |
  | the S2 training subset (a few hundred cm² per scroll × 8–10 scrolls) | | ~100–200 | ~$10–20 |

  The full-scroll line exceeds the per-job cap, so it would be split into jobs of ≤$3 and needs main's go. Gambiarra, Hecate and TimeSformer are priced after the pilot measures them.
- **Storage:** T and C are u8, volcomp-compressed, on the 9 µm grid: ~2 bytes per voxel near surfaces only.

**Validation:**
- on Paris 4 / frag6, the teacher volume's 3D metrics (below) against the labels, per model and combined;
- a short mega2 ink fine-tune (≤$3) with and without the teacher term, judged on the 3D metrics and the harness k2 AUC.

**Order:** this design note; then the pilot on 1756p sandwich-v5 and one Paris 4 box (the ink agent renders and runs the models; mega splats and combines); then the A/B.

## 3D ink metrics (user 12-19: true volumetric ink is mega2's headline output)
mega2 is judged in 3D, not only by surface AUC. The metrics are reported for the teacher volume T and for every mega2 ink checkpoint, beside the harness k2 AUC table. Region: the Paris 4 native 2.4 µm labels (p4h eval box), plus frag6 where labels allow.
- **Voxel AUC:** ROC AUC of the 2.4 µm prediction against the native 3D Paris 4 labels, over the labelled papyrus voxels (k0, and k2 with the same dilation convention as the harness).
- **Depth localisation:** along the surface normal at labelled ink points, the profile of the prediction across the sheet thickness:
  - the FWHM in µm;
  - the peak offset in µm from the labelled face (the inner face, toward the umbilicus; signed).
- **Recto/verso:** the share of labelled ink points whose prediction peak lies on the labelled face's side of the sheet's mid-surface (from the sheet/phase heads).
- **Leakage:** the mean prediction in the neighbouring wraps (±1 sheet along the normal, past the inter-sheet gap) over the labelled point's own peak, as a ratio. Lower is better.
- **Tool:** tools/ink3d.py ITEM=DIRS --pred NAMES [--out val/ink3d.tsv] (NAME/fine: infer2 MEGA_I2_FINE's 2.4 µm ink).
- **Baseline to beat (p4h b0-b3, 12-19):** r9synTod-s8 voxel AUC .674, k2 .689, FWHM 140 µm, peak +21 µm, recto .647, **leakage .74** (main 12-19: the number mega2 must beat); gamb2x .553 / .563 / 63 µm / +26 µm / .600 / .52.

## Gates and timeline
**Rules:**
- **mega2 is the submission.** Each gate fixes problems rather than stopping the line.
- If G4 misses on Jan 4, we submit the frozen r9synTod-s8.
- **Ink-line work stops except what mega2 reuses:**
  - S2 (the 2× SR retrain) **finishes** (user, 12-18): it's the first evidence on training with super-resolved data;
  - crush2 is dropped;
- **9 µm labelled data** (the seg9 strips, synthetic ink, fragments) is super-resolved by sr4, with labels upsampled, as at inference (user).
- **sr4 is checked against plain trilinear upsampling** on the ink harness, and the better one is kept (user).
  - the ink data, augmentations, harness and 8-bit fine-tune carry over.

| Date | Gate | Pass criterion |
|---|---|---|
| Dec 22 | **G1:** mega2 net in nwc; memory and step time at P256, P512 and P1024 | P512 fits 16 GB; P1024 fits 96 GB; step time reported (~$3–5 vast, RTX 6000 Pro approved) |
| Dec 24 | **G2:** sr4 trained | beats 2×scrollsr² on held-out pairs |
| Dec 29 | **G3:** short S1 distillation (P512) | the student's frozen features match the teacher's sheet-identity check (ufsm `dinovol-eval` analog) on held-out boxes |
| Jan 4 | **G4:** S2 ink | ≥ r9synTod-s8 on frag6 and p4h, and up on mean → becomes the submission model |

## Owners and files
**Owners:**
- **Compiler afa3eeeea5659fb56:**
  - It splits its time with the winding loop: the d192 line plus the per-class fp8 tests, which are cheap and mostly waiting.
  - It builds the mega2 net, memory modes and sr4 in nwc, starting now.
  - The ufsm sources are reference only, since ufsm itself is deprecated: src/unet.c, src/nn_attn*.cu, DESIGN.md, INFERENCE_MEMORY_PLAN.md.
- **Ink lead af9223ed461eb222d:** it lets S2 finish (about 6 h), drops crush2, then gives gpu1 to mega2. It builds the sr4 pairs, src/unet2.c and `mega distill`, and runs S1–S3. It replaces itself from its handover when its context is full.
- **Augmentations a5b3f638322899773:** ports the augmentations to 2.4 µm, so crush and RandConv run at P512.
- **No new agents** without asking.

## On approval (agents were held by plan mode)
- **a385fc0bc64801dae:**
  - send the WSM results to afa3;
  - rerun the overlap check on the umbilicus box with a shifted-tiling control ($0.2);
  - give the job 861 verdict when it lands.
- **a160627d4373d2401:**
  - carry on its plan;
  - add 0306B ingest workers once the 1585p ingest ends;
  - check slab 21's 0.75 s/tile slowdown (it may be the ingests competing for CPU).
- **All agents:** update their handovers and the cron's agent list, and put the mega2 plan into mega docs/plan.md.

**Files:**
- **nwc:**
  - examples/nets/mega2.c (the pattern of ufsm_tiny.c);
  - the activation-storage, recompute and slab-streaming lowering;
  - the scrollsr.c 4× mode.
- **mega:**
  - src/unet2.c (the net, via the nwc API, as resenc.c is now);
  - `mega distill` and `mega ft --base mega2`;
  - tools/sr4pairs.py.

**Money:** G1–G3 are about $15–30, and the S1 full run about $40–80, depending on the RTX 6000 Pro rate. This needs the credit top-up first; credit is $18 now.

## Precision accept rules (approved 12-18; trade-offs, not hard gates, per the user 12-18)
The user: "i dont want hard and fast naive accuracy gates" and "if we can benefit from lower dtypes through better rounding or
modifying the network slightly or whatever we can do that". So the thresholds below are reference points, not pass/fail bars:
nothing is rejected on one short run. For every low-precision line (fp8 / MX-fp4 / NVFP4 / stored formats, training or inference,
and network changes that make low precision work: normalisation before quantised tensors, bounded activations, scale migration,
32-aligned widths, weight standardisation, learned per-channel scales, QAT / fp8-warmup / fp8-cooldown schedules, SR everywhere
gradients are low precision) the precision agent reports, against the same line in bf16:
- the loss curve and whether the gap shrinks or grows (runs of 1000+ steps where it matters);
- where the error comes from (the layer class: level 0-1 convs, deep convs, bottleneck attention / SwiGLU, heads);
- the downstream metric that matters: harness ink AUC after a real fine-tune; sheet agreement for winding;
- the VRAM (bytes per voxel) and step time it buys;
and a trade-off table with a recommendation. A line that costs a little accuracy for large VRAM or speed may still be the choice,
with a recovery (SR, Hadamard, NVFP4, a short higher-precision cooldown, a network change) where one helps.
Reference points (the user's ink rule stays the bar for the submitted model):
**(a) Final model (S2/S4 ink), the user's rule:** k 2 AUC within 0.003 of bf16 on p4h and frag6. frag5, 0814 and w029 are reported but not gated.
- Training lines: the mean paired delta over seeds s8-s10 is at least -0.003, and no single seed is below -0.007.
- Inference lines: one checkpoint, deterministic, one comparison.
- Input path: 9 um -> sr4 -> mega2, scored exactly as the harness scores.
- The first level-0/1 ink check runs two lines side by side: 88888 everywhere, and 88888 with the level-0 output and skip in bf16.

**(b) S1 distillation.**
- Training lines: a short P512 run with the same steps and seed as the bf16 run. Pass if:
  - the mean teacher-feature cosine on held-out boxes (student level-5 projected tokens against DinoVol and WSM) is within 0.005 of bf16's;
  - the distillation loss over the last 100 steps is within 1% of bf16's.
- Inference lines: per-token cosine to the bf16 student's level-5 features, median >= 0.995 and p5 >= 0.98.
- Winding heads, downstream:
  - `uw sync` on the PHerc0332 umbilicus box (L1 org 6080,2580,2630, 344 x 3040^2), at the same tiling;
  - the phase compared up to a global sign and an integer gauge (phcmp.py);
  - pass: at most 0.5% of voxels in another integer turn, and median |frac diff| <= 0.02.
    For scale: WSM d192 gave 0% and 0.009; all8 gave 9.2%, a fail.
  - Also sheetcmp2's surface terms on the heads: p95 <= 0.35 voxel and >= 99% within 1 voxel.
  - A tiling change (overlap) is judged against a shifted-tiling control at the same overlap, not against 0.

**(c) sr4,** against f32 sr4 on held-out pairs.
- PSNR within 0.1 dB, edge-voxel PSNR within 0.1 dB.
- The sheet-edge profile, if `scrollsr eval` gains it: the 10-90% rise width across sheets within 0.1 voxel and the peak contrast within 1%.
- Then the SR rule downstream: harness ink AUC within 0.003 of f32-sr4 on p4h and frag6.

**Starting per-class plan** (train / infer; refined by the checks above):
- level 0-1 convs: 88888, with MX-fp4/fp8 activation storage plus recompute / fp8.
- levels 2-4 convs: 88888 / fp8.
- level-5 attention and SwiGLU: bf16 attention with fp8 SwiGLU GEMMs / fp8 attention only if WSM's d192a passes the winding rule.
- heads: bf16.
- sr4: fp8 once it passes (c).

## Low-precision robustness (design requirement, user 12-18)
mega2 must be robust to low-precision types by design; this is not a later optimisation. The user allows small network changes
for it, and wants trade-offs rather than hard, naive accuracy gates. Training defaults to the lowest precision that holds up on
the downstream metrics: the rules above are the yardstick, read as a trade-off table and not as pass/fail.
- **Arms** (a385 runs them against bf16; the compiler agent puts each behind an nt_mega2 config flag, so one binary runs every arm):
  - norm before stored or quantised tensors, skips and concats;
  - bounded activations (clipped SiLU / PACT); the last 1^3 head conv stays linear (MSE on Q / phase, logits on ink / sheet);
  - SmoothQuant scale migration on the level-5 GEMMs;
  - level-0 width 16 -> 32 (costs VRAM at P512: priced with the VRAM agent's B/voxel; alternative: 16 stored fp4/fp8);
  - weight standardisation; learned per-channel scales before quantisation (m2.* parameters, so they carry from S1 into ft2);
  - schedules: fp8 warm-up then fp4, or fp4 then an fp8 cool-down (per stage, not on S1's critical path).
- **Report per arm:** distill held token cosine for WSM and DinoVol (--dv) plus head loss; step time and B/voxel; then ft2 ink AUC.
- **Timeline:** architecture arms are decided by Dec 23 so S1 P512 starts Dec 24-25 (G3 Dec 29); the winners are folded into
  nt_mega2, `mega distill` and `mega ft2` defaults, and everything after S1 trains at the chosen precision.
- **So far (a385, P256 short runs):** fp8 everywhere (q3) +0.7% loss vs bf16; mx4 activations everywhere +9.4%; fp8 or fp4 stored
  DG gradients neutral. Job 903: fp4 storage at levels 0-1, fp4 at levels 0-2, with and without stochastic rounding.

## Verification
- **nwc:** CPU tests for the mega2 forward and backward against a double reference (ufsm's test_attn and test_hybrid_identity pattern). The memory dry-build prints bytes per voxel and is checked against the targets. The gate passes.
- **sr4:** held-out pair metrics, plus a fly-through video of one fragment, 9 µm against sr4 against real 2.4 µm.
- **Distillation:** teacher-feature cosine on held-out boxes, and sheetcmp2 of the student's winding heads against WSM.
- **Ink:** the harness table per checkpoint, scored on the desk, identical to how the base was scored. Beside it, the 3D ink metrics (voxel AUC, depth FWHM / peak offset, recto/verso, leakage) for the teacher volume and each mega2 checkpoint.
