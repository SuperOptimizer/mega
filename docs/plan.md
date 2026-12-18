# mega2: the new mega model, one 2.4 µm network for every scan (plan)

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

**S3, evaluation.**
- The current harness (frag5, frag6, p4h, 0814, w029 ink9) runs at 9 µm → sr4 → mega2, at k 2 AUC, against r9synTod-s8.
- Winding: sheetcmp2 against WSM on the 0332 box.
- An optional joint sr4 + mega2 fine-tune comes last.

**S4, small and fast.** Narrower students distilled from the S2 model, put on the winding-loop speed path (8-bit by the precision rules).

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
- **Ink:** the harness table per checkpoint, scored on the desk, identical to how the base was scored.
