# Training data the 3D Ink Detection Prize allows (2026-12-15)

The user's rule (2026-12-15): every training set mega builds from now on is filtered to what the 3D Ink Prize allows.
This covers ink labels, fibre labels, ATLAS-15k, SSL corpora and up-res pairs. This file records the rules and
mega's reading of them. Where the reading is uncertain, it says so.

Source: scrollprize.org/prizes, the 3D Ink Detection Prize section (deadline 2027-01-10), read 2026-12-15. The
section links no separate data-policy page. Quotes are partial: the page limits quoting.

## The rules

- **Reserved regions:** "the highest-z third of each 8–9 µm scroll volume listed under the 2027 Grand Prize", plus
  any other scan, at any resolution, covering the same physical region.
  - The 13 volumes are PHerc0125, 0191, 0211, 0257, 0268, 0358, 0800, 0813, 0826, 1203, 1218, 1447 and 1545.
  - The reserved z ranges are in data/reserved.tsv, checked by build/reserved: z >= floor(2 Z / 3) of the listed scan.
- **Forbidden:** "No data from them may be used for training in any form". The page lists:
  - supervised training or fine-tuning
  - self-supervised pretraining
  - distillation
  - pseudo-labels
  - manual labels
- **Also forbidden:** any model trained on reserved data, "whether as a teacher, an initialisation or a component".
- **Exceptions:**
  - The DINOVOL checkpoints released by the Vesuvius Challenge team on Hugging Face. The page says they were
    "trained or produced partly using reserved data, but without information about ink".
  - ATLAS-15k at revision fabd0c5, "restricted to its patches outside the reserved regions". It holds surface
    geometry only.
- **Community models:** "popular team and community models are allowed, alongside DINOVOL: for example" reader-v3,
  reader-v4, ink_9um and the m7 surface prediction model.
- **Third-party weights:** weights pretrained by third parties on non-scroll data are allowed.
- **Licences:** a non-commercial licence (e.g. CC BY-NC) does not by itself make a submission ineligible. Each
  resource's licence must still be followed.
- **Everything else:** "All other data, at any resolution, is yours to use however you like". This includes the
  lower two-thirds of the 13 Grand-Prize volumes.
  - The final model must be trained only on such data, reproducibly from what is submitted.
- **Submission:** list every volume and region used in training, with coordinates. Release code, weights and
  training data under an open licence by the deadline.
- **Inference:** one crop of at most 2.5 mm per side, with no segmentation, mesh or information from outside the
  crop. The same model and settings apply to every scroll.

## mega's policy

A training item is allowed only if every one of these holds:

1. **Its CT** passes build/reserved -r. That means no voxel read in a reserved range, crop margins included.
2. **Its labels**, if derived from a model, come from an allowed model:
   - DINOVOL;
   - the named community models;
   - a model whose own training data is documented to avoid the reserved regions;
   - a mega model trained only on allowed data.
3. **Its labels**, if derived from data, come from allowed data. For ATLAS-15k that means only patches with
   3DINK_PRIZE_ALLOWED = true. The CT read around the patch must still pass item 1.

A source whose provenance can't be shown to meet these is excluded until it can be, except that a scan (CT) is allowed unless the reserved regions disqualify it (user 2026-12-19: build/reserved -r on every box, crop and item).

**DLS scans** (user, 2026-12-21): the Diamond scans of the scrolls first named 1-5 (PHercParis4, PHercParis3, PHerc0332, PHerc1667, PHerc0172) are
not used, as input or behind a label; the ESRF scans of the same scrolls are fine. Fragments 1-6 have DLS scans only and may be used
(5 and 6 stay held out). An item cut from such a scan names it: scan:SCROLL-dls, which the filter refuses. A segment first traced
on one of them (its name carries the scan's date) is fine when the voxels and the ink map come from an ESRF scan.

## Sources

| source | verdict | why |
|---|---|---|
| Fragments 1-6 (DLS) with IR ink targets | allowed | fragments, not Grand-Prize volumes |
| PHercParis4 2.4 um (p4train, p4h) | allowed | not a Grand-Prize scroll |
| ink_9um's human labels (0139, 0814, 1667, Paris4) | allowed | VC human labels on non-GP scrolls; ink_9um is named |
| ink_9um pseudo-labels (0009B, 0343P, 0500P2) | allowed | named model, non-GP scrolls |
| M1 up-res pairs (0009B, 0139, 0343P, 0500P2, 0814, 0841, 0846A, 1451) | allowed | non-GP scrolls |
| SSL corpus sslb-v0 (0009B, 0139; 240 boxes) | allowed | non-GP, and build/reserved passes |
| M5 regions (111 boxes on 34 scans, incl. lower two-thirds of GP volumes) | allowed | build/reserved -r passes on all 111; the teacher (armA4, dg lineage) is allowed |
| DINOVOL (scrollprize/dinovol_*) | allowed | explicit exception, even though it saw the reserved thirds |
| ink_3d_dino_guided (base dg) | allowed | trained on non-GP scrolls (Paris4, 0139, 0500P2, 0814, 0841, 1667, MAN5, 0009B); DINO guidance from ps8_352500 (non-GP) |
| scrollprize/ink_paris4_3d_4.8um_gambiarra (student-v12A-25000, MIT) | allowed (2026-12-17) | card + RECIPE.md: PHercParis4 scribbles and clicks only (2,929 ink / 6,698 no-ink), unlabelled distillation on PHercParis4 crops only; teacher fine-tuned from dinovol_v2_ps8_with_paris4_352500 (2.2-2.4 um scans of 11 non-GP scrolls); no GP volume; p4h kept out of training |
| ATLAS-15k rev fabd0c5 | allowed only where 3DINK_PRIZE_ALLOWED is true | 12,868 of 14,678 patches; the CT around each patch is checked as well |
| Qualzz20/atlas-mini-h | not allowed (presumed) | trained on ATLAS-15k without the flag filter; its -3d-ink-prize variant exists for that reason |
| qual's AutomatedFiberVolumes (.afv) | **allowed, spatially filtered** (user, 2026-12-15) | every point in a reserved region dropped, polylines split there, pieces under the file's minimum length dropped; see below |
| Qualzz20/afv_fiber_9um(_v2), scrollprize/fiber_hz_vt | not used as a teacher (user, 2026-12-15; again 12-19: tooling and diagnostics only) | afv_v2 trained on GP scrolls (card: 0125 0191 0211 0257 0268 0358 0800 0813 0826 1203 1218 1447 among its 30; training docs/DATA.md: 0125 0175A 0191 0211 0257 0268 0306B 0800 1447, + 0358 early), with no z restriction stated |
| scrollprize/fiber_ink_4class_selfdistill (p4_4class_ddp8_20260526_step029000, MIT) | **allowed as a fibre teacher, classes 1-2 (vertical / horizontal fibre) only; its ink class (3) is never used** (user, 2026-12-19) | trained on PHercParis4 2.4 um (20260411134726) only. Fibre teacher "very likely" scrollprize/fiber_dinoguided_2class_step010000 (Paris 4 only, MIT), itself warm-started from and taught by scrollprize/fiber_selftrain_teacher_epoch30 (**training data undocumented**: no scroll, region or z range on its card; earlier lineage untraced, plausibly villa PR #825), with DINO guidance from scrollprize/dinovol_v2_ps8_supcon3class_step362500 (a continuation of the DINOVOL release dinovol_v2_ps8_with_paris4_352500 on PHercParis4 + PHerc0332, neither a GP scroll). The ink class's teacher is lost (training data unknown), hence excluded. A VC team model: the WSM v2 basis |
| scrollprize S3 fibre predictions | excluded until shown clean | the model behind them isn't documented |
| WSM v2 (scrollprize/winding_surface_model_v2) | **allowed** (ruled by the user, 2026-12-15) | see below |
| WSM v3 (scrollprize/winding_surface_model_v3) | **allowed** (ruled by the user, 2026-12-21) | no licence or card on its page; goes on from an earlier run whose data we do not know. `mega sheetink`'s default sheet finder |
| scrollprize/PHerc.1667-iteration-1..5 (2.5D ink, MIT) | **allowed** (as teacher) | trained on PHerc1667 segment l_2 only (model cards and config.json `train_segment: l_2`); PHerc1667 is not a Grand-Prize volume, so it has no reserved region; encoder initialised from Kinetics-700 video weights |
| scrollprize/PHerc.1667-iteration-0 | pending | cross-segment baseline on 500p2a + 658 + 20250910185200 + 20250919125754* (the last is PHerc0009B, non-GP); the cards don't name the scrolls of 658 and 20250910185200: not used until they're known |
| scrollprize/ink_canonical_2um (ResNet-152 3D, VC's production ink model) | **allowed as a teacher** (ruled by the user, 2026-12-21; pending before) | a model of the Vesuvius Challenge team. To our knowledge it was not trained on any of the 8-9 um volumes; its full training list isn't published. We run it only outside the reserved regions and off the scoring sets; if weights taught by it enter the entry, the entry says so |
| ink_canonical_2um's published maps (labels:canonical-2um) | allowed as labels (the same ruling) | on surfaces outside the reserved thirds, the dev set and the scoring sets. The PHerc0139 boxes of 2026-12-20 hold them; they were tagged labels:reader-v34 by mistake until 2026-12-21 |
| hecate (2.4 and 9.6 um, 3D ink) | **allowed as a teacher** (ruled by the user, 2026-12-21) | a model of the team; its training scrolls are not stated. The same limits and the same disclosure |
| Studio (`studio-softloss-20261023`, priyankaranke/vesuvius-studio-multiscroll-cpt) | **allowed, as a component and as a teacher** (ruled by the user, 2026-12-22) | no contest scroll in any published training list; weights CC BY-NC 4.0; part of its labels were drafted by ink_canonical_2um (to our knowledge it was not trained on any of the 8-9 um volumes; its full training list isn't published). See the last section |

### qual's AutomatedFiberVolumes

The .afv files are SQLite databases with tables `metadata`, `fibers` and `blocks`. A `blocks.points` BLOB holds
each polyline's points, with an rtree on `block_bounds`. Coordinates are level-0 voxels in XYZ order, in the named
open-data scan.

PHerc0125_3mm_v2's provenance metadata reads:
- `"algorithm":"NEWALGO"`
- `"modelCheckpoint":"50M_MULTISCROLL_8000"`
- `"thresholdPercent":60`

So the polylines are traced from a fibre model's predictions. They are pseudo-labels of that model. Its training
repo (github.com/Qualzz/afv-fiber-9um-training) trains on regions of nine scrolls, PHerc0125 among them, and says
nothing about the reserved z ranges.

**Ruling (user, 2026-12-15): use them, spatially filtered.** Every polyline point inside a reserved region (build/reserved -r:
the top-z third of the 13 Grand-Prize volumes and every other scan of the same region) is dropped; a polyline is split where it
crosses the boundary; pieces shorter than the file's minimum length (metadata minimum_length_mm) are dropped. The points and fibres
removed are logged per file. Only the cut product is a training source (data/allowed.tsv labels:afv-qual-cut; the raw files are
labels:afv-qual-raw, excluded). PHerc0125_3mm_v2 (native z 9425-11985) lies wholly below PHerc0125's reserved start (13893).

### WSM v2

What is clean:
- Its training windows stay strictly below z_cut = floor(2 z_max / 3) for every scroll. This is villa 78180bea4,
  atlas_surface/certify_wrap_ids.py, window_index_192_v9_highz_cert: "zero high-Z leakage".
- Its backbone is initialised from DINOVOL g256_compassrope_qknorm_step_781000.

Three points need a ruling:
1. **Label teacher.** Its training labels were certified with frozen atlas-mini-h (`AtlasMiniH.from_pretrained()`,
   Qualzz20/atlas-mini-h). That model was trained on ATLAS-15k without the 3DINK_PRIZE_ALLOWED filter, so it is a
   teacher presumed trained on reserved data. Its pseudo-sheet labels (pseudo_sheets_v14) descend from that pipeline.
2. **ATLAS-15k patches.** Its labels cut ATLAS-15k patches at z_cut by window. The rule allows only patches wholly
   outside the reserved regions.
3. **Validation.** Its validation pool (val_highz_pool) lies in the reserved thirds. That was model selection, not
   training.

It is a Vesuvius Challenge team model. The rules allow "popular team and community models" and name the m7 surface
model as an example, so WSM may be covered. But it isn't named.

**Ruling (user, 2026-12-15): allowed.** data/allowed.tsv base:wsm2 (wsm2 and wsmb runs).

## The filter (src/allow.c, data/allowed.tsv)

- data/allowed.tsv: one source a line, ID VERDICT NOTE; VERDICT allowed, pending (experiments only, flagged), lower (a Grand-Prize
  scroll: allowed only with reserved-checked, i.e. the item's boxes passed build/reserved -r when it was built) or excluded. An ID
  not in the table is allowed (user 2026-12-19: all data is allowed unless the prize's reserved regions disqualify it; the
  table is a deny-list of rulings, and build/reserved -r stays mandatory on every box, crop and item).
- Every mega ft item names its sources in a 7th field (its scan's scroll, its labels, reserved-checked where it applies); up-res
  pair lists take them as a second field; the base is base:dg or base:wsm2. The item builders write them (tools/p4train.py,
  pseudo.py --labels, segitems.py; existing tables converted 2026-12-15).
- mega ft leaves out excluded items and pairs (refuses an excluded base), warns at start and end on pending ones ("not for a
  submission"), and appends every verdict to OUTDIR/allow.txt: the run's training-data record for the submission.
- The reserved geometry stays in data/reserved.tsv / build/reserved, run where items are built.

## What the two nets of `sheetink.sh` were trained on, as far as it is public (2026-12-21)

We trained neither: both are used as published.

- **reader-v4** (domenicor046/reader-v4, MIT): Reader v3's corpus with the labels thinned to centrelines (its README). That corpus is in
  reader-v3's train_config.json: 99 segments of PHerc 0139, 1667, 0814, 0009B, 0343P, 0500P2, 0172 and PHercParis4, listed in
  data/reader-v4-segments.tsv. None is of a Grand Prize scroll, so none can lie in a reserved region. A segment's coordinates are its
  tifxyz in the open-data bucket.
- **WSM v2** (scrollprize/winding_surface_model_v2, no licence or card on its page): windows of 192^3 under z_cut (above). **The list of windows is
  not public**: the config names it (`window_index_192_v9_highz_cert.json`, and the pseudo-sheet manifests) by a path on the team's machine.
  Only the challenge's team can give the scrolls and coordinates.

## Studio, the third reader of `sheetink.sh`'s READERS=3 (2026-12-22)

READERS=3 averages reader-v4, reader-v3 and Studio. Reader-v3 has the corpus listed above for reader-v4 (its train_config.json). Studio is
`studio-softloss-20261023-ema.safetensors` (SHA-256 96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90), from the GitHub release of
priyankaranke/vesuvius-studio-multiscroll-cpt. We did not train it. All below is read from that repository's README, config.json and mixture.json
(commit bf66f75) and from the public manifest of its Expanded9 data; none of it was asked of or confirmed by the author or the organisers.

**Do any training surfaces lie in the highest third of the 13 contest volumes? None is listed: no contest scroll is in any of its
training lists**, so no listed surface can be there. All 13 names were searched for in the lists and in the Expanded9 manifest.

| Stage | Data |
|---|---|
| 1, from random weights | sparse labels on PHerc0814, 0841 and 0009B |
| 2, 30,000 updates | Expanded9: PHercParis4 (29 rows), PHerc0172 (13), PHerc0139 (14), PHerc1667 (6), fragments 1-3, 5 and 6, PHerc0500P2, PHercMAN5; Reader v2/v3 rows: PHerc0139 (20), 0500P2 (18), 0343P (5), 0172 (4); stage 1's again |
| 3, 3,000 updates, the soft loss | the same |

What is known besides:
- **Licence.** The code is MIT; the weights, the training data and its submission's outputs are CC BY-NC 4.0, the Reader v2 labels MIT.
- **PHerc0211, a contest scroll, was used to evaluate it, not to train it** (nine labelled segments; "No PHerc0211 pixel was used for training"). It did
  steer the training: groups of data were weighted by their likeness to PHerc0211's scan, and a setting was changed after its score there fell.
  The author says that the published checkpoint was not chosen by it. So its scores on PHerc0211 are not wholly independent.
- PHerc1447 occurs only in the name of an earlier architecture study whose code was reused.
- PHerc0139 w044 is among its training rows; w047 is in none of the three readers' lists.
- PHerc0841 is in its stage 1: our held-out surfaces of 0841 are not held out for Studio, nor for the average.
- Some of the training scans of PHercParis4 and PHerc1667 are the Diamond ones (7.91 um).

The teacher of part of its labels: many were drafted by scrollprize/ink_canonical_2um, then reviewed by people. To our knowledge that model was not
trained on any of the 8-9 um volumes; its full training list isn't published. It is allowed as a teacher (2026-12-21, above).

What is not known:
- Whether the nine evaluation segments of PHerc0211 lie in its highest third: not stated.
- Whether a third party can rebuild it in full: the stage 1 data is on Hugging Face behind a form that approves automatically; we have not
  downloaded it or retrained the net.

What it means for the entry:
- The non-commercial licence binds whoever ships or uses the weights: an entry that holds them must name them, their author and the
  licence, and cannot put them under a freer one. The prize page allows that (read 2026-12-22): a non-commercial licence "does not by itself make a
  submission ineligible", and of the entry's own code, weights and data, "Non-commercial licenses such as CC BY-NC 4.0 are fine."
- **Ruling (user, 2026-12-22): allowed in the entry, as a component and as a teacher.** Anything that contains Studio or is trained from it (its
  maps, the average's, a net distilled from them, the weights) is released under CC BY-NC 4.0; our own code stays MIT. The credit that goes with each:
  > Contains or is derived from Studio (`studio-softloss-20261023`) by Priyank Aranke, https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt,
  > licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/). Changes: [what we did, e.g. averaged with two other readers; distilled].
- **A net distilled from the average** has Studio's outputs among its training labels, so it goes out under the same licence and credit. It also inherits
  reader-v3's and v4's corpora, which hold no contest scroll. Its record should list all three teachers.

**READERS=3 is off, and is not the entry (2026-12-22).** Its rules were written before its scores. In the right layer order it passed: on PHerc1447 w058 +
w060 .503 of the hand-labelled centre lines are shown where 3% of blank papyrus is falsely marked, reader-v4 .398; on PHerc0211 it did no harm (no gain
is claimed there: the reference holds reader-v3's maps). **With the layers back to front, a control that should show nothing, it missed on both scrolls:**

| Layers reversed, at each one's own right-order level | reader-v4 | average | difference | limit |
|---|---|---|---|---|
| PHerc1447 w058 + w060 | .182 | .229 | +.047 | +.010 |
| PHerc0211, share of clear papyrus marked | .161 | .244 | +.083 | +.030 |
| PHerc0211, share of the ink points marked, fixed tables (below) | .179 | .282 | +.104 | +.010 |

The third row is a second, separate rule: one fixed set of tables, made from five other scrolls without labels (PHerc0191, 0257, 0268, 1218, 1545), in place
of each scroll's own. It passed its other three conditions (PHerc0139 w047 .418 against .278, a surface we had seen before; no harm on 0211; no
loss against each scroll's own tables) and missed this one. The rule allows no further tables after a miss, so those aren't shipped either.

The rank tables (data/three-ranks.txt) come from the three readers' outputs on 418 sheets of PHerc0139 (w047 and w044), without labels.
