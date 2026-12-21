# mega inventory (2026-12-11)

What exists for the 3D Ink Detection Prize: rules, reserved regions, scans and their registrations, models, labels and
predictions, and the provenance of each with respect to the reserved regions.

**Sources:**
- Rules: scrollprize.org/prizes, read 2026-12-11.
- Scan lists and shapes: the vesuvius-challenge-open-data bucket.
- Models: huggingface.co/scrollprize. Checkpoint configs were read from the files themselves.
- Transforms: dl.ash2txt.org/community-uploads/forrest/volcomp, mirrored to the desk's /data/mega/transforms.

## 1. Rules that shape the design

**Inference input and output:**
- At inference: one crop of at most 2.5 mm a side in, 3D ink out.
  - 256^3 at 9.362 um is 2.40 mm; at 8.64 um it is 2.21 mm.
  - 1040^3 at 2.4 um would also qualify, but the evaluation volumes are the 8-9 um Grand-Prize scans, so the input is ~9 um.
- Allowed extras: an umbilicus input, intermediate predictions from the same crop, and blending of overlapping crops.
- Not allowed: a segmentation, a mesh, anything outside the crop, or per-scroll settings. One model must serve every scroll.

**Training data:**
- No reserved data of any kind: not supervised, self-supervised, distilled, pseudo-labelled, as a teacher, or as an initialisation.
- Running the model on reserved regions during development is allowed.

**Explicitly allowed resources:**
- DINOVOL checkpoints on HF, "in any way".
- ATLAS-15k rev fabd0c5, outside reserved regions.
- reader-v3, reader-v4, ink_9um, surface_m7.
- ImageNet backbones.

**Judging:**
- Legible text in at least 5 reserved regions, each with at least 10 consecutive letters.
- Then the most readable text wins, judged in a thin slab around the recto. Ink localised to a single sheet is strongly favoured.
- We may state a preferred slab thickness.

**Submission (by 2027-01-10 23:59 PT, via the Google form):**
- Code, weights, and an inference script for a whole volume or a z-ROI.
- Every training volume and region, with coordinates.
- A write-up.
- An open release by the deadline (CC BY-NC is fine).

## 2. Reserved regions (data/reserved.tsv, checked by `build/reserved`)

**The rule:** the highest third of the z range of each of the 13 Grand-Prize volumes, plus every other scan of the same region.

| scroll | scan | um | shape z, y, x | reserved z >= |
|---|---|---|---|---|
| PHerc0125 | 20250821151825 | 9.362 | 20840, 8387, 8387 | 13893 |
| PHerc0191 | 20250821151635 | 9.362 | 18977, 8387, 8387 | 12651 |
| PHerc0211 | 20250821151803 | 9.362 | 19416, 7948, 7948 | 12944 |
| PHerc0257 | 20250821151750 | 9.362 | 18872, 8388, 8388 | 12581 |
| PHerc0268 | 20251110183117 | 8.640 | 14833, 12145, 12145 | 9888 |
| PHerc0358 | 20250821151737 | 9.362 | 14744, 7783, 7783 | 9829 |
| PHerc0800 | 20250521135224 | 8.640 | 24298, 9867, 9867 | 16198 |
| PHerc0813 | 20250821151723 | 9.362 | 16993, 7947, 7947 | 11328 |
| PHerc0826 | 20250821151701 | 9.362 | 16920, 8169, 8169 | 11280 |
| PHerc1203 | 20250820131727 | 9.362 | 18977, 6844, 6844 | 12651 |
| PHerc1218 | 20250521120456 | 8.640 | 23247, 7593, 7593 | 15498 |
| PHerc1447 | 20250521151220 | 8.640 | 24297, 8343, 8343 | 16198 |
| PHerc1545 | 20250821151648 | 9.362 | 20961, 7506, 7506 | 13974 |

**Other scans of these scrolls:**
- PHerc0125 20261202110721 (a vctomo re-reconstruction at 9.362 um).
- PHerc1203 20260319130212 (2.403 um; registered to the 9.362 um scan, p50 0.51 um).

**mega policy (stricter than the rule):**
- No voxel of any scan of the 13 Grand-Prize scrolls is used for training, nor anything derived from one: predictions, renders, pseudo-labels.
- `build/reserved` checks every training box. Default is the policy; `-r` checks the rule alone.
- The box list submitted with the entry is generated from the training manifests and checked by it.

## 3. Scans with 8-9 um and 2.4 / 1.1 um pairs (non-reserved), and their registrations

**Registration source:**
- The user's published transforms: forrest/volcomp/SCROLL/transforms/MOVING_to_FIXED.
- Each is made with `ufsm reg`: a refined affine plus a smooth residual displacement field.
- Each ships `eval.json` with accuracy on held-out boxes and a per-box certificate (NCC >= 0.3 and residual < 1/4 fixed voxel).
- Accuracy is on held-out boxes, in um and in fixed-scan voxels.

| scroll | moving -> fixed | um | p50 / p90 um | < 1/4 voxel | certified boxes |
|---|---|---|---|---|---|
| PHerc0009B | 20250820154339 -> 20250521125136 | 2.401 -> 8.640 | 0.56 / 1.45 | 96.3% | 1038/1078 |
| PHerc0139 | 20260102150214 -> 20250728140407 | 2.399 -> 9.362 | 1.04 / 2.68 | 86.5% | 1265/1462 |
| PHerc0139 | 20260319133050 -> 20250728140407 | 2.403 -> 9.362 | 0.67 / 1.67 | 96.8% | 1404/1451 |
| PHerc0139 | 20260319133554 -> 20250728140407 | 2.403 -> 9.362 | 1.44 / 6.18 | 65.0% | 951/1449 |
| PHerc0139 | 20260413113053 -> 20260102150214 | 1.129 -> 2.399 | 0.71 / 1.40 | 37.3% (of 2.4 um vox) | 494/1325 |
| PHerc0343P | 20260304131111 -> 20250521134555 | 2.215 -> 8.640 | 0.44 / 1.22 | 94.7% | 144/152 |
| PHerc0500P2 | 20250526151718 -> 20250820143440 | 2.215 -> 9.362 | 0.53 / 1.50 | 98.0% | 199/203 |
| PHerc0500P2 | 20250526151718 -> 20250528085330 | 2.215 -> 4.317 | 0.81 / 1.64 | 69.3% | 169/244 |
| PHerc0500P2 | 20250821110041 -> 20250526151718 | 0.550 -> 2.215 | 0.84 / 2.37 | 27.6% | 62/225 |
| PHerc0814 | 20260309142202 -> 20250804134230 | 2.399 -> 9.362 | 0.72 / 1.78 | 95.3% | 1355/1422 |
| PHerc0814 | 20260521123630 -> 20260309142202 | 1.129 -> 2.399 | 0.99 / 2.19 | 22.0% | 302/1373 |
| PHerc0841 | 20260319124803 -> 20250821151531 | 2.403 -> 9.366 | 1.05 / 2.85 | 84.4% | 1244/1474 |
| PHerc0846A | 20260319102732 -> 20250728152254 | 2.403 -> 9.362 | 0.74 / 1.84 | 95.4% | 1368/1434 |
| PHerc1451 | 20260319101107 -> 20250521151225 | 2.399 -> 8.640 | 1.22 / 4.30 | 65.7% | 938/1428 |
| PHerc1667 | 20260323082859 -> 20251217075048 | 1.129 -> 2.399 | 0.62 / 1.26 | 46.0% | 506/1099 |
| PHercMANBp | 20260427100434 -> 20251216152116 | 1.129 -> 2.399 | 0.90 / 3.07 | 36.7% | 18/49 |
| PHercParis4 | 20260323153942 -> 20260411134726 | 2.400 (137 keV) -> 2.400 (78 keV) | 0.63 / 1.43 | 45.3% | 164/362 |
| PHercParis4 | 20260608103018 -> 20260411134726 | 1.129 -> 2.400 | 0.85 / 2.05 | 31.2% | 463/1484 |
| (reserved) PHerc1203 | 20260319130212 -> 20250820131727 | 2.403 -> 9.362 | 0.51 / 1.21 | 99.6% | 1473/1479 |

**How good the 9 um <-> 2.4 um registrations are:**
- Sub-micron p50 and 1.2-2.9 um p90 against a 9 um voxel (0.05-0.15 voxel). That is plenty for a 2.4 um target, since a 2.4 um voxel is about 1/4 of a 9 um voxel.
- PHerc0139 20260319133554 and PHerc1451 are weaker (p90 4-6 um, 65% under 1/4 voxel). Use certified boxes only.

**1.1 um links:**
- These chain through 2.4 um, at 0.6-1.0 um p50. The certified share is lower because it is measured in 2.4 um voxels.
- Usable as an extra target in certified boxes.

**Paired real 9 um / 2.4 um (non-reserved):**
- PHerc0009B, 0139 (three 2.4 um scans), 0343P (2.215 um), 0500P2 (2.215 um), 0814, 0841, 0846A, 1451.
- 1.1 um extra: 0139, 0814 (via 2.4 um).

**Only high-resolution scans** (synthetic pairs: 2.4 um downsampled to the 8-9 um grid with the real scans' measured PSF and noise):
- PHerc0332, 1299, 1667 (+1.1 um), MAN5, MANB, MANBp (+1.1 um), Paris3, Paris4 (+1.1 um, plus a 45 um scan).

**Only 8-9 um** (input-domain data for SSL and pseudo-labels, no up-res target):
- PHerc0172 (DLS 7.91 um), 0175A/B, 0306B, 0343, 0483A/B, 0490A/B, 0846B.

## 4. Models

### DINOVOL (explicitly allowed "in any way")

| HF repo / file | size | arch | input | trained on |
|---|---|---|---|---|
| dinovol_v2_ps8_with_paris4_352500 / teacher_backbone.pt | 864 MB | v2 ViT, plain 8^3 patch embed, 864 wide, 24 blocks, 16 heads, SwiGLU 8/3, 4 registers, RoPE mixed; 215.9M | 1-ch CT, 128^3 crops | the 2.2-2.4 um scans of 11 non-GP scrolls (0009B, 0500P2, 0814, 1299, 0343P, 0332, 0139, MAN5, 1451, MANB, Paris4): **clean, but a 2.4 um model** |
| dinovol_v2_ps8_supcon3class_step362500 | 5.0 GB | as above + supcon head | as above | continues 352500 (Paris4, 0332 supcon) |
| dinovol_v2_ps6_step032350 | 863 MB | v2, patch 6, 864 wide, 24 blocks | 240^3 crops | not documented |
| dinovol_ps8_9.6um_101626 / teacher_305k.pt | 480 MB | v3, 'deeper' conv stem [16, 48, 128, 192], 288 wide, 10 blocks, 6 heads, mlp 7.11, 4 registers; 123.4M; dense head (64 + ink 32 + region 128) | 128^3 crops from 192^3, ~8-9.6 um | **every 8-9 um volume incl. all 13 Grand-Prize scans, whole z range** (z_trim 5%) + 2.4 um scans at scale 2 |
| dinovol_8um_ps192_102126 / teacher_step_640000.pt | 643 MB | v3, 'deeper' stem [32, 64, 128, 256], 480 wide, 10 blocks, 10 heads, mlp 7.2; 165.4M | 192^3 crops from 288^3, ~8-9.6 um | same as 101626: **saw the reserved thirds** |

**Local copies on the desk:**
- /data/mega/hf/{dinovol_ps8_9.6um_101626, dinovol_8um_ps192_102126}
- /vesuvius/ultra/upstream/dinovol_v2_ps8_with_paris4_352500

**nwc support:**
- examples/nets/dinovol.c is the 480-wide 'deeper' model.
- examples/nets/dinovol_vit.c is the 864-wide ViT.

**Decided (user, 2026-12-11):** the 8-9 um DINOVOL checkpoints may be used.
- They are the scrollprize Hugging Face ones (huggingface.co/scrollprize/dinovol_8um_ps192_102126 and dinovol_ps8_9.6um_101626).
- The rules' DINOVOL exception ("in any way") covers them, even though their pretraining saw the reserved thirds.
- The provenance notes above stay on record for the write-up.

### Winding surface model v2 (mega's base from 2026-12-15, coordinator / user)

- **Weights:** huggingface scrollprize/winding_surface_model_v2, wsm_v2_ckpt_025000.pt (the desk's /data/mega/wsm2/). Its ema_model:
  the dinovol 'deeper' 480-wide backbone (as dinovol_8um above, 68.61M) with qk_norm and Compass RoPE, fine-tuned from
  g256_compassrope_qknorm_step_781000; CleanTrilinearDecoder + heads, 9.86M.
- **Source pinned:** ScrollPrize/villa **78180bea4f664f1013445639daded9939ec523f7** ("Srf wind model updates", #3017),
  vesuvius/src/vesuvius/neural_tracing/winding_models/atlas_surface/ (model.py AtlasV9Model, configs/atlas_joint_192_v14_pseudo.json)
  and atlas_winding/atlas_mini_h.py (BACKBONE, standardise), with dinovol_2 at that commit. Read as data; staged on the desk at
  /data/mega/wsm2/src78180bea (only those files; no install or setup run).
- **Input:** standardise(): (v - mean) / max(std, 1) per crop over all voxels, on the u8 scale (training's; infer_volume.py feeds u8 / 255,
  which training never saw). The backbone pads its convs with zeros.
- **mega's copy:** tools/wsmextract.py -> /data/mega/wsm2/wsm2-enc.pt.zst ("teacher": backbone, Compass RoPE converted exactly to
  mix_frequencies; "decoder": decoder + heads; "meta"). Checked against the real forward on a 192^3 crop on CPU (tools/wsmfullref.py):
  megadv's encoder (MEGADV_QKNORM=1 MEGADV_ZEROPAD=1 MEGADV_NORM=zscore) to the patch tokens, rel rms 8.8e-6; mega's WSM net
  (resenc.c, `mega wsmref`) to the 192^3 decoder features 4.3e-6 and the band logits 4.3e-6.
- **Use:** `mega ft` on that file (base wsm2): the full WSM net with a new 1^3 ink head on the 192^3 features, backbone lr x0.1
  (--lr-backbone). The dino_guided ResEnc (base dg) stays selectable: its checkpoint, or MEGA_BASE=dg.

### Upstream 3D ink models

| model | arch | input | trained on | reserved? | role |
|---|---|---|---|---|---|
| ink_3d_dino_guided (ckpt_78k_fullsup.pth, 1.7 GB, MIT) | vesuvius ResEnc 3D U-Net, ~142M, 1 sigmoid head; EMA weights | 256^3 at 2.4 um, percentile min-max | teacher: surface-conditioned labels of Paris4, 0139, 0500P2, 0814, 0841, 1667, MAN5, 0009B; DINO guidance from ps8_352500; final run self-distilled on Paris4 2.4 um | none of the 13 | the best 3D model: the 2.4 um ink teacher; baseline port. Its Paris4 prediction is published (PHercParis4/representations/predictions/ink-3d/...-v3-78k-fullsup.zarr) |
| ink_paris4_3d_4.8um_gambiarra (98 MB, MIT) | ResEnc U-Net 32..320, 24.5M, IN + LeakyReLU | 2.4 um 128^3, p1/p99 of the 256^3 parent, avg-pooled to 64^3 at 4.8 um | Paris4 scribbles (2929 ink / 6698 no-ink), DINO ps8_352500 teacher | none | second teacher; published Paris4 prediction (student-v12A-25000) |
| fiber_ink_4class_selfdistill (2.3 GB, MIT) | vesuvius 3D UNet, 4 classes (bg, vertical fiber, horizontal fiber, ink) | 256^3 at 2.4 um | Paris4 only; its ink teacher is lost | none | optional fiber/ink teacher |
| ink_canonical_2um (ResNet-152 3D + decoder) | i3d | ~2 um | not documented | unknown | surface-conditioned; a teacher by the user's decision, 2026-12-21 (prize-data.md) |
| hecate (2.4 um and 9.6 um, 523 MB each, MIT) | from canonical_2um; volumetric + 2D ink on surface renders | surface-conditioned renders | 2D labels, the Paris4 3D teacher, "weak 3D supervision on other scrolls" (not enumerated) | not stated | a teacher by the user's decision, 2026-12-21; the scrolls behind its weak 3D supervision are not named (prize-data.md) |
| ink_9um (hybrid_3d2d, 14 checkpoints, MIT) | 3D stem + 2D U-Net on 17-of-21-slice surface volumes | ~9.6 um surface volumes | 0139 (9 + 5 native), 1667 (6), Paris4 (8), 0814 (1) | none | listed as allowed; a 2D teacher on segments (labels) |
| reader-v3 / v4 (DomRusso2) | hybrid depth-fusion stem + 2D U-Net | surface volumes | (see repos) | listed as allowed | 2D teacher on segments |
| surface_m7_nnunet (820 MB, Apache-2.0) | nnU-Net ResEnc L | CT | Dataset100_VesuviusSurface | listed as allowed | sheet / surface teacher |
| ours: ink96-im1-14000 (ufsm, 9.6 um 3D U-Net 16..256) | 7-level 3D U-Net | raw u8 at ~9.6 um | 2D labels of Paris4, 0139, 1667, 0009B, 0500P2, 0814, MAN5 + reader-v2 maps of 0139, 0814, 0009B, 0500P2, 0343P splatted into 3D; base ink96-wk1 learned from the published Paris4 3D prediction | label sources are clean; **the ink96 / wk1 lineage needs an audit** (ufsm trained other heads on many scans) | arm A starting point at 9 um, if the audit is clean |

**Never usable for training: our ink96-im1 predictions on Grand-Prize scans** (forrest/ink3d/ink96-im1-14000/PHerc0125..., PHerc0211, 0358, 0800, 0813, 0826, 1203, 1447, 1545). They are derived from reserved scans.

**Teachers (user, 2026-12-11):** nearly any model may act as a teacher at training time, hecate and ink_canonical_2um included.
Teacher provenance is not pursued further; the notes above stay for the write-up. The reserved-region ban on our own training data
(every box, every derived volume) applies in full.

## 5. Labels and samples on the desk

**/vesuvius/ultra/labels/ink-segments:** 2D ink labels on published segments (ink-labels + mesh). None from a Grand-Prize scroll.

| scroll | segments |
|---|---|
| PHerc0009B | 1 |
| PHerc0139 | 8 (w030-w045) |
| PHerc0500P2 | 1 |
| PHerc0814 | 1 |
| PHerc0841 | 3 |
| PHerc1667 | 6 |
| PHercParis4 | 8 |

**/vesuvius/ultra/samples:** ultra's 3D ink training samples, made by `ultra label`:
- Fragment-IR ink labels (fragir/*.fill: tifxyz mesh plus inklabels/mask) are projected along the mesh normal into a band below the CT-found papyrus face.
- Encoding: ink 0 / 255, 128 = not labelled; dep = 128 + 4 x depth.
- PHerc0343P 8.64 um: box lo (650, 2130, 1560), n (3155, 722, 1912), 274 mm^2 labelled, 18.3 mm^2 ink. The label band is +1..+3 voxels (AUC peak 0.60).
- PHerc0500P2 9.362 um: 1136 mm^2 labelled, 78.5 mm^2 ink.
- PHerc0009B: no labelled column, no papyrus contrast (no sample).

**Other sample sets:**
- samples-fine: PHerc0343P 2.215 um tiles.
- samples-dls: PHercParis2Fr47 DLS fragment at 3.24 / 6.48 / 8.64 um, with IR and published labels (a fragment, not a Grand-Prize scroll).

**Other files:**
- /vesuvius/ultra/upstream: the ps8_352500 backbone and g256_compassrope (2.6 GB).
- ink_3d_dino_guided embeddings: config only. The checkpoint is still to fetch.

## 6. Predictions to compare against (non-reserved, known text)

- **PHercParis4 2.4 um:** ink_3d_dino_guided v3-78k-fullsup and gambiarra student-v12A-25000, both on open data, plus our ink96-im1 (forrest/ink3d).
  - **Correction (2026-12-11):** Paris4 is Scroll 1 and has a real 7.91 um scan, 20230205180739 (54 keV, u8 zarr, 14376 x 7888 x 8096:
    dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/volumes_zarr_standardized/54keV_7.91um_Scroll1A.zarr). Not on the 2027
    Grand Prize list (`build/reserved -r`: ok, the whole volume; data/reserved.tsv has no PHercParis4 row). All 8 Paris4 label
    segments carry a mesh on it (`mesh/*-on-20230205180739-7.91um.tifxyz`) beside their 2D labels. It is the 2023 DLS scan and
    poorer than the ESRF ones (user): an extra SSL / augmentation view and harness domain only. Paris 4 training inputs are the ESRF
    2.4 um (and 1.1 um) scans downscaled to 9.362 um with the M1 degradation model; labels via the meshes on the 2.4 um volume.
  - **Fragments 5 (PHerc1667Cr1Fr3) and 6 (PHerc51Cr4Fr8):** DLS scans only (3.24 um and 7.91 um; dl.ash2txt.org/fragments/Frag5,
    Frag6), IR ink (inklabels.png) on the 3.24 um surface map (working/*3.24um/surface_processing/result.ppm), 3.24 -> 7.91 affines in
    transforms/. Validation only.
- **PHerc0139, 1667, 0814, 0009B, 0500P2:** published segments with 2D labels, plus our ink96-im1 renders (forrest/ink3d/.../renders).
- **Holdout used by ink96-im1:** PHerc0139 w039 and a Paris4 region (F1 0.45 and 0.68). We keep them as mega's validation regions.

## 7. Public ink-label sources for M4 and later (coordinator's survey, 2026-12-11; each to verify before use)

Use: per-source supervision with per-source weights and samplers (plan step 4); fragments 5-6 and the official ink9um validation
masks are validation only. Warnings (scrollprize): pseudo-labels drift off the surface and across layers, recto lines are offset in
places, ink9um seam regions were masked in an earlier upload (re-uploaded 2026-08-18).

| # | source | what | status |
|---|---|---|---|
| 1 | HF bucket scrollprize/datasets `ink/` (README scrollprize.org/data/datasets/ink-labels-README.md) | binary ink masks on surface volumes, folders phercparis4, 0009b, 0139, 0500p2, 1667, 814, 841, man5 (manual), unused; ~804 GB, 2.38M files; hand strokes refined by pseudo-labelling; likely the labels behind ink_3d_dino_guided | README read; the bucket's file listing not yet reached (the HF dataset scrollprize/ink-labels is 401 anonymous, 404 with our token) |
| 2 | Paris 4 human 3D labels | gambiarra scribbles (paris4_ink_scribbles.vc3d.json, 2,929 ink / 6,698 no-ink at 4.8 um); dl.ash2txt other/dev/volumetric_ink (4 Paris 4 segments, inklabels + 2D/3D vol labels); community-uploads/bruniss/labels/ink/s1/masked_labels (12,982 3D tiles, voxel size unverified) | to verify |
| 3 | cross-scroll eval (validation only) | official ink9um validation masks 0139 w016, 0814 46527, 1667 w029 (Nieuwlaar/ink9um-dense-native, scrollprize/ink_9um); bruniss train_ink_eval (100 tiles, 2 um) | to add to the harness |
| 4 | 0139 at 9.36 um native (113 keV) | manual native label sets; dense pseudo-labels (biased to the 78 keV teacher) | to verify |
| 5 | hard cases | bruniss crackle-annotated (49); ink_train_patches (auto-grown, 1667 / 172) | to verify |
| 6 | sheet prior (not ink) | Scroll1 volumetric-instance-labels (harmonized) | for the sheet head |

Never for training: our ink96 prediction volumes on dl.ash2txt of reserved scrolls (0358, 0800, 0813, 0826, 1203, 1447, 1545), and any
higher-resolution scan of a Grand-Prize scroll or data derived from it (the rule's text), beyond the SSL regions `build/reserved`
allows. Paris 4's current labels (/vesuvius/ultra/labels/ink-segments/PHercParis4, 8 segments with meshes on the 2.4 um scan) are in use.

## 8. Fragments with IR (for the IR-as-dense-target labels, M4) (2026-12-11, dl.ash2txt.org/fragments)

The rule for using them: 5 and 6 stay held out; 0500P2 is ink9um validation and stays out; every box goes through `build/reserved`.

| Fragment | CT on dl.ash2txt | IR | Already on the CT surface canvas? | Use |
|---|---|---|---|---|
| Frag1 PHercParis2Fr47 | DLS 3.24 um, 54 + 88 keV (zarr) | ir.png 8181 x 6330 u8 grey, plus raw 1000 nm reference tif (working/reference) | yes: working/54keV_exposed_surface has result.ppm, ir.png, inklabels.png, mask.png, alignment.psd | train (first end-to-end) |
| Frag2 PHercParis2Fr143 | DLS 3.24 um, 54 + 88 keV | ir.png + two 1000 nm reference tifs | yes (same layout) | train |
| Frag3 PHercParis1Fr34 | DLS 3.24 um, 54 + 88 keV | ir.png + 1000 nm reference tif | yes (same layout) | train |
| Frag4 PHercParis1Fr39 | DLS 3.24 um, 54 + 88 keV | 1000 nm reference tif only; inklabels + mask on a surface volume, no result.ppm | no: register the IR (fragir reg2d) | train, after registration |
| Frag5 PHerc1667Cr1Fr3 | DLS 3.24 + 7.91 um | ir.png on the 3.24 um surface | yes | validation only |
| Frag6 PHerc51Cr4Fr8 | DLS 3.24 + 7.91 um | ir.png on the 3.24 um surface | yes | validation only |
| PHerc0343P | ESRF 2.215 um + 4.32 um (TA) | 17-band multispectral (420 nm to 1050 nm; IR bands 700, 730, 780, 850, 940, 1050 x2) jpgs, ~17 MB each, plus PSC tif; front-surface path 2um_front_surface | no: ufsm2 fragir registered the published label canvas, residual p50 12.8 um / p90 27.7 um | train candidate |
| PHerc0500P2 | ESRF 2.215 um + 4.317 um | 17-band multispectral | no | out (ink9um validation) |
| PHerc0009B | 4.32 um TA | 17-band multispectral | no | out (no papyrus contrast in ultra; not a Grand Prize scroll: the prize page and reserved.tsv list the same 13 without it, checked 2026-12-20) |

Prior work (read only, never modify: /vesuvius is scroll data): /vesuvius/ufsm/ufsm2/fragir (registration of label canvases
to CT: faces.py, reg2d.py, warp_label.py, render_mesh.py, verify.py, regmap.py) and /vesuvius/ultra/fragir (*.fill: binary labels
projected into a band below the papyrus face). To be ported to mega/tools/fragir.

## Sheet tracers of the atlas-mini-h shape (test and scoring only, never training data)
- vincentl065/prism (DINOvol + a decoder, trained on SS3D blocks + ATLAS-15k) and vincentl065/ss3d-zero (SS3D blocks only), CC BY-NC 4.0; Qualzz20/atlas-mini-h, MIT.
- One runner for the three: tools/atlasextract.py makes the checkpoint, `mega atlas` runs it over a zarr's chunks (sheet band, normals; no turns).
- Checked on one 128^3 crop on the CPU against PyTorch (tools/atlasref.py, `mega atlasref`): band within 4.5e-5 (prism) and 4.8e-5 (ss3d-zero), normals |cos| >= .9998.
