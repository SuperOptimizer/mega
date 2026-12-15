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

A source whose provenance can't be shown to meet these is excluded until it can be.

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
| ATLAS-15k rev fabd0c5 | allowed only where 3DINK_PRIZE_ALLOWED is true | 12,868 of 14,678 patches; the CT around each patch is checked as well |
| Qualzz20/atlas-mini-h | not allowed (presumed) | trained on ATLAS-15k without the flag filter; its -3d-ink-prize variant exists for that reason |
| qual's AutomatedFiberVolumes (.afv) | excluded until shown clean | see below |
| Qualzz20/afv_fiber_9um(_v2), scrollprize/fiber_hz_vt | not used (user, 2026-12-15) | afv_v2 trained on 12 of the 13 GP scrolls, with no z restriction stated |
| scrollprize S3 fibre predictions | excluded until shown clean | the model behind them isn't documented |
| WSM v2 (scrollprize/winding_surface_model_v2) | **open question** | see below |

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

Until qual confirms that model's training regions avoid the reserved thirds, every .afv set is excluded. That
includes the ones on non-GP scrolls (Paris4, 0175A), because the teacher rule applies to them too.

PHerc0125_3mm_v2's own bounds (native z 9425–11985) are below PHerc0125's reserved start (13893). So its CT would
pass build/reserved; only the teacher question blocks it.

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

This needs the user's (or the organisers') ruling before any model we'd submit uses it.
