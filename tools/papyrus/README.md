# papyrus: legibility metric, layout prior and Greek reader tools

These tools score how legible an ink render of the known Herculaneum passages is, and measure text layout as a
content-agnostic prior for surface refinement. Everything runs on CPU (numpy, scipy, Pillow, zarr; torch for the reader).
Data, models and the reference transcription are not in this repo. Set `PAPYRUS_ROOT` to the data directory (default
`./papyrus`) and `PAPYRUS_LABELS` to the PHercParis4 ink-label segments directory.

## Self-test
    python3 tools/papyrus/selftest.py

## Legibility (CER) on known passages
    python3 tools/papyrus/score.py MANIFEST [--readers DIR] [--lines OUT.tsv] [--json OUT.json] [--null RENDER:SCALE:Y0:X0:Y1:X1]
    python3 tools/papyrus/compare.py A.tsv B.tsv ...       # paired CER of render arms on common lines, 95% bootstrap CI

- MANIFEST lines are `SEG RENDER SCALE [Y0 X0]`: an ink-bright render (png/jpg/npy) of one PHerc.Paris.4 Grand-Prize segment.
  render px = (label level-0 px - (Y0, X0)) * SCALE. Level 0 is the open-data ink-label grid (nominal 2.4 um).
- Outputs:
  - CER: wildcard character error rate over the edition's visible letters. Illegible traces and lacunae absorb freely.
  - CERc: the same, certain letters only.
  - lineacc: share of lines at CER <= 0.25.
  - null: letters read on blank-papyrus strips; must stay about 0.
  - Letter F1 against the letter-shaped open-data labels. It rises with blur, so it is reported but not used for ranking.
- Each edition column is read by a reader fold that never saw it in training (4 folds by column).
- Decoding is greedy CTC without a language model, so the score measures visual evidence only.
- Nothing is written back into any render.

## Layout prior (content-agnostic)
    python3 tools/papyrus/layout.py INK.png --um UM_PER_PX [--json OUT] [--overlay OUT.png]

Columns, line polylines, and these measures:
- spacing (um), spacing_cv, converge_um_per_mm (lines converging across a column), max_gap_ratio (a jump)
- slope_sd_deg, straight_um, height_um, stroke_um
- line_contrast, and a `text` flag (>= 3 lines, cv < 0.25, contrast > 0.3)

Library use: `ink, valid = binarize(load(p)); lay = measure(detect(ink, valid, um), ink, um)`.

## Building the ground truth and the reader
| step | what it does |
|---|---|
| `edparse.py EDITION.txt OUT.json` | parses the edition's line-by-line Leiden text into tokens: certain, uncertain (underdot), trace, lost |
| `layout.py` + `gtbuild.py` | maps the layout lines of the open-data ink maps to edition lines, using `gt/colmap.tsv` (checked by eye) |
| `islands.py` | builds the word islands and letter components of the open-data ink labels |
| `dclp.py` | extracts DCLP (papyri.info, CC BY 3.0) to scriptio-continua lines; PHerc.Paris.4 itself (TM 989336) is excluded |
| `synth.py` | makes synthetic bookhand lines from the DCLP text |
| `charlm.py` | builds a Witten-Bell character n-gram LM |
| `reader.py pretrain` | trains the CRNN+CTC on synthetic lines only |
| `reader.py train --fold K --init PRE` | fine-tunes on real strips plus blank and speckle null strips |
| `degrade.py` | makes sanity arms: blur, noise, stroke dropout |

## Synthetic ink and photo corpus
- `lettermasks.py OUT.npz [SCROLL..]`: single traced letters from open-data letter-shaped ink labels of scrolls other than
  PHerc.Paris.4 (env PAPYRUS_LABELS_ROOT = the ink-segments directory).
- `letterclf.py train BANK.npz OUT.pt` / `apply OUT.pt LETTERS.npz OUT.npz`: letter-class guesses for traced masks.
- `compose.py LETTERS_CLS.npz OUTDIR [--n N] [--spell]`: true-scale multi-line letter-mask blocks at 2.4 and 9.362 um for the
  synthetic-ink painter (Paris 4 and harness items excluded).
- `apis.py OUTDIR [--want N]`: Greek papyrus photos from the University of Michigan Library APIS collection (public domain;
  attribute University of Michigan Library, APIS) over its IIIF API, rate-limited and resumable.
- `photoink.py META.jsonl OUTDIR`: px/mm from the photo's mm ruler, papyrus mask and ink map (100 um/px).
- `photolayout.py INKDIR`: layout.py statistics (line spacing, letter height, column width, ...) per photo with date and genre.
- `reader.py train --glyphs BANK.npz`: half the synthetic lines spelled with real glyph-bank crops (training columns only).
- `ddbtext.py IDP_DIR OUT.json`: DDbDP published texts of Michigan APIS papyri by processing number (line lists per part).
- `photoalign.py INKDIR TEXT.json OUT.json`: pairs detected photo lines with published lines (length DP).
- `photoreader.py PAIRS.json INKDIR OUTDIR`: photo-domain CTC reader on those pairs, held out by papyrus.
- `photofibre.py INKDIR`: fibre directions (structure tensor) vs writing direction per photo.

## Idealized pages (display)
- `tiera.py RENDER SEGDIR SURFACE OUT`: Tier A geometry clean - masks off-surface, sheet switches (mesh normal turns,
  depth jumps), cracks (air-dark surface CT) and ink outside the detected line layout; no content prior.
- `tierb.py train BLOCKS NULL OUT.pt` / `apply OUT.pt RENDER OUT.png`: Tier B denoiser trained on synthetic pairs (other
  scrolls' letter blocks through a forward model on real blank-papyrus render texture).
- `tierc.py RENDER COL OUT.png`: Tier C diplomatic render - the reader's own letters re-typeset from the glyph bank; a
  labelled reconstruction for display only, never training data.

## Reading-based score for 3D ink outputs
- `readscore.py MANIFEST [--null BOX]`: for renders of 3D ink predictions on a surface ("SEG RENDER SCALE Y0 X0").
  Paris 4 columns get the reference CER (score.py). Every render, including untranscribed ones such as frag6, gets
  reference-free legibility: layout quality/flags, line contrast, letters per line and per mm, reader confidence, the
  character LM's bits/char on the decode, and letters hallucinated between lines and in blank boxes. Evaluation only.
