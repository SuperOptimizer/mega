# The entry, and what is left to do (December 22, 2026)

Our entry for the Vesuvius Challenge 3D Ink Detection Prize, due January 10, 2027, 11:59 PM Pacific. How to run it is in README.md, what the
nets were trained on in prize-data.md, the scans and reserved regions in inventory.md. Older plans: plan-mega2.md, plan-m1.md.

## What it does

`sheetink.sh` takes a scan of 7 to 10 um and an umbilicus, and writes the ink as a 3D volume on the scan's grid. It works on one crop of at most
2.5 mm a side at a time (264 voxels at 9.362 um, 288 at 8.64), and uses nothing from outside the crop but the umbilicus:

1. **Sheets.** The winding surface model v3 (the Vesuvius Challenge team's) reads the crop; its phase and the CT give the papyrus sheets in it.
2. **Flattening.** Each sheet is sampled as 17 layers along its normal, and turned where its fibres stand 30 degrees or more off the axes.
3. **Ink.** reader-v4 (a public 2D ink reader) reads each flattened sheet.
4. **Back to 3D.** That ink is written round the sheet's inner face, 4 voxels each way, never past half way to the next sheet.
5. **Blending.** Overlapping crops meet in a weighted mean, and nowhere else.

One setting serves every scroll. Only the crop's size follows from the voxel size. Both nets run in 8 bits.

## What the prize asks for

From https://scrollprize.org/prizes#3d-ink-detection-prize, read December 22, 2026:

- One crop of at most 2.5 mm as input. An umbilicus and simple blending are the two exceptions.
- The same method, weights and settings on every scroll.
- No training on the highest-z third of the 13 Grand Prize volumes, or on another scan of the same places. Running a model there is allowed.
- Handed in: code, weights, a script for a whole volume or a z range, instructions, a short write-up, and every training region with coordinates.
- Code, weights and training data public under an open licence by the deadline; CC BY-NC 4.0 is fine.
- **The organisers run the script on the reserved thirds and look for text.** We need not run it there, nor point at letters.
- The bar: legible text in at least 5 of the regions, at least ten consecutive letters in each, on one line or across two consecutive ones.

So the script has to work, unattended, on a machine that is not ours, and in a time they can afford. The 13 thirds hold about 326,000 occupied crops:
at the 1.8 to 1.9 s a crop below, some 163 to 174 hours on one RTX 5060 Ti. That is worked out from one short test, not timed. Parts of a scan can run on
several cards (`--slab I/N`, or z ranges).

Measured on two rented RTX 5060 Ti, the start included, crops of 264 voxels:

| CT read from | Crops | 8 bits (the entry) | 16 bits (`FAST=0`) |
|---|---|---|---|
| a local copy | 320 | 1.5 and 1.6 s a crop | 2.0 and 2.1 s |
| the public bucket | 64 | 1.8 and 1.9 s | not measured |

## What stands behind it

- **reader-v4 is the reader.** On PHerc1447 (w058 and w060) .398 of the hand-labelled centre lines are shown at the level where 3% of blank papyrus
  is falsely marked.
- **It also marks some papyrus when the layers are read back to front, where nothing should show:** .182 on the same surfaces at its right-order level.
- **The mean of three readers (`READERS=3`) is not the entry.** It showed more ink (.503) but failed the back-to-front control on both scrolls.
- **A run repeats.** One crop of PHerc0139 gave the same bytes on three RTX 5060 Ti, run after run, whichever of two nwc revisions ran it and with its
  tuning on or off. 64 crops killed three times, or split in two, gave a whole run's bytes.
- **8 against 16 bits, one card, the whole chain:** the ink's AUC moves by -.001 and +.004 on two patches of PHerc. Paris 4 and by .000 on fragment 6; we
  allow .003 of loss. The 95% ranges reach about .010 or more to either side, so a loss of that size is not ruled out. reader-v4 was trained on Paris 4: this
  compares two settings, not the entry's quality.
- **CPU against GPU:** close, not equal. On that crop both find the same 19 sheets, and the ink within them correlates .989. Why it is not closer is not known.
- **WSM v3 was chosen by us, not by a test it passed** (README.md, "The sheet finder").
- **Not validated:** ink read in folds, and turned papyrus on any scroll but PHerc0358.

## Under way

- **A net taught to copy the mean of the three readers.** It would take reader-v4's place at the same speed. It does so only if it passes rules written
  before its scores, the back-to-front control among them. Its weights and training data would be CC BY-NC 4.0, with credit to Studio
  (Priyank Aranke). If it is not ready and passed by January 3, reader-v4 is the entry.

## Left to do

- [x] Build from fresh public clones by README's commands, and one crop read there on the CPU
- [x] State how far a CPU run, an 8-bit and a 16-bit GPU run may differ
- [x] The same on a rented GPU that is not ours (its host's driver was already set up)
- [ ] The net fixed (by January 4)
- [ ] The list of training regions for the net that ships
- [ ] Revisions of nwc, microc and their parts pinned in the entry's tag
- [x] Licence files in sassy, microbuild and microlibc (MIT)
- [ ] The write-up
- [x] Development scripts with our own machines' folders taken out of tools/
