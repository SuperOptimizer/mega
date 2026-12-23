# mega

Our entry for the Vesuvius Challenge 3D Ink Detection Prize: ink detected directly in the ~9 um CT volume, one crop (at most 2.5 mm a
side) at a time, without segmentation. Built in C23 by microc's `mcc`, on [nwc](https://github.com/SuperOptimizer/nwc), our
trace + JIT neural-net compiler (pinned as the `third_party/nwc` submodule).

- docs/plan.md: what the entry is, what was checked, what is left (deadline 2027-01-10 23:59 PT); plan-mega2.md, plan-m1.md: older plans
- docs/inventory.md: scans, registrations, models, labels and their provenance against the reserved regions
- synscroll/: synthetic scrolls with exact labels (sheet, turn, place in the sheet), for sheet finding and unrolling; its README has the known flaws
- data/reserved.tsv + tools/reserved.c: the prize's reserved regions and the checker every training box goes through

## Build

    git submodule update --init
    make MCC=~/.local/mcc-<rev>/mcc          # build/reserved
    make nwc MCC=...                         # third_party/nwc/build/libnwc.a
    make test

From nothing, on x86-64 Linux with an NVIDIA driver, git, make, cc, curl, tar and bzip2 (two minutes on 8 cores, 0.5 GB):

    git clone --recurse-submodules https://github.com/SuperOptimizer/mega
    git clone https://github.com/SuperOptimizer/microc && cd microc && git checkout 6e8ffa9   # the mcc third_party/nwc/README.md names
    sh libc/ext/fetch.sh && make -j8 && make -j8 x64 && make -j8 cuda && make desk-install DEST=$HOME/.local/mcc
    cd ../mega && make -j8 && ./getmodels.sh                                                  # the nets, 1.3 GB: python3 with torch, zstd

### Windows

mega builds and runs as a native Windows program, without WSL or another compiler. Tested 2026-12-23 on Windows 11 with an RTX 5080 Laptop
(mcc fa528d2, nwc 65eabbf). In Git Bash:

    M=C:/path/to/mcc                                    # an install of microc's rootfs/mkwininstall.sh: mcc.exe, microbuild.exe, bin/ (our tools)
    export NWC_MCC=$M/mcc.exe NWC_CACHE=C:/path/to/cache NWC_TUNE=0 NWC_SEARCH=0 PATH="$PATH:/c/path/to/mcc/bin"   # (bin: zstd)
    $M/mcc.exe make MCC=$M/mcc.exe -j16                 # out/mega.exe, out/uw.exe, out/reserved.exe, out/synscroll.exe (out: the file BUILD is in build's way)
    $M/mcc.exe make MCC=$M/mcc.exe test testwsmlist teststream testsheetink testsynscroll      # PYTHON=python.exe with numpy, scipy for the last
    PYTHON=C:/path/to/venv/Scripts/python.exe sh getmodels.sh                                  # a Python with torch, once
    sh sheetink.sh ZARR_OR_URL OUTDIR UMBILICUS Z0 Z1   # as on Linux

- All five tests pass there. `mega wsmref` with WSM v3 (`nonzero`) in f32 on the GPU: every output within 1e-4 relative rms of villa's PyTorch model on two tiles.
- 64 crops of PHerc1447 (z 9600 to 9728) from the public bucket with WSM v3 and reader-v4: 132 s with the download, 84 s from a local copy, with the same
  bytes (the bucket's lossless array against the copy; its plain array was compared on one crop, also the same). That is 1.4 s for each of the 58 crops that hold papyrus (`FAST=0`: 1.9 s). Other programs shared the CPU.
- `mega wsm` with WSM v3, untuned: 0.23 s a tile in 16 bits, 0.16 s in 8 (`NWC_PREC_SET=data/prec-wsm-fp8.set`), after a start of 3 to 4 s.
- Not tried there: training and the tools in Python.

## Ink over a scan (`mega infer --stream`)

    build/mega infer CKPT ZARR_OR_URL OUTDIR --stream                    # the whole scan
    build/mega infer CKPT ZARR_OR_URL OUTDIR --stream --z 0 6400         # a z-range (rounded outwards to 128)
    build/mega infer CKPT ZARR_OR_URL OUTDIR --stream --slab 0/2         # the first of two parts, one a GPU; no seam between them

    build/mega infer CKPT COPY OUTDIR --stream --source URL              # a local copy, first checked against the bucket's list of chunks

A chunk missing from a local copy reads as "no papyrus": --source refuses a copy that lacks one or has one of another size.
ZARR is a local array directory or the http(s) URL of one level (`.../scan.zarr/0`). The same command goes on after an interruption.
`OUTDIR/ink.zarr` holds the ink probability (u8, 255 = certain) aligned with the scan; `windows.u8` and `coverage.u8` say where the
net ran and where there was no papyrus to read; `infer.json` and `run-*.json` record the settings and the run. src/stream.c has the
details. `make teststream` checks it on the CPU (about 4 minutes).

## Ink from the sheets of each crop (`sheetink.sh`, `mega sheetink`)

    MODELS=dir ./sheetink.sh ZARR_OR_URL OUTDIR Y,X                      # a whole scan; Y,X or a file of points: the umbilicus
    MODELS=dir ./sheetink.sh ZARR_OR_URL OUTDIR umbilicus.json 5120 6144 # a z range
    READER=net.pth ./sheetink.sh ...                                     # another ink reader of reader-v4's shape, from MODELS or a path

The ink reader will be our own net, now in training; until then reader-v4. data/reader.txt names the
one that runs by default: its file, sha256 and address, for `sheetink.sh` and `getmodels.sh` alike.

Each crop of at most 2.5 mm is worked on alone: the winding surface model (WSM v3; `WSM=2`: v2) on its corners, the papyrus sheets its phase and the CT show, a 2D ink reader
on each sheet flattened, and that ink put back round the sheet's inner face (`--ink 4,4`: from 4 voxels into the sheet to 4
past the face, toward the umbilicus; nowhere further than half way to the next sheet found in the crop, `--cap 0` lifts that). Crops meet only in a
weighted mean. Where two crops hold the very same 192^3 WSM tile (close spacings such as `--step` 72 with crops of 264, not the usual
168 or 192) it is computed once: the net's input is that tile's own voxels, so its output is the same whichever crop asks, and no crop
sees anything of its neighbour. `make testsheetink` checks both, a crop alone and one reusing its neighbour's tiles: other voxels
everywhere outside a crop leave its ink as it was. The program reads, resumes and splits as `mega infer --stream` does. `OUTDIR/ink.zarr`: 0 not predicted, v = 1 + 254 p
otherwise, p the reader's probability, not rescaled. Both nets run in 8 bits (`FAST=0`: 16) and are
no worse so against hand labels or the full-context reading. `make testsheetink` (CPU, 14 minutes on 8 busy cores).

On two rented RTX 5060 Ti, the start included, crops of 264 voxels: 1.5 and 1.6 s a crop from a local copy (320 crops; 16 bits 2.0 and 2.1 s), 1.8 and 1.9 s
from the public bucket (64 crops). A whole scan's time is worked out from these, not timed: docs/plan.md.

**Several processes on one scan:** `--slab I/N` (I from 0) or a z range each; ranges have to meet at multiples of 128. On one machine they may share OUTDIR, also
at the same time, and the same command finishes what was stopped: tested, the bytes of a whole run. Several machines on one shared folder were not tested: give each its
own OUTDIR and copy the `ink.zarr` folders together (no chunk is in two of them).

**The sheet finder** is WSM v3 (huggingface scrollprize/winding_surface_model_v3) since December 21, 2026, chosen by us and not by a test it passed: on
PHerc0358, both without turning, it keeps .407 of the labelled ink against v2's .396 (we had asked for .02 more) and covers a little more of
it (.90 against .84 on the hardest surface); on PHerc1447 w058 hand-label AUC is .784 against .791. Its page has no licence and no model card, and this
repository holds no weights. Its input is standardised over the nonzero voxels, as the checkpoint itself says; `WSM=2 ./sheetink.sh`
(and `./getmodels.sh`) goes back to v2.

**Folds.** Where a crop's sheets run in several directions, they are found over up to four planes, each with the part of the crop that lies
along it (`--split 1`, the default; `--split 0` drops such a crop whole, as before). On 168 slices of PHerc0211 that covers 97.1% of the
papyrus instead of 92.9%, with no harm on two segments below the reserved thirds. What it does not show: ink read in folds is not
validated, and about 1 folded plane in 7 may be read from the wrong side (the umbilicus was right on 85% of 46 checked in PHerc0358).

**Turned papyrus.** The reader reads letters turned by some 45 degrees badly, and a crop's sheets stand with z up whichever way the papyrus
lies. Where the fibres, measured on the crop's own CT, stand 30 degrees or more off the axes, the reader sees the sheets turned to them, on a
384 px tile instead of 288, and its ink is turned back (`--turn 0`: never; `--turn-from DEG,STRENGTH`: other limits). On PHerc0358 this kept,
measured with WSM v2, .485 of the labelled ink instead of .398 (mean of three surfaces); no crop of the PHerc1447 and PHerc0211 segments we test on is turned. What it
does not show: the limits were chosen on PHerc0358 itself, whose labels were drawn from models' maps, and no other tilted scroll was tested.

**Three readers (`READERS=3`): an option, off, and not our entry.** It puts the mean of the ranks of reader-v4, reader-v3 and Studio in reader-v4's
place. In the right layer order it shows more ink where 3% of blank papyrus is falsely marked: .503 against .398 of the hand-labelled centre lines on
PHerc1447 (w058 and w060). But read with the layers back to front, where there should be nothing, it draws more false ink than reader-v4, beyond the
limits set beforehand, on both scrolls checked: on PHerc1447 +.047 (limit +.010), on PHerc0211 +.083 of the blank papyrus (limit +.03). So part of what
it adds may not be ink. Its output is no probability, and it takes some 22 s more a crop. Studio is by Priyank Aranke, CC BY-NC 4.0, and so is what this
option writes (docs/prize-data.md).

The umbilicus says which face of a sheet is the inner one, nothing else. Its file is the challenge's own
(`SCROLL/representations/umbilicus/*.json` in the open-data bucket: `control_points`, each an x, y, z), or, made by hand, a text file of
one point a line:

    # z y x: the middle of the innermost turn, in the voxels of the level that is read (level 0)
    9600 5210 5900
    10100 5180 5940

A point every 500 slices or so, closer where the centre moves; linear between points, flat beyond the first and the last. A point outside
the scan is refused, one that stands far off both its neighbours is warned of. `-` takes our file for the scroll (`data/umbilicus/`: the six
Grand Prize scrolls the challenge publishes none for, and PHerc0211 corrected; placed from the CT alone).

## Reserved-region check

    echo "PHerc0139 20250728140407 15000 0 0 15256 256 256" | build/reserved -      # ok
    build/reserved -l logs/boxes.tsv boxes.txt                                     # the prize's rule, every box logged
    build/reserved -s boxes.txt                                                     # strict: no Grand-Prize scroll at all

Boxes are `SCROLL SCAN Z0 Y0 X0 Z1 Y1 X1` in level-0 voxels of that scan (half-open); derived volumes give their source scan's
coordinates. Default is the prize's rule, mega's policy since 2026-12-11: a Grand-Prize volume's top third and every other scan of
those scrolls are never read; their lower two-thirds may be (self-supervised training). Exit 1 when any box is reserved.

## License

Code: MIT (LICENSE). Weights, ink volumes and training data derived from Vesuvius Challenge CT: CC BY-NC 4.0.
