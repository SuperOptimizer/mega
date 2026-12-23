# synscroll: synthetic scrolls with exact labels

One C program that rolls a sheet of papyrus into a scroll, presses, folds and damages it, and draws the CT picture a scan at about 9 µm would give.
Every voxel's place in the sheet is known, so the labels are exact where real scans have only partial traces.

**Good for:** training and measuring nets that find sheets, count turns or unroll. **Not shown yet:** that training on it helps on real scans.
**Not for ink:** there is none in it.

## Build and run

    make MCC=~/.local/mcc-<rev>/mcc build/synscroll
    sh synscroll/make.sh ordinary 1 OUT                  # 64 slices of 2048 x 2048; settings may follow, e.g. --nz 384 -j 8
    make testsynscroll                                   # CPU, 10 to 15 minutes; python3 with numpy and scipy

Same seed and settings, same bytes. The recipes are in `recipes.txt`:

| recipe | what it is | state |
|---|---|---|
| ordinary | nearly round, sheets with air between them | in use |
| packed | sheets pressed together, little air | in use |
| loose | pressed out of round, gentle bends | trial |
| folded | broad S-shaped bends of whole packs | trial |
| crushed | packed, pressed and folded | trial |

The three trial recipes are 2560 wide. They are made round, then carried through a map that keeps area, so no turn can close on itself.

## Labels

`ct.u8` is the picture. At half resolution, on every even voxel:

- `turn.i32`: the turn, counted outwards; it steps by one on a line straight left of the middle (row n / 2). `W.f32`: the same as a running number, also in the gaps.
- `u.f32`, `v.f32`, `depth.f32` (w; until 2026-12-23 `w.f32`, which a Windows directory takes for `W.f32`): the place in the sheet: length along it, height, and depth from the face towards the core (-.5) to the outer one (.5).
- `s.i32` the sheet, `hinge.f32` the distance to the nearest fold, `flags.u8` and `dmg.u8`: missing papyrus, contact with the neighbours, layers apart, damage.
  **Leave out `dmg` bit 32** (turns closer than a scan can show, false loops) and, for lengths, `flags` bit 128.
- `mid.f32`: the middle surface as points. `meta.txt`: settings and shares.
- Fibres: the half towards the core has its fibres along the wrap, the outer half up the scroll. `--fine Z,Y,X,S` draws a box at four times the resolution with
  single fibres, their ids and directions; its look was judged by eye only, on an early version.

The head of `synscroll.c` has every file and flag.

## Known flaws

- **The trial recipes (loose, folded, crushed) are not released.** With the old noise they failed the turn line check twice. With the mended noise nine new
  scrolls pass it (+0.2 points where 2.5 are allowed), and are in order and free of a grid pattern. But they fail one last limit: whether a turn's number is a multiple
  of three can be guessed from the grey 51.0 % of the time, where 50.6 is allowed (that check is not in this folder yet). Why is not known.
- In folded scrolls the packs in the bends are too thick (.44 to .67 of the bend's radius; .18 to .44 in most real sections), loose and folded hold too much
  air (.55 to .6; real .26 to .57), corners are too smooth, and the shape does not change with height unless `--nz` is large. Some seeds have a hollow middle (2 of 11 in an earlier trial, none of the last 9): look at them.
- **`--turnnoise 0` is the old noise**, with a pattern that came back every 17 rows and columns; no real scan has it. It is there only to make old blocks again. Labels are the same either way.
- What `turnline.py` cannot see: a shift by one voxel, or a brightness step of 4 %.

## Where the numbers come from

The settings were fitted by eye and by measured shares (sheet thickness, gaps, papyrus and air, grey levels, noise, fibre widths): ordinary to PHerc0332, packed to PHerc1218.
PHerc0139, PHerc0814, PHerc0841, PHerc0343P, PHerc0490A, PHerc0490B and PHerc0009B were used only to judge heights and outlines. Of these scrolls only PHerc1218 is on the
prize's list (`data/reserved.tsv`); what was read of it ends at z 15,232, below its reserved third (from 15,498). No scan data is in this folder.

## Credit

The idea of training on synthetic scrolls with exact geometry comes from vincentl065's work (synthetic-scrolls-3d, Synthetic-Slices). This is our own program,
written from scratch; it holds none of that code, data or model weights, and is under mega's MIT licence.
