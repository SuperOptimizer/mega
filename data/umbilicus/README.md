# Umbilicus files

`sheetink.sh ZARR OUTDIR -` takes the file here whose scroll the scan's name holds. One point a line: z y x in level-0 voxels of the
challenge's volume, linear between points, flat beyond the ends. The umbilicus only says which face of a sheet is the inner one.

- **PHerc0191, 0257, 0268, 1218, 1447, 1545**: ours; the challenge publishes none for them (2026-12-21).
- **PHerc0211**: the challenge's (`PHerc0211-20250821151803-umbilicus-20260808112626.json`) with the points between z 11,400 and 17,400
  replaced. There the published line jumps about 1,800 voxels in x between z 15752 and 16911, and its points at z 16052 and 16066
  disagree by about 1,700.
- **PHerc0125, 0358, 0800, 0813, 0826, 1203**: use the challenge's own files.

How they were placed (`tools/umbilicus/`): from the CT alone, over the whole height, one level-2 plane every 512 slices. **No ink and no
model output was looked at, in the top thirds or elsewhere, and nothing was tuned on those thirds.** On a plane, `deep.py` counts the
sheets from the scroll's edge to every point (a path along a sheet is nearly free, one across is not); the centre is the deepest place.
`path.py` finds the line that stays deep and moves little from plane to plane. Planes where the scroll is broken open, or where the turns
are plain to see and the line misses them, were set by eye (named in each file; `final.py`).

How far to trust them (`agree.py`): over the scroll's planes, the share of papyrus whose inner side, by the sheet count, is the side
the umbilicus lies on.

| scroll | published | here | best single point a plane |
|---|---|---|---|
| 0191 | | .963 | .977 |
| 0211 | .953 | .963 | .973 |
| 0257 | | .931 | .973 |
| 0268 | | .884 | .951 |
| 1218 | | .940 | .964 |
| 1447 | | .948 | .972 |
| 1545 | | .948 | .969 |

The same count placed the points and scores them, so this is a check of consistency, not of truth. It also takes a broken edge for the
outside, so it is wrong on broken planes, where the points set by eye score worse (0268's ends give its low mean). On the seven scrolls
with a published file the unedited line scores higher on six (0826: .934 against .943); the two lie about 40 to 200 voxels apart where
the turns are regular and 500 to 1,300 where the scroll is crushed and has no one centre.
