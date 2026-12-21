# tools/unroll: physical unrolling

Two tracks: (1) flatten a stack of traced sheets jointly; (2) solve one winding coordinate S (phi) for a scan box, map it onto a
perfect spiral and unroll it. Python (numpy, scipy; pypardiso, libigl, pyamg for track 1). Volumes are read and warped by nwc's
`examples/volwarp` (`VOLWARP=` its path). Each script's docstring gives its arguments. Track 1 also exists in nwc's scripts/unroll.

- **Track 1 (sheets):** jflat, jgs (joint ARAP), jrefine, jreg, jmetric, jdist, distmap, midmap, segsmooth; gaps, stackprep, diag, morph.
- **Tiles and sync:** p0332tiles.sh (WSM tiles in resumable ranges, on a rented instance), then `uw sync`, phslab (slabs of its phase),
  cutcheck (the branch cut and holonomy), defects, defview, phaseview, rayorder.
- **Fibres:** afvscore, ftrace (tracer), lattice, layerfield, fibrecheck, fview.
- **CT ridges:** ridgesheets (points, links), ridgegroup (sheets, no phase used), denserows (local rows, block holdout), groupstat,
  grouppsi, groupview.
- **Solve and render:** phisolve (IRLS / PCG on a polar grid), spiralmap, `volwarp map`, spview.
- **Judging:** switchlist, switchjudge, switchpanel. "Off its turn" there means psi more than half a turn from the sheet's median:
  on PHerc0332 that is gradual drift along the sheet, not a jump.
- **Retired:** polarstraight, synpolar, ribbon. Polar straightness failed validation (a perfect two-ridge spiral reads 4.9 vox, a
  correct published sheet scores as badly as a wrong phase); synpolar and ribbon are the tests that showed it.
- frag6layers, frag6trace: sheet count and sheet-by-sheet tracing under a fragment's surface.

- **Long range:** holdlong (drift of psi along a sheet against distance, inside wedges a phisolve HOLD fold had no CT rows in),
  driftwhy, fibresheet (ridge sheets checked against traced fibres). denserows' own holdout blocks are small and touch solved ones: they
  test local interpolation only.
- **Drift along fibres:** geodrift (how far, in voxels, phi's own sheet ends up from a traced fibre: **the score to use**), turncount (turns
  kept across the sheets), fibredrift and driftby (drift in the solve's own turns: a solve that flattens phi across the sheets scores well
  there for nothing, so never without turncount), driftshape (where the drift sits), trackstrip (the CT along random fibres: are the tracks
  right?).
- **Sheet directions:** ctnormals (structure tensor on phisolve's grid), normcheck (do they follow the fibres?); phisolve `NORM= WN= KT=`. A
  heavy WN flattens phi: noise in a direction costs less where S is flat.
- **Tile sync:** edgeshape (what the overlaps disagree by). For phisolve use `uw sync --circ --whole`: phisolve wraps the phase's steps, so the
  whole-turn jumps that `--circ` leaves do not reach it.
- **Tried, no gain in phisolve:** far rows (farrows, `FAR=`), a trust map (`PHW=`), weaker or capped steps across the sheets (`KR=`, `KC=`),
  rows holding the sync's turn count over 45 voxels (`KW=`: much worse, those counts are often wrong), one-turn rows between
  neighbouring ridges pooled along the sheets (ctcount, `CNT= WC=`: nothing at a low weight, more drift at a high one).
- `NAMG=1` builds the multigrid hierarchy once instead of twice: less setup, a few more iterations.
- **Whole scroll:** slabs.py (phisolve slab by slab, resumable, joined without a step in z), seams.py (do traced fibres cross the joints as well as they run inside a slab?),
  smap (a solve as the map of a perfect spiral), page (a flat 3-D page of a few turns, moved onto the sheet's inner face). Base: `uw sync --circ --whole`, CT directions `WN=12 KT=0.05`, no ridge
  rows (`SHEETS=`): on the test box they cost turns and drift.
  **Pinning alone is not enough:** free slabs settle on different turn counts where they overlap, and the pinned slab between them takes the difference as a slant (V fibres off by over 1/4 turn over 48
  voxels: 30.7% against 19.1% in a free slab; seams.py does not see it). Three sweeps of windows shifted by half a slab, each started from the current whole (phisolve `INIT= WARM=1 NIT=2 RTOL=2e-5`, `PIN=` at
  its ends), bring it to 19.6%, tested on three slabs. `slabs.py MODE=sweep` does them, but on 11 slabs
  they stall: 41% after two passes against 30% in free slabs there. Unsolved.
- **Empty gaps:** ctvoids; phisolve `VOID= KV= VC=`. Scaling down the sync's steps where they gain over a turn across a gap changes nothing; trusting them less in gaps is worse. A cap on S itself is untested.
- trust: a map of where a solve may slip. Does not work: AUC 0.6 against traced fibres, no better than the wrap spacing alone.
