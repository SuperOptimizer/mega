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
