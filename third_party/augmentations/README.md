# augmentations

Scroll-CT augmentations in plain C23 (no dependencies beyond libc, libm and pthreads), shared by nwc and mega. Every random draw is a
pure function of the seed: the same seed gives the same bytes on any machine and any thread count.

Built by microc's `mcc` only:

    make MCC=~/.local/mcc-<rev>/mcc          # build/libaug.a (through microbuild when it is installed)
    make MCC=~/.local/mcc-<rev>/mcc test     # the CPU reference tests

## What is here
- `aug/crush.h`: the sheet-aware crush map: one smooth bijective pull (output voxel -> source voxel) that squashes the window in the
  sheet plane, bends and kinks the sheets along their normal, and collapses the gaps between sheets column by column from the source
  CT (papyrus keeps its thickness, voids shrink), so sheets pack and touch as in crushed scrolls. Exact inverse (`crush_push`),
  Jacobian, footprint.
- `aug/deform.h`: an elastic sine field composed with the crush map, about any centre and sheet normal.
- `aug/volume.h`: in-memory boxes through a deform. Every layer (CT trilinear, labels nearest) is read at the same pulled source
  coordinates, so CT and labels stay consistent; `aug_deform_src_box` gives the source box to load.

Coordinates are z y x voxels throughout. Normals of a pulled label map as `n_out ~ J^T n_src` (`deform_jacobian`).

Speed (one core of a desktop CPU, 192^3 output, CT + label): exact pulls 2.8 s, 0.7 s on 4 threads; `lat` 2 (pulls exact every
2 voxels, trilinear between) 0.6 s, 0.2 s on 4 threads, at a mean source error of ~0.3 voxels (up to several voxels inside
collapsed gaps, where the map compresses by up to 1 / j). Use `lat` 1 unless speed matters more.

## Pinning
The repo depends on nothing, so users pin it acyclically: nwc and mega carry a `deps.lock` row (`name url sha path`) and vendor
the tree at that path. A bump goes augmentations -> nwc -> mega.

## Origin
crush and deform are ufsm's `src/crush.c` / `src/deform.c` (SuperOptimizer/ufsm 53a5176), copied unchanged except for include
paths; ufsm's zarr tile-cache puller is replaced by `aug/volume.h`.
