# Downstream test using flatboi

This plan was written after examining the strip preprocessor and the fixed cut results, before running flatboi on real paired grids. A synthetic smoke test validated the command. The outputs under test are unchanged. This is a downstream conversion experiment, not a prediction test of a trained model.

## Fixed inputs

Use all 183 contact-bearing inputs whose source SHA-256 digests matched Windcheck v0.3.2 and all contact-bearing additional exports below the ordinary size limit. No cherry-picking based on numerical convergence. On the 183 compare the published excision to Connected Cuts Strip. On the additional set the comparator is the simple area-greedy solution. Keep these comparisons separate. The first group includes certain earlier displacement operations in the input. If the two cleanups yield identical XYZ planes, measure the export once and count it as a tie.

Treat one complete export as an input strip. The upstream routine is normally applied to concatenated spliced windings on the optional strip route. This protocol does not compare the default full-scroll lasagna method. Apply the actual upstream three-step erosion and largest connected component operation. Write the input coordinate planes with missing sites set to minus one, retain the source scales and give each derivative a fresh identifier.

## Execution and accounting

Use the Linux flatboi executable in [VC3D 583a11a](https://github.com/ScrollPrize/villa/releases/tag/vc3d-archive-latest-501806473) with 50 iterations of symmetric Dirichlet energy, 6.25 percent mesh density for SLIM, no inpainting and no early exit on tolerance. The [strip flags](https://github.com/ScrollPrize/villa/blob/583a11a/spiral-fitting/render_ink.py#L539-L546) supply these settings. Limit CPU threads for the test machine. Record the return code, times, energies and failures. Preserve failed cases in the totals. Each command runs in an isolated directory.

For paired successes, compare saved surface grids and measure quads with four valid corners and all six distances at most 60 voxels. Recompute area in the output coordinates using both diagonals. Also compare the number of vertices, the two-dimensional sampling counts and any new transverse contacts in this rasterized output. These surfaces have been resampled and do not inherit the coordinate or intersection guarantees of the excisions. Larger area alone could be distortion. Report diagnostics on both sides along with the paired differences. There is no reading or sheet identity claim.
