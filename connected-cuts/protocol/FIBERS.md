# Traced fibers near the compared surfaces

Dec 29 UTC. This exploratory test was designed after seeing the cut results and part of the flattening tests. At design time we had inspected public file and coordinate metadata, counts, line statistics and the registration landmarks. We had not compared any candidate cut with these fibers. No curve in this directory was used to tune the reported cut profiles.

## Inputs

Use the 56 winding-range exports on PHercParis4 specified in [the order experiment](ORDER.md). Compare the 31 benchmark cases and 25 additional cases separately. The latter use the simple greedy comparator and, when available, the frozen upstream operator. Keep the existing inputs, including any upstream displacements of benchmark coordinates. Do not substitute a different scan for a missing reference.

Use all 645 JSON files under `PHercParis4/representations/spiral/20260411134726-spiral-dataset-20261019084150/eval_fibers/` in the public Vesuvius Challenge bucket. See the [curated data description](https://scrollprize.org/data_datasets). Use only the XYZ points of the traced polylines. These are VC3D traces with interpolated or optimized steps. They are not 3 million independent human labels. They can have errors, can overlap and may have influenced other processing. Compare the subset with an explicit level-zero coordinate-space tag separately. Other traces in the same collection are treated as level zero in this study. Report any coordinate-format or support discrepancies.

The grid and curves refer to different CT scans. Use the public 3 by 4 mapping under `PHercParis4/transforms/20260411134726-to-20230205180739-r1/fit/transform.json`. Check its direction against the released landmarks. Invert it to place grid vertices in the higher-resolution space, at 2.4 micrometers per voxel. The two resolutions do not necessarily have matching UV grids. Do not use a direct row-column transfer between scans.

## Fixed assignments before flattening

For each point and input, find the nearest eligible quad under each of the two global diagonal choices independently. Use exact point-to-triangle distance in floating point on the original input, before cuts. For numerical ties prefer the lower row-major quad index. Require both distances to be at most 40 micrometers. Repeat at 20 and 80 micrometers. A point is supported after a change of mask only if both original assignments survive. Reassignment to a nearby layer is not allowed.

A **supported step** between consecutive trace points requires both endpoints to pass and for the two assigned quads under each diagonal to have row and column differences at most one. This tests local continuity in the parameter grid and allows corner adjacency. Discard zero-length steps and gaps longer than 12 native voxels in the high-resolution CT. Use the physical length along the trace. A step counts once across all overlapping exports of a given group if any one export supports it. Also give paired per-export contrasts and identify losses. Report the longest uninterrupted run **in a single export** per trace. Do not join runs across unrelated grids. Sensitivity checks at both other distances use the same masks and steps.

Compare the raw cuts, the three-step cleaned cuts, and the same Strip cut applied after original-boundary cleanup. Include the stricter contact variant separately. The reference and candidates see identical assigned points. Connected Cuts only uses geometry to choose the masks. A separate comparison on freshly resampled grids, if run, must find new assignments and be reported separately.

These are proximity and continuity checks. Their denominator is a collection of traced curves. Neither the length of unique papyrus nor correctness of winding assignment, ink signal, successful reading, user adoption or independent biological validation follows from them. Registration residuals can be comparable to a threshold, and even small distances can occur on the wrong side of a sheet.
