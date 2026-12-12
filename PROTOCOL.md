# Validation plan for tracing a single fiber between two clicks

Plan dated 2026-12-13, before fitting to CT or calculating any test scores.
Source data are the July 2025 Vesuvius Challenge fiber-skeletons release,
including EduceLab-Scrolls. See the data terms and citation in README.md.

The aim is to let an annotator follow one fiber with fewer intermediate
points, using just a CPU and the raw scan. The question is whether two
coordinates placed on the same fiber are enough to recover its course.
Finding endpoint pairs, identifying a winding and reading ink are out of scope.

## Separation of development and evaluation

Use the scan origin (ZYX) and side length from each file name, including the
s1a to s1 name mapping. Use development cubes only for tuning and training.
A preliminary geometry-only calculation already used annotations from four
of those blocks. Only file inventories, coordinate ranges and extents have
been inspected for the test set. No crop or tree is split across sets.

| Development | Test |
|---|---|
| s1_10997_02997_02997_256 | s1_00997_02497_02997_256 |
| s1_08997_02997_02497_256 | s1_00497_01497_03997_256 |
| s1_00497_02497_02997_256 | s5_03997_01497_03997_256 |
| s5_06994_00994_04994_512 | s5_07994_01994_05494_512 |
| s5_07997_02997_05497_256 | s5_06494_01994_03994_512 |
| s5_14997_01497_01497_256 | |

This is held-out regional evaluation on two known scrolls. It cannot
establish generalization to new scrolls, scanners or resolutions.

## Cases

- Read original NML edges. Use only trees forming one connected, unbranched
  path. Discard repeated adjacent positions. Follow connectivity, not XML order.
- Keep the longest contiguous run of annotated vertices inside the cube
  with a 4-voxel margin. A line between two such points stays inside the box.
- Use one central 64-voxel arc per eligible tree, with at least 12 voxels
  of annotated context on each side. Repeat the analysis for 128-voxel arcs
  as a harder secondary condition. Interpolate the annotations linearly.
- The tested two-click algorithm sees the CT and only two coordinates. It
  cannot see the arc length, manual tangents, labels or masked points.
  Skip coincident endpoints (chord shorter than 1 voxel), reporting exclusions.
- Report every eligible case, including any fallback. The two-click workflow
  assumes valid endpoint correspondence. Do not equate geometric deviation
  with evidence of a physical sheet switch.

## Comparisons and outcomes

Compare against a straight chord, cubic Hermite interpolation given extra
outer anchor information (two 12-voxel secants), and a CT-aware reference.
Where feasible, include an SD2 / Trace2CP transfer comparison with explicit
configuration and caveats. Do not treat a straight line as the official tracer.

For each tree, resample the estimate and reference at uniform arc fractions
and report the mean Euclidean distance across interior samples, in voxels.
The primary comparison is the average of these errors at 64 voxels, pooled
per tree. Also report the mean giving each cube equal weight and per-cube
scores. Include upper-tail errors, the count above a 4-voxel mean error,
and a symmetric closest-curve metric as secondary diagnostics. Four voxels
is an operating threshold chosen for this study, not an official criterion.
Cases in a cube are dependent. Publish descriptive comparisons and paired
wins and losses. Report limitations, failure cases and timing with the
machine configuration. No blind claims based on results used for tuning.
