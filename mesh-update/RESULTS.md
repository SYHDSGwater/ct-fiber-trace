# What survives a surface update?

The [original Sheet Center study](../reconnect/RESULTS.md) concerns where a fitted surface samples the CT. The [second region](../sheet-coverage/RESULTS.md) tests its transfer within PHerc0332, the Oxford scroll. Here the question is narrower. If a location update is already available, **how much of it can we apply to an exported grid while preserving reviewed sites and limiting geometric changes?**

The baseline is the input FR20 surface. The proposal applies the original Band field. A checked output uses the rollback below and optional local separation. Both initializations and all the windows refer to **one scan**, 20251211183505. Repeated vertices and overlapping windows count again. No result in this note measures reading or a new area of unique papyrus.

[Run the code](REPRODUCE.md) · [Geometry tables](results/windows.json) · [Reference positions](results/matched_positions.json) · [New-window protocol](NEW_WINDOWS.md) · [Source credits](../reconnect/SOURCES.md)

## The geometric contract

A valid vertex keeps its grid address. Coordinates can change. A quad is eligible for the edge-length screen if all four corners are present and all six pairwise distances are at most 60 **native** voxels. With level 2 working coordinates the threshold is 15. We preserve the Boolean eligibility of every quad. The crossing check is deliberately broader. It tests the triangles on each diagonal convention separately, including triangles incident to missing corners where all three required positions exist. It also examines long cells outside the edge-length screen.

1. Screen the starting positions. Preserve operator locks. The optional motion cap first shortens proposed vectors. During rollback, mark intersections, new nonlocal neighbors and unacceptable changes of surface normals or triangle areas. Relative to the original triangle, the target angle is at most 60° and the area ratio must be in [0.25, 4]. A nonlocal proximity event joins sites more than three samples apart on the grid in Chebyshev distance, but at most 0.70 nominal steps apart in space.
2. Return flagged positions to the original and taper neighboring changes over eight grid samples. Restore the eligibility mask using [projected interpolation weights](edge_project.py). Check stored float32 values, including the requested motion limit. Limit the number of repeated interventions. Return the original if the rollback cannot meet its contract.
3. With `--repair`, try to separate remaining intersecting triangles by a local optimization on their vertices, respecting operator locks. The solver penalizes overlap and changes to local geometry. Additional motion is limited to one quarter of a grid step from the checked intermediate position. At the tested step this is one working voxel. Verify both tessellations, total movement, nonlocal neighbors, normal and area changes, exact locks and the original eligibility mask again. Failed proposals do not replace the checked intermediate result.
4. Export to a separate directory and verify the decoded grid. Read `report.json` for the effective policy. A failure to remove a pre-existing event is visible in the report. Optional repair is off unless requested.

Intersection counts are triangle-pair records summed across two tessellations. One physical issue can generate many records. Proximity counts are vertex pairs. Neither screen proves a globally embedded surface, sufficient intersheet separation, or correct winding identity.

## Window survey

The ordinary and new surveys each cover 24 chart positions evaluated at both initializations. Each window has 65 × 1,921 sites. The [new set](NEW_WINDOWS.md) uses disjoint height bands from the ordinary small-window survey, on the same already studied fields. Three other locations were selected to challenge the guard. Larger and joined grids are counted separately. [Reproduce the locations](survey.py).

**Uncapped** means no additional limit on the magnitude of the original Band proposal. It leaves the other checks in force. **Capped** uses a six-working-voxel limit from the original surface. Exact retention always uses equality with the **uncapped** proposed float32 triples, including positions with zero proposed change. Counts of retained sites and comparisons of actual motion are different quantities.

| Uncapped group | Grids | Exact proposed sites | Pooled | Lowest grid | Below 99% | Capped pooled |
|---|---:|---:|---:|---:|---:|---:|
| Regular | 48 | 5,941,773 / 5,993,520 | 99.137% | 93.049% | 9 | 97.394% |
| New | 48 | 5,958,403 / 5,993,520 | 99.414% | 94.557% | 6 | 97.979% |
| Targeted | 6 | 722,193 / 749,190 | 96.397% | 94.336% | 5 | 93.127% |
| Near, full height | 2 | 2,495,111 / 2,501,142 | 99.759% | 99.746% | 0 | 96.389% |
| Far, full height | 2 | 1,915,766 / 1,924,842 | 99.528% | 99.461% | 0 | 94.932% |
| Joined | 2 | 448,030 / 449,410 | 99.693% | 99.620% | 0 | 97.653% |

The four full-height grids exceeded their 99% engineering goal without a cap. The smaller grids have a wider range. A strong pooled measure can conceal a poor window. No full fallback occurred in the 108 uncapped and 108 corresponding capped trials. These rows use the default SciPy solver with `--repair` enabled.

| Uncapped group | Eligible quads in original and result | Proposal loses / adds | Proposal normals ≥90° | New close pairs proposed | Crossings at input → proposal → rollback → repaired |
|---|---:|---|---:|---:|---|
| Regular | 5,882,223 | 4,025 / 1,437 | 560 | 232 | 146 → 92 → 146 → 0 |
| New | 5,878,706 | 4,326 / 1,542 | 338 | 305 | 15 → 9 → 15 → 0 |
| Targeted | 734,364 | 867 / 295 | 64 | 0 | 0 → 0 → 0 → 0 |
| Near, full height | 2,484,996 | 3,039 / 676 | 0 | 0 | 0 → 0 → 0 → 0 |
| Far, full height | 1,915,661 | 1,386 / 510 | 48 | 0 | 4 → 6 → 4 → 0 |
| Joined | 440,453 | 674 / 109 | 0 | 1 | 0 → 0 → 0 → 0 |

Rolling back a proposed edit can bring back an old intersection. The local correction acted on two regular grids, three new grids and one full-height far grid in each mode. All other windows needed no further action after rollback. Across all 216 outputs we found zero changes to the eligibility mask, zero new close pairs, zero joint-screen intersection records and zero historical Villa transverse pairs in a separate check at native scale. The latter used the original historical predicate through a separate reader. The local screen still reported **4,269 and 4,537 existing close pairs** on the uncapped regular and new groups respectively. A close approach merits inspection even after a crossing is removed.

## At matched reference positions

An unchanged eligibility mask can move away from a known line. As a separate endpoint, hold the chart cell and interpolation weights fixed, restrict to observations covered by the same chosen window in both fits and compare the interpolated positions to their CT references. Average Euclidean distances in working voxels after capping each distance at 24. Both fits contribute equally at each position. The sites, fits and groups are correlated. This measures distance to a fixed assignment. Assigning each observation to whichever winding is closest would answer a different question.

| Group and reference | Sites / groups | Original | Band | Checked | Checked with cap |
|---|---:|---:|---:|---:|---:|
| New near · drawn lines | 12,579 / 21 | 4.485 | 3.695 | 3.697 | 3.711 |
| New near · patch centers | 3,992 / 19 | 3.020 | 2.840 | 2.839 | 2.841 |
| New near · fiber references | 95 / 2 | 4.017 | 3.610 | 3.630 | 3.661 |
| New far · patch centers | 4,368 / 21 | 3.026 | 2.561 | 2.561 | 2.566 |
| New far · fiber references | 20 / 2 | 3.272 | 3.426 | 3.426 | 3.426 |
| Regular far · patch centers | 3,544 / 21 | 2.783 | 2.959 | 2.960 | 2.958 |
| Targeted far · fiber references | 75 / 4 | 5.094 | 6.174 | 5.589 | 5.165 |

The 21 new near line groups improved on average relative to the original, but those lines were known during development. The remote fiber evidence is sparse and mixed. On the targeted group the six-voxel cap reduced a regression substantially, yet did not eliminate it. The full fields and the exact windows have different coverage. Do not substitute these distances for the [original region-wide metrics](../sheet-coverage/RESULTS.md).

## Rerunning the local correction

On one difficult far window, the original had 59 and 71 crossing records under the respective splits. A reviewed disk at row 44, column 109, radius 8 fixed 197 valid vertices to their original coordinates. Both correction solvers preserved all 197 positions and the same 121,952 eligible quads. The default solver made 85 additional moves in the Windows run. Another SciPy build produced different positions while passing the same tests.

The optional `--solver fixed` rounds numerical proposals and gradient evaluations, accumulates dot products in a fixed order and uses a second schedule on a decline. It can choose a different correction and has no universal determinism guarantee. For **identical supplied positions**, we repeated all twelve incident configurations and the locked example under Windows and Linux. Decoded float32 coordinate digests, repair records and local displacements matched in [all 13 comparisons](results/local_solver.json). One required the second schedule. With the disk active the solver made 95 additional moves, with a maximum of 0.788 working voxel rounded up.

Recomputing the **initial coordinates from the fit** introduces another source of variation. Reprojecting the same difficult far window on Linux changed some inputs by up to 0.0022 working voxel. The fixed solver then moved 96 sites in its additional step compared to 95 on the saved pair. Both outputs still preserved 121,952 eligible quads with zero measured crossing records. Reuse exactly the same inputs for a strict replay. Regenerate lock plans if the input fingerprint changes.

## End-to-end replay from both fields

A separate CPU run on Linux rebuilt the 24 additional windows with both fits and motion settings, compared with the Windows run. All 96 exported outputs were read back and the decoded digests matched each run's own recorded arrays. The number of eligible cells stayed the same on each pair, with zero new close pairs or unresolved crossing records under the local screens. Both builds accepted exactly **5,958,403 of 5,993,520** proposed positions in the uncapped run and 5,872,381 with the cap.

There was numerical variation. In the uncapped group 96,548 stored XYZ triples differed across platforms. The mean distance between corresponding outputs was below 0.000005 working voxels, the largest 0.344 rounded up. The number of additional corrections was 30 on Linux and 27 on Windows. With the cap, 97,779 triples differed and the maximum discrepancy was below 0.214 working voxels.

The reference coordinates and group labels agreed. Two of 1,009,014 indexed entries changed their interpolation cell, with an address difference below 0.000371 samples. The indexed entries include alternatives for the same reference points. The five matched position counts, group counts and fractions within six voxels agreed. The maximum change to any mean distance in that table was below 0.000009 working voxels. This includes the unfavorable far-fiber result. [Replay aggregates](results/fresh_replay.json) · [Commands](REPRODUCE.md#repeat-the-additional-window-experiment)
