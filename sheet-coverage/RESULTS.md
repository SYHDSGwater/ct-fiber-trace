# Does the correction help where there were no test lines?

**The distance to the held graph patches fell in both regions. The effect on manual fibers remains uncertain.** In the far region, mean distance to the measured patch centers fell by 0.358 working voxel (8.88%). The 95% paired block interval for the reduction was 0.245 to 0.459 voxel. Some patches moved farther away, and a local mesh inspection flagged severe changes in face orientation.

[Overview](README.md) · [Reproduce](RUN.md) · [Original line study](../reconnect/RESULTS.md) · [Near results](results/near.json) · [Far results](results/far.json)

The initial study measured the distance to 51 hand-traced lines on **PHerc0332**, scan 20251211183505. The correction region had been chosen with knowledge of the test lines' location. The mean capped distance fell from 4.95 to 3.84 working voxels. That left an important question. Would the same estimator help away from those lines?

We applied the same Band rule in a second region. The two regions use **disjoint CT inputs** for the correction. This is one scan, and both runs start from the same two published FR20 fits and the same Atlas v2 weights. We already knew the near results and inspected the approximate distribution of held markers. This is a spatial check, with no claim of an independent scroll or blind competition score.

## Two windows on the same roll

| Item | Near, original experiment | Far, additional experiment |
|---|---:|---:|
| Fitted heights, working grid | 1650–4650 | 5148–7596 |
| Continuous turn coordinate | 42–60 | 12–64 |
| CT cubes, 192 voxels per side | 5,572 | 8,941 |
| Source chunk locations | 6,814 | 8,278 |
| In-region graph patches | 131 | 207 |
| Common in-region quad centers | 76,056 | 110,085 |
| Share of the complete graph area | 18.18% | 26.31% |
| In-region held fibers and points | 7 / 804 | 15 / 1,481 |

The masked Zarr scan stores some locations implicitly. The [reader](../reconnect/delivery/restart_store.py) verified the absence of 1,297 near and 1,661 far chunks against complete storage listings and used the declared zero fill. A failed read is not treated as a missing object. [Input counts](results/inventory.json)

The first proposal for the far region had no repeated cube origins. Checking the footprints showed that 33 cubes still overlapped the near inputs. We moved the start to the first tested position with a gap larger than one 128-voxel source chunk. The final CT footprints are separated by **144 working voxels** along the scan axis, with zero shared source chunks. The region and decision rules were recorded [before fitting the second correction](OX_FAR_PLAN.md). No adjusted score was used to pick the new extent.

## Physical distances

![Change in mean capped distance with paired intervals for the near and far regions](media/effects.svg)

Distances are in L2 working voxels, about 9.6 µm each. Reduction is the initial mean minus the adjusted mean, so a positive value is closer to the reference. Each seed has equal weight. The JSON tables store adjusted minus initial for consistency with the original evaluator.

| Reference and subset | Initial | Adjusted | Reduction | Paired 95% interval |
|---|---:|---:|---:|---:|
| Near · patches inside | 4.384 | 3.875 | 0.509 | [0.264, 0.776] |
| Far · patches inside | 4.026 | 3.668 | 0.358 | [0.245, 0.459] |
| Near · all matched patches | 4.514 | 4.421 | 0.093 | [0.022, 0.156] |
| Far · all matched patches | 4.514 | 4.419 | 0.094 | [0.016, 0.200] |
| Near · all held fibers | 5.028 | 5.002 | 0.026 | [−0.042, 0.118] |
| Far · all held fibers | 5.028 | 4.904 | 0.123 | [−0.052, 0.315] |

**A graph-growing algorithm generated the reference patches.** We use the same 597 held patches as the upstream area score. The original evaluator selects the target winding, including the way it handles cuts in the polar coordinate. Height, angle, mesh cell and interpolation weights are frozen separately in each seed. We use the same 24-voxel cap as in the [physical line comparison](../reconnect/OX_DISTANCE_PLAN.md). No candidate can change its correspondence.

Of 418,437 valid quad centers, the original fits both give targets to 416,752 (99.60% of the area). Each contributes 400 square working voxels. We include all of those centers in the all-region result. The in-region rows require a center to lie inside the corresponding rectangle in both initial fits. These subsets include points with zero movement. They are different sets of points, so the two improvements should not be ranked as a head-to-head comparison.

The near primary patch check used all matched centers. The far primary check used its own in-region centers. For intervals we sorted whole patches by height into ten contiguous groups and drew groups with replacement 4,000 times. The two fits stay paired, and each draw recomputes the total weight. The [original patch protocol](OX_PATCH_DISTANCE_PLAN.md) and the [far protocol](OX_FAR_PLAN.md) describe these separate choices. We did not refit a model using patch distances.

For the near window, the two seed reductions inside the region were 0.513 and 0.506 voxels. For the far window they were 0.376 and 0.339. The corresponding reductions in distance to the nearer of the two matched triangles were 0.450 and 0.329 voxels, respectively. The shares within two voxels changed by 7.03 and 4.28 percentage points. Both graph comparisons met their recorded criteria. The in-region means fell in all ten height blocks in each region. In the far region, the reduction was 8.88% among the 110,085 matched in-region centers and 2.09% over the complete set of common targets. This distinction matters when estimating the impact of a local correction.

### When did it get worse?

| Region | Patches closer / unchanged / farther inside | Newly far, seeds 1 / 2 | Recovered, seeds 1 / 2 |
|---|---:|---:|---:|
| Near | 99 / 3 / 29 | 8 / 1 | 136 / 123 |
| Far | 146 / 3 / 58 | 17 / 16 | 126 / 119 |

A newly far point moves from at most six voxels away to more than twelve. A recovered point makes the opposite transition. Each count is a number of matched quad centers inside the corresponding window. We report unchanged patch means within one millionth of a voxel. The prespecified screen requires lower means in both seeds, a paired interval supporting improvement, adequate coverage and no excess of newly far over recovered area. It does not require every patch to improve.

### What did the manual fibers say?

**Neither region met the criterion for a clear reduction in held-fiber distance.** The point estimates favor a reduction, but both intervals include zero. In the far experiment, nine fibers improved on average, seven were unchanged and six got worse. The nearest-winding sensitivity gave reductions of 0.012 and 0.080 voxel for near and far, also with intervals spanning zero. The wrong-winding counts stayed at 498 and 488 of 3,522 markers for the two fits under each correction.

The main marker comparison uses all 22 held fibers, equally weighted, even if they lie outside the window. It freezes the original reference-based winding assignment and resamples whole fibers. The secondary measure instead assigns each marker to the nearest original winding. We retain these two results and the in-region descriptions in the complete tables. The patch and fiber endpoints answer different questions.

## Existing project metrics

| Applied separately | Quarter-winding | Half-winding | Satisfied patch area | Jumps per 1,000 |
|---|---:|---:|---:|---:|
| FR20 CPU replay | 60.011% | 88.018% | 75.145% | 1.085 |
| FR20 + near correction | 64.017% | 87.389% | 75.886% | 2.745 |
| FR20 + far correction | 60.011% | 88.018% | 75.536% | 1.085 |

The far correction raised satisfied area by 0.39 percentage points on average. All 1,076,534 matched grid vertices used for the original line checks stayed fixed. The line scores did not move. This negative control confirms spatial separation at the measurement sites.

The first report used a matched Colab replay for its main comparison. This table uses the new local CPU replay. A few points near score thresholds explain small rounding differences in the baseline. For the near correction the quarter-winding result is better but the half-winding rate and angular jumps are worse. This is a reason to inspect paired candidate surfaces and leave the original fit in place. The reported increases on the hand traces cannot be carried over to the far region. No results here certify readable ink or absolute winding identity.

## Numerical sensitivity

The GPU projection and a CPU replay of 87,796 fixed probes differed by at most **0.0078 and 0.0062** working voxels in the two far fits, under the 0.05 limit. A different test found a longer tail in the original transforms. Mapping from the spiral to the CT and back produced residuals above one spiral-coordinate unit at 8 and 10 probes. The CPU maxima were 4.34 and 7.46, despite medians close to 0.0005. No affected positions were filtered out. [Probe results](results/node-roundtrip.json)

We checked the opposite round trip on the actual CT references. At the 110,085 common far centers, the largest CT residual was below 0.077 voxel. Keeping both matched surfaces fixed, replacing a reference point by its round trip can change either capped distance by at most the movement of that point. The paired change is bounded by twice the weighted mean residual. For the far in-region graph estimate the bound was 0.00157 voxel. For the all-fiber estimate it was 0.00194 voxel. This calculation cannot bound errors from selecting the wrong layer. [Diagnostic note](OX_CLOSURE_NOTE.md) · [CT residuals](results/physical-roundtrip.json)

## What the mesh checks caught

**The far surface needs local review.** Each displayed far grid has 962,421 vertices and 1,920,000 triangles. The first fit had four non-adjacent intersecting triangle pairs before correction and the same four afterward. The second fit had none. The normal of a corresponding triangle changed by at least 90° on one face in the first fit and on 21 in the second. A large angle can reflect severe bending or an unstable triangulation. It does not by itself prove a fold. The [face checks](face_change.py) group neighboring warnings and let you inspect the CT at each group.

We checked local sampling **after** seeing the warnings. The eight groups, including intersections, became three neighborhoods after padding and merging. At the original spacing the local replay recovered all four intersections. At twice the density along both axes it detected four in the initial mesh and one in the adjusted mesh. At four and eight times the original density there were none in the tested neighborhoods. Large normal changes persisted. At the finest sampling, the corresponding counts inside the flagged neighborhoods were 40 / 28,672 and 1,657 / 91,264 triangles. The maximum angle was 111.18°. These local checks do not replace the original exports. [Sampling results](results/sampling.json)

The proportion of vertices with local CT means below 48 fell from 30.45% to 24.11% across the two far grids. Even so, 38,709 and 37,990 vertices moved from brighter to weaker signal. About 0.64% of all grid vertices had two bright placements with a low signal between them. Brightness and local checks alone cannot establish paper identity. [All four displayed pairs](results/review.json)

In a separate overlap test, we exported consecutive 1¼-turn windows from the same field. Each segment had 65 rows. The 25,025 repeated vertices of both placements and their displacements agreed exactly. The stitched 2¼-turn grid contained 224,705 vertices and 442,368 triangles. The two original windows could be recovered exactly from the joined tifxyz surfaces.

- The short example had no new intersection or close-pair warning. A cold A100 notebook run took about 11 minutes 50 seconds while the far study shared the runtime. Adding the next turn separately with a cached field and a new display cache took about 95 seconds. Times vary by host and network.
- A separate height interval showed no proximity warning in either piece alone. After joining, one pair on neighboring windings went from **3.088 to 2.797** working voxels apart, crossing the 2.8-voxel threshold. There was no triangle intersection. The warning localizes a narrow gap for inspection. It does not show that the two sheets crossed.
- Reusing a projection on another machine exposed differences below 0.0008 voxel on the overlap. The software refused that join. Reprojecting both pieces with the saved field and one local numerical environment restored exact agreement. This took about 61 seconds on WSL with CT rendering disabled. No interpolation or relaxation of the seam check was used.

[Application checks](results/applications.json) · [Synthetic example](results/simulated.json) · [Run locally](RUN.md)
