# What moved closer to the paper?

On PHerc0332, the band method reduced the mean capped distance to the traced sheet by **1.113 working voxels**. The 95% paired block interval for the reduction was **0.978 to 1.236 voxels**. The mean improved on all 51 lines in each of two FR20 fits. Some individual points got worse.

[Overview](README.md) · [Algorithm](METHOD.md) · [Reproduction instructions](REPRODUCE.md) · [Table index](results/README.md)

## How the candidate was chosen

The original [coupled correction](OX_RADIAL_PLAN.md) failed. Its mean quarter-winding rate fell by 7.66 percentage points. A separate [within-turn comparison](OX_WITHIN_PLAN.md) specified phase as its primary candidate. That method passed the published geometry screen. Band probability and CT intensity were controls. We then examined strain, physical distances and the effect of finite precision, using the same lines.

We chose the **band** variant for the practical tool after seeing those results. It had the largest observed reduction in mean physical distance among the methods evaluated on this endpoint. Phase was close. The CT intensity control scored highest on the quarter-winding metric, but gave a much smaller reduction in distance. All intervals below describe the paired samples. They do not account for trying several methods or predict results on another scroll.

## Distances in the scan

Each point is assigned a winding using the median of the original line in unwrapped coordinates. We hold the original height, angle, mesh cell and interpolation weights fixed across methods. We then project each surface back into the CT. This prevents a candidate from choosing a more favorable match. Distances are Euclidean in the L2 scan, about 9.6 µm per working voxel. A cap of 24 voxels limits the influence of incorrect whole turns. All 152,139 samples are included, including samples censored by the angular metric.

| FR20, average of two initializations | Initial | Band | Change |
|---|---:|---:|---:|
| Mean distance, capped at 24 | 4.949 | 3.836 | −1.113 |
| Mean distance to the nearer of the two cell triangles, capped | 4.121 | 3.107 | −1.014 |
| Within two voxels | 27.78% | 38.14% | +10.36 pp |
| Within six voxels | 69.03% | 80.59% | +11.56 pp |
| Median distance, uncapped | 3.860 | 2.762 | −1.098 |
| 99th percentile, uncapped | 20.385 | 18.536 | −1.849 |

Each seed contributes equally. Each line contains many correlated samples. We order the 51 lines by mean height and keep them together in ten spatial blocks. The paired interval uses 4,000 draws and keeps both seeds in the same draw. The weakest block improved by 0.80 voxel after averaging the seeds.

![Distances and block intervals for all physical checks](media/physical.svg)

The seed-specific changes were −1.121 and −1.104 voxels. When each individual point instead takes its nearest original winding, the mean change was −0.734 voxel, with a 95% interval of −0.829 to −0.635. That second assignment permits a layer switch within a line. Neither assignment certifies the correct absolute winding.

[Protocol](OX_DISTANCE_PLAN.md) · [All distances](results/physical/geometry.csv) · [Paired intervals](results/physical/paired.csv) · [Spatial coverage](results/physical/spatial.csv)

### Why check two coordinate systems?

The phase and linear controls have the same predicted sheet centers. Between the centers, they transform depth differently. Their quarter-winding improvements differ by about 1.06 percentage points, even though their projected centers agree.

Our first distance run stopped. The phase and linear control differed by over 0.001 voxel at some nominal centers. Converting the input spiral coordinates to float32 early leaves a small depth offset, and the inverse fit can magnify it. We preserved the original test and threshold, documented the [precision change](OX_PRECISION_PLAN.md), and evaluated both depth functions in float64 before the normal float32 model call. On both seeds together, 117 vertices had exceeded the limit. After the change, all 1,076,534 control vertex pairs were identical. The unadjusted model input stayed identical as well.

The mean change in interpolated positions bounds the effect of rounding on mean capped distance at a fixed correspondence. For band it was below 0.00033 voxel in both assignments and seeds. [Vertex check](results/physical/precision.csv) · [Per-method bounds](results/physical/rounding.csv)

## Upstream scores

The table uses a matched CPU replay as the reference. The original band predictions were made on an L4. Quarter and half are the shares of scored points within those fractions of a turn of the line's median residual. Area is the satisfied share of the frozen area of 597 held graph patches. Jumps count consecutive line samples that differ by more than half a winding, per 1,000 scored points. Higher is better except for jumps. The final column records our local run of [the project's decision script](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/eval/promote.py).

| Method | Quarter | Half | Area | Jumps | Geometry screen |
|---|---:|---:|---:|---:|---|
| FR20 replay | 60.012% | 88.017% | 75.145% | 1.085 | Reference |
| Coupled | 52.353% | 81.361% | 73.001% | 1.098 | Failed |
| Single | 55.195% | 83.568% | 73.552% | 0.795 | Failed |
| Uniform | 49.784% | 79.111% | 72.591% | 1.446 | Failed |
| Narrow | 51.052% | 79.794% | 72.541% | 1.522 | Failed |
| Attenuated | 58.186% | 86.593% | 74.419% | 0.638 | Failed |
| Phase | 63.273% | 87.309% | 75.975% | 2.857 | Passed |
| Relative phase | 60.287% | 87.837% | 74.507% | 2.357 | Failed |
| **Band** | **64.017%** | **87.389%** | **75.886%** | **2.745** | **Passed** |
| CT intensity | 65.511% | 88.367% | 74.877% | 1.469 | Passed |
| Smooth | 59.875% | 88.038% | 75.687% | 1.183 | Failed |
| Bounded | 60.855% | 88.048% | 75.742% | 1.374 | Failed |
| Linear | 62.210% | 87.594% | 75.938% | 2.137 | Passed |

The increase in the quarter-winding metric was +3.98 and +4.04 percentage points for band. Its paired 90% interval was +3.37 to +4.66 points. Patch area improved by +0.74 points, with a 90% interval of +0.27 to +1.15. The extra [conservative strain targets](OX_STRAIN_PLAN.md) were not met by band. The half-winding rate declined by 0.63 points and jumps rose from 1.08 to 2.74 per thousand. This is why the application exports a separate pair of surfaces and leaves the fit unchanged.

The local CPU replay differed slightly from the published counts. A few points sit near thresholds. The same four variants passed against both references. [Every comparison](results/official/promotion.csv) · [Line windows](results/official/lines.csv) · [Patch areas](results/official/area.csv)

## Failure cases and material checks

- On the two seeds, 10 and 12 points previously within six voxels ended up more than twelve voxels away. Changes in the opposite direction occurred at 227 and 231 points. Neighboring projected samples more than twelve voxels apart fell from 484 to 464 and from 438 to 403. There were also 111 and 100 newly long steps. These are distances in the scan, distinct from jumps in winding coordinates. [Transition table](results/physical/adverse.csv)
- The held wrong-winding counts stayed at 498 and 488 out of 3,522 fiber markers. Only seven of the 22 held fibers intersected the correction region. The change in equal-fiber mean physical distance was −0.026 voxel, with a 95% interval of −0.118 to +0.042. There is no clear improvement on this endpoint. [Fiber data](results/fibers/anchors.csv) · [Paired changes](results/fibers/paired.csv)
- Both displayed full-scope meshes had 1,250,571 vertices and 2,496,000 triangles each. At the tested resolution, the [contact screen](OX_CHECK_PLAN.md) found no non-adjacent intersections, degenerate faces or reversed normals. It does not establish which sheet is visible. Median movements were 2.22 and 2.20 voxels. Both surfaces were ingested into a local Villa object store and exported again. All XYZ values and valid masks survived the round trip.
- On those meshes, the average share of vertices with a local CT mean below 48 fell from 15.36% to 10.27%. Even so, 45,192 and 45,331 vertices moved from brighter to weaker signal. About 0.71% of all vertices had bright endpoints with a dark sample between them. The [warning viewer](delivery/ox_inspect.py) deliberately shows extreme examples and surrounding XY slices. These checks can flag voids, fiber spacing and torn layers. They do not identify the cause. [Protocol](OX_SUPPORT_PLAN.md) · [Counts](results/display/view.csv)

## Repetition and scope

A fresh A100 run loaded the public weights and CT again, regenerated the same region plan, inferred all 5,572 cubes and used the streaming estimator. It reproduced the geometry verdict against both references. Hardware and inference order can change individual floating-point values. The mean absolute difference between the two correction tables was about 0.000025 turns.

| Same FR20 inputs and annotations | Original L4 | Fresh A100 |
|---|---:|---:|
| Quarter-winding change, pp | +4.00592 | +4.00460 |
| Patch area change, pp | +0.74073 | +0.74073 |
| Mean capped distance change, voxels | −1.112855 | −1.112857 |

[Repetition scores](results/replication/promotion.csv) · [Physical changes](results/replication/paired.csv)

We then kept the CT inventory and algorithm fixed and recomputed the mapping for both earlier WC21 fits. Mean capped distance fell from 4.963 to 3.850, a reduction of 1.114 voxels (95% interval 0.981–1.238). The quarter-winding rate increased from 57.35% to 61.94%. Jumps went from 0.84 to 2.62 per thousand. WC21 was a [sensitivity check](OX_HISTORY_PLAN.md) on the same lines. We did not run a full promotion decision for it. [WC21 results](results/historical/wc21.csv)

The public [PHerc0332 notes](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/README.md) identify NTW as the current baseline and FR20 as the latest published checkpoints. NTW was not tested. The public annotations and the upstream network's training history also limit generalization claims. No other scroll was used to establish these distance gains.
