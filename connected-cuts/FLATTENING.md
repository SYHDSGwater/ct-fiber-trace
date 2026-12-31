# What happens after flattening?

A geometric check holds on the coordinates it measured. A subsequent operation can sample a different set of points. In this experiment, the grid sent into the flattener was already free of historical transverse crossings. On the main set, 78 of 183 Strip outputs had at least one such crossing after resampling. **Check the written output again.**

[Commands](REPRODUCE.md#check-a-strip-after-flattening) · [Trial design](protocol/FLATTENING.md) · [Local scale method](protocol/RESAMPLING.md) · [Results before resampling](RESULTS.md)

## Paired test with the released engine

We treated each full export as an input to the optional strip branch. For both initial cuts we ran the upstream three-step erosion and largest component selection. We used the [released VC3D Linux engine](https://github.com/ScrollPrize/villa/releases/tag/vc3d-archive-latest-501806473), flatboi with 6.25% SLIM density, 50 symmetric Dirichlet iterations, no inpainting and four threads. We measured output rather than projecting input scores onto the new grid. See the [source record](SOURCES.md).

* **Benchmark** uses all 183 matched contact-bearing inputs. Compare published cuts and Strip. Of 366 runs, 26 were duplicate inputs with the same coordinates and scales. Reuse gives 340 actual engine calls.
* **Additional** uses all 32 contact-bearing inputs from the additional 42. The original control for this test is the simple area-greedy cut. One duplicate gives 63 calls. The 42-grid comparison to the separately run frozen upstream selector has a different purpose. Do not attach that label to these 32 controls.
* All 215 pairs produced measurable output. The same sparse omission pass rechecked each resampled grid against **both** historical diagonal choices and repaired any newly detected transverse pairs. Repair preserves positions relative to the resampled input. There is no such equality between the inputs and outputs of the flattener.
* Early and late contacts, the sparse cut and comparisons are experiments on surfaces. These flags do not by themselves identify a software defect, a layer jump or a particular source of distortion.

| Crossing and component checks | Benchmark reference | Benchmark Strip | Additional control | Additional Strip |
|---|---:|---:|---:|---:|
| Charts with renewed transverse contacts | 82 | 78 | 28 | 27 |
| Conflicting quad pairs after resampling | 47,800 | 43,646 | 30,261 | 38,558 |
| Vertices removed in the post-check | 4,042 | 4,223 | 6,004 | 6,103 |
| Remaining transverse pairs | 0 | 0 | 0 | 0 |
| Measured resampled area kept | 99.9963% | 99.9960% | 99.9845% | 99.9856% |
| Post-check misses of a new area core | 5 | 4 | 6 | 4 |

That last row uses a **new** core on the resampled coordinates before postprocessing. Do not add these misses to the 273-grid results. The ordinary solver has no guarantee of preserving a fragmented component after resampling. Inspect the hole pattern and the largest surviving piece. A decline may remain appropriate even if there are zero measured transverse pairs.

## Coverage and distortion

Here percentage changes are relative to the pooled control measurement **at that stage**. The comparison before flattening in [the main results](RESULTS.md) instead reports differences of fractions of input area, in percentage points. Measured areas are in squared coordinate units. Several exports cover the same material. These are not areas of unique or newly readable papyrus.

| Scope | Quantity | Higher | Tie | Lower | Relative change |
|---|---|---:|---:|---:|---:|
| 183 | Area entering flatboi | 151 | 30 | 2 | +0.1863% |
| 183 | Area after flatboi | 143 | 30 | 10 | +0.2242% |
| 183 | Area after post-check | 143 | 30 | 10 | +0.2239% |
| 183 | Largest connected area after post-check | 140 | 31 | 12 | +0.2644% |
| 32 | Area entering flatboi | 31 | 1 | 0 | +0.2585% |
| 32 | Area after flatboi | 31 | 1 | 0 | +0.3164% |
| 32 | Area after post-check | 31 | 1 | 0 | +0.3175% |
| 32 | Largest connected area after post-check | 30 | 1 | 1 | +0.2356% |

A relative change within 10⁻⁶ counts as an area tie. The median relative change after the post-check in the 183 was only **+0.0361%**. The worst was **−3.07%** and the best +2.30%. The engine's mean reported area-error statistic worsened, from 0.02043 to 0.02050 in the benchmark and 0.02413 to 0.02491 in the additional set. Area error rose in 110 of the 183 pairs and 31 of the 32. More area can be a poor trade.

We also measured local scale directly on the exported grid. For a limit of 1.25, both singular values must be in [0.8, 1.25] on all four triangles of a quad. The two triangles of either split must have consistent orientation, with the dot product of their oriented normals positive. A counted quad is one actual cell in the output chart. This count does not reward stretching a cell. Quads on separate charts can correspond to different physical scales.

| Local scale limit | 183, higher / tied / lower | Net eligible quads | 32, higher / tied / lower | Net eligible quads |
|---|---|---:|---|---:|
| No local scale or normal filter | 134 / 29 / 20 | +218,428 | 31 / 1 / 0 | +128,500 |
| 1.05 | 99 / 30 / 54 | +102,478 | 8 / 1 / 23 | **−171,735** |
| 1.10 | 126 / 29 / 28 | +176,506 | 23 / 1 / 8 | +18,913 |
| **1.25** | **128 / 28 / 27** | **+204,442** | **28 / 1 / 3** | **+76,960** |
| 1.50 | 130 / 29 / 24 | +211,478 | 29 / 1 / 2 | +77,198 |
| 2.00 | 133 / 29 / 21 | +214,936 | 30 / 1 / 1 | +92,847 |

The negative result at 1.05 on the additional set matters if the application needs nearly isometric samples. Use [scale_check.py](tools/scale_check.py) at the tolerance appropriate for a given task. The graph addresses change during resampling. It is not meaningful to compare retained pixel indices across two different output rasters.

[Benchmark geometry](results/flat_bench.json) · [Additional geometry](results/flat_extra.json) · [Benchmark scale](results/scale_bench.json) · [Additional scale](results/scale_extra.json)

## A second screen on the delivered chart

For a more conservative numerical screen use the separate, extended binary. Start at the actual output of the flattener. The two alternative post-checks may remove different sites. An existing historical cut is only an optional comparison.

```bash
python tools/final_cut.py raw-flat.tifxyz checked-final \
    --kernel depth-build/extended --workers 2
python tools/scale_check.py checked-final/review-cut.tifxyz final-scale.json
```

If a historical mask-only post-check exists, add `--prior prior/review-cut.tifxyz` to report its residual exposure. That mask is not used for the new choice. If given, `--lock` must already be in the **new** coordinate grid. Do not use a lock from the original, pre-flattening grid. The post-check never moves a retained point. It can leave a failed component, which appears in the report even if no transverse or positive-depth contacts remain. [Extended postprocessing design](protocol/POST_GUARD.md)

### How much did the extra check change?

We ran the extended post-check on the same 215 pairs, starting again from the raw rasters. Each edited raster was written and reloaded. We called both the historical header and the union checker on the result. Identical paired inputs reuse a call. These counts include both sides of the pairs. The 430 entries represent 403 distinct calls.

| After resampling | Benchmark reference | Benchmark Strip | Additional control | Additional Strip |
|---|---:|---:|---:|---:|
| Extra pairs on the raw output | 11,872 | 5,635 | 15,004 | 15,557 |
| Extra pairs remaining after historical post-check | 3,968 | 2,287 | 11,745 | 10,618 |
| Rasters with at least one such pair | 26 | 28 | 14 | 17 |
| Vertices omitted by the extended post-check | 4,441 | 4,529 | 6,739 | 6,849 |
| Union pairs after extended post-check | 0 | 0 | 0 | 0 |
| Resampled eligible area kept | 99.9962% | 99.9960% | 99.9841% | 99.9852% |
| Post-check misses of a new area core | 5 | 4 | 5 | 3 |

The extended pass is free to choose a different set of omissions. A local retry recovered one case in each arm of the additional comparison. It recovered none in the main comparison. These are separate from the fixed-input obstructions. At 1.25 the benchmark net gain over the corresponding reference was **204,437** qualifying quads. In the additional group the gain was **76,992**. The 1.05 result in that group was still negative at −171,721. There were still grazing and coplanar records, including 711 and 29,402 triangle records respectively for the benchmark Strip outputs across both diagonal conventions.

[Extended benchmark post-check](results/post_union_bench.json) · [Extended additional post-check](results/post_union_extra.json)

## When to make the cut

**Changing the order increases coverage and distortion together.** We [fixed the two range groups and controls](protocol/ORDER.md) after learning the initial benchmark results. There are 31 benchmark and 25 additional PHercParis4 range exports. These sets can overlap in the CT. We used the same ordinary Strip omissions in both orders. A further four examples outside the range groups were illustrative only.

* **Early** applies the cut before three erosions and selection of the largest four-connected group of vertices. Erosion enlarges even a one-vertex hole.
* **Late** applies the same mask after erosion and component selection of the original strip. No second erosion is applied. It can retain smaller islands and irregular cells near holes.
* **Post only** deliberately leaves input contacts for an experimental control. These enter the flattener in all 56 range cases. Avoid this path in production.

All 60 trials ran to completion with the same historical recheck after resampling. No historical transverse pair remained after that check. The table compares **late minus early on Strip itself**. It gives no credit to the choice of mask.

| Measure | 31 benchmark ranges | 25 additional ranges |
|---|---:|---:|
| Post-check area, relative change | +0.427% | +1.149% |
| Largest connected area, relative change | +0.400% | +1.204% |
| Eligible quads, net | +254,131 | +408,678 |
| Net at 1.05 | −398,010 | −641,599 |
| Net at 1.10 | −66,548 | −63,110 |
| Net at 1.25 | +119,944 | +214,945 |
| Higher / tied / lower at 1.25 | 31 / 0 / 0 | 24 / 0 / 1 |
| Input triangles left without UVs, early → late | 8,841 → 1,274 | 14,916 → 2,339 |
| Mean engine area error, early → late | 0.02184 → 0.02456 | 0.02492 → 0.03114 |
| Pairs requiring a new cut after resampling, early → late | 27,510 → 30,363 | 22,449 → 30,026 |
| New core misses after recheck, early → late | 2 → 2 | 3 → 4 |

Every range export kept more area in the late workflow. Every one also had higher reported area error. The effects can be much larger on one chart than the pooled differences suggest. For 1.10, 27 of 31 and 21 of 25 increased, yet the **total** declined in both groups. The post-only control carried 266,677 and 270,055 pairs into the post-check. Delaying all action until after flattening can create a large subsequent repair problem.

The four other examples all gained post-check area and quads at 1.25 under late excision, with a pooled increase of 6.61% in the latter. This selected set is a poor basis for forecasting effects on ordinary inputs. [Full paired counts, failures and sensitivities](results/order.json)

## What to do with the final raster

* If a component still falls below the gate, use the [integer checks and their limits](POST_EXACT.md). The arithmetic concerns a fixed raster after resampling.
* For another sampling origin, review the [actual engine comparison](ORIGIN.md) first. Fewer missing UV triangles alone was an unreliable objective.
* To protect an existing output, [grow only at empty samples](MARGIN.md) and then [test every point of each added cell](PULLBACK.md). [Selecting compatible neighbors](SELECTION.md) locks the first conservative answer.
* When a full-chart cell has a chord error that cannot be fixed by omissions, a [separate patch](PATCHES.md) can recover local shape at higher sampling density. Compare the same CT positions before considering further use.
* For measured effects at existing lines and scribbles use the [trace comparisons](TRACES.md) and [external positions](EXTERNAL.md).
