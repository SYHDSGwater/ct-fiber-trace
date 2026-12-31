# Keep the compatible cells beside a failed one

One missing corner is enough to withdraw a bad quad. Removing all four can waste its neighbors. The optional selector keeps every sample of the [conservative output](PULLBACK.md) and recovers as many additional quads as possible **from a fixed set of positions and source addresses**. It checks the count with a second implementation. The selection does not use CT intensity, ink, line labels or an operator's preferred outcome.

[CPU tutorial](https://colab.research.google.com/github/SYHDSGwater/ct-fiber-trace/blob/main/connected-cuts/SourcePatch.ipynb) · [Paired inputs](MARGIN.md) · [Experiment design](protocol/MARGIN_SELECTION.md) · [Scope of the source bound](PULLBACK.md)

## Use a paired output

Run [the PHerc1667 example](MARGIN.md#reproduce-a-paired-run) first. Keep the whole `pair` directory, including the original and expanded input surfaces. The tool recomputes the conservative decision on the same pair and hard-locks it. It needs no new render.

```bash
python tools/max_margin.py make pair selected --kernel depth-build/extended
python tools/max_margin.py check pair selected --kernel depth-build/extended
```

Open `selected/margin.tifxyz` in an authorized local viewer. `selected/added.tif` marks every new position relative to the baseline in `pair/strict`, including the conservative positions. Use the original grid and a CT section to judge the actual sheet. A missing portion of a neighboring winding can be more important than a change in area.

| File inside `selected` | Purpose |
|---|---|
| `offered.npz` | Address proposal for every incident vertex before the one-voxel screen. Even rejected choices matter for the bound. |
| `witness.npz` | Same address values on just the delivered additions and their shared vertices. |
| `source.json` | Conservative count, search interval, independent proof and maximum error rounded upward in millionths. |
| `verification.json` | Saved geometry, fixed coordinates, eligibility, scale and contact checks. |

The **total** selected count is `check.verified_cells`. The lower and upper bounds in `search.further` and `search.upper` refer only to cells beyond `prior.added`. A budget-limited result can still be a useful extension. Only report a maximum when the interval closes **and** `independent.proved` is true. The default budget is 50,000 states per region. With another budget or error limit, keep those settings with the files.

## Why the search can prove a count

Each cell beyond the conservative answer has between one and four optional corners. A cell appears exactly when every one of them is present. Each failed source test becomes a requirement to withhold at least one of its optional corners. A combination of individually useful corners can otherwise complete a forbidden cell. The no-join check protects the components of the starting raster under both adjacency conventions. A starting raster can itself fail the earlier component-retention test.

1. Split the variable cells into eight-connected regions. Different regions cannot share a possible corner or supply a connecting edge. Each can be solved separately.
2. In a region start with all individually admissible cells still possible. Discard those with no four-neighbor path through possible cells to the locked raster. The number remaining is an upper bound.
3. Enable the union of their required vertices. If this induces exactly the proposed set, it attains that bound. Otherwise take an extra cell it completes. Every feasible descendant must omit at least one of its optional corners. Branch on that choice and remove all cells requiring the withheld corner. This also handles an isolated cell completed unintentionally. Pruning an upper bound equal to a known feasible count is sufficient when only the count matters.
4. Verify the result from the saved masks. A second search asks whether even one additional cell is possible. It uses connected components on raster masks and branches on **including or excluding a good cell**. Required corners force other cells. The search rejects a branch when those cells are forbidden, no attachment is possible or too few candidates remain. Finding a larger solution invalidates the claim.

An addition must connect by edges to the original raster, possibly through already locked additions. Joining two old components would also have joined them in the complete proposal, which was screened for this condition. The final grid is rechecked for both edge and corner connectivity. The proof concerns **cell count**, with the original proposal, numerical screens, fixed witnesses, threshold and locks as premises. It does not maximize physical area, allow another chart correspondence or rule out a better adjustment to the geometry.

[Producer](tools/margin_choices.py) · [Independent proof](tools/check_choices.py) · [Written-grid checks](tools/max_margin.py) · [Exhaustive small-grid tests](tools/test_choices.py)

## Reproduction on two CPU environments

On the same PHerc1667 example, we tested the public workflow on Linux under WSL and a separate standard hosted Colab CPU. An independent implementation checked each selected count. Colab used Ubuntu 24.04, Python 3.13.18, NumPy 2.5.5, SciPy 1.18.1, tifffile 2026.12.12 and Numba 0.68.1. Its tutorial steps were executed in stages, reusing the same already checked render pair for the final selection. The Linux study used Python 3.12, NumPy 1.26.4 and SciPy 1.13.1.

| PHerc1667, same input file | Linux, 4 render workers | Colab, 2 render workers |
|---|---:|---:|
| Geometric proposal | 20,029 | 20,027 |
| Conservative cells | 12,203 | 12,201 |
| Further cells and matching upper bound | 2,004 | 2,004 |
| Selected total | 14,207 | 14,205 |

The multithreaded renders differed slightly. Check the interval and geometry on your own run. The [two local examples](PATCHES.md) reproduced their reported error bounds in both environments. The optional hosted CT comparison loaded 81 image chunks and displayed 85 existing seed positions on the first neighborhood. It is a local map around known samples. Its output stays private.

### When counts differ

We chose an additional PHercParis4 range **after noticing a large change** from the earlier study. We ran it again and verified byte equality of the input TIFFs and metadata for each of the two engine inputs. The worker count was four in both runs. The raw variant had two differences in validity and 60,159 differences in common XYZ triples. The largest raw coordinate difference exceeded 1,000 native voxels, a reminder never to replace the original by that variant. The final two selections kept 860 and 933 cells beyond their respective baselines. At common positions on those selections the largest displacement between runs was below 0.52 voxel. Within each run every baseline XYZ stayed fixed.

With `--workers 1` on `fine_strip.py`, the two new single-worker trials on this same input both kept 1,148. All stored coordinates and valid positions agreed on the original render, the second render, the baseline, the offer and the final selection. Repeating selection alone on one fixed four-worker pair also gave the identical XYZ and support with a single-worker recheck. This isolated repeat is evidence about **one sensitive case**. No cross-platform determinism guarantee follows. The first fresh result stays in the main comparison.

Keep the two input surfaces, the two renders and the exact membership masks when checking reproducibility. Reuse the recorded pair to isolate the selection step. If a new render is needed, try one engine worker when exact repetition matters. [Repeat measurements](results/repeat_control.json)

### Change from the original plan

The [plan](protocol/MARGIN_SELECTION.md) called for reuse of the first renders and their sample locations. The temporary render directory was unavailable after a runtime restart. We had the original inputs, measurements and software. We therefore regenerated **both** sides of every comparison, including the conservative baseline. Fixed addresses, locks and the common sampling locations apply within each new run. The aggregate results of the first run are a repeatability check only. A comparison against those earlier counts would combine selection with render variation.

## Full comparison on a fresh render of all 215 inputs

We repeated the entire paired workflow on the original 183 benchmark and 32 additional crossing-bearing inputs using the same engine and four workers. We fixed every previously accepted site **within that fresh pair** before optimizing. The [first conservative study](PULLBACK.md) describes an earlier set of renders. The two sets of outputs were kept separate. No trial was replaced by a more favorable repeat.

| Group | Inputs | Offered | Individually within one voxel | Conservative | Selected | Further quads | Charts improved over conservative |
|---|---:|---:|---:|---:|---:|---:|---:|
| Benchmark | 183 | 78,044 | 59,749 | 48,466 | 55,557 | **+7,091** | 144 |
| Additional | 32 | 17,774 | 9,691 | 6,905 | 8,456 | **+1,551** | 32 |
| Total | 215 | 95,818 | 69,440 | 55,371 | 64,013 | **+8,642** | 176 |

Selection increased the conservative count by **15.61%**. For scale, all selected additions are **0.0489%** of the 130,997,573 pre-extension quads. The median further gain was 11 cells per chart. 198 of 215 charts retained some new coverage. Among the 208 starting rasters that already met the component test, the conservative and selected totals were 47,546 and 55,038 respectively.

The search recovered 61.4% of the gap between the individually admissible cells and the conservative delivery. **5,427 individually admissible cells must be left out in any maximum solution with these locks.** This is a deficit in count. A different optimal choice could change which individual cells are absent.

All 8,807 variable regions closed their interval. The largest contained 56 cells, including inadmissible neighbors. The second implementation verified the matching upper bound for each chart. We reloaded the saved grids and also ran the historical header. Every old point and locked addition survived. The two crossing screens reported zero pairs. Added grazing and coplanar triangle records summed over both splits were 0 and 0. The largest certified error was 0.999992 native voxel. 37,099 of the selected additions also met the tighter 1.05 scale limit.

At the **count** level, the original checked raster matched the first experiment in 211/215 cases, the wider proposal in 208/215 and the conservative count in 209/215. The largest absolute change in the conservative count between renders was 109. Count equality does not imply identical coordinates. The relevant baseline here is 55,371 on the same runs, compared with 55,496 in the prior study. See the [sensitivity check](#when-counts-differ).

Two cases changed which registration path was taken. Across this Linux run the median time per chart was 35.0 seconds for preparation, rendering and the checked proposal, plus a separate median of 3.8 seconds for the selection stage, its file operations and verification. This includes the new address search, reopening inputs, saved-grid checks and a separate historical census. Five examples also repeated a complete check. These are wall times on a workstation under concurrent load, with local inputs already available.

[Counts, bounded search and repeats](results/selection.json) · [Selection tests](tools/test_choices.py)

## How much of the increment is far from other outputs?

Repeat the [fixed-frame comparison](PULLBACK.md#do-these-locations-occur-elsewhere) using the same source frames and sample seeding rule. The comparison uses samples drawn on these **fresh** offers, shared by every nested subset. All eligible old charts in the same scan remain competitors, including unchanged outputs. All other charts' full offers remain in the stricter exclusion set, even when their particular quads are later withdrawn. There were 204 exports in ten known frames. Exclude all additions without a reliable frame or a complete in-bounds cell. The selected row omits 2,100 such cells.

| Shared samples | Cells in bounds | Cumulative cm² | Beyond old surfaces at 40 µm | Also beyond other offers at 40 µm | Integration bound, cm² |
|---|---:|---:|---:|---:|---:|
| All offered | 90,853 | 23.91219 | 7.03520 | 6.84110 | ±0.01132 |
| Conservative | 53,867 | 13.18904 | 3.73573 | 3.61523 | ±0.00814 |
| Selected | 61,913 | 15.41516 | 4.34939 | 4.21148 | ±0.00886 |
| Increment alone | 8,046 | 2.22611 | 0.61366 | 0.59625 | ±0.00349 |

One frame contributes 3.36864 cm² of the 4.21148 cm² stricter estimate. The rest contribute 0.84285 cm². With only contributions from starting rasters that passed the core test the estimate is 4.04724 cm². The increment by itself is 0.59625 cm² at 40 µm. It is 1.24588 cm² at 10 µm and 0.33475 cm² at 80 µm. This estimate concerns coverage at a specified separation from other processed triangles. It cannot establish unique physical material or a correct winding.

For the archived tables we used the weighted Hoeffding calculation with 432 comparisons (four nested measurements, three proximity tests, four distances, three groups and three inclusion rules). The simultaneous 95% bounds quantify only integration error under independent uniform draws. The one-frame CLI computes its own smaller family of 48. Reuse exactly the same label, shape, pitch and sample count when comparing the measurements.

For a single frame create a local JSON list. Each row has a distinct chart label and four directories in this order, all for the same chart.

```json
[
  ["example", "pair/strict/review-cut.tifxyz", "pair/delivery/margin.tifxyz",
   "conservative/margin.tifxyz", "selected/margin.tifxyz"]
]
```

Add every other eligible chart in the frame. A one-row run checks only that one old raster. For example, the original PHerc1667 frame uses the following Z,Y,X shape and native pitch.

```bash
python tools/shared_area.py frame.json report.json --zyx 11174 3340 3440 --pitch 7.91
```

[Shared estimates](results/shared_area.json) · [Nested sample code](tools/shared_area.py) · [Numerical checks](tools/test_shared_area.py) · [Overview](README.md)
