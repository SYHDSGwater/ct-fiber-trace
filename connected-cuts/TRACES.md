# Protect a marked line

A local reviewer can ask the cutter to leave a surveyed line intact. A vertex can sit outside the line yet remove part of it three steps later when a cleanup shrinks the mask. The tool keeps track of that margin. It can shift the cut, flag requests it could not keep, or decline an edit that would sacrifice an existing request.

[Run the CPU tutorial](https://colab.research.google.com/github/SYHDSGwater/ct-fiber-trace/blob/main/connected-cuts/ProtectATrace.ipynb) · [Use your own positions](#your-own-lines) · [Test on PHercParis4](#an-example-on-phercparis4) · [Measurements](#results-on-traced-curves) · [Scope and credits](SOURCES.md)

## Quick test without scroll data

From this directory, first [install the numerical packages](REPRODUCE.md#first-run).

```bash
python tools/line_demo.py marked
```

Open `marked/trace.svg`. Two artificial sheets intersect. The original cut and cleanup keep 42 of the 51 marked steps on the first chart. Redirecting some omissions to the other sheet keeps 51. The code repeats the experiment inside a smaller chart with the same local contact. The relative area cost then exceeds the 0.01 percentage point budget, so the original cut remains. This is a designed demonstration of the decision rule.

## Your own lines

Start with an uncut tifxyz grid and an existing cut on that grid. The previous result can only remove input vertices. Kept XYZ must match. If you do not have a cut, use [run_cut.py](REPRODUCE.md#your-own-mesh) first.

Use a JSON file with one positive, isotropic stored voxel pitch in micrometers. Each line contains a sequence of XYZ triples **in the stored CT frame**, in voxels. Do not use row and column indices. For example, this short artificial line has two steps.

```json
{"voxel_um": 2.4, "lines": [[[48.25,85.32,70.0], [49.25,85.32,70.0], [50.25,85.32,70.0]]]}
```

Use finely sampled traces. Gaps longer than 28.8 µm are treated as breaks. The supplied line in `marked/lines.json` from the demo has 52 points. With the [ordinary build](REPRODUCE.md#build-a-local-geometric-check), try the full writer and independent geometric check.

```bash
python tools/trace_tool.py protect marked/source marked/prior/review-cut.tifxyz revised \
  --lines marked/lines.json --phase early --radius 10 --kernel build/sweep --require-all
```

The result is an unreviewed `revised/review-cut.tifxyz` **before** any erosion. The requested stage tells the solver which omissions might disrupt a step. To use that stage on the actual strip, follow the matching [order of processing](REPRODUCE.md#check-a-strip-after-flattening). A later resampling operation can break the line again.

* `--phase early` models a cut followed by three erosions and retention of the largest four-connected vertex component. `--phase late` models original-boundary cleanup first, then the same cut in the original chart coordinates.
* `--radius` sets the request threshold in µm, up to 80. The default is 40. `verification.json` records this threshold, the numbers of **eligible** and unmet requests, and the reasoning behind a decline. `lengths.json` also reports *all* supplied traces at 20, 40 and 80 µm. These can differ from the chosen threshold and from the subset used for editing.
* `--require-all` prevents export when there are no eligible steps or when at least one eligible request remains unmet. Steps that are already too distant, span a chart jump or fall outside the original boundary cleanup are out of scope. This flag cannot turn arbitrary off-chart marks into on-chart data.
* `--lock FILE.tif` adds hard **vertex** protection, irrespective of requests. The prior cut must already respect these locks. Locking a vertex does not protect its entire neighborhood through cleanup.
* Each output is separate. The saved positions and both historical contact counts are checked again. Review the entire mask, including areas where the change may have created a new hole. This particular tool uses the historical contact rule. Recheck the final grid under the [extended rule](protocol/DEPTH.md) if required.

## An example on PHercParis4

Only use the public data when allowed by their [terms](https://dl.ash2txt.org/LICENSE.txt). The official trace collection and registration are retrieved from the open data bucket. The runner checks the registration and a digest of the 645 input digests. It retains numerical positions and group tags, with no need to preserve the rest of the downloaded trace metadata. To work offline, replace `--fetch` on the first command with `--cache DIR` containing the original `eval_fibers/` collection and `transform.json`. The coordinate bundle, results, CT cache and generated web pages must stay in the permitted environment.

```bash
sid=20260701183131-w069-072
python tools/trace_tool.py fetch local-curves.npz --fetch
python tools/additional.py inputs plain --only "$sid" --kernel build/sweep --fetch
src="inputs/$sid"
prior="plain/$sid/strip/review-cut.tifxyz"
python tools/trace_tool.py protect "$src" "$prior" marked-real \
  --paris4 local-curves.npz --phase early --kernel build/sweep
python tools/trace_site.py "$src" "$prior" marked-real/review-cut.tifxyz review-real \
  --paris4 local-curves.npz --cache local-ct --phase early --fetch
```

Open `review-real/review.html`. This case was selected for the longest continuous gain in a single chart of the additional group. The line has an explicit high-resolution frame tag. In our run, 115,993 of 116,536 eligible steps on this chart were present after cleanup. The edit restored 313, with 230 still missing. The longest added run measured 1.570 mm. Its largest distance to the original chart was 17.96 µm. Use the seven XY positions and the depth toggle to inspect the CT.

That striking local change has a caveat. At 40 µm most of that run was already near another retained portion of a chart. It serves as an example of restoring a path **at its original address**. The more conservative test below is useful when the objective is physical coverage.

### Run a comparison without changing a cut

```bash
python tools/trace_tool.py compare "$src" "$prior" marked-real/review-cut.tifxyz paired \
  --paris4 local-curves.npz --phase early
python tools/trace_tool.py merge cohort.json paired --paris4 local-curves.npz
```

Pass additional paired result directories after `paired` to count an observed step only once across exports. Use consistent comparison methods and order in every directory. This also reports the longest uninterrupted run on a **single** chart for each line. The fixed Paris registration applies only to grids in the PHercParis4 20230205180739 coordinate system. Other grids must use lines in their own coordinate system. For an `additional.py` result containing `copy_of`, substitute the named branch in the path, commonly `area` for `strip`.

## Results on traced curves

The [predefined comparison](protocol/FIBERS.md) used the registered range exports, 31 from the benchmark and 25 from the additional set, including ones with no near-fiber observations. They cover overlapping material. The source is the [public spiral annotation collection](https://scrollprize.org/data_datasets), consisting here of 645 VC3D traces with 3,006,208 points. Many positions are interpolated or optimized. We did not treat them as independent human judgments. An explicit coordinate tag is present on 99 lines. Another 387 include base dimensions. The other 159 are treated as sharing the collection frame. All sample positions fit in the high-resolution volume. No training was performed.

We inverted the registered 3 by 4 mapping to the 2.4 µm XYZ frame. Across 24 registration landmarks the median error of the forward mapping was 1.50 lower-resolution voxels. We also checked 50,000 sampled vertices apiece from three corresponding grids against their higher-resolution re-exports. The three median distances were 0.070, 0.065 and 1.498 µm. This is consistency between related representations, **not** evidence of accurate sheet labels. For example, after shifting these samples by 1 mm, 19% to 46% could still fall within 40 µm of a chart. A nearby layer can look like support.

### Before giving the cutter any marks

Assign each point its two nearest original quads, one per diagonal choice. Keep a step only when the assigned quads at both ends survive, the addresses are adjacent or identical, and each of the four distances meets the threshold. Use physical step lengths and remove duplicate counts of the same trace interval across the exports **within a group**. These are supported lengths along a collection of lines. Overlapping lines are not deduplicated with each other.

At 40 µm the uncut benchmark range charts accounted for 33.455 m of supported steps, and the additional charts 33.489 m. The following changes are in **millimeters** at that threshold. The reference for the first group is the archived cut. The second group uses the separately run frozen upstream selector.

| Choice of cut and order | 31 grids | 25 grids |
|---|---:|---:|
| Early Strip minus early reference | +2.176 | +12.839 |
| Late Strip minus early reference | +25.689 | +116.696 |
| Late Strip minus late reference | +0.250 | **−1.136** |

The order change accounts for most of the increase on both groups. In the second group the same-order comparison favors the reference when cut late. In the first group the early advantage varies from +1.25 to +3.06 mm from 20 to 80 µm. On just the 99 explicitly tagged lines, the early changes are −0.038, +0.038 and +0.250 mm at 20, 40 and 80 µm. Aggregate direction does not imply reliable gains in all subsets. [First group](results/fibers_bench.json) · [Second group](results/fibers_extra.json)

### When the operator supplies marked lines

Starting from Strip on each chart, we first supplied every trace. The [protection mechanism](protocol/TRACE_LOCKS.md) holds already retained eligible requests fixed. If preserving all remaining steps is impossible, a small binary problem lets each conflicting pair lose an available corner, minimizing the requested length sacrificed. The edit still has to pass the geometric and area checks, including the actual component selection. A numerical solve by itself cannot authorize a changed export. If the budget is exceeded or the new result would lose a formerly retained request, keep the prior cut.

| Full-input operation, 40 µm | Improved grids | Added steps after deduplication | Net supported length | Previously supported steps lost |
|---|---:|---:|---:|---:|
| 31, early | 17 | 325 | +6.203 mm | 0 |
| 31, late | 12 | 51 | +0.979 mm | 0 |
| 25, early | 18 | 1,299 | +24.880 mm | 0 |
| 25, late | 25 | 541 | +10.325 mm | 0 |

For early cleanup the worst measured cost was 0.00664 percentage points of cleaned coverage in the 31 and 0.00829 in the 25. Changes to the **sum of per-line longest runs** were zero and +1.524 mm respectively. A restored local interval need not become a line's longest uninterrupted run. The no-loss check is for the requested steps at the requested threshold only. At 80 µm the 40 µm early solution lost four and 33 steps in the respective groups.

We then withheld every third whole line in filename order, retaining 430 for editing and 215 for checking. In early mode, length on supplied steps increased 4.587 and 17.515 mm. Withheld steps changed by **−0.019 and +0.139 mm**. No consistent improvement on unsupplied lines is demonstrated. The measurements are best read as compliance with a known request. The experimental holdout is reproducible via `--withhold`. [First group](results/protection_bench.json) · [Second group](results/protection_extra.json)

### Was another representation already nearby?

We repeated a deliberately generous search over all original **prior cut outputs**, including other exports in each group. Each endpoint could be represented by any nearby retained chart even if the two endpoints would not belong to the same grid. Of the early gains at 40 µm, **3.723 mm of 6.203 mm** and **16.784 mm of 24.880 mm** had at least one endpoint still lacking a substitute. Of the illustrative 1.570 mm run, this stricter count left only about 0.077 mm at 40 µm, compared with 1.094 mm at 20 µm. Registration, overlapping exports, wrong-layer matches and the chosen threshold all matter. [Test design](protocol/ALTERNATE_SUPPORT.md) · [First group](results/overlap_bench.json) · [Second group](results/overlap_extra.json)

The measurements above precede resampling. They concern sampling support on the supplied charts. Neither the inferred paths nor the measured coverage prove sheet identity. [Back to results](RESULTS.md)

## What happens after running the real flattener?

The [matched order comparison](protocol/FLAT_FIBERS.md) uses **all 56 PHercParis4 range exports**. No trace goes into the choice of cuts. Compare the two masks at each order and also change the order for a given mask. An export that already supports the requested step on another chart cannot create a second copy of that step in the same group.

* **Reference** uses the archived cut in the 31 benchmark cases and the unmodified frozen Windcheck selector on the 25 additional inputs. The separate simple control in the general flattening table is a different comparison. Its early engine input differed from the stronger reference on all 25 additional charts.
* **Early** first applies the chosen cut, then the three erosions and largest-component selection. **Late** cleans the uncut strip boundary and then omits the selected mask. In both arms the mask is applied before resampling. Follow the [engine and historical post-check settings](FLATTENING.md), without the optional component retries.
* **Replay.** The [plan](protocol/FLAT_FIBERS.md) allowed reuse of saved checked grids. After the temporary render directory became unavailable, we regenerated all 224 arms for this comparison. Each of the 224 arms required its own engine call. The input bytes of every arm were checked against a separate reconstruction. All four inputs on each chart passed the historical contact rule. All engine runs returned, and the saved post-check outputs had zero measured transverse pairs. The charts can still lose important pieces.
* **Scoring.** Match both diagonals on each final raster again. There are 2,999,506 eligible steps on 645 lines. For each step take the union over the charts in its own group. Also measure each line's longest uninterrupted run on any one export, summing over the lines. The restricted comparison requires the step to have support on the original uncut surface **of the same export** as well as the final grid. Nearby material and changes in assignment can affect all these measures. At 40 µm two benchmark exports matched no step under any of the four procedures. Both remain in the comparison. Every additional export matched at least one step in at least one arm.

### Paired changes at 40 µm

All lengths below are millimeters. The loss column is a positive magnitude. The last column restricts to original support, so it addresses a different population. A change in total length can have the opposite sign from a change in the sum of longest runs.

| Charts | Candidate − comparator | Gained | Lost | Net | Longest runs, net | Restricted net |
|---|---|---:|---:|---:|---:|---:|
| 31 | Early Strip − Early ref | 128.621 | 123.773 | **+4.848** | −1.699 | +5.718 |
| 31 | Late Strip − Late ref | 73.854 | 77.039 | **−3.185** | +3.106 | −1.983 |
| 31 | Late ref − Early ref | 267.305 | 235.136 | **+32.169** | −9.249 | +31.271 |
| 31 | Late Strip − Early Strip | 209.596 | 185.460 | **+24.136** | −4.445 | +23.570 |
| 31 | Late Strip − Early ref | 250.632 | 221.648 | **+28.984** | −6.143 | +29.288 |
| 25 | Early Strip − Early ref | 533.013 | 522.641 | **+10.372** | −13.019 | +5.004 |
| 25 | Late Strip − Late ref | 381.098 | 382.709 | **−1.611** | +5.219 | +1.375 |
| 25 | Late ref − Early ref | 759.769 | 649.702 | **+110.067** | +0.502 | +104.264 |
| 25 | Late Strip − Early Strip | 730.547 | 632.463 | **+98.084** | +18.739 | +100.635 |
| 25 | Late Strip − Early ref | 788.912 | 680.456 | **+108.456** | +5.721 | +105.639 |

### Support, geometry and operation order

| Charts | Input | New crossings after flattening, charts | Post-check core failures | Length at 40 µm | Longest runs |
|---|---|---:|---:|---:|---:|
| 31 | early ref | 23 | 2 | 32,840.118 | 1,860.594 |
| 31 | early strip | 22 | 2 | 32,844.966 | 1,858.895 |
| 31 | late ref | 28 | 2 | 32,872.287 | 1,851.345 |
| 31 | late strip | 28 | 2 | 32,869.102 | 1,854.450 |
| 25 | early ref | 25 | 4 | 32,197.950 | 1,779.979 |
| 25 | early strip | 25 | 3 | 32,208.322 | 1,766.960 |
| 25 | late ref | 25 | 3 | 32,308.017 | 1,780.480 |
| 25 | late strip | 25 | 4 | 32,306.406 | 1,785.699 |

Compare the cuts at **the same order**. The last two columns are changes to the total number of locally qualified post-check quads and to the mean area-error statistic in the engine’s reported units. An increase in area error is unfavorable.

| Charts | Candidate − comparator | At 20 µm, mm | At 40 µm, mm | At 80 µm, mm | Quads at 1.25 | Area error |
|---|---|---:|---:|---:|---:|---:|
| 31 | Early Strip − Early ref | −1.245 | +4.848 | +0.893 | +38,192 | +0.000178 |
| 31 | Late Strip − Late ref | +2.208 | −3.185 | +0.822 | +5,943 | −0.000053 |
| 25 | Early Strip − Early ref | +17.745 | +10.372 | +19.266 | +77,324 | +0.000806 |
| 25 | Late Strip − Late ref | +4.136 | −1.611 | −8.477 | +21,974 | −0.000184 |

The net changes in matched length are small relative to the covered lengths of tens of meters. Gross gains and losses are often much larger than their difference. For instance, the early comparison on the 25 additional exports gained 533.0 mm of coverage and lost 522.6 mm. Summed longest runs decreased by 13.0 mm in the same comparison. Comparing Late Strip to an early reference conflates two decisions. At 40 µm changing the order on the reference alone added 32.169 and 110.067 mm in the two groups. Switching from that late reference to Late Strip then lost 3.185 and 1.611 mm. The results do not support a universal improvement to trace continuity. The marked-path workflow above answers the narrower question of retaining explicitly requested steps.

### Check variation between runs

We compared the two Strip orders with the saved aggregate-by-export measurements from the earlier order study. For each comparison the original input count and area were checked before inspecting downstream output. This is a numerical sensitivity check on the same procedure.

| Charts | Order | Change in post-check quads | Change in quads at 1.25 | Same 1.25 count, charts |
|---|---|---:|---:|---:|
| 31 | early | 0 | 0 | 31 |
| 31 | late | −3 | +2 | 29 |
| 25 | early | −4 | 0 | 25 |
| 25 | late | +2 | +2 | 23 |

The earlier benchmark-only trace run and this complete replay agree to three decimal places on the net changes at 40 µm (+4.848 mm with the early order and −3.185 mm with the late order). Some final quad counts still differed.

[31, geometry](results/cross_measures_bench.json) · [31, traces](results/cross_traces_bench.json) · [25, geometry](results/cross_measures_extra.json) · [25, traces](results/cross_traces_extra.json)

### Repeat a pair of final-raster measurements

Use the trace bundle prepared above. The inputs are the two saved surfaces **after** flattening and their post-checks, in the original PHercParis4 XYZ frame. They can differ in raster size.

```bash
python tools/resampled_traces.py prior-flat.tifxyz alternative-flat.tifxyz measured --paris4 curves.npz
python tools/resampled_traces.py prior-flat.tifxyz alternative-flat.tifxyz restricted \
    --paris4 curves.npz --restrict parent.tifxyz
```

For same-grid additions supply `--extension --verify` to recheck monotonic support and compare the incremental nearest-triangle computation with a full assignment. A larger set of eligible cells can still **lose a matched step** when its closest location changes. Merge across the same input group before counting, for example `python tools/trace_tool.py merge totals.json trial01 trial02 --paris4 curves.npz`. Use the output directories of the same comparison on two different charts. Never add per-chart lengths when the charts overlap.

## A different comparison on already checked rasters

In the original [margin trial](MARGIN.md) we compared an extended-screen baseline with its own added samples. The broader proposal added a net 4.061 mm and 8.027 mm at 40 µm for the two respective groups. The [one-voxel conservative subset](PULLBACK.md) gave **+3.428 mm and +2.667 mm**, each losing one step of about 0.0192 mm after reassignment. Changes in the sums of longest runs were +0.168 mm and zero. This measures the first conservative answer. It is separate from the four-arm comparison and from the subsequent optimization of count at fixed source addresses.

[Broader proposal, 31](results/delivered_fibers_bench.json) · [Broader proposal, 25](results/delivered_fibers_extra.json) · [Conservative, 31](results/certified_fibers_bench.json) · [Conservative, 25](results/certified_fibers_extra.json) · [Ink positions](EXTERNAL.md)

## Sensitivity of the four-arm comparison to the reference solver

The frozen reference is a specific operator and policy, with a time budget. It can make different choices on the same input. The initial [pre-flattening transfer experiment](results/transfer.json) ran the operator with SciPy 1.18.1. For the fresh crossed replay we rebuilt the numerical environment with SciPy 1.13.1. We noticed small differences in input mask retention. We therefore also generated **every additional reference** using the older experiment's library version, kept the downstream software and thread counts the same, and compared against the identical saved Strip outputs. This is a sensitivity check on the 25 additional PHercParis4 ranges. No arm of the main comparison was replaced.

The policy fingerprint and contact constraint counts were the same. The two freshly generated masks differed on all 25 charts, at a total of 906 positions. Only two early inputs and two late inputs to the engine were byte-identical across the reference runs. Relative to the initial archived measurements, the maximum absolute change in retained input area was 0.001372 percentage points in the 1.13.1 environment and 0.001200 points in the 1.18.1 environment. The counts of changed pre-flattening pass decisions were 0 and 0, respectively. Matching a fraction would not establish mask identity.

| Reference environment | Early Strip − reference, 40 µm | Late Strip − reference, 40 µm |
|---|---:|---:|
| SciPy 1.13.1 | +10.372 mm | −1.611 mm |
| SciPy 1.18.1 | +10.016 mm | −1.191 mm |

Counts include the effects of recomputing a time-limited solution and rerunning a multithreaded flattener. The difference cannot be attributed solely to a library release. We used the same packages for both downstream comparisons. [Numerical versions and paired results](results/reference_versions.json)
