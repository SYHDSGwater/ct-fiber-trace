# What survived the cut?

**The main result is a change to the surface.** Four reference excisions that broke an important connected piece can be replaced by cuts that keep it together. All 267 previously passing inputs still pass. No surviving point moved. We can also give a checkable reason why cutting alone cannot fix the two remaining failures under this test.

[Try a matched comparison](https://colab.research.google.com/github/SYHDSGwater/ct-fiber-trace/blob/main/connected-cuts/ConnectedCuts.ipynb) · [Test the two limits](https://colab.research.google.com/github/SYHDSGwater/ct-fiber-trace/blob/main/connected-cuts/HardCases.ipynb) · [Run locally](REPRODUCE.md) · [Aggregate records](results)

## A comparison with the released excisions

We used the [Windcheck v0.3.2 topology benchmark](https://github.com/joe-carr-data/windcheck/releases/tag/v0.3.2). Its authors supply the input identities, two-diagonal crossing witnesses, reference masks and connectivity test. These are a published research comparison. They do not establish which winding a surface actually belongs to.

* **Input match.** 273 of the 274 eligible operands matched the released file hashes. A Scroll 5 source at the live public location had changed. It is excluded from every paired count. Of the 273 matches, 170 were direct, six used packaged displaced bases and 97 were restored using upstream records. The 103 prior displacements belong to the common inputs. The cut itself never alters a surviving position.
* **What counts.** A quad requires all four vertices and all six pairwise distances at most 60 coordinate units. Its area averages both diagonal tessellations. On these quads, take the largest input components until at least 99.9% of the input area is represented. Each such component must have a single surviving fragment with at least 90% of its own original area. The primary comparison allows quads meeting at a corner to connect.
* **How we checked.** We evaluated both profiles, wrote the cut grids and reread them. Area and Strip produced identical masks on 140 inputs. Across the resulting 406 distinct exports, retained vertices matched exactly and a new historical two-diagonal census found zero transverse contacts. We used the published evaluator and a reader coupled to the [original Villa predicate](SOURCES.md). Grazing and coplanar events remain. The later numerical screen below addresses a specific additional failure mode.
* **Development exposure.** The six problem cases and one tutorial were known. Additional examples informed the choice of prices and search. The study compares algorithms at fixed operands. It is not a blind trial. All four primary rescues come from the same PHerc0814 acquisition. The exports overlap. The 90 initially clean cases count as ties.

### Main figures for the 273 matched exports

| Measure | Published | Area | Strip |
|---|---:|---:|---:|
| Exports passing the core test | 267 | **271** | **271** |
| Failed components among 382 tested | 26 | **3** | **3** |
| Omitted vertices | 216,754 | 223,041 | 222,959 |
| Original eligible area retained | 99.45749% | **99.46935%** | 99.46716% |
| Sum of the largest fragments per input component | 99.36041% | **99.39218%** | 99.38242% |
| Area remaining after three-step strip cleanup | 90.48361% | 90.55819% | **90.63859%** |

The coverage rows pool area in squared grid coordinate units, weighted by original eligible area. Different scans have different voxel pitches. These totals are not square centimeters of unique papyrus. A larger number of omitted vertices can still cost less area because neighboring omissions can affect the same quad. No new vertices are generated.

| Paired direction against the published cut | Higher | Tied | Lower |
|---|---:|---:|---:|
| Area, original coverage | 97 | 156 | 20 |
| Area, after cleanup | 95 | 156 | 22 |
| Strip, original coverage | 63 | 122 | 88 |
| Strip, largest fragment per component | 36 | 122 | **115** |
| Strip, after cleanup | **151** | 120 | **2** |
| Strip, after cleanup on the other 176 crossing-bearing inputs | 147 | 29 | 0 |

A tie is an absolute difference of at most 10⁻⁹ of input area. The 176 exclude the six exceptions and tutorial. Do not treat that row as an untouched test set. The median per-export change after cleanup was only +0.0032 percentage points. At a threshold of 0.1 percentage points, 55 improved and one declined. Choose Area for an unprocessed export and check the alternative on the particular region of interest. A pooled improvement can mask a local loss.

### Where the effect comes from

The optional [strip preprocessing](protocol/STRIPS.md) masks invalid Z positions, erodes a vertex mask and selects its largest four-connected component by count. We ran the upstream cleanup on each complete export as a potential strip. Real strips can be assembled from multiple windings. The full-scroll Lasagna route is different. Here the test is applied to the **same** raw cut at each erosion depth. A depth of zero still selects a component.

| Erosion steps | Higher / tied / lower, Strip | Pooled difference in percentage points | Net eligible quads |
|---:|---:|---:|---:|
| 0 | 59 / 123 / 91 | +0.00729 | +13,563 |
| 1 | 137 / 121 / 15 | +0.15247 | +182,697 |
| 2 | 148 / 120 / 5 | +0.10113 | +120,888 |
| **3** | **151 / 120 / 2** | **+0.15498** | **+182,913** |
| 4 | 148 / 120 / 5 | +0.17701 | +208,110 |
| 6 | 145 / 121 / 7 | +0.25854 | +307,030 |

Both three-step losses occurred in the known problem cases. In the `cost` example the weakest component rose from 3.39% to 96.95% at the expense of 0.785 percentage points after cleanup. In the `bridge` example a rescued narrow bridge can disappear in that later operation. In `five`, a localized gain after cleanup accompanies a small decline in the weakest original component. The matched CT viewer shows both gains and sacrifices.

The same calculation grouped by the 12 source labels gave seven higher and five unchanged. Weighting each source equally gives +0.10186 points. Omitting one source at a time and pooling the rest gave +0.07372 to +0.28818 points. These are sensitivity checks. They do not make overlapping exports independent.

**Spatial overlap.** A new mask may retain a region already represented by a nearby fold. For 222 exports with a registered physical frame in seven scans we restricted to in-bounds geometry and estimated the directional difference in changed area more than 40 µm from the other output. Sampling used 64 uniformly distributed points on each changed triangle under each split. The sum across exports was +37.79 cm², with 138 positive, 80 tied and four negative. The 95% sampling bound of 0.0321 cm² concerns numerical integration only. Taking one large in-frame input per scan gave +7.73 cm² across seven exports. Nearby folds, duplicated outputs and incorrect layers remain possible. Neither quantity is a discovery of new surface. [Measurements](results/benchmark.json)

## A second group with a stronger comparator

The additional study used 42 non-archive exports from seven source groups. Ten had no historical transverse contacts. Several share material with each other or the main set. First we compared against an internal greedy control. We then ran Windcheck's unmodified, time-limited `select_global_frozen` on the same coordinates and conflict sets. These 42 surfaces do not have original Windcheck certificates. We measured its selection component, without any upstream pre-displacement. [Design](protocol/TRANSFER.md) · [Operator comparison](results/transfer.json) · [Simple control](results/additional.json)

| Measure | Frozen selector | Area | Strip |
|---|---:|---:|---:|
| Core passes | 39 / 42 | 40 / 42 | 40 / 42 |
| Original coverage | 99.39680% | 99.40897% | 99.40391% |
| Higher / tied / lower | — | 28 / 14 / 0 | 27 / 11 / 4 |
| After cleanup | 67.87802% | 67.90840% | 68.05032% |
| Higher / tied / lower | — | 23 / 14 / 5 | 31 / 11 / 0 |
| Largest-fragment coverage | 99.34599% | 99.35422% | 99.33841% |
| Higher / tied / lower | — | 25 / 14 / 3 | 11 / 11 / 20 |

The additional rescue was on PHercParis4. The affected input component represented only about **0.023% of that grid's area**. Its largest surviving piece increased from 75.12% to 99.08%. The weakest of all core components went from 75.12% to 95.12%. Switching to edge-only connectivity changes this example substantially. Do not equate passing the benchmark criterion with a fully connected physical sheet.

**Control for replay drift.** On the six known exceptions and one tutorial input, the freshly run selector had the same pass/fail status as the archived reference on all seven. Only two output masks matched exactly. The largest absolute difference in weakest component was 7.63 points. Use the archived derivatives for the benchmark comparison. Timing, hardware and solver scheduling can change a newly run reference. The pooled figures above describe one measured same-input run.

**Support definition.** Some inputs extend beyond their CT frame. For the extra 42, a separate experiment rebuilt the affected inputs on positive Z, changing the set of core components. Against the simple control the result was 37 to 40 passes, with 31 higher, 11 equal and zero lower after cleanup. This result has a different denominator. [Positive-Z experiment](results/positive_only.json)

## Checking a second definition of contact

A shallow intersection can fall outside the historical transverse label. The [second screen](protocol/DEPTH.md) tests positive penetration greater than 10⁻⁷ voxels on both tessellations. It supplements the historical rule. It uses floating-point arithmetic and deliberately does not forbid every possible touch. The graphs below count **distinct quad pairs**, combining events on both diagonals.

| What was checked | Benchmark | Additional |
|---|---:|---:|
| Historical input pairs | 1,636,306 | 750,979 |
| Extra pairs found by the second test | 27,613 | 21,234 |
| Exports with at least one additional pair | 132 | 31 |
| Pairs still present in ordinary Strip | 5,800 in 106 grids | 13,824 in 29 grids |
| Pairs still present after solving the union | **0** | **0** |
| Distinct extended exports reloaded, Area and Strip | 411 | 73 |

The published benchmark cuts had 6,160 remaining pairs under the second rule on 107 inputs. The historical predicate is applied as originally defined. The two rules count different things. The combined solver still leaves grazing and coplanar events. For example, its benchmark Strip output contained 1,853 grazing and 633 coplanar records.

Under the union, the benchmark Strip profile retained 99.46332% raw area. After cleanup it retained **90.62323%**, versus 90.48361% for the archived cuts, with 148 higher, 120 tied and five lower. Against the newly run frozen comparator on the additional 42, 30 were higher, 11 tied and one lower after cleanup. The combined rule asks more of the new cut than of the reference in these rows. For the same-rule comparison use the first two tables. [Extended measurements](results/strict_depth.json)

## How many cases can pass if we can only delete vertices?

For any conflict between two quads, at least one must be lost. Assign an integer charge to each conflict, capping the incident sum at each quad's area rounded **down**. Each lost quad can pay for every incident conflict. Thus the sum of charges is a lower bound on lost area. Compare ten times that lower bound to an upper enclosure of the component area. A strict excess rules out retaining 90%, even without asking for connectivity. The arithmetic check uses the sampled coordinates as given and conditions on the measured graph and required components. It does not depend on a solver reporting optimality.

We also tested a stricter definition of adjacency. Instead of joining quads at one common corner, require a shared edge on both input and output and reselect the core. A separate [small-component retry](tools/component_retry.py) proposes feasible local patterns, locks their vertices and checks the entire written result. A retry must pass both its chosen adjacency test and the historical one. It may spend at most 0.1 percentage points of raw coverage. This exploratory feature was developed on the misses. Its two extra rescues are not counted in the first table.

| Inputs | Adjacency on both sides | Ordinary reference¹ | Strip with both contact tests | After optional retry | Upper bound on possible passes |
|---|---|---:|---:|---:|---:|
| 273 benchmark | Corner or edge | 267 | 271 | 271 | 271 |
| 273 benchmark | Shared edge | 267 | 271 | 271 | 271 |
| 42 additional | Corner or edge | 39 | 40 | 40 | 40 |
| 42 additional | Shared edge | 37 | 37 | **39** | 39 |

¹ The reference column in this sensitivity test uses the published cuts and the **simple greedy** additional control. Each upper bound follows from a witness in every remaining failed export, independently for the historical and combined graphs. The matching feasible cuts establish the maximum **number of passing exports on these inputs**, under the fixed-input, fixed-connectivity, omission-only model. There is no assertion that total area, topology, parameterization or a different formulation is optimal.

Two additional edge-defined cores improved from 59.62% to 91.66% and from 41.10% to 94.42%. If only the output uses shared edges while the input still joins corners, the benchmark Strip pass count becomes 270. One apparent break is already present before cutting. Report which graph was used. [Sensitivity counts](results/connectivity.json) · [Obstructions and retries](results/component_retry.json)

One of the two failed benchmark inputs can be brought above the gate using a separately specified quarter-voxel displacement. The other has an obstruction even under a one-voxel motion budget in a more restricted geometric model. See [Movement and limits](MOTION.md). Neither result changes any fixed-geometry number above.

## Independent replays and scale

* Fresh Linux runs and the initial Windows runs produced identical logical vertex masks in all **630** Area and Strip comparisons on the 315 ordinary inputs under the historical rule. This is equality of removal decisions, not a claim that TIFF file containers or floating point reductions are bitwise identical. [Replay audit](results/linux_replay.json)
* Planning both profiles on the 273 matched grids took about 408 seconds in aggregate with a median of 0.25 seconds per grid. This excludes restoring inputs, building the geometric checks, additional runs, writing and reloading files, and CT processing. It is not an end-to-end or comparative speed benchmark.
* The separate sparse implementation processed one 82,022,025-position chart with a peak measured resident set of 2,957,368 KiB, taking 179 seconds including input and output geometric checks on Linux with four threads. It omitted 25,051 vertices, retaining 99.92949% of eligible area. The final historical transverse count was zero. The stored dimensions and a source metadata field differed, so the physical scale needs review. This case uses the TIFF shapes, a smaller search and no physical area claim. [Large input](results/large.json)

[Reproduction and commands](REPRODUCE.md) · [Detailed protocols](protocol) · [Acknowledgments](SOURCES.md)

## Sensitivity to regenerating the reference

For the [resampled trace study](TRACES.md) we repeated the unmodified Windcheck mask selection on **all 42 additional inputs** under SciPy 1.13.1. The earlier transfer experiment used 1.18.1. This is a time-limited optimizer. Byte-identical masks cannot be inferred from the policy fingerprint. We kept the original Strip alternatives fixed and checked each reference file again with the historical header.

The same 39 reference charts passed in both runs. Strip passed 40, with one rescue and no new failure. After the three-step cleanup, Strip retained more area on 31, tied on 11 and lost on zero in **both comparisons**. The pooled change was +0.17230 percentage points in the earlier comparison and +0.17140 in the replay. The two references differed by as much as 0.02389 percentage point after cleanup on a chart. These differences can reflect both time and numerical choices. Downstream fiber and ink support require [separate measurements](EXTERNAL.md).

[Replay aggregates](results/reference_replay.json) · [Initial comparison](results/transfer.json)
