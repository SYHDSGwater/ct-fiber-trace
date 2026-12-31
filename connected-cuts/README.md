# Connected Cuts

**Keep more of a papyrus sheet connected when removing self-intersections.** Given a Vesuvius Challenge `tifxyz` surface, this tool chooses which vertices to omit, writes a separate reviewable surface and checks the result. Its ordinary cut never moves a retained coordinate. No model or GPU is required.

[Open the CPU notebook](https://colab.research.google.com/github/SYHDSGwater/ct-fiber-trace/blob/main/connected-cuts/ConnectedCuts.ipynb) · [Bring a mesh](REPRODUCE.md#your-own-mesh) · [Paired results](RESULTS.md) · [Movement and limits](MOTION.md) · [Data terms and credits](SOURCES.md)

### Start with one decision

| I need to… | Try this | What to inspect |
|---|---|---|
| Keep a narrow link on a self-crossing surface | [Connected Cuts](https://colab.research.google.com/github/SYHDSGwater/ct-fiber-trace/blob/main/connected-cuts/ConnectedCuts.ipynb) | Start with the simulated bridge. Choose `bridge`, `five` or `cost` for matching real views. |
| Preserve earlier work | [Revise a cut](UPGRADE.md) · [Protect a line](https://colab.research.google.com/github/SYHDSGwater/ct-fiber-trace/blob/main/connected-cuts/ProtectATrace.ipynb) | Check preserved positions and the cost at nearby holes. |
| Recover coverage at a cut after flattening | [Source Patch](https://colab.research.google.com/github/SYHDSGwater/ct-fiber-trace/blob/main/connected-cuts/SourcePatch.ipynb) | First run the synthetic crease. Choose `four` for a complete PHerc1667 pair and inspect the registered CT. |
| Decide whether to keep searching | [Hard cases](https://colab.research.google.com/github/SYHDSGwater/ct-fiber-trace/blob/main/connected-cuts/HardCases.ipynb) · [Final raster bounds](POST_EXACT.md) | Look for an excision limit before considering a different parameterization. |

Run the default examples on CPU with no scan files. Real examples are opt-in and regenerate the images privately. Review the [terms](SOURCES.md) first.

## A cut can spare almost all the area and still split a sheet

A crossing can disappear if you omit a corner on either of two quads. The cheaper omission can break a narrow connection. In the synthetic example below, both cuts retain more than 99.8% overall. The largest surviving piece of the vulnerable chart covers only 49.89% under the greedy cut and 99.82% under the connected route. Protecting a wider band also matters if a later step shrinks the mask.

![Synthetic paired surfaces. An area-greedy cut breaks a narrow bridge, a different cut keeps the chart connected, and a marked band protects it through erosion.](examples/example.svg)

## What worked on real surfaces

To check the headline arithmetic offline, run `python tools/read_results.py` from this directory with Python 3.11 or newer. It reads the saved [aggregate tables](results) using the standard library. For a new measurement, [rerun an example on the original data](REPRODUCE.md#compare-a-real-case).

The [Windcheck v0.3.2 benchmark](https://github.com/joe-carr-data/windcheck/releases/tag/v0.3.2) has six published excisions that remove transverse crossings but fail its connectivity check. We verified the exact inputs of 273 of the 274 eligible cases. One upstream mesh had changed. The six exceptions and tutorial were known during development.

| Question | Measured result |
|---|---|
| Can a different cut protect the large pieces? | **Four of the six** known failures pass. No new failure on the 267 originally passing inputs. The pass count goes from **267 to 271 of 273**. |
| Did we move points to do that? | No. The saved surfaces preserve the surviving coordinates exactly. The historical Villa predicate reported zero transverse contacts on both diagonals. |
| Can a downstream strip retain more? | Under the three-step [Villa strip cleanup](https://github.com/ScrollPrize/villa/blob/c85d0ea363110571e49e7ea64eb80c5d918ec9db/spiral-fitting/render_ink.py#L207-L232), Strip retained more eligible area in 151 cases, tied in 120 and lost in 2. Across exports the net difference was **182,913 complete quads**. |
| Does the cut transfer to other exports? | On [42 additional inputs](RESULTS.md#sensitivity-to-regenerating-the-reference), the unmodified time-limited Windcheck selector passed 39, Strip passed 40. After cleanup the Strip area was higher on 31, tied on 11 and lower on zero. The same counts held in a second numerical environment for the reference. |
| What about the last two failures? | Both have checkable obstructions at fixed coordinates. An **optional** move capped at a quarter voxel rescues a fifth case. For the other case, a [verified geometric bound](MOTION.md) excludes a 90% result even with one voxel of motion per vertex under the stated model. |

Each important input component has to keep 90% of its own area in one piece. The components tested together cover at least 99.9% of input area. The four excision rescues and the movement case all come from **one PHerc0814 scan**. Several exports cover overlapping material. These are engineering results. They do not indicate that a winding is correct, a new physical area has been discovered or text has been read.

## Does the advantage survive the next step?

* **After flattening.** We ran the released VC3D `flatboi` and checked the resulting rasters again. On 183 crossing-bearing benchmark inputs, the extended checks left **204,437 more complete quads** meeting a local 1.25 scale limit. The count went from 95,641,624 to 95,846,061 (+0.214%). Strip retained more qualifying quads on 128 charts, tied on 28 and lost on 27. The engine's area error often rose. The [paired results and operation-order controls](FLATTENING.md) describe that tradeoff.
* **With an existing raster locked.** The [margin workflow](MARGIN.md) never replaces an old sample. It tests [the interior of each new cell](PULLBACK.md), then [chooses which corners to keep](SELECTION.md). In a fresh comparison across 215 exports, selection retained **64,013 added cells vs 55,371** after conservative withdrawal. That is 15.61% more additions. All selected cells together are 0.049% of the original raster count. On one PHerc1667 example, the selection gain of 2,004 cells repeated on both Linux and Colab.
* **At a finer local density.** A coarse chord can leave a curved input between exact endpoints. Across 2,223 eligible test windows on other exports, 394 already met all local tests. Sampling the input and adjusting only new interior addresses when needed increased that to **1,435**, with 788 refusals. These are [standalone local surfaces](PATCHES.md), with no transition to a surrounding mesh.

![A synthetic crease across the same chart positions. Sampling the source triangles recovers a crest that linear subdivision misses.](examples/crest.svg)

**Important limitation.** Existing ink marks on one PHerc1667 chart gained complete local context. At 40 µm the union of 20 charts gained **zero** new 9 × 9 ink neighborhoods with either the wider margin or its conservative subset. This annotation comparison predates the new count optimizer. Other charts already covered those marks. In a [matched comparison on 56 PHercParis4 charts](TRACES.md#what-happens-after-running-the-real-flattener), the cleanup order mattered more than the choice of cut. At 40 µm Strip gained 4.85 mm and 10.37 mm of total support in the two groups when cutting first. When cleaning first it lost 3.19 mm and 1.61 mm. Longer total coverage could accompany shorter continuous runs. See the [external annotation checks](EXTERNAL.md).

## Try it

In the [notebook](ConnectedCuts.ipynb), run all cells with `synthetic` to stay offline after setup. For an authorized real-data inspection, choose a named case and enable data access. The notebook checks the input hashes, writes a new `tifxyz` and lets you inspect the same CT positions across methods. The separate Linux instructions include a fresh geometric census.

Or start in this directory with Python 3.11 or newer in a fresh environment.

```bash
python -m pip install -r requirements.txt
python tools/run_cut.py demo demo-run
```

Open `demo-run/example.svg`. No data download occurs in the demo.

### Three real examples worth inspecting

Use only data you are permitted to access under the [data terms](https://dl.ash2txt.org/LICENSE.txt). Do not publish the downloaded or derived images. The repository includes the code for the comparisons. It recreates real images locally and keeps the raw data out of this repository.

| Case | What to look for |
|---|---|
| `bridge` · PHerc0814 | Inspect the original cut first. The weakest piece rises from 76.98% to 95.32%. Switch to cleanup. The thin bridge itself disappears under erosion. |
| `five` · Scroll 5 | After cleanup the retained share increases from 89.58% to 90.79%. The weakest core before cleanup loses about 0.10 percentage points. Inspect the outlines in the same XY slices. |
| `cost` · PHerc0814 | The weakest component grows from 3.39% to 96.95%. The selected cut loses about 0.78 percentage points after cleanup. |

```bash
python tools/run_cut.py example five five-cut --mode strip --cache cache --fetch --review
python tools/wide_view.py five five-cut five-wide --cache cache --fetch
```

Open `five-cut/local-ct/review.html` or `five-wide/atlas.html`. In the larger 64 × 44 quad view, move along a curve to link chart positions to the XY section. Switch between nine slice heights and three surface depths. There are also cases on PHercParis4 and PHerc1667 and two examples with obstruction checks.

## Choose a tool

* **Area** favors raw coverage among the solutions that preserve important components. **Strip** can trade a small amount of raw area for extra coverage after one specific cleanup. We treat a whole export as a possible strip in this experiment. Full-scroll Lasagna follows a different path.
* **Keep a prior cut** with the [checked revision command](UPGRADE.md), which can require the same components in both adjacency conventions.
* **Protect a reviewed region** with an aligned lock TIFF. A conflict completely covered by locks is reported instead of silently moving a mark.
* **Request a stricter contact screen** with [depth_cut.py](tools/depth_cut.py). Finite tolerances matter for shallow intersections. The two criteria and their costs are [reported separately](RESULTS.md).
* **Check after resampling** with [finish.py](tools/finish.py) for the historical screen or [final_cut.py](tools/final_cut.py) for the combined screen. Flattening generates new coordinates, so a pre-flattening check cannot establish the state of the new surface.
* **Handle large planar TIFFs** with [large_cut.py](tools/large_cut.py). On one 82,022,025-position export the sparse version removed all measured transverse contacts while retaining 99.9295% of the eligible area. This version uses a smaller search.
* **Explore a bounded change of coordinates** with [one_voxel.py](tools/one_voxel.py) only for suitable returns. This path has a distinct output and a separate evaluation.

All outputs are **unreviewed**. A local absence of transverse contacts has limited meaning. Inspect holes, nearby surfaces, duplicated geometry and the correct sheet in the CT before further use.

OpenAI Codex was used extensively to implement, test and document these tools. No external adoption or organizer endorsement is claimed.

[Reproduction guide](REPRODUCE.md) · [Experiments and adverse cases](RESULTS.md) · [Experiment records](protocol) · [License](../LICENSE) · [Data and software credits](SOURCES.md)
