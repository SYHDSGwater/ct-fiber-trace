# Reproduce Connected Cuts

[Overview](README.md) · [Measured results](RESULTS.md) · [Data and attribution](SOURCES.md) · [Two harder cases](MOTION.md)

Run the commands below from the `connected-cuts` directory of this MIT repository. They assume a new Python environment and unused output names. The Python-only quick start runs on Windows and Linux. The optional C++ geometry check and the flattening experiment were tested on Linux under WSL 2. No GPU, account token or remote inference is needed.

**Data use.** The simulation requires no scroll files. Before trying a real case, check that your use is authorized by the [data license](https://dl.ash2txt.org/LICENSE.txt). Keep inputs, derivative files and real-data notebook outputs private. A real example contacts the public sources only when a fetch option is enabled. The notebook also retrieves checksum-bound program files if it cannot find them locally. It never mounts a drive.

## Read the results offline

Run `python tools/read_results.py` to see the gain, loss and baseline for each of the main comparisons. This command needs only the Python standard library and the adjacent `results` directory. It checks group totals, paired differences, nested areas and the reported count versus its recorded upper bound. To check the geometry itself use the procedures below. In particular, [the proof checker](SELECTION.md#use-a-paired-output) reconstructs constraints on a specific saved pair.

## First run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tools -p 'test_*.py'
python tools/run_cut.py demo toy
```

Use Python 3.11 or newer. On Windows activate with `.venv\Scripts\Activate.ps1`. The first run can take longer while Numba compiles functions. The demo writes three alternatives, a synthetic original, a comparison record and `toy/example.svg`. The synthetic chart has an analytically known pair list. With no executable supplied the demo checks those pairs and reads the written grid again. Supply `--kernel build/sweep` to independently remeasure the contacts.

Three tested environments included Python 3.12 with NumPy 1.26.4 and SciPy 1.13.1, Python 3.12 with NumPy 2.5.5 and SciPy 1.18.1, and a hosted Colab CPU runtime with Python 3.13. The dependency file lists lower bounds. Environment, compiler, solver and thread scheduling can change timings, numerically tied optimization choices and rasterization near boundaries.

## Compare a real case

```bash
python tools/run_cut.py example bridge bridge-cut --cache cache --fetch --review --spatial
python tools/wide_view.py bridge bridge-cut bridge-wide --cache cache --fetch
```

The first command fetches a checked release archive plus the three source planes, their metadata and selected CT chunks. The solver reads the **input conflicts**, writes a proposed surface and checks it before reading the answer mask. A render is generated locally in `bridge-cut/local-ct/review.html`. The second command covers a larger field and can download hundreds of MB of additional chunks. Open `bridge-wide/atlas.html`. Add `--site 1` with a new destination to inspect the second site. The wide page displays the same input triangles at multiple CT depths, with curves linked to the sampled XY sections. The contours refer to depth zero. It does not interpolate across a gap.

The [CPU notebook](ConnectedCuts.ipynb) provides the smaller matched view with the same numerical code. Its default is synthetic. In a test with a separate hosted CPU runtime, the synthetic case took about 18 seconds. The five small CT comparisons took about 48–189 seconds each, including setup and retrieval in that environment. The two obstruction examples ran in about 49 and 97 seconds. The code was supplied locally to the test kernel. These times do not include the code fetch in an empty runtime, a C++ recensus or the larger-field viewer.

| Example name | Purpose |
|---|---|
| `bridge` | PHerc0814. A route through two almost separated pieces. |
| `cost` | PHerc0814. A recovery with worse post-erosion area. |
| `five` | Scroll 5, PHerc0172. Inspect both retained and sacrificed regions. |
| `paris` | Scroll 1, PHercParis4. The site selection excludes windows outside the scan. |
| `four` | Scroll 4, PHerc1667. The largest named CT example. |
| `limit`, `dense` | Fixed-coordinate obstruction checks. Omit `--review` and `--spatial`. |

Examples default to Strip. Add `--mode area` to prioritize raw coverage. Reuse `cache` without `--fetch` once the needed files are present. Use a new cache if a file hash differs. A stale source is a missing observation. Do not remove the identity check to make a run succeed.

## Build a local geometric check

Use a 64-bit Linux toolchain with g++ supporting C++17 and OpenMP, plus OpenCV core headers. On Ubuntu these are available via `g++` and `libopencv-core-dev`. Run in an environment where you have permission to build and use [this version of Villa](https://github.com/ScrollPrize/villa/tree/6c180b1fb7fece631ee9affe7da0ef6f3d23109d).

```bash
python tools/build_sweep.py build --fetch
python tools/build_sweep.py depth-build --header build/vc_tifxyz_selfcross_impl.hpp --extended
CC_TEST_SWEEP="$PWD/build/sweep" CC_TEST_EXTENDED="$PWD/depth-build/extended" \
  python -m unittest discover -s tools -p 'test_*.py'
```

The first command downloads one checksum-bound source header and builds the local driver. Supply a matching local file via `--header FILE` instead of `--fetch` for offline use. The header digest is checked before compilation. Use `--include PATH` if `opencv2/core/mat.hpp` is under a different root. The second command builds a separate extended program that returns two measures. Its stream is different. Use `depth-build/extended` with `depth_cut.py`, `component_retry.py` in extended mode, `final_cut.py`, `revise.py` and `fine_strip.py`. The original `build/sweep` is still needed by the ordinary cut, reader comparisons and `finish.py`.

Both drivers handle the two standard triangulations, exclude quad pairs within index distance one and count only complete quads with six native distances at most 60 voxels. The first uses the historical Villa predicate, including its classification of grazes and coplanarity. The second also screens both directions of face and edge separating axes. See [the depth protocol](protocol/DEPTH.md). Our indexing scheme bins physical bounding boxes in slabs and assigns a common bin to each pair once. The [original header](SOURCES.md) supplies the historical narrow-phase test. Neither executable is the discontinued upstream CLI.

## Your own mesh

Supply a local `tifxyz` folder with `x.tif`, `y.tif`, `z.tif` and `meta.json`. Use three aligned single-plane float32 TIFF files, XYZ order in native scan voxels, and a two-item positive `scale` in metadata. The ordinary reader accepts an optional aligned `mask.tif` with 255 marking retained positions. It treats the full (−1,−1,−1) sentinel and nonfinite positions as absent. It rejects an ambiguous PNG mask. Supply a registered grid in its correct coordinate system. A different sampling pitch changes the meaning of a 60-voxel threshold.

```bash
python tools/run_cut.py cut /path/to/source area-cut --kernel build/sweep
python tools/run_cut.py cut /path/to/source strip-cut --kernel build/sweep --mode strip
python tools/depth_cut.py /path/to/source strict-cut --kernel depth-build/extended
```

* To protect reviewed points, add `--lock protected.tif` to either cut command. Use a nonnegative integer TIFF aligned to the **vertices**, with nonzero meaning preserve. If all opportunities to clear a conflict are forbidden the solve stops.
* `run_cut.py cut` defaults to Area. `--quick` uses the earlier route selector without the later Area/Strip refinements. The in-memory programs cap inputs at 18 million grid positions. For larger inputs see below.
* A completed ordinary run produces `review-cut.tifxyz/`, `removed.tif`, `plan.json` and `verification.json`. In `removed.tif`, 255 means removed. In the output surface's `mask.tif`, 255 means retained. A directory or a plan alone is not evidence of success. Check the return status, the verification record, the core result and the source in CT.
* Output coordinates at omitted sites are stamped with the missing sentinel on all axes. The source and its sampling grid stay separate. Metadata intentionally describes a fresh unreviewed derivative. Unrelated files from the input folder are not copied.
* The full certificate-style support can include nonpositive Z where the position is otherwise valid. The C++ counts include a separate positive-Z subset. Villa's strip preprocessor uses Z ≥ 0. The historical reader adapter drops Z ≤ 0. A different support defines a different comparison. Coverage units are squared coordinate units unless otherwise stated.

## Check against the released evaluator

Use a verified Windcheck v0.3.2 benchmark archive. The small example cache already has one. Extract just the evaluator into a new file, inspect it, then run it with our original-index reader. The program checks the exact script digest before importing it. It runs the upstream evaluation function unchanged.

```bash
python tools/make_eval.py cache topology_eval.py
export TOPOLOGY_EVAL="$PWD/topology_eval.py"
g++ -O3 -ffp-contract=off -std=c++17 -pthread -isystem /usr/include/opencv4 \
  -Ibuild tools/header_reader.cpp -lopencv_core -o build/ccreader
sid=20250926051122-auto_grown_20250926051122829
python tools/evaluate_output.py "cache/cases/bridge/surfaces/$sid" \
  "cache/cases/bridge/benchmark/$sid" bridge-cut/review-cut.tifxyz \
  "$TOPOLOGY_EVAL" build/ccreader bridge-evaluated.json
```

If you start with no example cache, `make_eval.py` also accepts `--fetch` once licensed. Expect the example to pass its core gate. A successful execution of the evaluator can also report a **failed** gate on harder examples. Inspect the record. The reader in this check uses the original Villa header's triangle indexing. It is a second path through the geometry. Neither this invocation nor the other tests imply a review by any external organization.

The [MOTION.md instructions](MOTION.md#reproduce) produce a fifth case with deliberately changed coordinates and a separately checkable obstruction for the last case. The movement check is opt-in. By default the evaluator adapter rejects changed coordinates.

## Replay the archived comparison

For this larger run, allow several GB for inputs, local release archives and uncompressed output masks and grids. Use the Python 3.12 environment in the quick start or a separate clean environment. If reproducing the historical displacements, supply a trusted LF checkout of the [Windcheck v0.3.2 release](https://github.com/joe-carr-data/windcheck/releases/tag/v0.3.2) at commit `b9f5e1364bd624b9912db7743cc6d6ea66d6e090`. Preparation verifies the exact bytes of the four imported upstream modules.

```bash
git clone --depth=1 --branch v0.3.2 https://github.com/joe-carr-data/windcheck.git windcheck-source
git -C windcheck-source rev-parse HEAD
python tools/prepare_archive.py archive-cache --engine windcheck-source/src/windcheck --fetch
python tools/run_archive.py archive-cache paired-run --kernel build/sweep --workers 2
```

Use `--case SEGMENT` in preparation and `--only SEGMENT` during scoring to test a subset first. These options can be repeated. The archive cache is independent from the small example cache. The reconstruction log, `missing.json`, `paired.csv` and per-mesh plans make omissions explicit. If both profiles select the same mask, the metric record refers to the Area copy. Skipping `--kernel` evaluates only the archived witness list, including the mask coverage test. This lighter option is not an independent measurement of surface intersections.

Some published operands are already displaced before excision. Preparation uses verified original planes, the packaged subset of corrected bases, or the historical movement journals and a previously emitted derivative to disambiguate the order of the two branches in those transactions. The candidate optimizer receives none of the reference answers. All three input coordinate-plane digests must match before a score is allowed. Different archive availability or serialization versions may reduce the count. The measured study used 170 matching direct sources, six packaged displaced inputs and 97 replayed inputs. One original had changed at the live location.

For the additional cohort, the short registry in `tools/additional.json` contains public source paths and SHA-256 digests. Run the same command without `--only` for all 42. The full download is about 703 MB. Use a fresh output with `--positive` to re-solve on positive Z. Here the CSV field `reference` refers to our simple greedy control.

```bash
extra=20260220214732-auto_grown_20260220144552896
python tools/additional.py extra-cache extra-run --only "$extra" --kernel build/sweep --fetch
python tools/frozen_reference.py "extra-cache/$extra" stronger-run \
  --engine windcheck-source/src/windcheck --kernel build/sweep
```

The second command uses the upstream time-limited `select_global_frozen` function on a common set of eligible quads, with identical eight-corner constraints collapsed as in the upstream reduction. It does not invoke the full upstream pipeline. It writes a local `verification.json`. Time-limited choices need not match old reference masks. Keep those tests separate. See the [transfer protocol](protocol/TRANSFER.md).

## Check a strip after flattening

The checks above apply to the coordinates that were actually measured. A rasterized surface emitted by a flattener has new coordinates. Recheck it. If necessary the program writes one new surface with a sparse follow-up cut.

```bash
python tools/finish.py /path/to/flattened.tifxyz post-check --kernel build/sweep
```

For a full demonstration, supply a trusted Linux `flatboi` or the extracted `AppRun` from the pinned [VC3D release](https://github.com/ScrollPrize/villa/releases/tag/vc3d-archive-latest-501806473). This is for the optional strip path. The command does not run the different full-scroll Lasagna workflow, apply ink inference or modify your source. The tested checksums were as follows.

| Asset | SHA-256 |
|---|---|
| Linux AppImage | `3931aa61634d60b652495595c47e84347f16240c513edbec008c04b698b37123` |
| Included flatboi | `bf70d7e35e7d0ccca15ae2c8d493d0f255856d938af222f5f6e49ffb5eb9e827` |

```bash
VC=/absolute/path/to/extracted/AppRun
sid=20250926051122-auto_grown_20250926051122829
python tools/finish.py bridge-cut/review-cut.tifxyz early --kernel build/sweep --appimage "$VC"
python tools/late_cut.py "cache/cases/bridge/surfaces/$sid" bridge-cut/review-cut.tifxyz late \
  --kernel build/sweep --appimage "$VC"
```

Here `sid` is the bridge ID from the preceding evaluator example. If using a standalone executable, pass `--flatboi /absolute/path/to/flatboi` in place of `--appimage`. The first command erodes the cut surface. The second erodes the original, takes the largest component and only then applies the existing cut. Both check the strip before flattening and the raster afterward. Omit the engine from `late_cut.py` to stop before flattening. The pre-cleaned strip may contain disconnected pieces and has less clearance around newly cut holes.

Inspect `early/report.json` and `late/order.json`. The `final_surface` field is relative to the respective output directory. Run `python tools/scale_check.py PATH_TO_FINAL_GRID quality.json` to check nominal sampling distortion at multiple thresholds. For an already clean grid `finish.py` writes a check record without duplicating the grid. A standalone strip check is not an assessment of shape quality or reading. [Procedure and limitations](protocol/FLATTENING.md).

## Large surfaces

```bash
python tools/large_cut.py paris19-cache paris19-result --kernel build/sweep --threads 4 --fetch-paris19
```

This opt-in example downloads approximately 985 MB. For a local input omit the download option and replace the first path. The file-backed path needs uncompressed contiguous little-endian float32 X, Y and Z, each in its own TIFF, with no extra mask. The limit is 160 million grid positions. Larger or dense intersections can require substantially more memory. The measured example had about 82 million positions. The sparse search does not use all the connectivity and strip refinements. Check `verification.json` for readback, post-census and metadata warnings. The example's shape and sampling metadata do not support an area claim in cm².

## Interpreting small differences

Costs use floating point. Tiny ties and multi-threaded flattening can change which boundary points survive. Compare the complete valid-quad sets and contact counts before interpreting a count of changed vertices. In a duplicate flatboi run on the same bridge input, the eligible count was identical and three output sample locations differed slightly. The release distinguishes exact checks of unchanged coordinates **within** each cut from reproduction of another process's floating point output. The local solver never fills missing geometry.

## Follow-up workflows

Each workflow writes to a new folder. Keep the original, masks, raster pair and software versions until you have rechecked the output. Use the exact numerical checker named by the workflow. The ordinary sweep and extended binary have different stream formats.

| Task | Inputs to retain | Run and read back |
|---|---|---|
| Change an existing cut with locks | Parent and same-grid prior | [Upgrade](UPGRADE.md#one-command-for-a-checked-revision) |
| Keep a drawn path | Parent, prior, line archive in a known frame | [Marked traces](TRACES.md) and [tutorial](ProtectATrace.ipynb) |
| Check a difficult reference | One named benchmark case | [Geometric limits](MOTION.md) and [tutorial](HardCases.ipynb) |
| Recheck an engine output | Uncut raster after resampling | [Post-check](FLATTENING.md#a-second-screen-on-the-delivered-chart) and [infeasibility tests](POST_EXACT.md) |
| Increase coverage while preserving samples | Original source, cut, two real resamplings | [Prepare a pair](MARGIN.md#reproduce-a-paired-run) and [tutorial](SourcePatch.ipynb) |
| Require a source bound on every new cell | The full pair | [Conservative delivery](PULLBACK.md) and [fixed-address selection](SELECTION.md) |
| Refine a neighborhood | Pair and zero-based quad coordinates | [Patch builder and viewer](PATCHES.md) |
| Inspect annotation coverage | Paired charts, registration, locally prepared seed archive | [External measures](EXTERNAL.md#replay-the-annotation-test) |

The main Python tests include a complete artificial input pair, retained-coordinate checks, deliberately damaged witnesses, small-grid exhaustive comparisons and independent checks of repeated area estimates. Timing-sensitive optimization, downloading remote inputs and running the official flattener are distinct from these tests. A passing set of tests does not establish the correct layer in a real scroll.

## Reproducing a particular measurement

* Run the **same** input bytes, cut profile and numerical check. A reference mask cannot simply be moved from the unflattened source to its rasterization. Look at the before-and-after filenames in the command guide for each trial.
* Set the worker counts explicitly for the numerical comparison. In the frame and selection experiments the engine used four workers. The hosted tutorial uses two. Python, compiled dependencies, CPU and exact ties can change boundary cells and break a bit-for-bit comparison. Re-read the actual grid and verify all conditions on the same pair.
* Within a real example, `review.html` is a generated private comparison. Share only allowed code and aggregate results. The notebooks in this repository are free of execution outputs.
* The records in [protocol](protocol) document the state of each experiment when planned. Their future tense refers to the decision at that time. Results and corrections are in the linked reports and [aggregate JSON](results).
