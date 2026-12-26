# Reproduce the windows and measurements

[Overview](README.md) · [What was measured](RESULTS.md) · [PHerc0332 sources and attribution](../reconnect/SOURCES.md)

Use Bash on Linux or WSL. Keep this directory and [reconnect](../reconnect) side by side. The scripts use the same NumPy and PyTorch modules as the original Sheet Center release. Use fresh destinations and a dedicated, trusted cache. The examples write only to the named output trees and caches. Do not publish the generated files.

## Environment

For a CPU-only simulation, follow the [quick start](README.md#start-without-scan-data). For the Oxford paths, first install a suitable [PyTorch build](https://pytorch.org/get-started/locally/) for your accelerator in an isolated Python environment. Then run the following from this directory.

```bash
export PYTHONPATH="$(cd ../reconnect && pwd)"
export TORCHDYNAMO_DISABLE=1 VC_DISABLE_NATIVE_SPIRAL_SAMPLING=1 FIT_SPIRAL_TRITON=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m pip install -r ../reconnect/requirements-oxford.txt
python -B -m unittest discover -s . -p 'test_*.py'
python -B check_study.py
```

The file check does not use the network. For real data read the [access and distribution terms](https://dl.ash2txt.org/LICENSE.txt) and [model information](https://huggingface.co/scrollprize/winding_surface_model_v2) first. If authorized, `--fetch` permits downloads. This includes external Python code and checkpoint files in the original workflow. The loader verifies the pinned sources and model files before use. A GPU is needed for Atlas inference. A completed field can be projected on a CPU.

## A short real example

Allow at least 15 GB of free disk for this example. These commands use one FR20 initialization. The second command reuses the field, the s1 checkpoint and the CT cache from the first command.

```bash
python -m delivery.ox_workflow initial --cache small-cache --fetch --contacts --workers 6
python continue_strip.py initial small-cache extended --contacts --fetch
```

Open `extended/joined/review/review.html`. The command reads the first window, projects its neighbor and compares all 385 shared columns. The two sets of coordinates and their displacements must match element for element. The join keeps the first window and appends only the non-duplicate columns from the next. It then checks that *each input* can be sliced back out of the result unchanged.

If the field was created elsewhere, select a fresh destination and reproject both pieces locally. This reuses the saved correction. To avoid the optional CT review and work fully offline, run the following with an intact cache.

```bash
python continue_strip.py initial small-cache rechecked --reproject --contacts --no-review
```

The original run is never overwritten. Reprojection saves the new first window separately. A persistent mismatch stops the join. Confirm the same model, field, orientation, sampling and runtime before investigating any discrepancy.

## Choose a window

The example uses a fixed spiral height interval, expressed in L2 working voxels in the fit frame. The start and stop are inclusive. Their difference must be a multiple of four and at least 128. The turn parameter is the integer start of a full turn. There is an extra eighth of a turn on each end. Keep this range inside the supported correction region.

```bash
for turn in 50 51
do
    python pair_window.py "piece-$turn" --seed s1 \
        --data small-cache/data --plan small-cache/plans/strip.json \
        --field initial/band.npz --turn "$turn" --start 3022 --stop 3278
done
python join_windows.py wider piece-50/sheet.npz piece-51/sheet.npz \
    --contacts --ct small-cache/ct --fetch
```

You can join more consecutive windows in ascending order, with identical height and angular spacing. They must come from one Band field and one FR20 fit. The scripts do not stitch unrelated manual meshes.

- For geometry alone, omit `--ct` and `--fetch` from the join. The `--contacts` check uses Numba. It produces intersection counts and a proximity table even without CT.
- To focus CT reads on a small number of warnings, keep `--contacts --ct small-cache/ct` and add `--alerts-only`. Include `--fetch` only to permit missing CT downloads.
- A proximity pair is separated by more than three grid steps along at least one axis, but by at most 70% of the nominal grid spacing in 3D. The table uses zero-based indices on the joined grid. It distinguishes new, retained and resolved pairs. The local page displays up to six new examples, closest first. These tests can miss contacts between sampled locations.
- All real tifxyz coordinates are written at L0. Do not multiply them by four again. The grid is uniform in the fitted frame, so the physical sampling interval can vary. A valid mask means the coordinates exist. Check the tissue before tracing or flattening.

For a larger area, use `full` or `far` below. The final near demonstration of the warning used the full plan, turn numbers 50 and 51, and working heights 3250 through 3506. It differs from the short example.

## Measure the near region

The expensive step is inferring the 5,572 Atlas cubes. If you already ran the [original full experiment](../reconnect/REPRODUCE.md), use those paths. Otherwise start in this directory and run the following. Reuse one completed cache in sequence.

```bash
python -m delivery.ox_workflow near-s1 --scope full --cache near-cache --seed s1 --fetch --contacts
python -m delivery.ox_workflow near-s2 --scope full --cache near-cache --seed s2 --fetch --contacts
python window_measure.py near near-cache/data near-cache/plans/full.json \
    near-s1/band.npz near-s2/band.npz near-measure --fetch
python window_report.py near near-measure near-measure/report.json
python verify_pair.py near-measure
```

The additional commands inspect the patch centers, fibers, line scores and physical line distances. The matched manual line metric is also documented in the [first study](../reconnect/RESULTS.md). The two windows are scored independently. They are never added up to claim a promotion.

## Build the far region

The far field covers 409 height samples, 1,024 angular samples and 209 radial nodes. It uses **8,941** CT cubes across **8,278** CT chunks. Plan for a high-memory machine and ample free disk. We used an A100 with 40 GB of accelerator memory and about 83 GB of host memory, and recommend at least 50 GB of free disk for the far workflow. The full experiment can take several hours. The actual resources depend on the runtime.

```bash
python far_window.py plan far --fetch
python far_window.py separation far --old-plan near-cache/plans/full.json
python far_window.py tiles far --fetch --workers 7

for seed in s1 s2
do
    python far_window.py coordinates far --seed "$seed" --device cuda --fetch
    python far_window.py solve far --seed "$seed"
    python far_window.py view far --seed "$seed" --fetch
done
```

The separation step is a diagnostic if both plans are available. Skip it when building only the far region. The GPU projection checks every 997th node against a CPU inverse using the same inputs. If the maximum discrepancy exceeds 0.05 voxel, do not use the GPU positions. Use the CPU coordinate path in a fresh destination. The probability sampler, displacement estimator and bounds are the original implementation. The view stage exports one matched pair for each initialization, starting at height 5350 with 501 rows and a turn index of 50.

The application steps above do not request the held patch grid or manual references. Once both estimates are complete, run the evaluation on CPU. The `--fetch` flag here enables the scoring inputs.

```bash
python window_measure.py far far/data far/far.json \
    far/band-s1.npz far/band-s2.npz far-measure --fetch
python window_report.py far far-measure far-measure/report.json
python verify_pair.py far-measure
```

The evaluation folder includes per-center and per-fiber data. Keep it private. The distributed summaries in [results](results) contain no individual trajectories, CT samples or surfaces. Results can differ slightly between hardware and library versions.

## Inspect the far surfaces and local warnings

The following commands use either completed far view. Repeat with `s=s2` for the second fit. The signal and triangle checks use different criteria. Use `--fetch` only with permission.

```bash
s=s1
python -m delivery.ox_inspect "far/view-$s/sheet.npz" far/ct "far/alerts-$s" --fetch
python face_change.py "far/view-$s/sheet.npz" "far/flags-$s" --ct far/ct --fetch
python check_sampling.py far/data far/far.json "far/band-$s.npz" \
    "far/view-$s/sheet.npz" "far/flags-$s" "far/sampling-$s.json"
```

Open `warnings.html` in the alerts folder for weak CT and `triangles.html` in the flags folder for changes in face normal and intersections. The latter groups adjacent flagged cells and shows one site from each group. Keep `locations.json` private.

The [sampling diagnostic](OX_FACE_NOTE.md) reprojects small neighborhoods around the warnings. Fourfold and eightfold sampling refine both axes, so the triangle counts rise by factors of 16 and 64. Compare rates with the appropriate denominators. The original meshes and scores stay unchanged.

## Numerical diagnostics

```bash
python roundtrip.py far/data probe-roundtrip.json
python physical_check.py far/data reference-roundtrip.json
```

These use the unmodified FR20 fits, after installing the evaluation inputs. The first measures the residual of mapping from spiral coordinates to CT and back. The second measures the opposite round trip at CT references and bounds the effect of substituting the round-tripped references in the fixed-correspondence metric. Neither bound applies to changing a winding assignment.

## Protocol and file layout

The [patch comparison](OX_PATCH_DISTANCE_PLAN.md), [far study](OX_FAR_PLAN.md), [numerical note](OX_CLOSURE_NOTE.md) and [local sampling note](OX_FACE_NOTE.md) were recorded locally in that order. The checksums retain their original relative names. The verifier maps the research folder `supplement/` to this directory and `output/center-final26/` to the sibling `reconnect/`. These records document our choices. They are not third-party preregistrations.

The original archive-specific runners in `graph_centers.py` and `graph_summary.py` check particular file digests from the first study. Use `window_measure.py` and `window_report.py` for the supported reproduction path. They reuse the same geometry and statistical functions and validate the inputs supplied by the current workflow. The additional `verify_pair.py` checks arithmetic from the saved observations using NumPy. Use ordinary Python with assertions enabled.
