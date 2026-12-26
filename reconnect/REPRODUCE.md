# Run the Oxford workflow

[Overview](README.md) · [Measurements and caveats](RESULTS.md) · [Input sources](SOURCES.md) · [Tutorial](SheetCenter.ipynb)

The examples use Bash and a fresh environment. All paths below are relative to the directory containing this file. The commands create new outputs. Give each result a new name. Keep real scan data and derived files private.

## A. Check the installation

For a small CPU-only demonstration, use Python 3.11–3.13.

```bash
python -m pip install -r requirements.txt
python -m gaps.sheet_center demo demo-output
```

Open `demo-output/review.html`. The example should report 63,945 vertices, an initial mean error near 2.54 voxels and an adjusted error near 0.59. One area has deliberately missing evidence. You can inspect the two coordinate grids under `synthetic-before/` and `synthetic-after/`.

For real data, use Linux or WSL. Install PyTorch for your accelerator first, following [the PyTorch installation instructions](https://pytorch.org/get-started/locally/). Then run the following.

```bash
python -m pip install -r requirements-oxford.txt
python -B -m unittest discover -s tests
export TORCHDYNAMO_DISABLE=1
export VC_DISABLE_NATIVE_SPIRAL_SAMPLING=1
export FIT_SPIRAL_TRITON=0
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
```

We tested the CPU code on Python 3.12 with PyTorch 2.10.0, NumPy 2.3.5 and SciPy 1.18.1. The full GPU repeat used a hosted A100 with 40 GB, Python 3.13.18, PyTorch 2.14.1+cu130 and NumPy 2.4.6. The first inference run used an L4. Both GPU runs used the published Atlas v2 EMA weights. The subsequent fit, mesh projection and paired scoring use CPU operations for FR20.

## B. Build a pair of surfaces

Read the [data terms](https://dl.ash2txt.org/LICENSE.txt) and [software and model references](SOURCES.md) before enabling downloads. Use an empty, dedicated cache at first. The `--fetch` flag permits the program to retrieve public scan chunks, the reference source archive, the initial fit and, for band, the upstream predictor. The installer verifies the expected model and code hashes before loading. This executes software from the named sources. Work only with a trusted cache.

```bash
python -m delivery.ox_workflow strip-output --cache sheet-cache --fetch --contacts
python -m delivery.ox_inspect strip-output/sheet.npz sheet-cache/ct strip-checks --fetch
```

A strip run uses 773 CT regions and 2,761,728 inverse coordinates. It samples the central 256 working voxels in height, with 1¼ turns around the axis. The cold A100 run took 852 seconds with other work on the machine. Its 6.63 GB input cache excludes Python packages and the output folder. Plan for at least 10 GB of free disk and a machine with 16 GB of host RAM or more. A high-memory runtime is useful for the full protocol. Actual memory and disk use depend on the runtime.

| Output | Meaning |
|---|---|
| `strip-output/review/review.html` | Paired textures, displacements and scrollable CT cuts at 27 positions |
| `strip-output/surfaces/` | Original and adjusted tifxyz directories, each with X, Y, Z and mask planes |
| `strip-output/sheet.npz` | Matched vertices in working ZYX coordinates with provenance |
| `strip-output/band.npz` | Inverse displacement table in turns |
| `strip-output/record.json` | Input digests, method, scope, environment and cumulative timing |
| `strip-output/geometry.json` | Mesh and optional contact diagnostics |
| `strip-checks/warnings.html` | Selected weak-signal regions, CT cuts and displacement profiles |

Do not multiply the exported tifxyz coordinates by four again. The program has already converted them from L2 to L0. The meshes have regular sampling in the initial spiral parameters, with varying physical distances. They are unreviewed. Keep the original and inspect neighboring slices before accepting a change.

To skip Atlas entirely, try the raw CT control.

```bash
python -m delivery.ox_workflow gray-output --cache sheet-cache --channel intensity --fetch --contacts
```

This replaces the network signal with brightness, while retaining the original FR20 model. It is useful for a CPU-only test. With positions, inputs and CT cached, the strip example completed in about 93 seconds with the GPU disabled. The control's field is in `gray-output/direct/lift.npz`.

## C. Reproduce the main comparison

Use both full-scope runs. The two commands can reuse the same completed CT and prediction bank. Run them in sequence to avoid concurrent cache writes.

```bash
python -m delivery.ox_workflow run-s1 --cache sheet-cache --scope full --seed s1 --fetch --contacts
python -m delivery.ox_workflow run-s2 --cache sheet-cache --scope full --seed s2 --fetch --contacts
python -m delivery.ox_compare evaluation --cache sheet-cache --s1 run-s1 --s2 run-s2 --fetch
```

Allow at least 32 GB of free disk and preferably 32 GB or more of host RAM. The 5,572-region run read 6,814 CT chunks. The bank occupied about 2.09 GB and both sets of inverse coordinates about 0.90 GB. On the A100, generating the bank took about 33 minutes while sharing the machine, excluding preparation. The inverse-coordinate calculation and patch scoring can also take tens of minutes. The workflow can run for hours depending on the host and download speed.

The **application** creates its two sheets before any scoring. It checks the full ordered bank, the input origin inventory and the mesh on disk. The **comparison** checks both records, loads the reference annotations, replays the unmodified fits in the same environment and evaluates the variants. A strip run is rejected by this comparison.

| Evaluation artifact | Expected interpretation |
|---|---|
| `physical.csv` | Two controls and two adjusted measurements under two assignment rules |
| `paired.csv` | The median-assignment mean24 change should be near −1.11 working voxels |
| `gate-replay/decision.json` | Technical decision against the local CPU replay |
| `gate-published/decision.json` | Decision using the published reference counts |
| `initial/`, `inner-band/`, `distance/` | Detailed private measurements needed for the comparison |

The reported measurements are paired differences. Do not require every floating-point result to match across software versions. The first published experiment and the second device run both produced the geometry verdict. Individual threshold counts can vary. Compare the [aggregate tables](results/README.md), and report a changed verdict or direction.

### Move a completed bank to a CPU

Keep `data/`, `plans/full.json`, `positions/full/` and the complete `tiles/full/v2-cuda/` directory under one cache root. Include `ct/` to regenerate the real textures offline. A complete bank includes its `complete.json` file. Copy its original path and contents as a unit. The device label records the producer of the bank. Leave the option at its default of CUDA when reusing a CUDA bank on a CPU.

```bash
python -m delivery.ox_workflow local-s1 --cache sheet-cache --scope full --seed s1 --no-review
python -m delivery.ox_workflow local-s2 --cache sheet-cache --scope full --seed s2 --no-review
```

The program can reuse the checked predictions without loading Atlas. In a fresh Linux working directory with CUDA disabled and no Atlas weights, these two export-only commands took 252 and 266 seconds while running concurrently. The exported positions agreed exactly with both full-scope meshes from the original L4 predictions. [The offline score check](results/replication/offline.csv) reran section C on those products. A missing or changed file prevents the correction from being saved. A raw scan is unnecessary for this export-only path. If you also want to evaluate offline, first retain the full public scoring inputs obtained in section C, including the frozen source, the promotion script and the graph coordinates.

### Recover an interrupted run

Use the same cache and a new output directory. Completed tiles are rechecked. If a transfer stopped midway through a model, source file or coordinate array, use a new dedicated cache for that component or a fresh cache. A checksum mismatch never authorizes an overwrite. Do not concatenate partial banks from different frameworks or devices. For a lower-memory run keep the strip preset and reduce `--threads` and `--workers`.

## D. Additional checks

[Protocol commands](EXPERIMENTS.md) cover the original study arms, the late-rounding comparison, the historical WC21 check and the fiber endpoint. They require the full bank. These are optional for using the application.

For Villa object-store integration we used a new store and the upstream ingest and export commands. We used the original scan UUID, a scale factor of one for the stored L0 coordinates, and one stable namespace with `--derive-uuids`. For an exported surface named `X`, the patch ID is UUIDv5 of that namespace and `patch:X`. All coordinate values and mask support agreed on all four full-scope grids after export. Use a separate store when inspecting results.
