# Reproduce the study

Work in the extracted source directory with Python 3.11 or later. Create a
fresh environment before installing dependencies. The wheel has the tracer
and viewer. These experiments additionally use `tools/` and `study/` from the
source release. Run each output-producing command with a **new output
path**. The downloaders can reuse verified local data. The external SD2
runner can resume its own partial output.

## Offline checks

With just NumPy, SciPy and tifffile, this checks the released scores without
downloading any CT.

```sh
python -m pip install .
python -m unittest discover -v -s tests
python tools/verify_study.py
```

The default verifier checks both numerical locks, the split, block and
pooled counts, weighted error identities, paired gains, threshold rates,
coverage, ideal corrections and the budget calculations. The repository
contains aggregate evaluation tables. The optional `--runs` check below
also recomputes the summaries from individual scores you generate locally.
Both checks test internal consistency. To test actual predictions,
use the original data below. The Zarr test is optional. Enable it with
`python -m pip install ".[zarr]"`.

The numerical runs used Python 3.12.4, NumPy 1.26.4, SciPy 1.13.1,
tifffile 2023.4.12 and, when required, PyTorch 2.15.0+cpu on Windows 11.
[System and fit settings](study/skeleton/config.json) and
[training settings](study/training/run.json) are recorded separately.
Use the [PyTorch CPU distribution](https://pytorch.org/get-started/locally/)
appropriate for your machine to train or evaluate SD2.

Set BLAS and OpenMP to one thread for tracing, **before** starting Python.
This is particularly helpful on small matrix products. In PowerShell use

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
```

In a POSIX shell use

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
```

Exact timings and floating-point results vary across libraries and CPUs.
A second run with NumPy 2.5.5, SciPy 1.18.1 and tifffile 2026.11.26
repeated all 90 omitted-control cases and the first three arcs per block and
span in the main study. The largest absolute change in combined control
distance was below 0.000003 voxels. Across the 180 archived method/case
pairs the largest change in mean error was below 0.0003 voxels. The 63 tests
also ran with the Zarr 3.4.2 library, including v2 and v3 array formats.
For optional native format checks and the Python reader comparison,
see the [interoperability test](study/INTEROP.md).

## Archived skeletons

Review the [data terms](https://dl.ash2txt.org/LICENSE.txt) and the
[manual label description](https://dl.ash2txt.org/datasets/fiber-skeletons/README.txt).
The archive includes **EduceLab-Scrolls** data. See the
[attribution and source references](METHOD.md#data-and-attribution).
The 442,491,886-byte ZIP is read directly. It need not be unpacked.

```sh
python tools/get_data.py work/fiber-skeletons.zip
python tools/evaluate.py work/fiber-skeletons.zip work/quick --split test --limit 3
python tools/summarize.py work/quick work/quick-tables
```

Expect 30 paths across five blocks and two spans, with six methods.
`--limit` is for a smoke test. For the complete evaluation run

```sh
python tools/evaluate.py work/fiber-skeletons.zip work/run/skeleton --split test
python tools/summarize.py work/run/skeleton work/run/summary
python tools/review_budget.py work/run/skeleton work/run/review-budget.csv
```

The full four-part evaluation took about 31 minutes here, including input
noise, matched pairs and simulated review. Compare `work/run/skeleton/counts.csv`
with [counts.csv](study/skeleton/counts.csv). Use `(cube, span, tree,
method)` to match rows between runs, adding `location` for review.
Ignore `ms` when comparing predictions. The [case viewer](docs/WORKFLOW.md)
can replay difficult trees using the same archive.

Compare the resulting tables against [the published summary](study/summary/tracing.csv)
and [budget curves](study/review-budget.csv). The six-method version will
lack rows involving `sd2_beam8`. The budget analysis is exploratory and
uses the archived correction experiment without any new model fitting.
The separate [two-neighbor experiment](study/SCREEN.md#reproduce)
reuses those links and computes an additional 409 distractor scores.
The [screen table](study/screen.csv) includes trials where neither
presented endpoint belongs to the original annotation.

### What was frozen

[Protocol](PROTOCOL.md) and [stress tests](STRESS_TESTS.md) describe the
selection and analysis. [First lock](study/lock.json) records the model,
code and protocols locally before calculating the five test blocks.
The [transfer protocol](TRANSFER.md) and [second lock](study/transfer-lock.json)
were added after the archive experiment started and before scoring
the omitted controls. Dates in the protocols are local dates at UTC+8.
The locks use UTC and normalized LF text. These are local integrity
records without an independent timestamp. Later interfaces and documentation
are outside the numerical locks.

### Retraining from scratch

Install PyTorch for this section. The bundled inference model is already
trained. To check the portable implementation against the training graph
and launch a separate training run, use

```sh
python tools/check_inference.py
python tools/train_bridge.py work/fiber-skeletons.zip work/retrained --seed 58461 --threads 4 --steps 13600
python tools/check_inference.py --weights work/retrained/bridge.npz
```

Training requests deterministic algorithms. The original run took about
17 minutes for the optimization loop. The bundled archive has SHA-256
`1329408e0dc30614602cd78ce4bd6c32b1c3ebffd7879eecb79abc3fa76f21d4`.
Its check used three synthetic crops and one noise crop. The largest
differences against PyTorch were 2.84 × 10⁻⁷ or less in normalized mean
position and 2.27 × 10⁻⁶ or less in link logit. Optimization trajectories
can diverge across builds even if inference is equivalent. The evaluation
uses the bundled weights and checks their digest. It never picks up a
different run automatically.

## Omitted controls from 2026 scans

The [selection and storage conventions](TRANSFER.md) are part of the
experiment. Use the challenge's original distribution only. This command
retrieves 160 annotation files and builds a sparse local cache of 472
level-2 chunks occupying 944 MiB before filesystem overhead. One chunk is
an implicit fill entry checked against the public listing. Do not copy
that cache into a public release.

```sh
python tools/transfer_data.py work/transfer
python tools/transfer.py work/transfer work/run/transfer
python tools/replay.py --transfer work/transfer --source 0332 --rank median
```

Expect 43 and 47 scored cases for PHerc. 0332 and PHerc. Paris 4.
Compare `work/run/transfer/summary.csv` with the
[released summary](study/transfer/summary.csv).
The last command opens a local viewer. Stop with Ctrl+C. For one case
only, see the [8 MiB example](README.md#try-one-real-case). The
`--record` option also accepts other eligible record hashes.

Once both local score sets are complete, verify the per-case selection,
exclusions, thresholds, matched alternatives, corrections and reductions.

```sh
python tools/verify_study.py --runs work/run --without-sd2
```

This checks the six methods. A local rerun can have different timings.
Published numbers are for the implementation and versions described above.

## Optional SD2 transfer

Read the [configuration and limitations](REFERENCE.md) first. This
requires PyTorch, several hours of CPU time and temporary disk space for
a seven-channel float32 prediction array, up to 3.5 GiB for a 512³
block. The source downloader checks pinned digests. Use a private fresh
directory, since the comparison imports code from that directory.

1. Obtain the
   [S1A SD2 checkpoint](https://huggingface.co/scrollprize/lasagna-fiber/blob/main/s1a_128_2_single_8x8_20260728_094259_best_25_9k.pt)
   from its publisher. Place the unmodified file at `work/sd2.pt`.
2. Prepare the subset from the pinned Villa revision, run inference and
   combine the per-case results with the original six-method study.

```sh
python tools/prepare_villa.py work/villa --download
python tools/benchmark_sd2.py work/fiber-skeletons.zip work/villa work/sd2.pt work/run/sd2 --split test --threads 4 --beam 8
python tools/summarize.py work/run/skeleton work/full-tables --sd2 work/run/sd2
python tools/verify_study.py --runs work/run --summary work/full-tables
```

For a shorter check add `--cube s5_03997_01497_03997_256` to the
benchmark and use the same cube in `evaluate.py` with no limit. The
summarizer rejects an incomplete reference set. Keep the parameters fixed
when resuming a run. Timings for restarted volume inference have separate
`.resume-*.json` files. The checkpoint and upstream sources are not bundled.

## Regenerate the figures

The first two HTML files require only the repository. The exercise uses a
synthetic volume. The results panel embeds aggregate measurements. The
remaining two commands need the local `work/run` directory created above.
The private explorer reads individual scores, including SD2 if a complete
SD2 folder is present. It lets you select a path or failed ranking and copy
the corresponding local CT replay command. Keep that file with your local
experiment. The last command needs Matplotlib.

```sh
python tools/make_demo.py work/exercise.html
python tools/panel.py work/results.html
python tools/explorer.py work/explorer.html --study work/run
python tools/figures.py work/overview.png --study work/run
```

To build the wheel locally, use `python -m pip wheel --no-deps . -w work/dist`.
For a complete reproduction, retain the source release alongside the wheel.
