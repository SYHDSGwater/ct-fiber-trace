# Reproduce a checked mesh update

[Overview](README.md) · [How the checks work](RESULTS.md) · [Oxford data and models](../reconnect/SOURCES.md)

## Local test

Use Python 3.11 or later and a fresh environment. Start in `mesh-update`. Keep the two companion directories `reconnect` and `sheet-coverage` alongside this one. A simulation requires no CT access, GPU or trained model.

```bash
python -m pip install -r requirements.txt
python -B -m unittest discover -s . -p 'test_*.py' -v
python update.py demo example
```

Open `example/edited/review.html`. The [included simulation](examples/review.html) was generated with `python update.py demo simulated --repair --solver fixed`. In that example the rollback resolves the intersections before any further separation is needed. On replay, the full page and embedded report matched after excluding elapsed time. The default run shows the same image comparisons, with optional repair switched off. Compare the proposed red surface with the checked one, move the slice control through the crossing and paint a small region to preserve. Save the lock plan. To use the plan against the exact same pair, give its path in place of `saved-locks.json`.

```bash
python update.py apply retry --original example/inputs/original \
    --proposal example/inputs/proposal --level 0 --locks saved-locks.json
```

For your own grids, the three XYZ files must name identical sample identities at identical row-column addresses. The metadata, validity and resolution checks cannot establish this for you. Supply a local ZYX CT array with `--ct` if available. For a Zarr array, install the matching `zarr` package. The real-view loader uses read-only mode. For an unrelated pair of parameterizations, re-establish exact correspondence before using these commands.

## Inspect one real window

The following uses **PHerc0332**, scan `20251211183505`. All real data, geometry, intermediate files, locks, logs and generated pages should remain in your authorized research environment. Review the [data license](https://dl.ash2txt.org/LICENSE.txt) and [source credits](../reconnect/SOURCES.md) before accessing the inputs.

If starting without a fitted correction, first follow the companion [environment instructions](../sheet-coverage/RUN.md#environment) and either the [near](../sheet-coverage/RUN.md#measure-the-near-region) or [far](../sheet-coverage/RUN.md#build-the-far-region) workflow, in `sheet-coverage`. For the near experiment, use `--scope full`. The short strip example has a smaller domain. Building the full fields from scratch includes the GPU model and substantial downloads. The code here reuses the resulting fields for CPU projection. It cannot reproduce a Band field from a single surface alone.

After those steps, return to `mesh-update` and use the same environment. The examples below assume the companion naming scheme. The shell variables make it possible to use another trusted local data root. These are Bash commands.

```bash
export PYTHONPATH="$(cd ../reconnect && pwd):$(cd ../sheet-coverage && pwd)"
export TORCHDYNAMO_DISABLE=1 VC_DISABLE_NATIVE_SPIRAL_SAMPLING=1 FIT_SPIRAL_TRITON=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
python -m pip install -r requirements.txt -r ../reconnect/requirements-oxford.txt
survey="$(cd ../sheet-coverage && pwd)"
far="$survey/far"

python survey.py --data "$far/data" --plan "$far/far.json" \
    --field "$far/band-s2.npz" --seed s2 --dest one \
    --only 7050 20 --limit free --solver fixed --export

window=one/regular-far-7050-20
python update.py apply locked --original "$window/original" \
    --proposal "$window/proposal" --level 2 --lock 44 109 8 \
    --repair --solver fixed
```

Look for 197 operator-protected vertices in `locked/report.json`. This example uses a known difficult window. For the same comparison with CT texture and sections, run the last command again with a different, unused output directory and add `--oxford-cache "$far/ct"`. Add `--fetch-oxford` only when authorized to retrieve any missing CT chunks. With no CT option, the report and the geometry viewer are still available. To reproduce the SciPy alternative, omit `--solver fixed`.

## Repeat the additional-window experiment

The [planned coordinates](NEW_WINDOWS.md) are built into [survey.py](survey.py). The `fresh` group includes eight near and sixteen far positions. For each position the two FR20 fits are projected separately. Use both motion limits and write the coordinates for the fixed-reference comparison. All output directories below must be new. The loop requires both fields and the two earlier measurement folders from `window_measure.py`.

```bash
near="$survey/near-cache"
for s in s1 s2
do
    python survey.py --data "$near/data" --plan "$near/plans/full.json" \
        --field "$survey/near-$s/band.npz" --seed "$s" --group fresh \
        --export --dest "runs/near/$s"
    python survey.py --data "$far/data" --plan "$far/far.json" \
        --field "$far/band-$s.npz" --seed "$s" --group fresh \
        --export --dest "runs/far/$s"
    python markers.py index "$near/data" "$survey/near-measure" \
        "fixed/near/$s" --seed "$s"
    python markers.py index "$far/data" "$survey/far-measure" \
        "fixed/far/$s" --seed "$s"
done

python markers.py measure fixed/near runs/near measured-near.json --group fresh
python markers.py measure fixed/far runs/far measured-far.json --group fresh
```

* `survey.py` writes the exact inputs when `--export` is given. `free` means no cap on the proposed edit. `cap` bounds the final shift by six working voxels. Both use local repair. Read `settings.json`, each window's two JSON records, and `finished.json`. Do not pool missing windows with successes.
* For the first survey, repeat with `--group regular`. The three `targeted` positions exist only in the far region. Use `--group large` for a full-height test of the region. For the joined pair, use the [join workflow](../sheet-coverage/RUN.md#choose-a-window) and supply the corresponding original and corrected grids to `update.py apply`.
* `markers.py index` fixes positions separately on each fit. It reads the original scoring observations, checks identities and writes compact interpolation data. Both fits must have observations for the same window. The measure step checks the field digest and each pair's fingerprint. It reopens both surfaces and both outputs. An alternative nearest-winding assignment, where available for large windows, is a separate sensitivity test.
* Check the [aggregate comparison](RESULTS.md#at-matched-reference-positions). Independent input projection can change small numerical details. The [Linux rerun](results/fresh_replay.json) is provided to show the scale of this effect. No later change to the position assignment is made in response to the measured result.
