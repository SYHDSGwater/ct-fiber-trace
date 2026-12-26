# Recreate the controls and sensitivity checks

For the recommended two-seed comparison, use [the shorter workflow](REPRODUCE.md#c-reproduce-the-main-comparison). This page is for reproducing the additional rows. It assumes the full CUDA tile bank, both CPU coordinate arrays and the evaluation inputs from that workflow. All commands run from the directory containing this file. Choose fresh output names. Allow additional storage for aligned observations and intermediate grids. Some combinations are slow on a CPU.

The chronological record begins with the [radial study](OX_RADIAL_PLAN.md) and the separate [within-turn plan](OX_WITHIN_PLAN.md). It continues through the [strain controls](OX_STRAIN_PLAN.md), [distance measure](OX_DISTANCE_PLAN.md), [numerical amendment](OX_PRECISION_PLAN.md), [additional checks](OX_CHECK_PLAN.md), [historical comparison](OX_HISTORY_PLAN.md) and [raw CT warnings](OX_SUPPORT_PLAN.md). The adjacent lock files record local hashes at each step. They do not provide independent timestamp certification or a new holdout sample.

## Recreate the fields

Set these variables once in a Bash shell. The directories below contain local, private outputs.

```bash
set -euo pipefail
export TORCHDYNAMO_DISABLE=1 VC_DISABLE_NATIVE_SPIRAL_SAMPLING=1 FIT_SPIRAL_TRITON=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
C=sheet-cache
DATA="$C/data"
PLAN="$C/plans/full.json"
NODES="$C/positions/full"
BANK="$C/tiles/full/v2-cuda"
WORK=controls
mkdir "$WORK"
FIELDS="$WORK/fields"
mkdir "$FIELDS"
```

Build the registered alignment tables. The study used the alignment path for all original candidates, including band and intensity. A production band run can skip this step through [the streaming reader](delivery/ox_band.py).

```bash
for S in s1 s2; do
  A="$WORK/aligned-$S"
  python -m delivery.ox_observe "$PLAN" "$NODES" "$S" "$BANK" "$A"
  for M in coupled single uniform narrow attenuated; do
    python -m delivery.ox_correct "$A" "$FIELDS/$M-$S.npz" --profile "$M"
  done
  for M in phase relative band intensity; do
    python -m delivery.ox_within fit "$A" "$FIELDS/inner-$M-$S.npz" --channel "$M"
  done
  for M in smooth linear bounded; do
    python -m delivery.ox_strain derive "$PLAN" "$S" "$FIELDS/inner-phase-$S.npz" \
      "$M" "$FIELDS/inner-$M-$S.npz"
  done
done
```

The brightness control can be regenerated directly from the scan. The following expects the full CT cache from the band study. To authorize missing downloads, add `--fetch` to the fit command.

```bash
for S in s1 s2; do
  python -m delivery.ox_direct fit "$PLAN" "$NODES" "$S" "$C/ct" "$WORK/direct-$S"
  python -m delivery.ox_direct compare "$PLAN" "$S" "$WORK/direct-$S" \
    "$FIELDS/inner-intensity-$S.npz"
done
```

## Full official comparisons

Use each method with its own two runs. The `evaluation/initial` folder comes from the main comparison. For the historical table exporter the directory name `colab` means a local reference replay. Substitute your own fresh matched replay, with the same software environment as the candidates.

```bash
REPORT="$WORK/score"
mkdir "$REPORT"
cp -R evaluation/initial "$REPORT/colab"
for S in s1 s2; do
  for M in coupled single uniform narrow attenuated; do
    python -m delivery.ox_replay "$DATA" "$PLAN" "$S" "$FIELDS/$M-$S.npz" "$REPORT/$M/$S"
  done
  for M in phase relative band intensity; do
    python -m delivery.ox_within evaluate "$DATA" "$PLAN" "$S" \
      "$FIELDS/inner-$M-$S.npz" "$REPORT/inner-$M/$S"
  done
  for M in smooth linear bounded; do
    python -m delivery.ox_strain evaluate "$DATA" "$PLAN" "$S" \
      "$FIELDS/inner-phase-$S.npz" "$FIELDS/inner-$M-$S.npz" "$REPORT/inner-$M/$S"
  done
done
METHODS=(coupled inner-phase single uniform narrow attenuated inner-relative
         inner-band inner-intensity inner-smooth inner-linear inner-bounded)
for M in "${METHODS[@]}"; do
  python -m delivery.ox_gate "$DATA" "$REPORT/$M" "$WORK/$M-local" --reference "$REPORT/colab"
  python -m delivery.ox_gate "$DATA" "$REPORT/$M" "$WORK/$M-pub"
  for R in local pub; do
    cp "$WORK/$M-$R/decision.json" "$REPORT/$M/gated-$M-$R.json"
  done
done
python -m delivery.ox_tables "$DATA" "$REPORT" "$WORK/official" --methods "${METHODS[@]}"
```

The comparison uses the frozen public evaluation routines for the angular scores, both anchor sets and the patch calculation. The local driver adapts workstation-specific paths and supplies the transformed model. It recomputes all 597 patch areas with the initial fit and every proposed modification. It verifies the identities and denominators of the evaluation units before using the upstream decision script.

## Distances and spatial tails

The original `delivery.ox_distance` run stopped on an early-rounding discrepancy. Run this version to retain the original limit, keep the early-rounding sensitivity bounds and use the original locations and scorer.

```bash
for S in s1 s2; do
  python -m delivery.ox_precise "$DATA" "$PLAN" "$FIELDS" "$S" "$WORK/physical/$S"
  python -m delivery.ox_fibers measure "$DATA" "$PLAN" "$FIELDS" "$S" "$WORK/fibers/$S.npz"
done
python -m delivery.ox_metric "$WORK/physical" "$WORK/distances"
python -m delivery.ox_spatial "$WORK/physical" "$WORK/tails"
python -m delivery.ox_fibers summarize "$WORK/fibers" "$WORK/fiber-summary"
```

## A different starting fit

These commands download WC21 into its own cache namespace, reuse the same ordered CT regions, recompute the inverse map and rerun the band calculation. The coordinate step compares a periodic subset of GPU and CPU projections. Use `--device cpu` on that step if needed. On the solve step, `--device` records the original tile producer, which is CUDA in this example.

```bash
for S in s1 s2; do
  python -m delivery.ox_wc coordinates "$DATA" "$PLAN" "$S" "$WORK/wc" --device cuda --fetch
  python -m delivery.ox_wc solve "$PLAN" "$BANK" "$S" "$WORK/wc" --device cuda
  python -m delivery.ox_wc evaluate "$DATA" "$PLAN" "$S" "$WORK/wc"
done
python -m delivery.ox_wc summarize "$WORK/wc" "$WORK/historical"
```

The historical summary includes line counts, jumps, two physical assignments and spatial block intervals. It deliberately omits a promotion verdict. Both sets of fits share the same annotation sample.

## Reviewing the actual surfaces

For each full-scope product, run `python -m delivery.ox_inspect run-s1/sheet.npz sheet-cache/ct inspect-s1 --fetch`, substituting the second seed for a second inspection. The display in `review/review.html` includes 105 regularly selected locations per full run. The warnings view shows deliberately extreme cases. Inspect both. The [tables](results/README.md) aggregate the measurements, without embedding real scans or individual predictions.
