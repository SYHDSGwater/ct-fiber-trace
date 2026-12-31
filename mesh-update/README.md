# Mesh Update

**Apply a correction to a papyrus surface while protecting reviewed positions.** Compare the original and proposed coordinates in matched CT views, roll back unsafe changes and write a new `tifxyz` surface. The operator can pin a region for a second run. The original surfaces are never edited.

[Open the simulated example](examples/review.html) · [Oxford measurements](RESULTS.md) · [Reproduce](REPRODUCE.md) · [Original Sheet Center method](../reconnect/README.md) · [Joined windows](../sheet-coverage/README.md)

A fitter can move a mesh toward a useful band of material while introducing a local fold or a new crossing. This step keeps the two inputs in correspondence. It accepts, limits or rejects the proposed move at each existing site. It does not create new grid positions.

![Synthetic correction with a folded proposal in red, matching XY sections, the checked surface and an edit map](examples/synthetic.png)

The image above uses a simulated roll. The red proposal crosses a neighboring wrap. Observe where the edited surface returns to the original, and where it can still follow the proposal. The example page is a complete file. Use **Download raw file** on GitHub and open it locally.

## Try it

Keep the repository together. From this directory, in an isolated Python environment, run the following.

```bash
python -m pip install -r requirements.txt
python update.py demo trial
```

Open `trial/edited/review.html`. The three textures share a contrast range. Switch to **Close-up**, step through the flagged sites, use the depth buttons and toggle the colored lines in XY. For a case with the synthetic inputs above, the original proposal had 1,648 recorded triangle crossings across two splits and four normal changes of at least 90°. The edited grid retained 62,703 of 63,945 proposed positions exactly, and the same two screens found zero such records.

To fix a region to its **original** positions, click a map, then **Save locks**. Place the resulting JSON in the working directory as `my-locks.json`. Apply it to the same input pair.

```bash
python update.py apply revisited --original trial/inputs/original \
    --proposal trial/inputs/proposal --level 0 --locks my-locks.json
```

The brush changes the lock plan. Rerun the command to compute and check an actual surface. The saved JSON binds the lock positions to a fingerprint of the pair. A plan for another grid is refused.

## Use real surfaces

Start with corresponding original and proposed grids from the same scan, with identical shape, sampling, valid sites and row and column meanings. **Do not pair two independent flattenings.** A numerical check cannot tell whether matching array indices actually refer to the same part of a winding. The [Oxford walkthrough](REPRODUCE.md#inspect-one-real-window) creates the required inputs.

```bash
python update.py apply output --original base.tifxyz --proposal proposal.tifxyz \
    --level 2 --lock 44 109 8 --max-shift 6 --repair --ct working-zyx.npy
```

* `--level 2` means stored native XYZ divided by four gives the working CT frame. The optional CT is a uint8 ZYX `.npy` file or a local Zarr **array** in that frame. For a crop give `--origin Z Y X` in working coordinates. The export uses native units again. Use `--level 0` when already working at native scale.
* `--lock ROW COLUMN RADIUS` is repeatable and uses zero-based grid positions. `--mask` accepts a nonnegative integer lock TIFF of the same size. Nonzero sites are held fixed. These operator masks have a different purpose from a surface's own validity mask.
* `--max-shift` bounds total motion in **working voxels**, including any local repair. A smaller cap can mean giving up more of the proposal. Without a cap the geometric screens still apply.
* `--repair` attempts additional local motion around existing crossings. It can decline. The default solver for this option is SciPy. Use `--solver fixed` to try the separately tested, quantized optimizer. It can find a different answer.
* `--no-review` skips the page when a geometric run is all that is needed. Omit CT options in this mode.

An accepted input uses aligned `x.tif`, `y.tif`, `z.tif` planes and `meta.json`. Valid coordinates must be finite, nonnegative and exactly representable in float32 at the working scale. Use the full XYZ triplet of minus ones for an absent site, or a single matching TIFF validity mask with values 0 and 255. An ambiguous PNG mask is rejected. Review input metadata and correspondence before use.

## Read the output

Wait for `report.json` and use its `edit_folder` to locate the delivered `tifxyz`. The other files have distinct uses.

| File | Interpretation |
|---|---|
| `review.html` | Local review of geometry, original and edited samples, and optional CT. With real data keep this page private. |
| `weights.tif` | Interpolation applied before any additional local repair. A value of one alone does not imply an unchanged proposal. |
| `reasons.tif` | Bit set for reasons such as an operator lock, an edge constraint, rollback or additional repair. See `reason_bits` in the report. |
| `repair_motion.tif` | Length of any additional local correction in working voxels, for the two-diagonal path. |
| `report.json` | Original and proposed screens, output counts, displacement, locks, fallbacks, measurement settings and decoded output digest. |

Look at `fallback_to_original`, `repair.status`, `output.by_diagonal`, `output.added_close` and `output_support`. The output is **unreviewed**. A fallback or declined repair can leave a pre-existing problem. Even with no warning, inspect the sheet in several CT planes. Proximity is a discrete screen, and local geometry does not prove correct layer identity.

## What it protected on real windows

On 48 uncapped checks at 24 additional Oxford chart positions across two fits, **99.414%** of proposed positions were retained exactly. The original six-edge eligibility mask was preserved in each case. Six of the 48 kept less than 99%. Optional repair cleared the 15 baseline crossing records. **4,537 existing close pairs remained** across this group. The [results and counterexamples](RESULTS.md) explain the two kinds of geometry checks and show separate comparisons at reference positions.

This is the delivery step for [Sheet Center](../reconnect) and [Joined Windows](../sheet-coverage). For cuts that omit vertices without moving the survivors, see [Connected Cuts](../connected-cuts). The methods answer different questions. Code and simulated examples use the [repository license](../LICENSE). The [source and data conditions](../reconnect/SOURCES.md) apply separately to real material.
