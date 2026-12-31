# Preserve the old landmarks on a finer local patch

A useful 9 × 9 neighborhood can fail the [one-voxel check](PULLBACK.md) even when every corner lies on the source. Try a separate higher-density chart of the same footprint. Every coarse point, including every proposed new point at the original density, must remain identical at its corresponding address.

[Open the full example](https://colab.research.google.com/github/SYHDSGwater/ct-fiber-trace/blob/main/connected-cuts/SourcePatch.ipynb) · [Geometry study](results/patch_transfer.json) · [Marked windows](EXTERNAL.md)

## From a paired run to a verified patch

Run [the PHerc1667 example](MARGIN.md#reproduce-a-paired-run) through `fine_strip.py`. Use the **wider proposal** as the input to this test, even if a different set of cells was kept at full-chart resolution. Choose zero-based **quad** row and column. The default radius of four gives nine cells on each side and ten vertex positions per side at the original density.

```bash
python tools/chart_patch.py make pair local 423 1577 --kernel depth-build/extended
python tools/chart_patch.py check pair local 423 1577 --kernel depth-build/extended

python tools/chart_patch.py make pair second 444 718 --kernel depth-build/extended --adjust
python tools/chart_patch.py check pair second 444 718 --kernel depth-build/extended --adjust
```

Read `report.json` after creation. A refusal writes the reason and no grid. Run `check` only for a report containing `chosen`. It reloads `patch.tifxyz` and `addresses.npy`, verifies the pitch and locked grid, reconstructs the new points and checks the surface and the full interpolation bound. Using `--adjust` on a retry is explicit in both commands. Results on the two selected examples were as follows.

| Center | First density | Linear control at chosen density | Accepted surface | Worst scale ratio |
|---|---:|---:|---:|---:|
| 423, 1577 | 2.189175 voxels | 2.079683 at 4× | 0.683196 at 4× | 1.225053 |
| 444, 718 | 2.143654 voxels | 2.151689 at 2× | 0.922136 at adjusted 2× | 1.247266 |

These are upper bounds in the input's native voxel units, including the old part of the window. The first case has 74 of the 81 coarse cells on the earlier raster. In the second, the unadjusted 2× surface had four cells over the scale limit. The optimizer reached its 64-iteration cap. After snapping the new addresses, the independent tests passed on all 324 cells. The maximum change to a new sample was 0.874044 native voxel. No convergence claim is needed.

### Inspect the CT in the registered frame

After reviewing the [terms](SOURCES.md), fetch the public registration. Keep the generated page and data private.

```bash
python tools/patch_assets.py assets --fetch
python tools/patch_view.py pair local review --case four --cache ct-store --fetch \
    --transform assets/transform.json --kernel depth-build/extended
```

Open `review/review.html`. Compare the matched cross sections and the height samples, then inspect the error fields. The high-resolution CT is a different scan from the input. The images use its published transformation and 2.399 µm native sampling. The source bound remains in the original grid's units. To inspect STOS positions too, install `pyarrow` and add `--seeds` on a fresh assets run. This retrieves a further 308 MB. Add `--labels assets/labels` to the view command with a fresh page directory. Without seed data the field centers on the requested cell. The browser shows **one local comparison**, with an overlay only where eligible positions were matched.

A patch is a separate, unreviewed surface. The density multiplier changes the grid spacing. Recheck against other surfaces before any assembly. There is no transition mesh around the boundary. A corner can remain exact while the surrounding surface is still wrong.

## Selection rule

* Reconstruct a supported address for every original position. Reject a folded chart boundary, an orientation failure, a missing source endpoint or an unsupported portion of a mapped triangle.
* Try 1×, 2× and 4× in order. Interpolate addresses bilinearly, round them to 1/65,536 of an input cell and sample the source triangles. Put back the exact original XYZ at each coarse node. Test the whole patch, including existing cells, against the same 0.01-voxel endpoint and one-voxel continuous bounds.
* Test both triangle splits for measured crossings, edge length, local singular-value ratio at most 1.25, agreeing normals, bends and nonlocal approaches. This is local to the patch. The first acceptable density wins.
* On request, after a refusal at all three densities, adjust new interior addresses only. Each stays in its original source square. Bound each coordinate change by $1/(8k)$ input cells at density multiplier $k$ and bound XYZ movement by one eighth of a refined step. Keep the entire boundary and all coarse samples fixed. Minimize a squared scale-violation cost with a small movement penalty. The validity tests are applied again after quantization. The objective value alone has no authority to accept a surface.

[Patch builder and verifier](tools/chart_patch.py) · [Interior adjustment](tools/patch_relax.py) · [Tests](tools/test_workflows.py)

## How often did it work?

Five inspected examples were used in development. We selected their 404 geometry windows without looking at marks. Some may overlap the separately targeted windows. The controls and retries were specified in [the first experiment](protocol/LOCAL_PATCH.md) and [the retry](protocol/LOCAL_RETRY.md). Only after this did we [freeze the transfer test](protocol/PATCH_TRANSFER.md).

The transfer test considers **all other 210 export pairs**, including 18 with no suitable center. Select only centers with a complete 9 × 9 proposal where the baseline lacked at least one cell. From the ascending row-major list on each chart, take up to 12 evenly spaced ranks, flooring the indices between the two endpoints. No CT or annotation is used for these choices. The windows can overlap. The trial measures success conditional on this opportunity.

| Result | Five development charts | Other benchmark exports | Additional exports |
|---|---:|---:|---:|
| Charts considered | 5 | 178 | 32 |
| Opportunities | 27,873 | 52,645 | 22,207 |
| Windows tested | 404 | 1,839 | 384 |
| Acceptable at 1× | 98 | 379 | 15 |
| First accepted at 2× | 182 | 483 | 45 |
| First accepted at 4× | 58 | 365 | 99 |
| Additional accepts after adjustment | 7 | 46 | 3 |
| **Accepted, including the 1× cases** | **345** | **1,273** | **162** |
| Declined | 59 | 566 | 222 |

In the two transfer groups, 1,435 of 2,223 windows passed (64.6%). Of these, **1,041** were beyond the 394 already suitable at 1×. At least one window passed on 188 of the 210 charts. The stricter test rejected 788 windows. Of these, 21 lacked a continuous map or a source endpoint and the other 767 had no acceptable configuration. Of the 49 additional accepts through adjustment, 24 reached the iteration cap. All 1,435 accepted files were reopened. Repeating the historical header check on their 846,450 cells found no measured transverse contacts.

The control subdivides existing XYZ triangles without resampling the input surface. On 1,822 and 380 mapped transfer windows, neither 2× nor 4× linear subdivision passed both the old geometry requirements and the endpoint test against these same new addresses. The control kept the 394 already qualified at 1×. This is a demanding source-fidelity test. It does not establish that a linear approximation is useless at another tolerance. At 4×, median maximum error was 1.6163 vs 0.5070 on the main group and 3.0078 vs 1.0195 on the additional group, comparing linear and source sampling.

The additional group had substantially more refusals. One named development case, PHercParis4, still declined 30 of 100 windows. These are correlated measurements on known exports. We cannot infer a clean success rate for another scroll or a change in ink detection accuracy.

[Development and targeted measurements](results/patch_examples.json) · [Transfer measurements](results/patch_transfer.json) · [Home](README.md)
