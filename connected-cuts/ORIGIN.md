# Missing UVs and the sampling origin

Fewer missing UVs do not guarantee a better surface. The [released flattener](SOURCES.md) produced fewer warning records on every selected shift. In one group this came with 28,810 additional conflicting quad pairs before the post-check. Even the stricter input rule sometimes reduced usable area.

## How to inspect a strip

Use a strip with the **cleanup already applied** in a fresh directory. The command below estimates the support of the two fine triangles per cell, writes two separate inputs if a change is preferred, and records each alternative. No XYZ point moves. Prefix padding changes the indices.

```bash
python tools/origin.py cleaned/review-cut.tifxyz origin-test --keep-supported
```

To run the [paired engine check](REPRODUCE.md#check-a-strip-after-flattening) as well, supply the historical sweep binary and one flattener.

```bash
python tools/origin.py cleaned/review-cut.tifxyz paired-origin --keep-supported \
    --kernel build/sweep --appimage "$VILLA" --workers 4
```

Read `plan.json`, then `measured.json` and the two engine logs. In `changes.tif` bits 0 and 1 mark predicted gains for each fine triangle and bits 2 and 3 mark losses. Rows and columns refer to input quads. A shifted input has `rows` extra top rows and `cols` extra left columns of invalid XYZ. Do not use an unshifted vertex mask on the new chart. The **resampled** axes can differ by much more than this prefix translation.

The optional post-check in this tool uses the historical contact test. Use [final_cut.py](tools/final_cut.py) separately on each `resampled.tifxyz` when an extended check is required.

## What is being predicted?

At the tested 6.25% density the engine uses a stride of four. Moving the starting row and column over the sixteen phases changes the coarse cells available for lifting texture coordinates to each fine triangle. The support model uses the distance to these cells, up to twice the stride. See [the engine's interpolation code](https://github.com/ScrollPrize/villa/blob/583a11aa0c5ccdb2b9bc2a772b2a6bb52c100519/volume-cartographer/core/src/SurfaceMeshing.cpp#L60-L112) and [our independent count](tools/sample_origin.py).

We first counted sites using the geometry mask. The predicted warning counts disagreed with 14 of 403 logs. For these unmasked engine inputs we obtained exact agreement on **403 of 403** by requiring finite XYZ, nonnegative X and Y, and positive Z. This excluded 39,945 otherwise marked positions on 22 inputs. This is an empirical check on one build, with no comparison of actual UV values. All measurements below use the corrected count.

The [first policy](protocol/UV_ORIGIN.md) minimizes the number of missed triangles. The [second](protocol/UV_PRESERVE.md) excludes any choice that would lose a previously supported fine triangle. The unchanged origin wins ties. Repeated identical calls are counted once.

| Input support | 340 benchmark calls | 63 additional calls |
|---|---:|---:|
| Fine triangles | 384,618,300 | 132,785,664 |
| Missing at the original origin | 84,883 | 35,093 |
| Improved calls, first policy | 181 | 50 |
| Triangles gained / lost | 44,012 / 22,113 | 17,854 / 9,873 |
| Improved calls, second policy | 80 | 7 |
| Triangles gained / lost | 2,334 / 0 | 503 / 0 |

Among the first choices, 110 benchmark calls and 46 additional calls would lose at least one previously supported triangle. The net change of 29,880 hides this turnover. The second policy improves 87 calls and has a net change of 2,837.

## Real outputs on targeted subsets

Each selection favors predicted gains. The second includes three identical trials from the first benchmark subset and one from the first additional subset. All runs completed and their measured missing-triangle counts matched predictions. These are 59 distinct shifted runs. Each policy compares to its own unshifted inputs. Do not combine the rows to estimate a population success rate.

| Origin policy and group | Calls | Missing triangles before → after | Contact pairs before post-check | Change at 1.05 | Change at 1.25 | Change in largest area |
|---|---:|---:|---:|---:|---:|---:|
| Minimum missing, benchmark | 20 | 51,034 → 41,646 | 77,949 → 106,759 | −13,149 | −1,780 | −0.0206% |
| Minimum missing, additional | 20 | 27,967 → 22,785 | 63,157 → 79,436 | −44,413 | +19,609 | +0.0137% |
| Preserve support, benchmark | 16 | 1,644 → 313 | 38 → 61 | +1,703 | −47 | −0.2385% |
| Preserve support, additional | 7 | 730 → 227 | 89 → 143 | +2,476 | −187 | +0.0070% |

The two scale columns count **complete post-checked quads** passing [both diagonal scale and orientation screens](FLATTENING.md). The last column compares the pooled area of the largest surviving part of each chart. All four rows had zero historical pairs after the geometric post-check. For the first policy, two of the seven additional core failures no longer occurred and no new failures appeared. Both were on the same export. The denominator can change with the raster. We cannot conclude that the same physical material survived.

Only 5/20 and 4/20 first-policy choices improved the 1.25 count without either increasing the reported area error or losing largest-piece area. The corresponding counts were 4/16 and 2/7 for the stricter rule. Use these as diagnostics. When existing samples must stay fixed, consider [adding a checked margin](MARGIN.md).

[Aggregate first policy](results/uv_shift.json) · [Aggregate second policy](results/uv_keep.json) · [Fixed-grid obstructions](POST_EXACT.md)
