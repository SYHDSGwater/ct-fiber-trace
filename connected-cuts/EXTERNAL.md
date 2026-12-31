# Does a larger grid help near independently supplied annotations?

**At 40 µm we found no new complete 9 × 9 ink neighborhoods across the whole PHerc1667 group after the margin extension.** There is a useful single-chart result. A reviewer can keep more context around existing marks on one export, including locations that are already covered on other charts. We measured geometric sampling support. No classifier was trained and no text was read.

[Recreate a local comparison](PATCHES.md#inspect-the-ct-in-the-registered-frame) · [Annotation protocol](protocol/POST_LABELS.md) · [Window protocol](protocol/INK_WINDOWS.md) · [Fiber results](TRACES.md)

## Measure a full neighborhood around each point

Use the [STOS seed archive](https://huggingface.co/buckets/scrollprize/datasets/tree/stos). Take the 9,263 seed rows from 19,094 rows. Exclude grown regions. Within each scroll collapse duplicate XYZ locations and remove positions assigned to more than one class. Keep ink, no-ink, verso, verso fiber and air separate. Use the appropriate high-resolution transform, including nonlinear residuals where supplied. [Code and registration hashes](tools/stos_points.py).

For each location find a nearby eligible triangle under each diagonal convention. A pass requires **one chart** that supplies both matches and all squares in the requested neighborhood of each assigned quad. The two assignments can land on different cells. For a cut, fix the original assignment. For a resampled raster, match again independently, and also compare using the original raster anchors. Count a location only once in each group. A sample near two wraps need not belong to the correct one.

| Group at 40 µm | Input charts | Ink positions queried | With a 9 × 9 window after early cleanup, prior → Strip |
|---|---:|---:|---:|
| PHercParis4, benchmark | 55 | 8,638 | 7,496 → 7,496 |
| PHerc1667, benchmark | 20 | 432,450 | 409,891 → 409,911 |
| PHerc0139, benchmark | 38 | 47,348 | 42,234 → 42,234 |
| PHerc0500P2, first frame | 36 | 1,063 | 736 → 736 |
| PHerc0814, benchmark | 13 | 2,541 | 588 → 588 |
| PHerc0500P2, other frame | 7 | 1,063 | 1,033 → 1,033 |
| PHercParis4, additional | 26 | 8,638 | 3,920 → 3,920 |

The original references are the published benchmark masks and the frozen selector on the additional inputs. These are **195 exports**, including exports without a change. The same positions may be queried in multiple groups. The measured increase of 20 is small and sensitive to operation order. In the PHerc1667 group the late prior also reached 409,896. Results are available for 20, 40 and 80 µm and radii of zero, two, four and eight cells. [Original chart totals](results/ink_context.json).

For the resampled comparison, 148 outputs had the required frame and annotation match. Compare the strictly post-checked original Strip raster to the [geometric proposal](MARGIN.md) and to the [conservative subset](PULLBACK.md). **No group gained or lost ink positions at the primary 9 × 9, 40 µm criterion when pooled across its outputs.** This includes 400,857 of 432,450 on the 20 PHerc1667 outputs in all three arms. At radius two there were eight more in that group with either extension. At radius eight there were twelve more with the wider proposal and no net change with the conservative subset. The radius changes the question.

[Wider proposal](results/ink_context_post.json) · [One-voxel subset](results/ink_context_cert.json)

## Why the local example can look much better

On one selected merged PHerc1667 chart, the wider proposal changed the complete ink neighborhood count from 336,661 to 336,943. All **282** newly supported positions were clustered in seven seed IDs, with **nine** assigned window centers. One position had different centers on its two splits. This chart lost no ink positions. There were also 243 gains and nine losses of no-ink samples, 26 gains on the verso and seven in air. Gains in air and in other classes are reasons for caution.

The merged chart is a strict stress test of the whole-grid source rule. Every new ink neighborhood included a cell whose proposed map exceeded the one-voxel bound. **Zero of 282** survived the conservative extension. Raising the limit to two voxels kept all 282, a sensitivity result only. Selecting a different subset at the original threshold cannot admit individually disallowed cells.

We then used the known positions to evaluate [standalone patches](PATCHES.md), with the entire local grid required to pass. This is targeted evaluation, with no held-out claim. Deduplication across the four changing classes left 12 distinct windows for 558 gained samples. Eleven windows passed directly at 2× or 4×. One more passed after the bounded interior retry. For ink, 214 of 282 positions had complete support directly on the finer patches and 68 required the retry. The final local checks passed for all 282. The patches do not make a full merged chart. These marks were already covered elsewhere in the collection.

[Targeted and geometry-only results](results/patch_examples.json)

## Replay the annotation test

After preparing the PHerc1667 [paired example](MARGIN.md#reproduce-a-paired-run), use a fresh private directory. Run the following only with permission to access the data.

```bash
python -m pip install pyarrow
python tools/patch_assets.py assets --fetch --seeds
python tools/point_windows.py assets/labels pair/strict/review-cut.tifxyz \
    pair/delivery/margin.tifxyz windows --frame 20231117161658 \
    --transform assets/transform.json
python tools/ink_site.py pair/strict/review-cut.tifxyz pair/delivery/margin.tifxyz \
    assets/labels assets/transform.json ink-review --cache tiles --fetch
```

The first measurement writes `windows/summary.json` and the local per-position support in `windows/support.npz`. Use a different directory to compare `conservative/margin.tifxyz`. The viewer selects a gained neighborhood if present. Inspect `ink-review/review.html` locally. For two alternative same-grid cuts add `--parent original.tifxyz` to `point_windows.py` so that both use the same original assignments. For a pooled comparison, combine per-position support over charts in the same frame **before** summing locations.

## Other external position checks

A separate experiment used [PHercParis4 3D scribbles](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_paris4_3d_4.8um_gambiarra) (2,929 ink and 6,698 no-ink positions), and [the PHerc1667 recto and verso collection](https://huggingface.co/buckets/scrollprize/datasets/tree/pherc1667-two-faced). Use every scribble point in the second collection and sample the 25%, 50% and 75% indices of its other lines, producing 1,000,767 queries. Compare the 19 earlier exports and the single merged export separately. [Loading and coordinate mapping](tools/label_space.py).

* Among the 31 and 25 PHercParis4 range charts, early prior and Strip tied on ink at 40 µm, with 2,465 and 1,907 positions respectively. At 20 µm one early benchmark position favored Strip. The late prior matched that change.
* After resampling the strictly checked Strip matched 2,474 and 1,912 ink positions respectively. The wider and conservative margins made no change at 40 µm on these groups or the two PHerc1667 groups, in any measured class.
* A million PHerc1667 coordinate comparisons to corresponding high-resolution exports had maximum discrepancy below 0.005 µm. This verifies numerical transformation agreement. Physical registration accuracy is a separate question. Moving all PHercParis4 ink probes by one millimeter along each positive axis still left 1,493–1,503 matches on the uncut benchmark range group at 40 µm. Nearby material is common.

[Before resampling and offset controls](results/labels_early.json) · [After the broad extension](results/labels_post.json) · [After the conservative extension](results/labels_cert.json) · [Data sources](SOURCES.md)
