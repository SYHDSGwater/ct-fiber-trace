# How the published SD2 model transfers to the older scans

We ran the [published SD2 checkpoint](https://huggingface.co/scrollprize/lasagna-fiber)
with the Villa two-control-point decoder on all five evaluation blocks.
The inputs were the raw archived CT and the same two clicks as in the
[primary experiment](RESULTS.md). The test asks whether the checkpoint
can serve as a drop-in option on that particular archive. It measures
transfer between scan settings. It does **not** compare complete production
systems or test a live VC3D session.

| Span | Scroll | Cases | Chord | Registration | Combined | SD2 transfer | Lower error with combined | Lower error with SD2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 175 | 2.876 | 1.477 | 1.282 | 2.962 | 157 | 18 |
| 64 | 5 | 908 | 2.774 | 1.622 | 1.377 | 2.763 | 775 | 133 |
| 64 | Both | 1,083 | 2.790 | 1.599 | 1.362 | 2.795 | 932 | 151 |
| 128 | 1 | 146 | 5.041 | 2.608 | 2.005 | 5.389 | 134 | 12 |
| 128 | 5 | 856 | 5.101 | 2.526 | 2.112 | 4.972 | 791 | 65 |
| 128 | Both | 1,002 | 5.092 | 2.538 | 2.096 | 5.033 | 925 | 77 |

The four method columns report mean path error in archive voxels.
The last two columns are paired counts for combined versus SD2. There
were no ties. The two spans reuse trees. Combined had lower block mean
error than this transfer on all five blocks at each length.

| SD2 detail | 64 voxels | 128 voxels |
|---|---:|---:|
| Median path error | 2.409 | 4.310 |
| 90th percentile | 4.847 | 8.758 |
| Mean symmetric distance | 2.698 | 4.800 |
| Paths with mean error > 4 | 196 | 563 |
| Paths with any sampled error > 4 | 625 | 902 |
| Median decode time, seconds | 1.649 | 4.064 |

Under this transfer the average path error was close to the chord's.
The fraction of paths with at least one large local deviation was lower
than for the chord at both lengths. Among the 49 long paths where combined mode had
mean error above four voxels, SD2 had the smaller error 13 times and
brought seven within four. These are retrospective counts. The comparison
provides no rule for choosing a better curve on unseen data.

## Checks on the transfer

All 2,085 returned curves were finite and had at least two vertices.
The decoder reported `pairwise_arc_length_meeting` in every case.
The largest discrepancy at either input click was below 0.000026 voxels.
The empty-curve fallback never ran. In [the tracing table](summary/tracing.csv)
`used_model` counts applications of this project's compact bridge model
only. The SD2 rows all used the external network.

We used PyTorch 2.15.0 on CPU, four threads to build the prediction
field and one for two-point decoding. Processing all five volumes took 9,820.5
seconds of inference and 8,283.8 seconds of decoding. Other CPU work overlapped the run. Field
construction is reusable. The per-pair timings exclude that cost.
These figures are useful for budgeting a reproduction on similar
hardware. They do not predict interactive latency on a GPU or a live
tracing service.

| Block and run settings | Field, seconds | All pairs, seconds |
|---|---:|---:|
| [S1 · Z 00497](sd2/s1_00497_01497_03997_256.json) | 549.7 | 432.2 |
| [S1 · Z 00997](sd2/s1_00997_02497_02997_256.json) | 550.8 | 649.6 |
| [S5 · Z 03997](sd2/s5_03997_01497_03997_256.json) | 532.8 | 281.0 |
| [S5 · Z 06494](sd2/s5_06494_01994_03994_512.json) | 4,225.1 | 3,339.2 |
| [S5 · Z 07994](sd2/s5_07994_01994_05494_512.json) | 3,962.1 | 3,581.9 |

## Interpretation

Resolution and scan conditions differ from those of the checkpoint's
training pipeline. The archive has no normal fields. Both starting
directions came from the chord, with an isotropic smoothness cost.
CPU tiling used 32 voxels of context per side. The upstream default
is 48. Some Scroll 1 labels may overlap the checkpoint's training
material. The model and decoder could behave differently with their
intended volumes, fields, tiling, cache and operating parameters.
A controlled same-geometry training comparison would require additional
experiments.

[Transfer setup and code provenance](../REFERENCE.md) ·
[Paired comparisons](summary/paired.csv) ·
[Reproduce this run](../REPRODUCE.md#optional-sd2-transfer)
