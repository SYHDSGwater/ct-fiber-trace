# Transfer to recent VC3D controls

**Secondary experiment designed after the main benchmarks started.** The
primary results remain those in [PROTOCOL.md](PROTOCOL.md). This document
records the transfer test before scoring these controls. The model and the
registration settings have already been frozen in [the local record](study/lock.json).

## Question

Given two nonadjacent control points on a 2026 fiber, can a CPU trace
pass near the intervening control that was left out? This targets a real
editing operation. A useful result would justify trying longer gaps between
clicks. The clicks themselves may be imprecise or influenced by earlier
software assistance. This experiment measures proximity to **one** omitted
control per fiber. It cannot certify the whole path or distinguish nearby
windings.

## Sources and sample

Use the Vesuvius Challenge [spiral input collection](https://scrollprize.org/data_datasets)
and [open CT volumes](https://scrollprize.org/data), specifically

- [PHerc. 0332, 266-file set](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/fibers/manual/hub_fibers_266/),
  volume 20251211183505. This is a different scroll from either training scroll.
- [PHerc. Paris 4, 645 files](https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/eval_fibers/),
  volume 20260411134726. This is another scan of Scroll 1. It may contain
  the same physical fibers as parts of the training set.

These annotations have VC3D versions 4 and 3 respectively. The records
include software-assisted segments. Use their control positions only.
Do not treat the intervening optimizer outputs as independent ground truth.
Follow the collection README files for
[PHerc. 0332](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/README.md)
and [PHerc. Paris 4](https://scrollprize.org/data/datasets/spiral-input-PHercParis4-README.md).
Divide level-0 XYZ by four and reverse the axes to obtain level-2 ZYX
(9.596 and 9.600 µm per voxel). Some files lack explicit scale metadata.
Use the documented collection convention for these too. No alignment to CT
is estimated using the hidden points.

Sort each directory by SHA-256 of the UTF-8 string `v1/controls/` followed
by the full filename. Consider the first 80 JSON files per source. Inspecting
control spacing and metadata on this sample informed the selection rules.
There is no selection on intensities, estimated paths or measured errors.

1. Consider every triple of consecutive controls P, R, Q. Exclude triples
   if any point has tags or either of the two spans has tags. This keeps
   explicit breaks, gaps and marked terminations out of the task.
2. Keep chord lengths from 32 to 154 level-2 voxels inclusive. Require
   `t = dot(R-P,Q-P) / dot(Q-P,Q-P)` between 0.15 and 0.85 inclusive so
   the test point is away from both ends in projection. There is no
   threshold on its distance from the chord.
3. Choose one triple per file by smallest absolute difference in chord
   length from 96, then smallest absolute difference of t from 0.5, then
   earliest index. The planned sample contains 43 and 47 links respectively.
   Use **all** selected cases, including any fallbacks. The sample represents
   relatively close controls. Many gaps in the original records are much
   longer. Count any missing CT blocks and stop if the cache is incomplete.

## Scoring

Only P, Q and the CT are given to each tracer. Compare the straight segment,
brightness, uncompensated patch matching, registration and the frozen combined
model. Compute the shortest Euclidean distance from R to **any segment** of
the predicted polyline, including its ends. The primary summary for this test
is the arithmetic mean per scroll. Report paired wins, median, 90th percentile,
worst case and number exceeding four voxels as well. For context, also score
a cubic Hermite curve using two extra adjacent control positions where present
and untagged. Show its subset separately and compare the other methods on
that same subset. No per-case method selection or fine-tuning.

Results concern 2026 VC3D controls and a different metric from the regular
arc experiment. Do not pool these scores with archived skeletons. No
CT chunks, coordinates or annotated curves are distributed.

## Storage check before scoring

The cache covers 472 level-2 chunks at 128³ bytes each. The source contains
471 stored chunks and one implicit fill chunk. In PHerc. 0332 the complete
S3 listing at `2/48/23/` has keys 12 through 22. It omits key 11. The
array metadata specify unsigned bytes with a fill value of zero. The
[Zarr v2 specification](https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html)
thus defines `2/48/23/11` as zero throughout. The downloader checks the
metadata and listing before materializing that one tile. An interrupted
request or a missing local file is an error. All cached tiles have checksums.
