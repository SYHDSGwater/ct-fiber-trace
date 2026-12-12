# What two clicks tell us about a fiber

**Abstract.** Using Vesuvius Challenge and **EduceLab-Scrolls** data, a
local CPU tracer reached a mean error of 1.36 voxels across 1,083 held-out
64-voxel paths. The training-free solver reached 1.60 and a straight chord
2.79. With paired distractors the combined score chose the same-tree
endpoint in 509 of 528 short cases. At twice the arc length local
excursions were common. In a separate test on PHerc. 0332, an unseen
scroll, the combined trace came closer to a hidden control than the chord
in 34 of 43 cases. These results support supervised editing of short
connections. They leave automatic long-range connectivity unresolved.

[Compare results offline](../docs/results.html) · [Review the CT locally](../docs/WORKFLOW.md) ·
[Method](../METHOD.md) · [Reproduction](../REPRODUCE.md)

## 1. Interpolation between known endpoints

Use manual WEBKNOSSOS [fiber skeletons](https://dl.ash2txt.org/datasets/fiber-skeletons/README.txt)
and CT from Scrolls 1 and 5. Data used for this analysis include
**EduceLab-Scrolls** ([Parsons et al., 2023](https://doi.org/10.48550/arXiv.2304.02084)).
Development used six regional blocks. The [protocol](../PROTOCOL.md)
separates five blocks for evaluation. Each test case supplies just two
positions and the CT, except for an explicitly marked extra-input baseline.
The arc length is used to construct a case and score it. The tracer never
sees that length.

Of 1,263 trees in the test blocks, 26 did not form simple paths and 59
lacked a usable interior run. A further 95 were too short at 64 voxels,
or 176 at 128 voxels. None of the remaining cases had coincident endpoints.
The [per-block counts](skeleton/counts.csv) leave 1,083 and 1,002 cases.
**The longer arcs come from a subset of the same trees.** Do not count the
2,085 fits as independent fibers.

The error for one path averages the Euclidean distance between corresponding
interior samples at equal arc fractions. Sample each curve at 129 positions
for the shorter task and 257 for the longer one, counting both endpoints
before excluding them. All error columns below are in voxels. The primary
endpoint is the arithmetic mean of per-tree errors at 64 voxels.
`>4` counts paths whose **mean** exceeds four. `Any >4` counts paths
with at least one such interior deviation. This cutoff is a study choice.

| 64-voxel arc · 1,083 paths | Mean | Equal-block mean | Median | P90 | >4 | Any >4 | Median ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Straight chord | 2.790 | 2.934 | 2.486 | 4.768 | 197 | 704 | <0.01 |
| Hermite with two extra secants | 2.265 | 2.307 | 2.018 | 3.903 | 100 | 584 | 0.08 |
| Brightness and smoothness | 2.417 | 2.519 | 1.965 | 4.603 | 158 | 539 | 26.3 |
| Uncompensated patch cost | 2.312 | 2.288 | 1.944 | 4.155 | 117 | 474 | 26.5 |
| Registration | 1.599 | 1.590 | 1.436 | 2.546 | 15 | 236 | 30.4 |
| **Combined** | **1.362** | **1.339** | 1.235 | 2.132 | 5 | 141 | 138.4 |

| 128-voxel arc · 1,002 paths | Mean | Equal-block mean | Median | P90 | >4 | Any >4 | Median ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Straight chord | 5.092 | 5.305 | 4.630 | 8.382 | 636 | 973 | <0.01 |
| Hermite with two extra secants | 4.975 | 5.171 | 4.530 | 8.398 | 593 | 964 | 0.08 |
| Brightness and smoothness | 4.770 | 5.001 | 4.151 | 8.468 | 527 | 922 | 85.1 |
| Uncompensated patch cost | 5.325 | 5.011 | 4.387 | 10.198 | 548 | 888 | 85.3 |
| Registration | 2.538 | 2.575 | 2.191 | 4.180 | 118 | 630 | 97.4 |
| **Combined** | **2.096** | **2.062** | 1.874 | 3.273 | 49 | 500 | 200.2 |

The registration-only result illustrates the effect of comparing local
matches against alternatives at **both** ends of a transition. Simply
penalizing raw patch differences did poorly at 128 voxels. Combined mode
uses a learned curve and keeps the registration result for ranking and
review. Its average symmetric sampled closest-curve distances were 1.320
and 1.969 voxels, against 1.546 and 2.398 for registration alone.

The measurements include tracing and the combined model's registration
pass, with images and weights already loaded. The study ran on an AMD64
Family 25 Model 117 CPU using a single thread for BLAS and OpenMP. CPU
work for the external reference could run simultaneously. Latency includes
neither loading the archive nor transporting or displaying sections.
[Machine details](skeleton/config.json) · [Per-case evaluation code](../tools/evaluate.py) ·
[All summaries](summary/tracing.csv)

### Sensitivity to the held-out region

| Test block | 64 n | Chord | Reg. | Combined | 128 n | Chord | Reg. | Combined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_00497_01497_03997_256` | 74 | 3.555 | 1.704 | 1.387 | 65 | 6.115 | 3.010 | 2.256 |
| `s1_00997_02497_02997_256` | 101 | 2.379 | 1.311 | 1.205 | 81 | 4.179 | 2.285 | 1.803 |
| `s5_03997_01497_03997_256` | 48 | 3.228 | 1.710 | 1.366 | 42 | 6.130 | 2.530 | 2.020 |
| `s5_06494_01994_03994_512` | 405 | 2.849 | 1.518 | 1.222 | 390 | 5.108 | 2.514 | 2.091 |
| `s5_07994_01994_05494_512` | 455 | 2.659 | 1.705 | 1.516 | 424 | 4.992 | 2.536 | 2.140 |

Combined mode reduced mean error on all five blocks relative to each
of the five comparisons above. On individual paths it beat the chord
935 times and lost 148 at 64 voxels, then won 966 and lost 36 at 128.
Against registration it won 732 and lost 351, then won 683 and lost 319.
Relative reductions in the pooled means against registration were 14.8%
and 17.4%. The mean gain giving blocks equal weight was 0.250 and 0.513
voxels. Dropping one block at a time kept those gains within 0.227–0.286
and 0.453–0.542 respectively. With just five correlated regions from two
scrolls, the [block resampling results](summary/paired.csv) are descriptive.

### External transfer comparison

See [the separate SD2 measurement](SD2.md) and
[exact configuration](../REFERENCE.md). The archive lacks the surrounding
production pipeline. Resolution, tiling, missing normals and possible
training overlap limit the interpretation.

## 2. Choosing between nearby endpoints

Use the [fixed distractor rules](../STRESS_TESTS.md) to compare each
original endpoint with one nearby endpoint on a different annotation,
keeping the start position and chord length identical. The median endpoint
separation was 15.60 and 16.19 voxels for the two lengths. A competitor
existed for 528/1,083 and 602/1,002 cases. All such pairs received scores.
The table reports paired preference with ties worth one half. The AUC
compares the entire pool of original scores to the entire pool of
distractor scores at that length.

| Evidence | 64 preference | AUC | 128 preference | AUC |
|---|---:|---:|---:|---:|
| Chord length | 50.0% | .500 | 50.0% | .500 |
| Chord brightness | 50.2% | .500 | 50.5% | .514 |
| Local direction | 65.2% | .576 | 56.6% | .534 |
| Model link head | 94.1% | .935 | 91.5% | .898 |
| Registration | 94.7% | .944 | 91.7% | .878 |
| **Combined** | **509/528 (96.4%)** | .959 | **571/602 (94.9%)** | .923 |

At the preselected combined cutoffs of −3.5 and −6, **441/528 and
506/602** original links passed. **41/528 and 90/602** competing links
also passed. Both options passed in 32 and 81 cases. A preference between
two provided candidates is easier than deciding whether a proposed link
can be trusted in isolation. Different annotations can even describe the
same physical strand. Actual error rates on an open set of unknown
candidates could differ substantially.

[Pair construction](../tools/alternatives.py) · [All methods and thresholds](summary/connections.csv)

### When neither option is right

The [exploratory screen](SCREEN.md) lets the combined mode decline to
recommend either option. With the original present, it offered an
inspection order on 721/1,130 pairs. Among these there were 11 wrong
leads, down from 50 errors when choosing every time. It also passed
over 370 correct leads. Only 409 starts had a second suitable neighbor
for a matched test without the original. The screen abstained in
359 of these 409 missing-target trials. The remaining **50 false leads**
include 10 of the 26 long Scroll 1 trials. Always inspect the proposed
link, including when the scores agree.

## 3. What happens during review?

### Triage

Keeping the lower half by mean internal review priority reduced combined
errors to 1.252 and 1.864 voxels. One of 542 short estimates and nine of
501 long estimates in that half still had mean errors above four. At
90% coverage the corresponding counts were 4/975 and 35/902.
[Coverage by block and solver](summary/coverage.csv)

### A simulated third click

At 128 voxels, give the solver a perfect point where the reference first
crosses the chosen section in the forward direction. These are idealized
corrections. Actual human placement and editing time have not been tested.

| Correction | Mean | >4 | Improved | Worse | Same three clicks joined by lines |
|---|---:|---:|---:|---:|---:|
| Registration, center | 1.735 | 14 | 849 | 153 | 2.991 |
| Registration, suggested | 1.749 | 14 | 853 | 149 | 3.130 |
| Combined, center | 1.433 | 6 | 875 | 127 | 2.991 |
| Combined, suggested | 1.468 | 3 | 870 | 132 | 2.994 |

A central click gave the better average for both methods. The suggested
location gave fewer combined cases above four, a difference of only three
cases. No corrections were skipped. With the suggested location 176 of
the 2,004 combined subspans used registration alone because of length.

[Correction totals](summary/review.csv)

### How to spend a limited number of clicks

**Exploratory.** This comparison was added after seeing the results
above. Reuse the original 1,002 combined 128-voxel estimates and give
exactly 250 of them one ideal central control each. Leave every other
estimate untouched. The two queue policies use values available from
the initial estimate, before seeing the correction or the reference.

| Choose the 250 by | Mean over all paths | Mean >4 | Peak >4 | Above 4 before, now ≤4 | Newly above 4 | Error increased |
|---|---:|---:|---:|---:|---:|---:|
| Highest average review priority | 1.844 | 21 | 413 | 28 | 0 | 21 |
| Weakest endpoint support | 1.887 | 28 | 429 | 22 | 1 | 27 |
| Uniform selection, expectation | 1.931 | 38.3 | 436.6 | 11.0 | 0.2 | 31.7 |
| No corrections | 2.096 | 49 | 500 | 0 | 0 | 0 |

Review priority found 31 of the 49 cases with original mean error above
four. The ideal control corrected 28 of those below or at the threshold.
Of the 250 edited paths, 229 improved and 21 worsened. The count whose
mean error increased and the count still above four happen to match.
With the suggested section instead of the center, this same queue left
19 above four, with a mean error of 1.860. The choice of metric matters.
A threshold on mean error can miss a large excursion.

For random selection each path has inclusion probability 250/1,002.
Mixing each path's edited and unedited outcomes with this probability
gives the exact expected totals without a Monte Carlo sample. The
[interactive budget curves](../docs/results.html) show 13 budget levels
for each block and for the pooled data. Round the requested click count
to the nearest integer with ties to even. Break exact score ties by block
and tree key. Budgeting separately in each block can select a different
set from pooling. The software queue keeps input order on ties.

These estimates assume that a reviewer always supplies the stipulated
reference point. They measure the value of one extra control under that
assumption. No user study has measured annotation time or realistic
placement errors here. [All 936 settings](review-budget.csv) ·
[Reduction code](../tools/review_budget.py) ·
[Run a priority queue](../docs/WORKFLOW.md#choose-a-review-order)

### Noisy clicks

Displace both endpoints independently by 1.5 voxels in random directions.
The combined means rose from 1.362 to 1.831 at 64 and from 2.096 to 2.470
at 128. Counts above four rose from 5 to 11 and 49 to 72 respectively.
Registration gave 2.063 and 2.949, and straight chords gave 3.122 and
5.333. [Noise summaries](summary/jitter.csv)

## 4. Transfer to real VC3D control points

This later [experiment](../TRANSFER.md) uses 2026 collections and CT from
[Angelotti et al., Vesuvius Challenge](https://scrollprize.org/data). The
model was already frozen. Screen 80 files per source, select at most one
eligible triple per file, hide the middle point and measure its minimum
distance to the fitted polyline. The measurement is in level-2 voxels.
It concerns **one point**. Keep it separate from full-arc errors above.

| Source | Method | Mean | Median | P90 | Worst | >4 |
|---|---|---:|---:|---:|---:|---:|
| PHerc. 0332, 43 links | Straight | 6.376 | 5.441 | 12.404 | 31.69 | 24 |
| | Registration | 3.494 | 1.890 | 7.357 | 22.39 | 13 |
| | Combined | 2.680 | 1.788 | 4.487 | 20.90 | 7 |
| PHerc. Paris 4, 47 links | Straight | 10.214 | 4.629 | 28.442 | 63.13 | 25 |
| | Registration | 6.644 | 2.860 | 19.455 | 44.04 | 16 |
| | Combined | 6.080 | 2.396 | 17.930 | 44.97 | 15 |

The combined path was closer than a straight line for 34/43 and 33/47
links, and closer than registration for 30/43 and 28/47. There were no
ties or fallbacks. PHerc. 0332 is a different scroll. PHerc. Paris 4 is
another scan of Scroll 1, with possible physical overlap. Some controls
may reflect earlier software assistance. Many real intervals are longer
than this study permits. In the subset with clean outer controls
(37 and 42 links), cubic Hermite gave means of 6.749 and 7.701,
while combined mode gave 2.199 and 6.320 on those same links.

[Distance computation](../tools/transfer.py) · [All methods and matched subsets](transfer/summary.csv)

## 5. Where the method fails

- **A convincing wrong endpoint.** Scroll 5 tree 498 in the block starting
  at Z 07994 ranks the other tree first at 128 voxels. Even the correct
  endpoints give a mean error of 4.23 voxels. Inspect both before export.
- **A missed excursion.** In the block starting at Z 06494 the 128-voxel
  fit for tree 1321 had mean error 11.13 and peak 19.26. A perfect
  central control reduced its mean to 1.91. A strong correction on one
  path does not imply improvement on every path.
- **A fold.** Tree 203 at Z 07994 doubles back in projection. A single
  chord-aligned estimate cannot represent every crossing. Even with the
  simulated center click the mean error remained above five.
- **A gap in a new scan.** Paris 4 record `0602cf6f43d0433777d8` missed
  the omitted point by almost 45 working voxels despite improving on a
  straight chord. Large gaps need intermediate evidence.

Use the [replay commands](../docs/WORKFLOW.md#inspect-hard-cases-on-the-archived-scans)
or [generate a private case explorer](../REPRODUCE.md#regenerate-the-figures).
The published tables contain aggregate measurements. No source CT,
manual polylines or individual score files are included.
