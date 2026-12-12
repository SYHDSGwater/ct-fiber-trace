# A local tracer for one fiber link

An annotator supplies **two positions** and one 3D image. The output is a
polyline through those positions, a scalar for comparing plausible endpoints
and per-section diagnostics for deciding where to look. Existing VC3D
workflows already support guided fiber tracing. This implementation works
from a bounded region of raw CT on the CPU. It needs neither a predicted
orientation field nor a volume-wide model pass. It can therefore be used
while experimenting on an individual block or as a second opinion on an
existing pair of controls.

See [usage](README.md), [the experiment](study/RESULTS.md), [reproduction
instructions](REPRODUCE.md) and the Vesuvius Challenge discussion of
[fibers as connectivity clues](https://scrollprize.org/2026_open_problems#fibers-as-connectivity-clues).
The scope is point-to-point tracing. Candidate generation in an entire scroll
and robust inference of sheet identity remain open problems.

## Coordinates and assumptions

Let the two clicks be `p` and `q` in a locally isotropic voxel grid. Let
`L = ‖q − p‖`. Build an orthonormal frame with first direction along the
chord and two axes spanning its normal plane. Trilinear interpolation gives
a sequence of 2D images perpendicular to the chord. Only a bounding box of
the source array is materialized for each crop. Intensities beyond the array
use nearest-border extension. In the registration solver, states centered
outside the actual volume are excluded.

A single fit gives one position in each plane. A path that doubles back,
a discontinuity or a large bend outside the search window violates this
assumption. Split the link at a verified bend. A chain of clicks fits the
intervening spans independently and preserves each click, with no guarantee
of tangent continuity. A uniform scan produces a flagged straight-line
fallback without a score.

## Registration from local texture

[Implementation](ctfiber/registration.py) · [enumeration test](tests/test_core.py)

A fiber can be dimmer than a neighbor or have a dark lumen. Matching the
texture around a point gives information beyond its own brightness.

1. Space sections about four voxels apart. The default search square has
   integer offsets within ±`clip(round(0.11L) + 4, 6, 24)` voxels on each
   transverse axis. Add 13 pixels of image context. Normalize at the 10th
   and 90th percentiles over the stack, falling back to extrema, and clip
   to [−0.6, 1.6]. Smooth each section with σ = 0.4.
2. Connect each offset `i` in one plane to offsets `j` in the next plane
   with integer displacement `d = j − i` of squared length at most 10
   and each component at most 3 in magnitude. Let `Δ` be the difference
   of the aligned patches. Let `G` denote Gaussian averaging with σ = 4.
   The edge cost is

   ```text
   E(i,j) = 150 [G(Δ²) − 0.2 G(Δ)²] + 0.4 ‖d‖² .
   ```

3. A raw patch residual can favor flattening out onto a smooth background.
   Compare each match with **both** of its local alternatives. Subtract
   half of the least cost leaving `i` and half of the least cost entering
   `j`. This preserves a symmetric treatment of the two directions. In the
   code these two adjustments are accumulated on the nodes. They do not
   change the support of the transition graph. A weak unary cost
   `0.75 G₅(I) − 1.2 G₁.₆(I)` favors locally bright structure.
4. Weight each path by the exponential of minus its total cost. Condition on
   the central states of the first and final sections. Evaluate the suffix
   log partition functions backward with log-sum-exp, then propagate
   probabilities forward from the first click using the resulting
   conditionals. Keep the mean displacement, radial standard deviation and
   mass on the square perimeter at each section. Interpolate the resulting
   points linearly. The mean can fall between two plausible fibers in a
   multimodal region.

For `T` planes, `S` states per plane and `K` transitions per state, the
chain pass takes `O(TSK)` time and stores `O(TSK)` scalars. The patch
filters add work on padded sections. They are evaluated one displacement
at a time. This avoids storing a separate image patch at every transition.

### Link score

Use the same potentials with one or both ends fixed. Write `Zpq` for the
partition function with both clicks fixed, `Zp` for just the first click
fixed, and `Zq` for just the last. The score is

```text
s_reg = log Zpq − (log Zp + log Zq) / 2 .
```

It is the log geometric mean of the two conditional endpoint probabilities
on this particular grid. If almost any endpoint can explain the observed
structure, this quantity is low even when a path can be drawn between the
clicks. Window, length, texture, boundaries and voxel size all affect it.
Use it to compare plausible links under similar conditions. A high score
can still select the wrong fiber.

## Compact model and combined mode

[Training graph](tools/architecture.py) · [sampler](tools/train_bridge.py) ·
[NumPy inference](ctfiber/portable.py) · [integration](ctfiber/learned.py)

The CPU model has **144,658 trainable parameters**. Its input is a single
40 × 24 × 24 image with two fixed coordinate channels highlighting the chord
and the two clicks. Of the 40 sections, 32 cover the chord and four on
either side provide context. The square half-width is `10 + 0.09375L`
before training augmentation. Standardize within the crop and clip to ±3.

A 3D residual encoder with stages of 8, 16 and 24 channels produces two
outputs. A decoder upsamples and uses skip features to predict a 12 × 12
heatmap per interior or endpoint plane. A second head pools a link logit
from the bottleneck. The model does not receive the labels, path length
along the fiber, tree IDs, a scroll identifier, or the competing crop as a
second input.

### Training

- The six [development cubes](PROTOCOL.md) supply unbranched paths. Sample
  a block and tree uniformly among available choices, with path length at
  least 52. Sample an arc between 47 and 154 voxels capped by available
  length. Require a chord of at least 32 voxels. Use random reversal, roll,
  reflection and transverse scale between 0.85 and 1.15. Very large
  displacements beyond 1.15 times crop half-width are downsampled.
- Each eight-crop batch contains five same-tree links and three alternative
  links. Each alternative comes from a different annotation intersecting
  a sphere at the same radius from the first click. Sample a candidate among
  qualifying neighbors during training. Evaluation instead uses the
  nearest qualifying alternative [by rule](STRESS_TESTS.md). These are
  proxies for incorrect connections.
- Project the reference onto the chord, sort by longitudinal coordinate
  and interpolate transverse offsets to the 32 planes. This approximation
  loses folds. Use a Gaussian target with σ = 0.085 in normalized plane
  units. The position loss on same-tree links combines heatmap cross
  entropy, 7 times a smoothed Euclidean error and 3 times a smooth L1 error
  on first differences. Add 0.75 times a class-balanced logistic loss over
  all links.
- Use AdamW with one learning-rate cycle to 0.003, weight decay 0.005 and
  gradient norm cap 2. The bundled model is the final step of 13,600 CPU
  updates. [Configuration](study/training/run.json) and
  [training log](study/training/progress.jsonl) accompany the weights.
  Logged accuracy concerns training crops only.

### Prediction

At test time average two rolls (0° and 45°), each paired with the reversed
crop across all three axes. Convert each heatmap to a distribution at
temperature 0.8. Transform the mean offset back into volume coordinates
and average across views. Clip to the volume, then set both endpoints
exactly. The model supplies the curve in combined mode, while registration
supplies independent evidence for scoring and review. There is no weighted
average of the two paths.

```text
link score       = s_reg + 1.5 × mean link logit
spread           = mean within-view radial SD + between-view radial SD
review priority  = spread + 0.25 × distance to the registered point
```

Match the two paths at equal chord fractions for the last expression. The
viewer suggests the plane with highest priority, rounded to the closest
interior inspection section. For registration alone it uses that solver's
radial standard deviation. The geometric coverage experiment orders paths
by **mean** priority. Endpoint ranking uses the link score. Neither score is
a calibrated measure of physical connectivity.

For chords below 32 or above 154 voxels the fitted span uses registration
alone. All public APIs reject spans below 1 or above 256 voxels. The
ranking command falls back to the same scoring mode for the entire set if
any candidate is outside the model range. A flat image yields no evidence.

## Comparisons

| Label in the files | Inputs and interpretation |
|---|---|
| `chord` | The two clicks joined directly |
| `extra_tangents` | A cubic Hermite curve with additional outer secants and chord-length speed |
| `brightness` | Same graph as registration with patch matching and compensation disabled |
| `plain_ssd` | Same graph with patch costs and no two-sided compensation. Retains the local mean correction and unary term |
| `registration` | Full training-free chain |
| `combined` | Learned curve, combined endpoint score and disagreement-aware review |
| `sd2_beam8` | External Lasagna SD2 transfer on the archive. See [configuration and limitations](REFERENCE.md) |

The `model` row in endpoint ranking uses the link head alone. The
`local_direction` comparison estimates a CT structure tensor at both clicks
and averages the absolute alignment of the lowest-eigenvalue directions with
the chord. `chord_brightness` averages raw CT at 129 points on the line.

## Data and attribution

Part of the data used in this work came from the **EduceLab-Scrolls**
dataset, described by [Parsons, Parker, Chapman, Hayashida and Seales
(2023)](https://doi.org/10.48550/arXiv.2304.02084). The archive includes
original [manual WEBKNOSSOS annotations](https://dl.ash2txt.org/datasets/fiber-skeletons/README.txt).
The newer volumes come from Angelotti et al.,
[Vesuvius Challenge — CT Scans of Herculaneum Papyri](https://scrollprize.org/data).
[Transfer protocol](TRANSFER.md) lists the specific VC3D collections.
Use the original distributors and observe the [data terms](https://dl.ash2txt.org/LICENSE.txt).
Only synthetic images appear in this repository.
