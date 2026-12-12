# Additional checks for ambiguous endpoint pairs

Added on 2026-12-13 after experiments on development blocks. The five test
blocks remain untouched. These checks supplement the primary endpoint
interpolation experiment in [PROTOCOL.md](PROTOCOL.md).

## Can the method tell two possible connections apart?

Build one matched alternative for every eligible reference path where possible.
Keep the first click and the Euclidean distance between the two clicks
unchanged. Intersect a different annotation with the sphere centered at the
first click and passing through the second. Select the nearest intersection
that meets all these requirements, breaking ties by tree ID.

- The original chord has length at least 32 voxels.
- The endpoints at the far end differ by 5 to 24 voxels and by at most
  35% of the chord length. The alternative has a local tangent with absolute
  cosine at least 0.70 relative to the original chord.
- A second path must continue back by three quarters of a chord length
  along its own arc, making at least 55% of the chord length in projected
  progress back toward the first click.

Run the tracer on each pair independently. Its input contains no tree IDs,
annotation directions or indicia of which pair is correct. Score the fraction
of pairs where the original ranks higher, with ties worth one half. Also
report the area under the ROC curve on this balanced subset and the counts
of pairs that could be formed. Compare with the same chord length (ties),
CT brightness along the chord, a local structure tensor and registration
support. Two different annotations may occasionally describe parts of one
physical fiber. These are matched distractors, not independently verified
sheet crossings. A high success rate at choosing between two hypotheses
does not give an absolute probability of correspondence.

## What is the value of review?

On the same-tree cases, rank paths by the method's internal review score.
At 50%, 75%, 90% and 100% coverage report actual errors and the fraction
with mean error exceeding four voxels. Include a per-block view to expose
shifts across scans. A score used for ranking does not establish calibration.

For 128-voxel paths, simulate a reviewer who can add one perfect point on the
manual reference. Compare a central correction, a correction at the suggested
review section and a three-point polyline. A simulation cannot measure time
saved or actual annotator accuracy. State the matching rule and any exceptions.
Evaluate sensitivity to modest endpoint perturbations separately from the
primary benchmark.

## Implementation choices before opening the test scores

The two study variants are a training-free registration model and an optional
combined model. The combined model predicts the curve from a CT crop for
chord lengths 32–154. Outside that range it uses registration. Its ranking
score adds 1.5 times the network's mean link logit to the registration
log-support statistic. Neither statistic is a calibrated probability.

Use fixed screening thresholds as a supplemental check. At 64 and 128 voxels
respectively use −6 and −8 for registration, −3.5 and −6 for the combined
method. These round the approximate lower quintile of original-pair scores
on a four-block development subset, using a prototype trained on the other
two blocks. Report separately the fractions passing the threshold for correct
and different-tree pairs. Treat a missing score as unscored and report it.

For geometric review, sort by increasing mean internal priority over path
samples. Compute coverage for each block as well as pooled. A single extra
click lies on the first forward intersection of the manual polyline with the
requested inspection plane. Use either the central plane or the suggested
plane in the viewer. If a new span would be shorter than one voxel, retain
the prior curve and record the exception. Compare each to a polyline passing
through the same three controls. Use the combined model only on corrections
within its stated range. For input noise, independently displace each endpoint
by 1.5 voxels in a uniform random direction generated from a per-case seed.
Score the displaced estimate against the same original annotation.

All model tuning uses development cubes. A regional bootstrap (if reported)
resamples whole cubes, each weighted equally. With only five cubes the result
is descriptive. It does not justify population-level confidence claims.
