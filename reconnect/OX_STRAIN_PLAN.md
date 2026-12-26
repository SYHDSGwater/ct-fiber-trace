# A more conservative change of depth

## Why add this check?

The [within-turn phase study](OX_WITHIN_PLAN.md) passed the geometry
route in the published decision tool. Its gain in quarter-turn
agreement was 3.25 and 3.27 percentage points across the two FR20
fits. Held-out patch satisfaction also rose, but the fraction inside
half a turn declined by about 0.7 points. The number of steps over
half a turn between consecutive scored positions rose from about 1.1
to 2.9 per thousand. A mesh vertex and a sample on a scored line
measure different things. Keeping each fitted layer number fixed
does not bound the difference between two nearby samples.

This extension responds to those outcomes. The earlier scores and
images in both seeds are known. The new variants use the same public
test, and results are exploratory. The rule below was chosen before
measuring them. Neither of the two preceding studies changes.

## Mapping

Use the existing estimated surface displacement d on the continuous
helical strip. Let x measure the depth away from a nominal center in
turns, with −0.5 ≤ x ≤ 0.5. The inverse correction maps it to

    y = x + d (1 − 2 |x|).

This sends x = 0 to d and fixes each endpoint. The slopes of the two
pieces are 1 + 2d and 1 − 2d. These are the average slopes required on
the left and right halves by any absolutely continuous function with
the same three values. No such function can have both a smaller
essential maximum and a larger essential minimum. For the forward
correction divide y − d by the corresponding slope, switching at d.
In particular the mapping is strictly increasing when |d| < 0.5.

1. **Linear** keeps the full phase displacement, changing only the
   interpolation between the three values. Thus the recovered sheet
   center is unchanged in exact arithmetic.
2. **Bounded** first replaces d with 0.10 tanh(d / 0.12), giving a
   maximum nominal movement of less than two normalized voxels at
   the FR20 pitch of about 19.18.
3. **Smooth** adds a cross-turn average with weights 1/8, 3/4 and
   1/8 on the same bearing in consecutive turns. Apply Gaussian
   smoothing over two bins in each surface direction. Limit changes
   to 0.025 turns per bin using the midpoint between upper and lower
   slope envelopes, first along continuous turn then along height.
   Clamp by the distance to the fixed support margins times 0.025.
   The bound applies to the tabulated displacements and their bilinear
   interpolation. For bounded and smooth the inverse derivative in the
   radial direction lies between 0.8 and 1.2. Physical displacements
   can be larger after accounting for the original flow.

The [mapping](gaps/leaf_strain.py) uses no reference positions.
The [evaluator](delivery/ox_strain.py) verifies the original estimate
and re-derives the field before scoring.

## Decision

Use **smooth** as the conservative candidate. Retain all earlier scores
and the same published decision, line inventory, held fibers, patch
accounting, distortion and winding checks. Compare with the two
unchanged local replays and the published numbers. As an additional
practical target, ask for the published geometry verdict against the
local replays, an increase of at most 30% in jumps per thousand, and a
decrease of at most 0.10 percentage points in half-turn rate relative
to the local replay, in each seed. These additional thresholds are our
own. The earlier transition from WC21 to FR20 also incurred roughly
30% more jumps. The targets do not guarantee continuity. Report the
controls separately even when one looks better.
