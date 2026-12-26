# A refinement with fixed layer boundaries

This is a supplementary experiment on the same cylinder as the
[FR20 radial study](OX_RADIAL_PLAN.md). It has its own decision and
cannot replace that study's primary result. Its controls, both original
FR20 fits, both baseline replays and all the official comparisons remain
in the report. There is no new holdout here.

## Evidence used to choose this design

The first 418 CT cubes from the first spiral were available for
unsupervised checks. The band response peaks close to zero phase while
the average CT intensity peaks slightly away from zero. The
[separate cross-scan tests](EQUAL_RESULTS.md) also show good localization
of clean surfaces from the raw v2 phase. We inspected the original
FR20 texture of the predetermined turn, the published scores and the
reference evaluator. We have not yet scored a nonzero correction on
these lines, winding records or patches.

An initial surface filter of 0.65 bins gave a maximum step of 0.275
turns between adjacent angular samples on the pilot. To reduce these
changes we increased the filter to 1.25 bins. The final maximum step
was 0.140. That was an input diagnostic. We have not optimized this
setting against the scoring labels.

## Latent surface

In spiral coordinates write u for the radius divided by pitch and t
for angle in turns. A nominal sheet center has u = k + t for an integer
k. Estimate the signed **inverse** radial displacement of those centers
on a continuous strip, concatenating turns in order. The grid has
501 rows at six-voxel spacing and 18,433 columns at 1,024 intervals
per turn. It covers radii 42 through 60.

1. Use the verified [alignment](gaps/radial_signals.py) of each CT
   phase to the fitted frame. In the primary **phase** approach, take
   the complex exponential of the signed network phase minus (u − t),
   with one revolution per turn. The local integer offsets cancel.
   Preserve the noninteger part of each local phase offset.
2. Average with the support taper, orientation confidence and
   0.16 + 0.84 times the band probability. Smooth numerator and
   denominator separately in the cylinder with Gaussian widths
   0.85, 0.85 and 0.7 bins. Use periodic angular padding and add
   0.055 to the denominator. Interpolate the resulting complex
   response C to the helical strip.
3. For a trial displacement d use a likelihood proportional to
   exp(5 Re[C exp(2πi d)]), with a zero-centered Gaussian prior
   of standard deviation 0.20. This treats the residual as locally
   constant across the surface. Compute the posterior mean by
   33-node trapezoidal quadrature over −0.375 to 0.375. Clip to
   ±0.225 turns, blur the continuous strip at 1.25 bins, and taper
   to zero toward the boundary. Keep centers within half a turn
   of the radial limits fixed.
4. Compare to **relative**, which first subtracts the continuous
   offset of each cube. Two additional controls (**band** and
   **intensity**) replace the phase response by a normalized
   first harmonic of the band probability or brightness over a
   one-turn window. These use the same CT sample locations and
   interpolation. Give full results for all four variants.

## Conserving the original winding

Let x be the offset from a nominal sheet center, in the interval
[−0.5, 0.5]. The inverse map adds d times the smaller of 1 and
(0.5 − |x|) / 0.375. A central slab of width 0.25 therefore translates
rigidly on each ray. Each shoulder connects linearly to its original
half-integer boundary.

The [map](gaps/leaf_lock.py) is continuous across a change in the angular
branch, since the real coordinate k + t does not change. Its inverse
depth derivative lies between 0.4 and 1.6 wherever defined. The forward
mapping uses the exact inverse on each of the three intervals. In
exact arithmetic the radial order and original nearest integer of every
interior point are preserved. This also preserves original wrong layer
assignments. It cannot repair lost turns.

## Decision and diagnostics

Use the same baseline replays, seeds, spatial groups, metrics, patch
recalculation and [promotion test](delivery/ox_gate.py) as the
[radial study](OX_RADIAL_PLAN.md). Seek the geometry route for
**phase**. This is a second, dependent experiment. Report the results of
both, without combining their probabilities or selecting a primary
method after seeing the scores.

Report the derivative bounds, largest adjacent changes, the original
closure and motion probes and counts of any changed nearest indices
at another 262,144 random locations per seed. Separate positions
within 0.00002 of a half-integer threshold. Check the observed
evaluation counts against the conservation property, including
finite-precision effects. For phase inspect both turns according to
the [same view plan](OX_VIEW_PLAN.md) as for coupled. Smooth geometry
does not certify the correct identity of a sheet.
