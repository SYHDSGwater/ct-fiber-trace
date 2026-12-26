# Numerical amendment to the sheet-distance test

We keep the original [test](OX_DISTANCE_PLAN.md), [locked code](OX_DISTANCE_LOCK.json),
and 0.001 working-voxel maximum difference limit. The early float32 run for
seed 2 stopped at that check after storing the initial and phase surfaces'
distance arrays. No complete distance result was available. The earlier
official scores and previews are known.

In exact arithmetic a center of continuous turn u has radius pitch × u
at angle 2πu. Its depth relative to the center is exactly zero.
The phase and linear profiles share the same displacement table. At a
nonzero depth x near zero, their inverse displacements differ by
2 |x| times that displacement. A float32 round trip through Cartesian
coordinates and the radius left small nonzero depths at some nominal
centers. The original inverse fit then magnified a small number of
differences beyond the stated limit. An input-only audit reproduced this
on both seeds. We measured discrepancies without assessing agreement
to the hand annotations.

Construct both polar and Cartesian nominal centers in float64 and apply
each of the two depth maps independently at that precision. Round once
to the original float32 model input, where all coordinates must agree
exactly between those two controls. Verify that the uncorrected model
input still equals the original. Use the same underlying model and
the frozen location, projection, integration and bootstrap code otherwise.

For every method also calculate the original float32 result to bound
the effect of the amendment. The Euclidean change at the same interpolated
position bounds the change in its capped distance to any fixed target.
Report the mean bound separately for both assignments and both seeds.
No tuning is permitted on this measurement. We retain the mean distance
capped at 24 working voxels as the principal endpoint. For a practical
release seek reductions on both seeds with the upper paired 95% block
interval below zero and verify that the rounding bound cannot reverse
the result. Check the individual costs, including adjacency and facet
distances. The same previously seen reference sample serves throughout.

Run [ox_precise](delivery/ox_precise.py) once per seed, then the unchanged
[ox_metric](delivery/ox_metric.py) on both. The original line, anchor
and patch scores use the original code, unaffected by this amendment.
