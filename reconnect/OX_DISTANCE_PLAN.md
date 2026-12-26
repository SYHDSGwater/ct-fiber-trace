# Do the surface vertices get closer to the CT lines?

This is a diagnostic prompted by the FR20 results. The published
promotion decisions are known for the phase and band rules. The
intensity scores, some strain results, and previews are also known.
The 51 lines have been used many times. This is a different endpoint
on the same sample, with no new independent test data.

## Motivation

A change in the winding coordinate between two fixed sheets can change
a line's quarter-turn rate even if neither sheet moved. In particular
the [linear depth control](OX_STRAIN_PLAN.md) and the original phase
adjustment have the same sheet centers but different depths between
them. Measure the geometry in CT voxels at those centers. Keep the
canonical scoring tool unchanged.

## Correspondences

Use every point of the published full-window sample for both FR20
seeds, with the same stride of eight. Keep all 51 lines and 152,139
points including points the published metric might censor. Input
coordinates, angle and layer assignment always come from the original
fit. No method gets to choose its own correspondence.

For each point let z, r and t be its initial spiral height, radius and
unwrapped polar angle in turns. Compute w = r / pitch − t. For the
main correspondence let k be the closest integer to the line's median
w. In a secondary check use the closest integer to each individual w.
This version permits different points of one reference line to be
assigned to different layers. The arbitrary absolute turn and the
start of the angular walk cancel in z and u = k + t.

On the same mesh lattice as the [inspection view](OX_VIEW_PLAN.md),
use four-voxel axial steps starting at 1850 and 1,536 angular steps
per turn. Extend the lattice through the required turns and heights.
Evaluate the initial and modified inverse fits at the four vertices
of the cell containing z and u. Use the same two triangles per cell
in both fits, with a diagonal from the lower to the upper corner
in both indices. Interpolate with the original barycentric weights.
This yields the CT position of the sheet at the fixed correspondence.
The resulting distance includes lateral displacement. It is not a
closest-point distance over the entire surface.

## Readout

Compare the phase, intensity, band, relative, smooth and linear rules
to their own initial fits. Include absolute distance capped at 24
working voxels, fractions at most 2 and 6 voxels away, raw percentiles,
and mean distance to the nearer triangle in that cell. Use line-level
counts and pooled rates. Include jumps over half a turn between
adjacent line samples from the published implementation and report
the change in actual neighboring mesh positions as a separate check.
Verify that linear and phase return the same surface to 0.001 voxel.

The principal check is the change in capped correspondence distance
to each reference point for the three variants that passed the
geometry screen, with lower values favored. Report both seeds and an
average of paired changes with descriptive 95% intervals using 4,000
draws of ten contiguous spatial blocks of lines ordered by mean
height. Keep paired seeds in the same draw. Use the same three
measures on both assignments. The comparisons do not test all
positions, identify absolute sheet numbers, or measure handwriting.
