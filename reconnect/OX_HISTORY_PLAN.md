# Historical fit sensitivity

The FR20 line and physical results, including local failures, are known.
The released WC21 scores are also known. This test does not introduce
a new scroll or new target lines. It asks whether the band correction
also works on the immediately preceding lower-resolution fit.

Use both public WC21 seeds. Fix the same CT inventory of 5,572 cubes
selected from FR20 before evaluation. Use the verified Atlas v2 bank
from the fresh GPU replay. Recompute the inverse node coordinates of
WC21 and apply the existing band estimator on that grid. Do not copy
the FR20 shifts or tune any model. Use a CPU for the final readouts.
If using CUDA for the input coordinate map, first compare periodic
inverse probes to a CPU replay. Stop that backend if any disagreement
exceeds 0.05 working voxel. This threshold applies to the input map
only. The late-rounding rule for the projected mesh is unchanged.

For both fits and both initial assignments, measure the same 51 lines,
152,139 sampled points, distance to a fixed mesh correspondence and
nearer triangle. Keep the 24-voxel cap. Report both seeds separately,
the same block-resampled interval across both, and the unmodified
official line rates and jumps. Primary comparison is the change in
mean capped distance using the line median assignment. The practical
target is a reduction on both fits with a paired 95% interval below
zero. A full promotion decision is outside this sensitivity check.

Preserve any failure of the historical check in the report. The WC21
inputs, annotations, measurements and checkpoints stay private. The
[reader](delivery/ox_wc.py) verifies the released file and state hashes
before use.
