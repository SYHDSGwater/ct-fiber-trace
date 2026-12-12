# External reference and limits of the comparison

The external run asks how a published Lasagna SD2 checkpoint behaves on
the legacy fiber-skeleton blocks with the same two input clicks. This is an
independent transfer test. The accompanying results make no claim about
performance inside a fully configured live VC3D environment.

## Provenance

- [SD2 checkpoint and card](https://huggingface.co/scrollprize/lasagna-fiber).
  The filename is `s1a_128_2_single_8x8_20260728_094259_best_25_9k.pt`.
  Its SHA-256 fingerprint is
  `2528a46e38844c06e591084f1dc1af9442ccb45a17aae9b2a68441e6028bbdd6`.
- [Villa at the evaluated revision](https://github.com/ScrollPrize/villa/tree/f182f60bde294c50583515b7a1e97e44386af848),
  including
  [trace2cp_tool.py](https://github.com/ScrollPrize/villa/blob/f182f60bde294c50583515b7a1e97e44386af848/vesuvius/src/vesuvius/neural_tracing/fiber_trace_3d/trace2cp_tool.py)
  and [its license](https://github.com/ScrollPrize/villa/blob/f182f60bde294c50583515b7a1e97e44386af848/LICENSE).
  The optional preparation script checks the hashes in
  `tools/villa_sha256.json`. It extracts the dependency closure of the
  two-click tracing functions and uses the upstream model and decoder.
  These source files and the checkpoint are separate downloads.

**Potential label overlap matters.** The checkpoint configuration references
`fibers_s1a_*.nml` as training annotations transformed onto a newer
2.400 µm source volume at pyramid level 2. This pattern could include
Scroll 1 labels from our evaluation. The checkpoint configuration alone
cannot establish which files actually contributed gradients. Scroll 5 does
not match that pattern. Neither checkpoint predictions nor weights are
used to train CT Fiber Trace or to compute its outputs. Regional holdout
claims apply to the model trained in this project. Treat the external
numbers as context.

## Configuration

1. Run the unconditioned seven-channel network in CPU evaluation mode on
   128³ tiles with a 64³ central core. Standardize the valid voxels in
   each tile to zero mean and unit population deviation. Pad with zero
   after standardization. Use a sigmoid on network outputs. Cache the
   central predictions in a temporary float32 array.
2. Read the tensor at the original archive grid. A 32-voxel margin limits
   duplicate CPU work compared with the upstream default of 48 per side.
   The change can alter border and seam behavior. There is no pyramid
   transform, downsampling or blur. Training and evaluation scans differ.
3. Interpolate fields trilinearly using aligned voxel centers, decode
   direction and presence using the pinned implementation, and call
   `trace_native_3d_pair`. Initialize both directions with the chord.
   Use beam width 8, step 4 voxels and the upstream lookahead and fusion.
   The legacy input supplies no sheet normals. Use the isotropic penalty
   with weight 2, disable specialized tangent and normal costs, and turn
   off the cumulative tangent cost. No annotated directions are supplied.
4. Score the fused path as returned. Record deviations at the clicks and
   fusion reason. If the returned line is empty, too short or nonfinite,
   score the chord and set the fallback flag. Store full volume inference
   time separately from the per-pair decoding time. A cached service could
   reuse inference across requests.

For an audit of this configuration use the pinned implementation, the
reference runner and its result files together. A comparison to the
official tool with its preferred volume, local cache and auxiliary fields
would be a different experiment.
