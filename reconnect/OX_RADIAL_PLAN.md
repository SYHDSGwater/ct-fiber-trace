# Can a CT phase field improve the published PHerc0332 spiral?

## Status

This is a prospective analysis record for a postprocessor. We have already
read the public benchmarks, the project's promotion criteria and the known
geometry of the evaluation zone. We reproduced the baselines and checked
per-unit differences. We have also seen results on a separate Oxford
fiber-marker task, on native surface patches, and on Paris 4. The method
has been tested on a synthetic cylinder and with an identity correction on
the real fit. Box extraction and evaluation-grid preparation are in progress.
No nonzero candidate has been scored on the real Oxford spiral benchmark.
This is a local record, without external registration.

## Input and extent

Use the [Oxford release](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/README.md)
for scan 20251211183505. [FR20](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/fr20/README.md)
has both released full-size fits. The December 5 switch to NTW removed
tracks. Its checkpoints were unavailable in this release. Our paired
comparison uses the two published FR20 initializations. It cannot
establish an improvement over a fresh NTW fit.

Use the CT at level two in ZYX order (about 9.6 µm) and the public
[v2 winding model](https://huggingface.co/scrollprize/winding_surface_model_v2).
No hand trace or anchor goes into the adjustment. The FR20 input models
already reflect their training data. We cannot rule out previous exposure
of the upstream networks to this volume.

In FR20 spiral space use axial samples 1,650 through 4,650 every six,
1,024 periodic angle bins and 73 radius nodes at quarter-turn pitch from
42 to 60. The project reports scoring lines near turns 49–53 and heights
1,870–4,420. Thus this is a targeted region chosen with knowledge of the
benchmark. Outside the slab the adjustment is exactly zero.

Take every fourth node on each axis in the first fit. Map those 612,864
positions back into physical space. Cover the result with the nearest
centers on a cubic lattice of step 112 and origin 96 on each axis.
Use the same 5,572 boxes and their 6,814 required CT chunks for both
fits. The [origin file](delivery/ox_plan.py) generated on CPU has SHA-256
`81c4f22a0ae64b68f9fb2332aef828b562af95a3d2ab7de7e62985cb2662163f`.
The first 418 boxes can be used for input checks. The evaluation runner
rejects a pilot as a complete adjustment.

## Primary method

The input is a 192³ cube. Measure the raw phase, band and CT every three
voxels within 72 voxels per axis of the center. For each fit separately,
map all 37,450,752 chart nodes into scan coordinates. Interpolate measurements
at every covered node. The last 32 voxels per axis use a cubic taper so
that two adjacent windows have unit total weight across their overlap.

* Let u be radius divided by pitch. Lift the transformed angle about
  the local circular mean. Subtract this angle in turns from u.
  Match the phase sign by weighted covariance and remove the robust
  local offset. The weights are the overlap taper multiplied by
  `0.1 + 0.9 × band²`. Downweight
  low correlation, insufficient spread or an ill-defined angle.
* Use [the coupled rule](delivery/ox_correct.py) as the primary method.
  Blend the centered residuals for four passes. Use pseudo-Huber scale
  0.38 for disagreements with the preceding pass. After the first pass,
  re-estimate 70% of the local offset relative to the current solution.
  Blur numerator and weight separately with standard deviations
  (1, 1, 0.8) in chart bins, periodic only in angle. Divide by the
  weight plus 0.045.
* Bound this change smoothly by 0.58 turns. Fade to zero across 120
  axial voxels and two radial turns at each edge. Project each radius
  profile using upper and lower slope envelopes of magnitude 0.70.
  Add the resulting trilinear displacement only along the radius.
  Do not round the warp to a winding or change the reference points.

The corrected radius has derivative between 0.30 and 1.70 along each
ray wherever differentiable. Interpolation in angle and height forms
convex combinations of the same radial segments. With zero boundary
displacement the map is strictly increasing and onto each ray. Invert
by bracketing a radial segment and solving its linear interpolation.
This argument applies to the correction. It does not certify the
original fit or the topology of the physical material.

Secondary arms use one pass, equal band weights, a narrower filter with
weaker ridge, and half gain. The [profile definitions](delivery/ox_correct.py)
specify the settings. Report each separately. A secondary win cannot
retroactively change the primary test.

## Evaluation

Run both seeds and all windows with the frozen reference functions.
Include the full 51 lines (152,139 points), ordinary and censored quarter-
and half-turn rates, jumps per thousand, off-model counts and the
172 training and 22 held fibers. A line's errors are centered on its
own median. Constant winding mistakes can disappear from the line
metric. Report the equal-fiber and pooled wrong-winding fractions
separately. Use all 597 held graph patches. Recompute geometric
satisfaction from the original grids after reference erosion, including
the inverse transform and the six-voxel physical tolerance. Do not carry
forward the baseline patch fractions. The full frozen area is
167,374,800 square working voxels before clipping to the evaluation
window.

The primary comparison uses the same Colab CPU scoring environment and
the same geometric evaluation for both initial and adjusted fits.
Also compare against published counts. Report numerical replay differences.
Use [the release's promotion driver](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/eval/promote.py)
with its default 4,000 draws. Only the data paths change. The driver
is pinned at `8cc3d25e1f09940c084810f377c359d162048f1875524e2ed80bd7e8428092df`.

Seek the geometry route. Both seeds need gains of at least one percentage
point in quarter-turn rate, with the paired spatial intervals above zero
in both groupings. The upper bound for deterioration in the held fiber
rate must be below one point. Check the patch criterion in the driver
for both routes. Also report the individual seed changes and the result
of dropping each line block in turn. Report the actual verdict even
if the point estimates improve. This tool is a technical screen and
does not decide awards.

Check every discrete radial slope. At 49,152 fixed pseudorandom positions
per model, measure the correction's inverse error, the original and
corrected scan-space round trips, and how far the corresponding mesh
position moved. The additional [diagnostics](delivery/ox_replay.py) are
independent of the held labels. No claim about ink or the untested top,
bottom, inner or outer windings follows from this study.
