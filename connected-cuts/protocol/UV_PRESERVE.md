# Preserve existing triangle support

Dec 30 UTC. Follow-up to [UV_ORIGIN.md](UV_ORIGIN.md). We already know the total turnover from the 403 input masks and have partial engine results for the 40 targeted changes. In the main-set calls, 44,012 fine triangles gained and 22,113 lost predicted UV support under the unconstrained shift. In the additional calls those counts were 17,854 and 9,873. This motivated a stricter alternative.

Use the same all-coordinate validity and distance rule. Choose the best origin among shifts that leave **every previously supported fine triangle** supported. Use the same tie break, so when there is no strict gain, keep the current origin. This guarantee only applies to predicted support at the lift step. The UVs, distortion and resampled coordinates can all change.

Measure on all 403 calls. For an engine check, select up to ten calls in each cohort with the largest **positive** gains under the preservation rule, then up to six remaining positive gains ordered by the original draw hash. Within a gain tie use the same call key as in the unconstrained test. Reuse an earlier trial only if the exact input and settings are the same. Report the overlaps, failures and paired effects. The two selections are targeted, and may overlap. Do not add the denominators or use the samples to estimate a success rate for all shifts.
