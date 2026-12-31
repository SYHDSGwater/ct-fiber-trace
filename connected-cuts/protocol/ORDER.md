# Timing the cut in a strip workflow

Dec 29 UTC. We know the preprocessing results, part of the flatboi comparison and the distortion findings on the 32 contact-bearing additional exports. We have not tested the following order changes on real grids. The goal is to identify when erosion around artificial holes destroys useful support. Recovering larger area at the cost of a distorted or disconnected chart may be a poor trade.

## Fixed cohort

Take all measured segment identifiers matching exactly 14 digits followed by `-wDDD-DDD`, where each D is a digit. This gives 31 benchmark cases and 25 additional exports. All are associated with PHercParis4. The name convention looks like an exported winding range. A name alone does not establish its processing history. Keep the two sets separate as they can cover the same material. Include the five named CT examples as a separate, illustrative check. One of those is in the range group. Do not count it twice.

## Arms

* **Early** is the existing Strip run. Select the cut on the full input, then apply the actual three-step Villa erosion and largest four-connected component by vertex count. Pass the result to the official flattener. The earlier test also compares the published reference or internal greedy cut in the same order.
* **Late** applies exactly the same three-step operation to the uncut input. Apply the same Strip mask from the full grid in this cleaned domain without a second erosion. Do not re-optimize the mask or choose another component. Export with no coordinate changes, then flatten. This arm changes the order, not the contact solver. It may keep disconnected or poorly conditioned pieces, or offer too little margin to operators who expect erosion around every hole.
* **Post only** feeds the original cleanup result straight to flatboi. The grid entering flattening can still have contacts. This is an experimental control, not a suggestion to bypass safety screens.

Use the same released Linux build, SLIM flags, thread limits and numeric conditions in all arms. Reuse a measured command only for identical serialized coordinate planes and matching scale. Retain failed cases in the counts, record convergence and missing support. After resampling apply the same historical two-diagonal census and sparse follow-up cut to every comparable output. Do not reuse a pre-flattening guarantee. The stricter numerical depth test has a separate purpose.

Measure pre-flattening support, counts of contact pairs before and after resampling, measured post-check area, largest connected area, quads passing the local scale and normal criteria in RESAMPLING.md, and engine-reported area error. Report adverse cases and pooled changes. Inspect whether coverage differences survive the 1.25 scale check. Retain the 1.05, 1.1, 1.5 and 2 sensitivity checks. A higher nominal or measured area should not be treated as new material, improved reading, a correct winding or a reason to substitute a different processing order without reviewing it.
