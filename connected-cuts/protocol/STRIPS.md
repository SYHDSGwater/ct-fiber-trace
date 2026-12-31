# A downstream test for cuts

On Dec 29 we noticed that [Villa's render_ink.py](https://github.com/ScrollPrize/villa/blob/c85d0ea363110571e49e7ea64eb80c5d918ec9db/spiral-fitting/render_ink.py#L207-L232) contracts a valid vertex mask, then retains its largest 4-connected piece by vertex count. Its [strip defaults](https://github.com/ScrollPrize/villa/blob/c85d0ea363110571e49e7ea64eb80c5d918ec9db/spiral-fitting/render_ink.py#L544-L546) are three iterations and largest-piece selection. The full-scroll lasagna path skips this step. A path of intact quads can be too thin to survive.

## Scope

This is an additional stress test after inspecting the benchmark, the extra exports and the first results of applying this routine to existing cuts. Treat each export as one strip input. We do not claim all the exports were actually concatenated spliced windings. No intent to replace the full-scroll processing route. We do not evaluate SLIM, ink or reading accuracy in this test. The known six cases already influenced the design. Views on correlated exports can cover overlapping material. Retention does not establish that a surviving connection follows the right physical sheet.

## Test

Apply the upstream numerical routine with defaults to the original, published cut and our written grid. Feed contiguous ZYX vertex coordinates with invalid sites set to the full minus-one sentinel. Follow its Z >= 0 rule here. Track the fallback when nothing would remain. Count retained vertices, complete quads and the geometric area inside the original benchmark support. Price all results using identical coordinates. A cut that changes which input component is largest may not cover the same area. Include both gains and losses.

## Investigation

Prioritize cuts that share a deletion footprint after three erosion steps. Search for routes that remain usable after that operation. Use only the input and conflict set to choose a standalone result. Recheck zero transverse contacts on both diagonals, no added sites and exact surviving positions. Preserve core gate gains and look for area improvements over the prior alternative and over the Windcheck reference. An optional workflow reviewing a pre-existing cut can retain it by default when a trade-off is unconvincing. Report that policy separately. Compare to the plain area greedy cover on the outside-of-index cohort separately. Verify against the upstream implementation and separately vary erosion depth without optimizing for those depths.
