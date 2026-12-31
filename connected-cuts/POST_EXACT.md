# When another cut cannot help

The extended post-check passed **413 of 430** resampled charts. For each of the 17 misses we found a core where **no choice of omitted vertices** can pass. This is the exact maximum pass count on these *stored rasters* subject to the measured contact pairs and the fixed input conventions. There is no claim of maximum area on each surface.

If the check fails on your grid, a proof can tell you to try a different parameterization or inspect duplicate layers before spending more time on mask selection. A timeout gives no answer.

[How the rasters were made](FLATTENING.md) · [Design](protocol/POST_EXACT.md) · [Aggregate bounds](results/post_exact.json) · [Generator and reader](tools/core_certificate.py) · [Branch verifier](tools/small_core.py)

## Scope

Both arms of 215 paired exports were counted. There were 403 distinct engine calls. The 27 identical-input reuses all passed. Reference means the archived control in the benchmark and the simple control in the additional comparison. Each row below includes a **fresh** post-check of that arm. The two arms do not share a post-resampling grid. Do not interpret the counts as independent tests of different scroll regions.

| Input to the flattener | Records | Passed after check | Maximum possible | Edge packing proofs | Branch proofs |
|---|---:|---:|---:|---:|---:|
| Benchmark reference | 183 | 178 | 178 | 2 | 3 |
| Benchmark Strip | 183 | 179 | 179 | 2 | 2 |
| Additional reference | 32 | 27 | 27 | 5 | 0 |
| Additional Strip | 32 | 29 | 29 | 3 | 0 |

Fix the uncut raster's eligible quads. Use eight-neighbor components and the cumulative 99.9% area core ranking of this grid. Every core must retain 90% of its original area in **one** connected component. A surviving quad has all four corners. An omission removes every incident cell. No new vertex, motion, reindexing or selective triangle removal is allowed.

Every successful edit survived both historical diagonals and the positive-depth addition. The 17 proofs use only **historical** internal contact pairs remeasured on the uncut rasters. Thus the same count ceiling holds with and without the added depth condition. Relaxing the depth condition leaves these count ceilings unchanged. Numerical contact tests and input core membership are premises. The area comparisons and branch replay use integer arithmetic.

## Recheck a case

First [build the extended binary](REPRODUCE.md) and run [the extended post-check](FLATTENING.md#a-second-screen-on-the-delivered-chart) on an uncut raster. A convenient way to obtain a new example is to use a candidate from [the paired margin tool](MARGIN.md). Its `original/raw.tifxyz` is the uncut raster and `strict` contains the result. A different engine run can move samples, change labels or generate no failed core.

```bash
python tools/final_cut.py raw-flat.tifxyz checked --kernel depth-build/extended
python -c "import json; t=json.load(open('checked/verification.json')); print(t['selection']['retry'])"
```

For a failed core with a packing obstruction use `bound.label`. If the local retry could not resolve a failure, look in `targets` for a label that still fails. The following uses the label from one PHercParis4 Strip raster in our run. Pass **your own label** on a regenerated raster.

```bash
python tools/core_certificate.py make raw-flat.tifxyz 243 evidence.json --kernel depth-build/extended
python tools/core_certificate.py check raw-flat.tifxyz 243 evidence.json --kernel depth-build/extended
```

Both commands reconstruct the original grid and contact list. The digest identifies the weighted local problem. The checker reads no trusted area, pass or contact list from the proof file. It checks the information required for the local inequalities again. The local proof belongs with the corresponding raster. If you add `--union` use it for both calls. A proof that needs the extra depth pairs may not apply to the historical rule alone.

## Why the checks work

For a stored float32 quad let $w_q$ denote the sum of the four triangle cross-product lengths divided by four, in millionths of a squared voxel, with each term rounded down separately. This is a lower bound for the mean area over the two splits. The true area in these units is less than $w_q+4$. The implementation [uses dyadic coordinates and integer square roots](tools/area_bound.py). Write $U=\sum_q(w_q+4)$ over the chosen component.

**Packing.** Place nonnegative integer charges on internal conflict edges. At each quad, incident charges cannot exceed $w_q$. Every edge has to lose an endpoint, so its charge is paid at least once in lost area. If ten times the sum of charges exceeds $U$, the output cannot retain 90%, even before considering connectivity. A linear solver may suggest charges. Feasibility and the strict inequality are checked separately.

**Branching.** Start with every cell of a single failed core. At a node, both endpoints of the chosen conflict must still be present. Some corner of one of the two quads must disappear. There are up to eight choices. The corresponding child removes *all* remaining cells incident to the chosen vertex. A child that discards a superset of the cells discarded by another child can be omitted. Every final surviving set from it is contained in the other child's remaining set. The verifier requires such a covering child for each of the eight choices.

At a leaf, let $M$ be the largest sum of lower weights among the remaining connected pieces. Any further omission is confined to subsets of these pieces. A successful final component would leave at least $L=\sum_q w_q-M$ outside it. The verifier accepts this leaf only if $10L>U$. The least such loss bound across the tree therefore applies to any legal answer. This argument never assumes that the largest surviving piece is known in advance.

The five branch proofs contain 19,227 nodes and 15,972 leaves. For 2,913 leaves the loss from missing quads alone was insufficient and the component calculation mattered. The tightest displayed bound is at most **89.999842%**, rounded upward. Rounding it to 90% would erase the result. We checked the serialized proofs with a second thread count and a set-based replay that does not call the bit-mask search. [Small exhaustive and corrupted-proof tests](tools/test_certificates.py)

## Limits

The bounds constrain a fixed sampling of the paper. A changed sampling grid or additional vertices can change the feasible set and the denominator. New evidence of sheet identity could justify correcting the input. The arguments establish neither a lower bound on the amount of unread text nor a problem with any particular engine.
