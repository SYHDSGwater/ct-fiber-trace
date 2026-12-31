# How a quarter voxel changes one case

In the [Windcheck v0.3.2 topology benchmark](https://github.com/joe-carr-data/windcheck/releases/tag/v0.3.2) six of the published excisions clear the transverse contacts but miss a connectivity criterion. Four of them admit a better choice of omissions on the identical grid. The remaining two are particularly interesting. How much of their difficulty is due to holding every coordinate fixed?

| Development example | Reference weakest core | With original coordinates¹ | Upper bound at zero motion² | With at most one voxel of motion³ |
|---|---:|---:|---:|---:|
| PHerc0814 · `limit` | 26.59% | 84.44% | 89.9923% | **91.18% achieved**, maximum 0.24969 voxel |
| PHercMANBp · `dense` | 0.00% | 76.87% | 88.1414% | **≤ 89.8465%** under the geometric model below |

¹ The table shows the original Area or Strip result on the measured contact graph. The threshold is 90% for **each** of the largest input components whose combined area reaches 99.9% of the total. Compare the largest connected surviving piece of each such component with its own area. A quad is eligible when its four corners are valid and the six corner distances are at most 60 native voxels. Use eight-connected quads and the mean of the two triangulations' areas, as in the [release evaluator](https://github.com/joe-carr-data/windcheck/releases/tag/v0.3.2).

² See the [unchanged-coordinate certificate](tools/area_bound.py). These bounds use the measured historical conflicts. Upper bounds in the table are rounded up. They need not be attainable.

³ This last column changes the problem. A kept vertex may move in any direction by up to one native voxel. Compare both diagonal conventions, never add valid sites and require that all eligible quads survive exactly when none of their four vertices was omitted. In particular a method cannot drop inconvenient faces by stretching an edge across 60. Measure area on the **original** geometry. A loss of support cannot be offset by stretching a different quad. The upper bound concerns proper geometric penetrations, including very shallow ones. It does not limit other grid topologies, different contact conventions or greater displacement. See the [experiment record](protocol/ONE_VOXEL.md).

## One affirmative construction

The PHerc0814 component with label 2 contains 2,446 eligible quads and 812 internal conflict pairs. At these conflicts, the lower-column and higher-column arms involve disjoint vertex sets. Their oriented normals mostly agree. This case supports a specific trial.

1. Average incident quad normals within the component, using averaged across and down edges. Group the two members of each conflict by column. Reject contradictory assignments and poor directional agreement. Keep a two-sample collar around each group and taper the offset across two more samples.
2. Move the two arms in opposite normal directions. Choose the signed quarter-voxel setting and reduce the scalar step until every **stored float32** vertex meets the budget.
3. Verify the eligible support on the full grid. Find the union of the historical transverse pairs and a numerical positive-depth screen. Use the connected route solver with input-area prices. There is no reference mask in the construction.
4. More than one vertex mask can encode the same retained quads. Mark every vertex on a retained quad as unavailable for deletion. Select forced corners first, cover the rest by current incidence count with row-major ties, then reverse redundant choices. Require identical surviving quads. Re-open the written file, verify displacement, repeat the geometric checks and evaluate the result against the original input.

The final grid retains 86,466 eligible quads. It omits 1,506 vertices, moves 895 of the retained vertices, and leaves the other retained positions bit-identical. The largest step is 0.249686 voxel, about 2.34 µm at the 9.362 µm pitch. The two-diagonal check found no transverse records. It still counts 5 and 1 grazing records. The second screen found zero penetrations above 10⁻⁷ voxel. The largest normal change is 0.518° and all retained triangle area ratios are between 0.995 and 1.007. Windows and Linux produced identical decoded X, Y, Z, both masks and the displacement maps.

This gives 94.7563% coverage at input prices. All six core components pass, including with edge-only adjacency. The weakest component keeps 91.1803% using the original adjacency. The unmodified release evaluator flags **coordinate fidelity as false** and reports the same core pass. That distinction matters. The nominal quarter-voxel separation can keep duplicate reconstructions of one physical sheet. Review the CT. There is no new material or reading claim here.

Of the 812 conflict pairs internal to component 2, the result retains both sides at **367** pairs. At each original intersection use the barycentric weights of that point separately on the two original faces. Reusing those weights after motion moves each point by at most the maximum vertex motion. Thus the two triangles still come within **half a voxel**. A no-penetration condition does not guarantee clearance. For this very reason, a requirement of more than half a voxel of clearance at the original crossings would restore the fixed-coordinate obstruction at the quarter-voxel budget.

The [local return viewer](tools/return_view.py) reports matched positions on those 367 pairs. It shows the shallowest, median and deepest initial penetrations among the pairs that keep both sides. The largest measured distance of the tracked points was 0.49914 voxel. The 91.25% displayed for component 2 in the viewer is its own connected share. The weakest share of 91.18% across the six components now comes from component 1.

The initial exploratory version had 894 or 895 moved vertices depending on numerical tie breaking. The retained quad set and geometry on shared sites already agreed. The final deterministic face-to-mask operation above removes this variation on this case. A narrower collar, a half-voxel trial and a one-voxel trial also passed on this known example. The positive construction was developed on the example and is not an estimate of a new-case success rate.

## A negative result that allows non-rigid motion

For `dense`, even unconstrained directions at individual vertices cannot keep 90% of the main component under the one-voxel conditions. The result is relative to that component, the original regular grid, the prescribed area accounting and the two triangular surfaces. It holds even without the extra normal and stretch limits used in the positive construction. It is not an extension of a rigid-motion result by assumption.

### Step 1 · Force a missing quad

Let A and B be two closed triangles from different nonadjacent quads on the **same** diagonal choice. Define the convex set

$$
P=A-B=\operatorname{conv}\{ a_i-b_j : 1\leq i,j\leq3\}.
$$

Suppose the origin is at distance strictly greater than two from every facet plane, inside each corresponding half-space of P. Moving each of the six vertices by a vector of norm at most one changes each of the nine difference points by a vector of norm at most two. For every unit direction, the maximum scalar projection of the nine points can drop by at most two. It stays strictly positive in every direction. Consequently zero is still in the interior of the new difference polytope.

For nondegenerate triangles this implies an intersection of their relative interiors, and the two planes cannot be parallel. To see the first assertion, a small ball around zero permits writing zero as a convex combination with **positive** weight on the barycenter of all nine points. Expand the other term using the nine points. Taking the row and column sums gives strictly positive barycentric coordinates of the same point on both triangles. Parallel planes would make their difference lie in an affine plane. Therefore a geometric output without proper crossings must omit at least one of the two quads.

Two independent implementations check the supporting planes. [The compact checker](tools/motion_bound.py) uses the two face normals and the nine edge cross products. A facet of the difference is exposed by a face and vertex, an edge and edge, or a combination containing a face. Nonzero candidate axes suffice, in both directions. [The second checker](tools/inspect_bound.py) instead enumerates all 84 triples of the nine difference points, rejects non-supporting planes and tests every facet. Both compare squared margins with integers. The dense input has exact coordinates in multiples of 1/4096 voxel.

### Step 2 · Price neighboring omissions

Take one binary variable per original eligible quad in the main component. Its value is one if that quad is lost.

* An edge of the forced-conflict graph needs at least one lost endpoint.
* A three-clique needs at least two lost vertices of this graph.
* A lost quad has a missing grid corner. Pick a set of its neighboring quads that collectively meet all four of its corners. At least one selected neighbor must be lost too. Thus the sum of the neighbor variables minus the center variable is nonnegative. Use this constraint only for neighbors originally in the component.

The third inequality is the practical difference between deleting arbitrary triangles and producing a valid vertex mask. In the public replay, edges and three-cliques alone produced a lower bound of about 8.10%. Two rounds of local constraints raised the checked lower bound past 10%.

### Step 3 · Make the conclusion independent of the LP solver

The linear program suggests nonnegative multipliers. Round them down to integer units of 10⁻⁶ voxel² and verify every inequality used. Let the resulting aggregate inequality be $\sum c_i y_i \geq B$. Let $l_i$ be an integer lower enclosure of the original price of quad i. Since $0 \leq y_i \leq 1$, an unconditional lower bound on lost area, in those same units, is

$$
L=B-\sum_i\max(c_i-l_i,0).
$$

Compute each quad's area as one quarter of the sum of four cross-product lengths. Convert float32 coordinates exactly to scaled integers and round each contribution down with an integer square root. Adding four integer units per quad is a valid upper enclosure. The independent verifier checks the component, witnesses, corner incidences, cliques, nonnegative charges, all overdraw and the final comparison with unrestricted Python integers.

| Quantity | Verified public replay |
|---|---:|
| Eligible quads in the component | 358,050 |
| Active geometric witnesses | 53,416 |
| Pair / clique / neighboring-quad inequalities with nonzero charge | 34,702 / 7,499 / 24,359 |
| Weighted right-hand side B | 17,540,049,922,391 |
| Overdraw deducted | 799,293,687,802 |
| Lower bound on loss L | 16,740,756,234,589 |
| Upper bound on component area U | 164,875,232,742,671 |
| Exact positive margin 10L − U | 2,532,329,603,219 |

So at least 10.15359% must be lost. Even the **sum** of the remaining pieces cannot reach 90%. The largest connected piece cannot do so either. The first exploratory certificate used only the triangle pairings already listed as transverse by the historical checker. Its 53,326 active witnesses gave a weaker upper bound of 89.8575%. The public generator considers all eight allowed triangle pairings at the input conflict pairs.

The logical conclusion comes from the integer check. Different LP versions can propose different valid certificates or fail to find one. An unsuccessful search is inconclusive. The numerical tolerance behavior of a historical program is not a mathematical definition of penetration. A grid that merely avoids the program's transverse verdict need not satisfy the no-penetration hypothesis here.

## Reproduce

Follow the [setup and example steps](REPRODUCE.md). Use a licensed local cache. The procedures read only the original sources and write new folders. No real certificate, mask, moved points or CT imagery is bundled with this repository.

```bash
python tools/run_cut.py example limit limit-cut --mode area --cache cache --fetch
python tools/run_cut.py example dense dense-cut --cache cache --fetch
sid=20251001060526-auto_grown_20251001060526760
src=cache/cases/limit/surfaces/$sid
trace=cache/cases/limit/benchmark/$sid
python tools/one_voxel.py "$src" quarter --component 2 --amount 0.25 --kernel build/sweep
python tools/evaluate_output.py "$src" "$trace" quarter/after-offset/review-cut.tifxyz \
  "$TOPOLOGY_EVAL" build/ccreader quarter-evaluation.json --movement-limit 0.25
python tools/return_view.py cache limit-cut quarter quarter-ct --fetch
```

View the private CT comparison at `quarter-ct/review.html`.

The proof search and the independent audit do not need the C++ component. The second command defaults to one voxel. Use that budget for the standalone checker.

```bash
python -m pip install highspy==1.16.1
python tools/proof_search.py cache proof
python tools/inspect_bound.py cache/cases/dense/surfaces/20251217234605-w2_20251217234605189 \
  proof/witness.npz proof/terms.npz checked.json
```

The data sources are credited in [Data and attribution](SOURCES.md). This treatment uses a geometric question motivated by the [Windcheck motion budget](https://github.com/joe-carr-data/windcheck/blob/b9f5e1364bd624b9912db7743cc6d6ea66d6e090/bench/min_exit_sweep.py). The rules, measurements and certificates in this note are a new experiment.
