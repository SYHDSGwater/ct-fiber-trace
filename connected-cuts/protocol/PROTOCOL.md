# Evaluation protocol for the connectivity option

Recorded Dec 29, 2026 UTC. This is a local record made after inspecting aggregate metadata for this benchmark. It does not create a blind split.

## Question

Can a change in which vertices are omitted keep important components connected? In the Windcheck v0.3.2 topology benchmark, the published mask-based reference clears transverse contacts but six traces miss the core gate. Those six examples and the tutorial trace were used during development. This is a targeted response to known failures.

The benchmark has 284 records and 274 eligible inputs. The historical inputs contain 90 that already have no contacts. Of 274, 103 are the bases after a previous displacement operation, not raw traces. Input identity is that of the benchmark. No positions change in the proposed cut. Historical inputs are required to pass every recorded coordinate-plane digest. The shifted base may need to be reproduced offline from the previously published transaction records. Its reference derivative was used only to resolve side ordering for the reconstruction. The excision algorithm never receives that derivative.

## Frozen method

Run the same solver on all available inputs. Use only the source grid, a list of two-diagonal transverse quad conflicts and any user locks (none in this evaluation). Charge the union of the quad areas lost by an omission. Treat damage to a small core component as costlier when a first plain cover misses the core gate. For split components try preserving paths of original quads between the two largest survivors. Forbid a route if it requires all eight vertices of any conflict to survive. Select a passing candidate with the most retained area among those tried. If no alternative passes, record the failed gate. There is no global optimality claim about the mask.

## Evaluation order

1. The six known failures and the benchmark tutorial case are development cases. Keep them separate. An early experiment on the first four rescues was successful using the unmodified evaluator and independent reader/official header adapter. Record those results including cost.
2. Freeze the code before evaluating the remaining 267 records. One known file at the live source differs from the benchmark hashes. Skip any nonmatching input. Avoid using candidate outputs to select a subset. Reference outcomes are public. These are a check for newly introduced failures, not validation of a success rate on new failures.
3. The independent criterion is the original topology_eval.py routine, with --provenance and a loader adapter invoking the unmodified Villa self-crossing kernel from PR 1303. It runs on written files. Require both diagonals, positive triangle counts, zero transverse contacts, native XYZ equality at kept vertices, no added cells, and no geometric area invented. Evaluate again with certificate support where nonpositive z differs. Compare against the input using the published canonical area and eight-connected quad conventions. Check exact witnesses on the input, including duplicates. The original full CLI is no longer in Villa main.
4. Report both full standalone use and a scoped deployment policy. A user already running Windcheck can keep an existing passing result and request an alternative for a failed gate only. This is a separate analysis; never attribute the unchanged reference masks to our solver. Do not interpret safety screening as physical sheet identity, correct ink or recovered text. Give the total, lower-tail behavior and adverse cases as well as gains.
