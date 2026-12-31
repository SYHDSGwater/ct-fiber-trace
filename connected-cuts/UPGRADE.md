# Keep an operator's cut where it works

Two cuts of a papyrus mesh can solve different local problems. The best complete replacement can leave useful changes on the table. We let the operator reuse the existing cut at some locations and take the new one at others. Each accepted surface comes with a check against the supplied baseline and the original coordinates.

[Use your own mesh](#one-command-for-a-checked-revision) · [Results](#measurements) · [Construction](#how-the-local-search-works) · [Preserve all the pieces](#why-counting-pieces-is-not-enough)

## One command for a checked revision

Use the [extended build](REPRODUCE.md). Supply an uncut parent and the operator's existing **mask-only cut of that parent**. The input positions must agree exactly at surviving sites. Existing cuts must already have zero historical transverse pairs. For initial geometry with unresolved crossings, start with the [ordinary cut](REPRODUCE.md#your-own-mesh). Do not use the output of another flattening as the prior.

```bash
python tools/upgrade.py parent.tifxyz prior.tifxyz revised \
    --kernel depth-build/extended --workers 2
```

When successful, inspect `revised/review-cut.tifxyz` and `revised/verification.json`. The command never edits either input. It also writes the decision record on a **decline**. In that case it exports no alternative. The prior can still have unresolved positive-depth contacts. A decline is not an all-clear.

The command generates two proposals automatically, using the historical and additional positive-depth contacts together. Both surviving coordinate equality and coverage are checked on the resulting file. Every accepted strict revision has zero detected pairs under both screens. The following options control the correspondence of the pieces.

* **`--pieces separate` (default)** keeps a one-to-one correspondence of all connected components by surviving cell overlap. Both corner and edge adjacency must pass.
* **`--pieces linked`** permits joins. An old component still cannot disappear or split, and a new component must have an old cell.
* **`--pieces area`** uses the quantitative guarantees below, allowing changes in smaller pieces. Consider this only when you can inspect the entire extent.
* Add **`--lock keep.tif`** for vertices you have reviewed. These must be present in the prior. Mark nonzero entries of an aligned integer TIFF.

To check the result yourself, compare the two masks and re-open the new chart with CT and both old surfaces available. A change outside a locked vertex can still remove a cell incident on it. Protect all four corners if the entire cell has to stay. A later erosion or resampling needs its own checks.

## What the guarantees mean

The comparison always uses the uncut parent as its area denominator. Surviving sites cannot move. Restoring a previously omitted point is allowed, using the parent coordinates alone. The alternative may omit different points. With or without a total-piece requirement, a revision must meet all these tests.

1. No loss of total eligible area or area surviving the [three-step cleanup](RESULTS.md). Reject any new fallback to an empty-strip policy.
2. No loss of the sum of the largest surviving piece from each original component. Also check each of the components making up the original 99.9% area core separately. Test both eight- and four-connected **survivors**, using the same original eight-connected parents for the denominators.
3. No earlier pass of the 90% gate in any core can become a miss.
4. At least one of the measured area fractions must improve by more than 10⁻⁹. A loss larger than 10⁻¹² in any protected fraction rejects the result. The no-new-failure check compares directly to 0.90.

An area test does not protect every local feature. Small holes, individual cells, relative spacing under a later flattening and labels on a different grid are outside these promises. A self-intersection count does not establish winding identity.

## Measurements

For these tests we **use the existing control mask**. These are follow-ups to the [independent initial-cut comparison](RESULTS.md). We used 273 matched archive controls, including 90 without crossings, and the separately reproduced **frozen upstream selector** on 42 additional inputs. All comparisons used the same fixed parents. Each group includes every decline.

### Require a clean result

The [strict trial](protocol/CLEAN_REVISION.md) compares switching between complete Area and Strip proposals against offering local combinations as well. Each proposal is independently generated using the combined pair list. We also tried the two component safeguards on the winning edit. They can withdraw part of it or decline it. They do not search every possible revision.

| Strict policy | Changes in 273 | Changes in 42 | Net raw quads, 273 / 42 | Net after cleanup, 273 / 42 |
|---|---:|---:|---:|---:|
| Whole proposals only | 50 | 15 | +9,840 / +1,719 | +29,403 / +9,513 |
| Add local choices, area tests | **65** | **21** | +10,058 / +4,739 | +45,716 / +38,768 |
| Also preserve pieces, joins allowed | 28 | 1 | +329 / +91 | +2,890 / +669 |
| Also disallow joins | 22 | 1 | +197 / +88 | +2,250 / +669 |

Before revision, 107 archive masks and 29 additional masks still had positive-depth pairs. The area-only policy improved and cleared 51 and 21 of these respectively. It eliminated 2,082 and 2,174 pairs. It also increased the number of eight-connected pieces in 30 and 19 cases. The one-to-one option is deliberately selective. In the additional group, it accepts only one revision. The rest include unresolved prior results. These policies must not be applied silently as a batch replacement.

In the accepted additional example `20260701183129-w059-063` (PHercParis4), the one-to-one option reduced 18 residual pairs to zero. Raw coverage rose from 99.6576% to 99.6608%. Coverage after cleanup rose from 68.5970% to 68.6317%. We ran the public command on this input. The geometry improvement accompanied a small coverage change.

[Strict results and rechecks](results/clean_revision.json)

### Preserve the old numerical exposure set

A second workflow, studied [earlier](protocol/UPGRADE.md), takes two existing alternatives from the ordinary, historical solver. It accepts remaining positive-depth pairs only if those **same pairs** occurred in the prior. The union of the two tests can still flag such a result. Use it when comparing alternative ways of revising earlier work.

```bash
python tools/run_cut.py cut parent.tifxyz area --mode area --kernel build/sweep
python tools/run_cut.py cut parent.tifxyz strip --mode strip --kernel build/sweep
python tools/revise.py parent.tifxyz prior.tifxyz comparison \
    area/review-cut.tifxyz strip/review-cut.tifxyz \
    --kernel depth-build/extended --no-joins
```

Here `revise.py` exports the prior when it cannot improve it. If using locks, supply the same mask to all commands. Inspect `revision.final_exposure` in the verification file. Omit `--no-joins` and use `--keep-pieces` for the linked option. Omit both to permit changes in small pieces.

| No new pair under the union rule | Changes in 273 | Changes in 42 | Net after cleanup, 273 / 42 |
|---|---:|---:|---:|
| Whole proposals only | 33 | 1 | +2,994 / +76 |
| Add local choices, area tests | **84** | **24** | +64,629 / +51,904 |
| Also preserve pieces, joins allowed | 75 | 21 | +43,445 / +24,711 |
| Also disallow joins | 64 | 18 | +37,322 / +19,520 |

Local changes let us improve 74 existing results for which none of the whole offers passed the guards. The area-only policy gave +0.0559 and +0.1044 percentage points of pooled post-cleanup area. It left **5,754** positive-depth pairs across 106 archive cases and **13,533** across 29 additional cases. The absolute counts depend on both the proposals and the rule. Neither table alone measures the cost of a stricter predicate. All 315 choices of complete and locally revised masks were repeated under Linux with the same decisions as on Windows.

[Archive](results/upgrade_bench.json) · [Additional](results/upgrade_extra.json) · [Correspondence study](protocol/PIECES.md) · [Archive follow-up](results/pieces_bench.json) · [Additional follow-up](results/pieces_extra.json)

## Why counting pieces is not enough

On 57 of the 108 area-guarded revisions in the second comparison, the number of eight-connected pieces increased. Matching the count alone would still allow one small component to disappear while another split. The [guard](tools/piece_guard.py) first finds each changed region responsible for an orphan, disappearance, split or forbidden join. It withdraws those choices and reinstates the old crossing witnesses they supported. It allows up to 12 rollback rounds. An unfinished repair declines.

For verification, label every old and new eligible component under each adjacency. Build their relation from **identical cell addresses present in both masks**. Every previous component must have exactly one image. The image must include every new component. For the separate option require an injection as well. Verify the final edit against the area tests again. In the stricter workflow a rollback can restore an old crossing, so repeat the union test.

In the follow-up, 32/108 passed the linked requirement immediately and 64 more passed after withdrawal. For separate pieces the corresponding numbers were 28 and 54. A separate global replay verified both relations on all 108 cases. The 207 earlier declines remained unchanged. Every eligible component counts, even at zero area. One output retained exactly 2,131 edge-connected pieces but raised the number of positive-area pieces from 2,097 to 2,098. A zero-area piece acquired area. This is why the report distinguishes `components` from the older positive-area `pieces` field.

## How the local search works

A variable for every differing vertex chooses whether to switch to the proposal. Each covered conflict has at least one missing corner. If a corner is missing in both cuts, the conflict is covered regardless of the switches. Otherwise select a witness from each cut. Restoring the old witness requires omitting the new one. If there is no alternative witness, forbid the restoration. The strict version first covers prior residuals using proposed omissions, comparing two ways of choosing those initial witnesses. These provisional masks never replace the original baseline.

[The implementation](tools/merge_graph.py) adds weighted nodes for cells. A restoration benefit implies every required restoration. An omission that causes a loss implies the corresponding cost node. Consider a cell with competing changes. Let $R$ be one if all restorations happen and $D$ one if any new omission happens. The available cell indicator is $R(1-D)$. The surrogate $(R-D)/2$ is a lower bound for the four binary choices. Clean gains or losses are charged at full price. We include a second set of prices for the three-erosion footprint, with weights 0, 0.05 and 0.25. This surrogate stops before the largest-component selection.

A directed minimum cut maximizes the resulting **integer closure objective**. Implication capacities exceed the sum of all finite capacities. The implementation checks every implication and the profit against the flow. Integer price rounding, choosing one witness and approximating competing gains can all exclude useful solutions. The computation is not a global area optimization. We independently re-evaluate the actual surface, including largest-component selection, at each decision. Rank eligible offers first by fewer missed component gates and then by raw fraction plus a tenth of the cleaned fraction.

[Closure tests](tools/test_revise.py) · [Component tests](tools/test_pieces.py) · [Strict workflow tests](tools/test_workflows.py)

### Independent read-back of the strict decisions

The separate replay recomputed all 315 selection decisions and compared the accepted masks with those saved on the first platform. It materialized **159 distinct accepted outputs** across the four policies (121 benchmark and 38 additional). Identical masks from multiple policies shared a single read-back. All 159 showed zero pairs in the union test, with a separate census through the historical header on each saved grid. In 72 of those outputs a loader requiring positive depth saw a smaller population of quads. The legacy and stricter conventions must therefore be distinguished even when both crossing tests are clean. Counts of accepted outputs exclude declines. A declined prior may retain existing crossings.
