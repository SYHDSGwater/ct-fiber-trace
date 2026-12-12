# What if neither endpoint belongs to the starting fiber?

**Exploratory extension.** The main benchmark already showed high paired
preference, including cases where both options cross a screening threshold.
The original candidate counts and aggregate results were known before
this extension. The protocol below was written before scoring second
distractors. No additional weight fitting. Use the same five test regions.

## Decision with abstention

Given two scored candidate endpoints for a single shared start, require
both chords in 32–154 working voxels and a maximum length ratio of 1.05.
Use their mean chord length to choose between the two existing cutoffs
in [the original stress tests](../STRESS_TESTS.md). Up to and including
96 voxels, use −3.5 for combined and −6 for registration. Above 96, use
−6 and −8. The cutoffs originally corresponded to two study arc lengths.
The rule here uses only information available from clicks and CT.

1. **Rank.** Prefer the larger combined score. Abstain on exact ties.
2. **Unique.** Exactly one combined score must pass its cutoff (≥).
3. **Agreement.** Also require exactly one registration score to pass its
   own cutoff, and the same endpoint to pass both. Require the learned
   model alone to prefer this endpoint strictly. On missing evidence,
   a tie in either required comparison or disagreement, abstain.

The operational hint uses agreement. It makes no change to the curve.
The signals are correlated. No probability is assigned.

## Challenges

Start with every case with an original endpoint and at least one neighbor
from [the same construction](../tools/alternatives.py). The original
comparison is the endpoint against its nearest qualifying neighbor.
For each such case look for a second neighbor from a different tree,
in order of distance from the original endpoint. Pick the first
at least five voxels from the first neighbor. This additional separation
keeps the new comparison from presenting nearly identical options.
Preserve the original start and the common chord length.

Run three tasks.

- **one** uses every original comparison.
- **matched** repeats that comparison on just the cases having a second
  neighbor. This subset is selected geometrically.
- **neither** pairs the two neighbors on that very same subset, with
  the original removed. Any tentative lead counts as wrong. Abstaining
  is the desired behavior.

These are annotation identities. Distinct annotations may follow parts of
the same physical fiber. Matching does not establish that a proposed pair
crosses a sheet. Pool counts within span, and also report by scroll.
The prevalence of missing targets in real work is unknown, so keep the
three results separate. In particular, do not present the accuracy of
issued choices in the first task as the reliability of a new connection.

## Results

Each cell gives **correct / wrong / abstained** in that order.
The matched rows repeat a subset of the first two rows. Keep them out of
the totals. See [all counts by scroll](screen.csv).

| Original endpoint | Span | Trials | Rank | Unique | Agreement |
|---|---:|---:|---:|---:|---:|
| Present | 64 | 528 | 509 / 19 / 0 | 409 / 9 / 110 | 364 / 6 / 158 |
| Present | 128 | 602 | 571 / 31 / 0 | 425 / 9 / 168 | 346 / 5 / 251 |
| Present, matched | 64 | 161 | 154 / 7 / 0 | 123 / 4 / 34 | 107 / 4 / 50 |
| Present, matched | 128 | 248 | 239 / 9 / 0 | 178 / 1 / 69 | 145 / 1 / 102 |
| Absent | 64 | 161 | 0 / 161 / 0 | 0 / 24 / 137 | 0 / 16 / 145 |
| Absent | 128 | 248 | 0 / 248 / 0 | 0 / 50 / 198 | 0 / 34 / 214 |

With an original option present, agreement issued **721 of 1,130**
hints. Among these, 710 favored the original, 11 the neighbor. Compared
with ranking alone it suppressed 39 wrong leads and 370 correct leads.
The price of requiring agreement matters especially on long links.

For starts with two available neighbors, agreement suggested the original
in 252 of 409 matched comparisons. When the original was replaced, it
still suggested a lead in 50 of 409 comparisons. The latter fraction was
**10/26 for the long Scroll 1 cases** versus 24/222 for Scroll 5. The
small Scroll 1 group and the dominance of Scroll 5 limit generalization.
Two similar-looking distractors are just one way for a link to be wrong.

**Use the hint to decide where to inspect first.** If both candidates
are implausible, look for another endpoint or place an intermediate
control. A positive hint is insufficient to join segments. Try the
[paired and missing-target replays](../docs/WORKFLOW.md#inspect-hard-cases-on-the-archived-scans).

## Reproduce

Run the [main study](../REPRODUCE.md) first. Use its local full
`alternatives.csv` and `core.csv`. The script reuses the original scores,
verifies IDs and lengths, and fits the second distractors on your local
CT. It writes only a new aggregate table.

```sh
python tools/screen_study.py work/fiber-skeletons.zip work/run/skeleton work/screen.csv
```

The output contains counts of trials, original picks, wrong picks and
abstentions. For a positive task, coverage is the fraction with any pick,
and success among picks uses only those trials. For **neither**, every pick
is wrong by definition. Use its pick rate as the separate failure measure.

A second pass on NumPy 2.5.5 and SciPy 1.18.1 fitted every pair from
scratch in reversed presentation order using `rank_endpoints`. Recounting
the three decisions separately reproduced all 54 aggregate rows.
