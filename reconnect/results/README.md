# Aggregate tables

[Study report](../RESULTS.md) · [Methods](../METHOD.md) · [Reproduction](../REPRODUCE.md)

All rows aggregate over evaluation units. Seed 1 and seed 2 are the two public initializations. They share annotations. Fractions range from zero to one unless specified. The working level is L2. No image, individual trace, per-fiber score or estimated field is included here.

## Official criteria on the original run

| Table | Unit and interpretation |
|---|---|
| [Lines](official/lines.csv) | Per fit and scoring window. The windows overlap. Use `all` for the main comparison. `f025` divides by scored points. `f025_cens` retains censored points in the denominator. |
| [Fibers](official/anchors.csv) | Original training and held sets listed separately. The official guard compares equal-fiber error. |
| [Graph patches](official/area.csv) | Satisfied and total frozen area. Area counts are in square working voxels. |
| [Diagnostics](official/geometry.csv) | Bounds and motion probes. Empty entries indicate checks that do not apply to that profile. |
| [Decisions](official/promotion.csv) | Deltas in percentage points. The matched CPU replay is labeled `colab`. The other reference is `published`. `geometry` denotes a positive local script verdict and `no` a negative one. |

## Physical correspondence

The methods below omit the `inner-` prefix. The main assignment is `median`, one turn for the whole line after unwrapping. The sensitivity check `nearest` selects an initial turn at each point. A negative change in distance favors the adjustment.

- [Distance measures](physical/geometry.csv) include the capped mean, uncapped quantiles, motion and adjacent edges. The `facet_` columns use the nearer triangle of the original cell.
- [Paired changes](physical/paired.csv) include 95% spatial block intervals. The 2 and 6 columns measure fractions of samples within the stated radius.
- [Spatial spread](physical/spatial.csv) reports per-line and per-block changes. Seed 0 denotes the mean over both seeds.
- [Adverse changes](physical/adverse.csv) count transitions between ≤6 and >12 voxels, and changes in the number of adjacent steps longer than 12 voxels.
- [Precision check](physical/precision.csv) and [rounding sensitivity](physical/rounding.csv) record how moving the float32 cast affected the control and the sensitivity bound.
- [Held-fiber distances](fibers/anchors.csv) and [paired intervals](fibers/paired.csv) use the separate set of 22 fibers. The initial off-winding and rejection totals refer to the entire scored set, even on the rows restricted to the correction region.
- [Displayed surfaces](display/view.csv) records movement, contact counts and CT warning counts. The two meshes in each pair share all vertex indices. The threshold is specific to the masked byte scan.

## Repetition

- [Fresh A100 geometry](replication/physical.csv), [paired changes](replication/paired.csv) and [promotion decisions](replication/promotion.csv) repeat the selected band comparison. Decision changes are in percentage points. The other changes are in voxels or fractions.
- [Per-table changes](replication/repeats.csv) summarize absolute differences in the displacement table, measured in turns. `device` compares a new A100 replay with the original L4 experiment. `stream` reuses the initial L4 predictions and positions on a different host.
- [Offline verification](replication/offline.csv) repeats the complete export and scoring path on a CPU using the checked L4 bank. Timing includes the export but excludes scoring and rendering.
- [Preview cost](replication/preview.csv) uses cumulative elapsed seconds. The band example began with a new cache. The intensity example reused the coordinate and CT caches and had CUDA disabled. The times are not a head-to-head benchmark.
- [WC21 results](historical/wc21.csv) and [paired changes](historical/paired.csv) use the preceding fit and the same public annotations. Angular scores are repeated across the two assignment rows because only the physical measurement uses the assignment.
