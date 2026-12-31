# Fiber support after resampling, with a matched order control

Dec 29 UTC. We saw the fixed-anchor measurements on the 31 range exports of PHercParis4 in the benchmark. Changing the order of cleanup and excision on the published mask alone produced most of the apparent increase in fiber support. A fair check must give both cuts this opportunity. Part of the order study is already available. This is a follow-up, with these decisions made before measuring fiber coverage on resampled grids.

## A crossed comparison

Use all 31 benchmark and 25 additional range exports from [FIBERS.md](FIBERS.md). In each group compare two masks and two orders, with identical settings in [FLATTENING.md](FLATTENING.md) and [ORDER.md](ORDER.md). Use the published reference on the first 31 and the separately measured frozen upstream selector on the 25 additional inputs. Keep the groups separate. Always use the ordinary Strip profile for the alternative. No curve locations are passed to the cutter.

1. Early reference and Early Strip use the saved post-checked grids when available. Confirm the exact bytes of the inputs to the engine. Run the same transform when needed, including on the stronger comparator.
2. Late reference and Late Strip apply their own existing cut to the result of the same original-boundary cleanup, before flattening. Run both arms. Reuse an engine output only for identical input coordinates and scales. All these inputs must pass the historical contact gate.
3. Recheck the engine output and use the same postprocessing cut as in the order study. Do not use local component retries in these results. Count failed runs. Compare nominal and locally scale-qualified coverage as well as remaining historical contacts.

## Two views of possible support

Assign the trace positions again on each final grid independently using the [same distance and continuity test](FIBERS.md). Measure length, including its paired gain and loss, and longest continuous run on a single final grid. Account for changes in the rasterization. Also restrict results to steps that were supported **both** on the input original and on the final grid at the same threshold. The restricted count cannot gain steps from newly occupied regions. This comparison still allows a step to rematch to a different patch of a nearby sheet. Neither view establishes the correct physical sheet.

Keep a separate report of the earlier fixed-anchor comparison before resampling. Differences between runs using multithreaded numerical optimization are possible even from identical inputs. When possible compare the two executions of Late Strip to measure the size of this variation. None of these tests measure readability.
