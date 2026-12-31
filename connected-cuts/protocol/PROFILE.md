# Selection policy, fixed before the full strip test

We explored the footprint and local exchange on the six known exceptions, two small area losses and three large exports. Some of these used only one of the two ideas. We also knew the earlier solver's results on both cohorts. This is a same-input methods comparison. There is no blinded generalization claim.

Each case receives two alternatives. Both start with the route solver and include it among their choices. Freeze the proposed bridge and intact small components when refining a rescue. Try a raw-area neighborhood search as well as two footprint prices (0.05 and 0.10 per unit of threatened post-erosion quad area). Use bounded branching over nearby cuts, then reconsider those results against plain area cost. All choices use only measured input coordinates, the conflict list and any operator lock.

1. Prefer passing the 99.9% area-core test. If infeasible among these choices, rank by number of missed core components and then by weakest core. Within that group prefer a passing edge test if available.
2. **Area** takes the largest raw coverage among the remaining solutions.
3. **Strip** may spend up to 0.06 percentage points of raw coverage and up to 0.10 percentage points of largest-piece coverage relative to Area. The single weakest core may drop by at most two points and must still pass if Area passes. The objective weights raw retention ten times as highly as strip retention. This corresponds to spending one unit before erosion only to gain at least ten units after cleanup. In case of an empty-output fallback use Area.

Compare to the released reference only after selection. In a separate option, an existing operator may prefer to leave their passing result untouched unless both coverage measures are at least as high. Do not count that reuse as an independent solver result.
