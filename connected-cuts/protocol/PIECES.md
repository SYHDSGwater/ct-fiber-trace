# Follow-up on smaller pieces

Dec 30 UTC. The two-policy study in [UPGRADE.md](UPGRADE.md) is complete. Of the 108 revisions that improved its declared criteria, 57 have a larger count of eight-connected components. Retaining area in the largest descendant does not protect small pieces. This is a prospective, additional filter on those 108 revisions. The other 207 inputs remain unchanged.

Use the same eligible quads before and after revision. Under **both** edge-only and edge-or-corner adjacency, require the following.

* Every previous component has at least one cell in common with the new support.
* All of a previous component's surviving cells belong to a single new component.
* Every new component contains a cell from the previous support.

An optional stronger version also forbids joining two distinct previous pieces. Report the unchanged rule, the number meeting each extra requirement directly, and the number after trying to withdraw unsafe parts. The checks concern connected components of a grid, without a claim about winding identity, preserved holes or homotopy.

For a failed correspondence, withdraw local changes at the responsible removed or added regions and restore the corresponding crossing witnesses on the original cut. Repeat for at most twelve rollback rounds. Check again against the original area, largest pieces, 90% thresholds, cleanup, locks and contact requirements. A decline returns the operator's cut. Use the previous raw and early cleaned measures, include all refusals, and measure partial recoveries and loss of gain relative to the first upgrade. No external coordinates or labels are involved.
