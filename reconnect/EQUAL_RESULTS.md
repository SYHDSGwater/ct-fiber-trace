# Earlier sparse-field check

This context note explains the earlier result referenced in the [within-turn design](OX_WITHIN_PLAN.md). The earlier task asked how well a small set of landmarks preserved local layer geometry under thin-plate interpolation.

Across 80 regions in 16 scans, with 9,658 reference locations, the fraction of locations reached within two voxels increased from 58.96% to 71.34% by exchanging the positions of a fixed budget of 32 retained landmarks. The sampling algorithm saw the local CT field. Reference positions and surface geometry were reserved for measurement.

The test motivated using dense phase and band information directly. It does not measure a global winding assignment. It also uses different samples and units from the PHerc0332 comparison. None of these numbers enter the [Oxford distance analysis](RESULTS.md).
