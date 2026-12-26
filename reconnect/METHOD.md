# How the sheet moves

A spiral fit supplies a map between the scan and a cylindrical frame. The nominal center of each layer in that frame is known. The CT can put the actual papyrus a little to either side of that center. We estimate a signed shift at each center and project the shifted sheet through the same inverse fit.

[Try the notebook](SheetCenter.ipynb) · [Measurements](RESULTS.md) · [Commands](REPRODUCE.md)

## Coordinates

All internal 3D arrays use Z, Y, X. Let $h$ be the pitch in working voxels per turn, $u=r/h$ the normalized radius and $t$ the polar angle in turns. The angle increases from the positive X axis toward positive Y. The spiral fitter handles the scan's winding sense. A nominal center has $u=k+t$ for integral $k$.

Use a continuous column coordinate $s=k+t$. At a polar seam, the integer changes while $s$ stays continuous. One additional winding lies one full angular grid width away on this strip. Keep the two strip ends separate.

Our [Oxford grid](delivery/ox_plan.py) has 501 height samples, 1,024 angles and 73 radii. For every height and angle, four samples span each turn radially. This is an annular region of an existing fit. The resulting shift table contains 501 × 18,433 values. The displayed sheet is a separate 651 × 1,921 grid covering 1¼ turns. In particular, “full” refers to the full experiment region.

## From a band field to a displacement

1. Generate CT regions from a fixed set of inverse-fit probes without using manual traces. For each cube the upstream Atlas v2 predictor gives a local band probability. Use its byte-quantized samples at offsets 24 to 168 every three working voxels. Trilinearly interpolate to the inverse-fit nodes. Average overlapping observations with a smooth edge taper. The central 80-voxel width carries full weight and the taper reaches zero at 72 voxels from the center.
2. For each ray form the first complex harmonic of the probability at radial offsets −½, −¼, 0, ¼, ½ turns. Multiply each sample by $\exp[-2\pi i(u-t)]$ and use weights $(1,2,2,2,1)/8$. Require a complete radial neighborhood. The phase of that harmonic identifies the offset modulo one turn.
3. Smooth the complex response and mean probability over height and periodic angle. Multiply the response by $2/(m+0.04)$, where $m$ is the smoothed mean probability. Cap its magnitude at one. Interpolate this complex field to the nominal continuous strip.
4. Estimate the posterior mean shift $d$ at every center. Use a Gaussian prior with standard deviation 0.20 turns, and integrate a circular likelihood proportional to $\exp(5\,\mathrm{Re}(C\exp(2\pi i d)))$ at 33 equally spaced points on [−0.375, 0.375]. Clip the mean to ±0.225 turns. Smooth the strip by 1.25 grid samples and taper the boundaries to zero.
5. Build the mesh at the requested height and angle. Apply the fitted inverse coordinate map at radius $h(s+d)$. Keep the same vertices, face connectivity and CT window for the two views.

[Estimator](gaps/leaf_fit.py) · [Streaming band sampler](gaps/leaf_band.py) · [Raw CT control](gaps/ct_layers.py) · [Continuous projection](gaps/sheet_precision.py)

The band sampler ignores the predicted local phase. It therefore needs no phase alignment or additional learned weights. For a different control, the same harmonic calculation uses CT intensity directly, with the signal strength specified in the estimator. That control still depends on an initial fit.

## Between layers

Let $x$ denote a point's signed radial depth from its nearest nominal sheet, in turns. The inverse correction from refined coordinates to the original fit is

$$
y = x + d\,\min\left(1,\frac{0.5-|x|}{0.375}\right),\qquad -0.5 \le x \le 0.5.
$$

The center moves by $d$. Both half-turn boundaries remain fixed. A central interval translates without strain and the two shoulders are affine. With $|d|\le0.225$ the inverse radial derivative is between 0.4 and 1.6 wherever it exists. The forward map inverts the three intervals explicitly. This preserves order and the original nearest integer on each ray in exact arithmetic. Wrong initial layer assignments can remain wrong.

The linear control uses $y=x+d(1-2|x|)$. Its center agrees with the main construction. Scores on positions between sheets can differ. This motivates [the fixed physical test](OX_DISTANCE_PLAN.md). Center construction keeps double precision until the original model call, as detailed in the [numerical amendment](OX_PRECISION_PLAN.md).

## Use a different fit

For an existing band estimate, no external model download is needed. Save the array in a NumPy archive. Its shape is **height × angle × radius**, and its values are probabilities in [0,1]. The optional boolean mask has the same shape. A false value denotes missing data. Sample angular index $j$ at $j/n_a$ turns. For a general fit first map the chart nodes into scan space with your own inverse fit.

```python
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from gaps.radial_chart import Cylinder
from gaps.sheet_center import estimate, radial_sample

# Example dimensions only. Supply a matching band field for your own fit.
chart = Cylinder(z0=0., dz=4., nz=181, na=352, u0=7., du=.25, nu=29)
assert band.shape == chart.shape
lift = estimate(chart, band, valid)
lift.save(Path("center-field.npz"), {"channel": "band", "source": "dense-grid"})

# A continuous turn coordinate, measured in the same frame as the input fit.
z = np.array([200., 204., 208.])
u = np.array([9.99, 10.00, 10.01])
shift_in_turns = radial_sample(lift, z, u)

with open("observations.npz", "xb") as out:
    np.savez(out, chart=json.dumps(asdict(chart)), band=band, valid=valid)
```

The same dense input also works with `python -m gaps.sheet_center fit observations.npz another-field.npz`. An arbitrary fit needs a positive pitch and an inverse that implements the convention above. Use integral start and end radii, at least three turns of support, an even angular count and a quarter-turn radial interval. The shift is zero outside the fitted region.

With PyTorch, a CPU transform that accepts a float32 tensor of N × 3 points and implements `.inv` can be attached directly.

```python
from delivery.ox_sheet import attach
from gaps.leaf_geometry import Domain
from gaps.sheet_precision import map_sheet
from gaps import tifxyz

paired = attach(my_scan_to_spiral, pitch, lift)
domain = Domain(turn=10, start_z=68., step=4., rows=145, angular=352)
mesh = map_sheet(paired, pitch, domain)
support = np.ones(domain.shape, bool)
tifxyz.store(Path("my-adjusted"), mesh.after, support,
             domain.step, level=0, name="my-adjusted")
```

The example assumes a complete mesh and input coordinates already expressed at the desired storage level. For the Oxford commands we work at L2 and export at L0 by multiplying XYZ by four. At nominal spacing four, the stored scale is 1/16. Read back at the original working level. A valid vertex mask means the coordinate was defined. It says nothing about the presence of papyrus.

## Review before tracing

Use the [CT checks](OX_SUPPORT_PLAN.md) to locate possible voids. The display triangulates each quad along the same diagonal in both surfaces and intersects the triangles with each axial plane. Rings project the two center positions, even when the centers lie outside that plane. A line through a dark gap or a sharp fiber from a neighboring layer deserves manual inspection.

The [mesh check](gaps/leaf_contacts.py) tests for contacts between triangles without shared vertices using a separating-axis screen. It also checks for nonlocal vertex pairs closer than 70% of nominal spacing. This is a discrete inspection of the final meshes. It cannot rule out changes between sampled locations or motion through a different layer.
