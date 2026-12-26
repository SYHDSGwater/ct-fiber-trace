# Checks after the line-distance experiment

The [numerical amendment](OX_PRECISION_PLAN.md) was successful. The
band estimate was most accurate on the principal physical measure.
The intensity control had the highest quarter-winding score. These
results, together with the FR20 line, patch, and off-winding summaries,
are known. These checks use no fresh scrolls. They assess limitations
of the measurements and guard against new damage.

## Mesh contact screen

Use both early December FR20 fits on the [full view](OX_VIEW_PLAN.md).
Use the late-rounding band surfaces. Their vertex motion and triangle
area summaries, including the absence of reversed normals, are known.
Use exactly the two triangles of each quad in their original float32
coordinates. Check every before and after pair within each fit separately.
Screen intersections between triangles without shared vertices using the
existing separating-axis tolerance and check for near-degenerate faces.
Check vertex pairs closer than 0.70 times the nominal four-voxel spacing
despite more than three rows or columns of separation. Distinguish
newly close pairs from persistent ones. The close-pair screen is a
warning and does not by itself define a crossing. Report all added
intersections. A negative screen is limited to this lattice and domain.

## Annotated fibers

The old off-winding scores on the 22 held fibers are known. Ask a
different question. Is the original assigned surface now nearer to
these same annotations in the scan? Keep the initial fit's angle,
height and the reference turn at each in-range point. Also record
the nearest initial winding as a second assignment. Use the same
grid, triangulation, two-voxel and six-voxel hit rates and 24-voxel
cap as the [line-distance check](OX_DISTANCE_PLAN.md). Keep every
in-range point including initial errors and report how many fall
inside the adjustment support. Compare phase, band, intensity and
the initial fit on the same correspondence. Average per fiber then
over the two seeds. Resample whole fibers in pairs across seeds.
As a sensitivity check, pool points and assess the subset within
the open support. Fiber centerlines can be offset from sheet centers.
This is a descriptive check on closely related data, with no claim
of statistical independence from the prior analyses.

## Spatial distribution

For the principal line-distance assignment, count lines improved per
seed and in their average. Report the spatial block with the smallest
benefit, the least favorable line change, the change in long-edge
frequency, and the number of points moving from within six voxels to
more than twelve and vice versa. The selected views include difficult
areas. Local failures should remain visible even when pooled measures
improve. Retain all candidates and all downstream costs.
