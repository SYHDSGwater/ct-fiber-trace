# Inspect a complete turn and its surroundings

A lower numerical error on centered reference lines can hide local
problems. Inspect the unwrapped textures, a map of the radial change
and axial CT with both sets of mesh intersections. This is a visual
check alongside [the paired numerical test](OX_RADIAL_PLAN.md).

## Selection before viewing the full adjustment

Use both initializations of FR20 and their corresponding coupled
corrections. For each view use the same parametric grid on the two
surfaces. Start at spiral height 1,850, finish at 4,450 and step by
four fitted voxels. Use a continuous winding parameter from
50 − 1/8 to 50 + 9/8, with 1,536 intervals per turn. This places
one full revolution between overlapping ends and crosses the
polar seam twice. The rectangular mesh has 651 × 1,921 vertices.
The actual physical spacing and area can vary throughout it.

Use 15 evenly distributed angular positions and seven axial positions.
Count all 105 views, including difficult areas. The operator can select
by location or inspect the largest displacements. No ink, hand trace,
patch accuracy or glyph classifier takes part in choosing a site.
The pilot showed some steep changes between angle bins.

## Reconstruction and cautions

At each parametric position evaluate the inverse original fit for A.
For B first invert the radial correction on the same ray, then apply
the same inverse fit. Use the original grid diagonal consistently.
Render close-ups by interpolating positions before sampling CT in 3D.
Apply the same CT window to both textures. Keep the original normal
as the common axis of the depth control. Mark mesh intersections in
the actual XY plane and distinguish them from a projected center.

Report the moved-surface area, nominal radial excursion in turns,
mesh-step changes and any change by half a turn or more. The monotonic
radius test alone does not show that a sheet is correct. A feature that
gets sharper may come from a different layer. Check neighboring sections
before using the output.

Real textures, surfaces, scan coordinates and individual outcomes are
private. The public tool will regenerate them from a user's own inputs.
Only the procedural demonstration can be shared as an example.
