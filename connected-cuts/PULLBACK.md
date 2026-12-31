# A source check that includes the space between samples

**Does the new quad follow the given input surface all the way across?** A check at the corners can miss a crease. For each proposed addition we supply one input-chart address per incident vertex, test the whole domain and bound the discrepancy on both possible output triangulations. The primary bound is one **native input voxel**. The result is conditional on the input surface and the recorded correspondence.

[Try the CPU notebook](https://colab.research.google.com/github/SYHDSGwater/ct-fiber-trace/blob/main/connected-cuts/SourcePatch.ipynb) · [Make a paired run](MARGIN.md) · [More retained cells](SELECTION.md) · [Refine a local patch](PATCHES.md)

![A synthetic crease. Linear subdivision preserves the original approximation. Sampling the input captures a peak between two old points.](examples/crest.svg)

```bash
python tools/source_demo.py toy
```

In this artificial example the coarse grid hits its input exactly at all 100 vertices. Nine of 81 cells still exceed one voxel. Doubling the density by splitting existing triangles leaves a worst error of 2.606118 voxels. Reading the input at the new locations brings the bound to 0.106885 over 324 cells. Add `--kernel depth-build/extended` to exercise the complete local write and read-back test.

## What the certificate checks

1. Use the original source split between the upper-right and lower-left corners. Build two supported domains from complete eligible source quads, respecting the reader's treatment of missing points. An old vertex must map into the old domain. A new vertex can use the expanded domain. The address finder considers nearby triangle projections and can fail. Its floating-point guesses carry no guarantee.
2. Record each candidate address in units of 1/65,536 of a source cell. Share the same address between adjacent cells. Check the stored XYZ against the source at that address to within 0.01 voxel. Require strictly positive signed areas for all four possible mapped triangles and a bounded footprint. An open portion crossing an unsupported source cell fails, even if the endpoints matched.
3. Map each output triangle affinely into the source chart. Intersect it with the chart's piecewise-affine source triangles. On every resulting convex polygon the difference of the two XYZ maps is affine. Its Euclidean norm is convex, so at least one polygon vertex realizes the maximum. The possible vertices are output corners, contained source lattice points and intersections with horizontal, vertical or diagonal grid edges. Testing the six edges of the quad includes both output diagonals.
4. Use integers for the containment, orientation, intersection and squared-distance tests. Every finite stored float32 value is an integer multiple of $2^{-149}$. Keep that denominator, along with the address denominator and rational intersection factors, until rounding the bound **up** in millionths of a voxel. Compare only these conservative integers at the acceptance threshold.

[Address finder](tools/chart_lift.py) · [Integer verifier](tools/chart_certificate.py) · [Rational clipping tests](tools/test_chart.py) · [Protocol](protocol/PULLBACK.md)

## Conservative whole-raster result

After the [paired workflow](MARGIN.md), use `source_margin.py make` to discard all new vertices incident on a failing cell, and then any loose or detached additions. Verify the remaining positions against the old and offered rasters. A failed cell can therefore cost neighboring cells. [The later selection experiment](SELECTION.md) keeps the same bound and locks, and asks which corners must actually be withdrawn.

```bash
python tools/source_margin.py make pair conservative --kernel depth-build/extended --sensitivity
python tools/source_margin.py check pair conservative --kernel depth-build/extended
```

The broader sensitivity report uses the same addresses and all four limits. For a different delivery use a fresh destination and the same `--limit` value for both commands.

| First run | Benchmark, 183 | Additional, 32 |
|---|---:|---:|
| Offered new quads | 78,077 | 18,064 |
| Incident vertices matching within 0.01 | 169,637 of 169,642 | 41,958 of 41,967 |
| Quads with continuous supported map | 77,703 | 17,973 |
| Individually within one voxel | 59,771 | 9,872 |
| Kept at 0.25 after withdrawal | 5,468 | 3,266 |
| Kept at 0.50 | 22,419 | 4,395 |
| **Kept at 1.00** | **48,483** | **7,013** |
| Kept at 2.00 | 67,806 | 11,847 |
| Charts improved at 1.00 | 163 | 32 |
| Added after the optional integer registration at 1.00 | 25,605 | 5,343 |

Among the 465 quads without a continuous map, 10 failed an endpoint, 3 exceeded the bounded search extent, and 452 crossed unsupported chart domains. A refusal may reflect a poor proposed correspondence. It does not exclude another map. No threshold was chosen from ink scores.

Of 130,997,573 baseline quads, 55,496 were added at one voxel, about **0.042%**. The median additions per chart were 39 and 76 respectively. Seven starting rasters missed a core component requirement. Restricting to the other 208 still gave 47,563 additional quads on 188 charts. Independently clipping mapped triangles with rational polygons agreed on 220 real cell errors and 31 unsupported domains across five examples. This cross-check covers a sample. The integer verifier checks all accepted additions.

[Full totals](results/pullback.json) · [Clipping cross-check](results/independent_clipping.json) · [Annotation and trace comparisons](EXTERNAL.md)

## Do these locations occur elsewhere?

The broad proposal and the conservative subset were each compared with the same collection of prior strictly checked Strip rasters. There were 204 exports in 10 known source frames, including charts that added nothing. Eleven lacked a trusted frame. Require every corner to be in the frame's interpolation domain. Of the original 55,496 conservative quads, 1,504 have unknown frame and **53,992** enter this calculation.

For every in-frame proposal quad sample 64 uniform positions on each of its four triangles. Give each triangulation half the area. Reuse exactly those draws for its subsets. Measure Euclidean distance against complete eligible triangles in native XYZ, rescaled by scan pitch. The last test excludes both sides of a close match to additions on another chart. All the broader proposals remain in this exclusion set.

| Geometric area in cm² | All proposed | Conservative one-voxel subset |
|---|---:|---:|
| In frame, with repetitions | 24.0235 | 13.2321 |
| Beyond 40 µm of the same chart, corresponding split | 18.4263 | 9.9076 |
| Beyond 40 µm of all prior charts in frame, either split | 7.0361 | 3.7335 |
| Also beyond 40 µm of all other charts' proposals | **6.8394** | **3.6125** |
| Same exclusion, 10 µm | 13.6311 | 6.6881 |
| Same exclusion, 80 µm | 3.6303 | 1.9532 |

In the last 40 µm comparison the conservative result is positive on 172 of 204 charts. One frame contributes 2.9694 cm². Removing it leaves **0.6431 cm²**. Restricting the contributed samples to charts whose baseline passed the core test gives 3.4963 cm² with all competitors still present.

The simultaneous 95% integration bounds for 6.8394 and 3.6125 are ±0.0114 and ±0.0082 cm². Under independent uniform sampling, for weights $w_i$ in cm² use $\sqrt{\sum_i w_i^2 \log(2m/0.05)/2}$ with $m=432$ comparisons. These are bounds on **numerical integration** alone. They exclude model, scan, registration, choice of split, input ambiguity and correlated sampling across exports as physical observations. Nearby windings can suppress a useful sample. Two parts of one chart can represent the same material. Other scans, source meshes and outside collections are beyond this comparison. The numbers cannot tell how much new papyrus or text was recovered.

To repeat the two-arm check on one frame, supply a JSON list of `[unique_label, old_directory, offered_directory]` rows to [frame_union.py](tools/frame_union.py). The label seeds the sample locations. Use the exact segment name to replicate the study. For nested subsets use [shared_area.py](tools/shared_area.py) with two additional directories per row, as in [the selection guide](SELECTION.md).

[Frame comparison](results/frame_union.json) · [Sampling rule](protocol/FRAME_UNION.md) · [Overview](README.md)
