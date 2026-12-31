# Recover a narrow margin after flattening

**Keep a checked raster exactly as it is, then try to add samples only where its raw render had none.** This is useful when an operator wants to revisit a cut without disturbing landmarks on an existing chart. A fine input point must already exist on the parent surface. No intensity or annotation steers the selection.

[Run the notebook](https://colab.research.google.com/github/SYHDSGwater/ct-fiber-trace/blob/main/connected-cuts/SourcePatch.ipynb) · [Continuous source test](PULLBACK.md) · [Local patches](PATCHES.md) · [Numbers](results/margin.json)

## Reproduce a paired run

Start with the [Linux setup](REPRODUCE.md#build-a-local-geometric-check). Run in this directory with Python 3.11+, a C++17 compiler and the OpenCV core headers. Review [data and software terms](SOURCES.md) first. The example uses a **separate, trusted upstream executable**. The optional helper checks the 138,447,352-byte Linux x86-64 AppImage against its published SHA-256, runs its extractor without mounting the image and verifies both AppRun and flatboi. It makes no system installation. You can instead provide your own compatible trusted flatboi executable, although the measured numbers apply only to the pinned version.

```bash
python tools/build_sweep.py build --fetch
python tools/build_sweep.py depth-build --extended --header build/vc_tifxyz_selfcross_impl.hpp
python tools/engine_install.py engine --fetch

python tools/run_cut.py example four cut --mode strip --cache cache --fetch \
    --kernel build/sweep --workers 4
sid=20260612121456-w011_20260108140509268_merged_v4_flatboi_straightened_v4
python tools/fine_strip.py "cache/cases/four/surfaces/$sid" cut/review-cut.tifxyz pair \
    --kernel depth-build/extended --workers 4 --retry-registration \
    --appimage engine/squashfs-root/AppRun
python tools/source_margin.py make pair conservative --kernel depth-build/extended
python tools/source_margin.py check pair conservative --kernel depth-build/extended
```

Use an unused folder at every creation step. An existing local installer can be used with `--from-file /path/to/VC3D.AppImage` in place of `--fetch`. The [pinned release](https://github.com/ScrollPrize/villa/releases/tag/vc3d-archive-latest-501806473) digest is `3931aa61634d60b652495595c47e84347f16240c513edbec008c04b698b37123`. A digest mismatch stops the helper.

For another surface, provide a matching input and the cut made by [the Strip profile](REPRODUCE.md#your-own-mesh). The input must have one uniform scale. `fine_strip.py` needs the original and the mask-only derivative before cleanup. It generates the paired rasters itself. Omitting both executable options just writes the two prepared inputs.

| Location | What the files mean |
|---|---|
| `pair/original` and `pair/variant` | Unflattened strip inputs, engine logs and raw resamplings. Both inputs agree point for point on the stride-four lattice. |
| `pair/strict/review-cut.tifxyz` | Baseline after both numerical crossing screens and the component check. Check `old_core_pass` in `pair/report.json`. The extension can inherit an existing failure. |
| `pair/delivery/margin.tifxyz` | Wider geometric proposal with a verified baseline subset. It can still leave the source between vertices. |
| `conservative/margin.tifxyz` | Subset after one-voxel continuous checks on every added cell. `witness.npz` contains the addresses needed to check it again. |
| `added.tif` in each delivery directory | New **vertex** locations in white. A quad requires four eligible corners. |

For a denser selection with the same bound, see [keeping compatible neighbors](SELECTION.md). For a local inspection of the conservative extension use the following with authorized CT access. It can decline if there are no usable additions. The named example must match the actual scan.

```bash
python tools/fine_view.py four pair/strict/review-cut.tifxyz conservative/margin.tifxyz \
    inspect --cache ct-cache --fetch
```

Open `inspect/review.html` locally. The optional `--mode strain` picks a different field. Do not redistribute the generated page.

## What stays fixed?

1. **Input.** Form the original three-erosion, largest-component strip. For the second input erode the uncut boundary, respect the cut mask and grow at most four edge steps from the original strip. Freeze rows and columns sampled together at stride four. Reject newly exposed contact pairs, long complete cells and disconnected additions. Existing input exposures under the extra depth rule can remain at this stage. See [input construction](tools/extend_input.py).
2. **Rendering.** Use the same [flatboi settings](FLATTENING.md) for each. Matching decimated inputs alone does not force identical resampling. By default require equal scale and dimensions, 99.9% of old valid points present and 99.9% of common points within 0.01 native voxel. Even a matching old point is always taken from the baseline. Only previously absent **raw** locations can enter. Sites rejected by the post-check stay absent.
3. **Optional integer registration.** On a declined match, `--retry-registration` looks for a common crop offset. At least 95% of up to 10,001 fixed sample positions must match the same offset within 0.01 voxel. Verify the same threshold on the entire original valid raster. Require the full original rectangle to fit, with no interpolation. Exclude candidates within two rows and columns of a disagreement or farther than four edge steps from a matching anchor. This additional rule was developed after seeing initial declines.
4. **Delivery.** Reject additions that make an overlong cell, disagree in orientation, exceed the local 1.25 singular-value ratio or have an edge-neighbor bend above 60°. Test each added position against all valid sites for nonlocal approaches closer than 0.70 nominal steps, beyond a three-index neighborhood. Require every new group to attach to one old component, under both four- and eight-connectivity. Re-read XYZ, check component correspondence and test both diagonals and the additional depth rule on the file. See [geometry filter](tools/fine_guard.py) and [paired driver](tools/fine_strip.py).

## First paired experiment

The two groups below include all 215 crossing-bearing examples in the [flattening comparison](FLATTENING.md). Counts are over exported charts. The direct group includes four cases without new input positions. A retry entry is an initial refusal, never another case in the denominator.

| Result | Benchmark, 183 | Additional, 32 |
|---|---:|---:|
| Original strictly checked quads | 96,553,906 | 34,443,667 |
| Failed core test at the start | 4 | 3 |
| Direct improvements | 135 of 149 | 23 of 23 |
| Additional improvements after registration | 32 of 34 | 9 of 9 |
| New quads from direct path | 34,847 | 8,793 |
| New quads after registration | 43,230 | 9,271 |
| Both paths, before source test | **78,077** | **18,064** |
| Of these, also within a 1.05 scale ratio | 37,413 | 7,565 |
| New quads as a share of the old count | 0.0809% | 0.0524% |
| Conservative one-voxel delivery | **48,483** | **7,013** |

All 211 requested second renders returned. In 105 of them the engine warned of **more** source triangles without flattened UVs. The proposal is intentionally a small addition. It is unsafe to substitute the whole second render. In one globally accepted comparison, an individual common point moved over 1,200 native voxels. Among the 43 retries, 18 required a nonzero offset. The worst full-grid anchor agreement was 95.62%. These issues motivate keeping old samples and demanding [source witnesses](PULLBACK.md).

No retained old position changed in any delivery. The counted transverse and positive-depth pairs were zero. The total measured grazing and coplanar counts did not increase. Existing holes, prior component failures, close layers and mistakes in the parent remain possible. The 215 exports overlap. A gained quad is a new sampling opportunity on a chart, with no claim of additional readable material.

[Direct trial](protocol/MARGIN.md) · [Registration follow-up](protocol/MARGIN_REGISTER.md) · [Possible ink and fiber support](EXTERNAL.md) · [Back to the overview](README.md)

For an especially sensitive render, try a single worker and save both outputs. In a [repeat diagnostic](SELECTION.md#when-counts-differ) two single-worker solves agreed and two four-worker solves differed on the same input files. This does not establish that either worker count follows a more accurate physical surface.
