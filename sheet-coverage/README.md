# Follow the next turn of a papyrus sheet

Start with two estimates of the same surface and follow them into the next winding. Use an existing Band correction to export another window on a CPU. Join adjacent windows only where **every shared vertex agrees**, then check the wider mesh for new contacts. The original fit and surfaces stay intact.

[Run the joined example in Colab](https://colab.research.google.com/github/SYHDSGwater/ct-fiber-trace/blob/main/sheet-coverage/JoinedWindows.ipynb) · [Real measurements](RESULTS.md) · [Commands and resources](RUN.md) · [How the correction works](../reconnect/METHOD.md)

![Three joined windows of a simulated roll, before and after correction with an axial view](media/three-windows.png)

*Simulated roll with a known center, noise and missing observations. Three overlapping windows produced the same 166,025 vertices as a direct projection. The viewer lets you compare the two textures and nearby CT slices. Real images are generated locally.*

## Start without scan data

Run these commands from the `sheet-coverage` directory of this repository. Use Python 3.11–3.13. The example uses NumPy, SciPy, Pillow and tifffile. It needs neither PyTorch nor a model download.

```bash
export PYTHONPATH="$(cd ../reconnect && pwd)"
python -m pip install -r ../reconnect/requirements.txt
python try_join.py example
```

Open `example/review.html`. Select a location on a map. Use A and B to toggle the surface intersections in the axial view. Follow a fiber into a neighboring slice using the up and down keys.

## Extend an Oxford strip

If you already ran the [original strip example](../reconnect/README.md), keep the result folder and cache. In the same environment, use the paths to your own folders. After reviewing the [data terms](https://dl.ash2txt.org/LICENSE.txt), enable downloads only if authorized.

```bash
python continue_strip.py ../reconnect/strip-output ../reconnect/sheet-cache extended --contacts --fetch
```

- `extended/joined/surfaces/` contains the before and after tifxyz surfaces, already in original-volume coordinates. The grid now spans 2¼ turns.
- `extended/joined/review/review.html` shows both textures and XY intersections.
- `extended/joined/proximity.html` shows up to six of the closest newly flagged pairs. The complete warning table is in `proximity.csv`.

A run on a hosted A100 machine added the next turn in **95 seconds** with an existing correction and a fresh CT display cache. No second Atlas inference was needed. On a CPU, `--no-review` skips the texture and CT reads. When moving between machines, tiny differences in numerical libraries can prevent an exact join. Use `--reproject` in a new destination to regenerate both windows from the same field on the current machine. The program compares the old and new first window in `reprojection.json`. The seam check stays exact.

If you prefer a different height and winding, [choose the region and export both surfaces](RUN.md#choose-a-window). The [notebook](JoinedWindows.ipynb) also starts from scratch on a GPU.

## What can still go wrong?

In a separate real example, two 1¼-turn windows had no flagged nearby vertices individually. Joining them revealed **one new pair** at a distance of 2.797 voxels, just below the 2.8-voxel warning threshold. A triangle test found no new intersection. Agreement at a seam is necessary for a consistent export, but cannot certify that nearby layers were assigned correctly.

The original [51-line experiment](../reconnect/RESULTS.md) targeted a region where the manual annotations occur. The [additional study](RESULTS.md) checks a second region on the same scroll with disjoint CT inputs. The mean distance to graph-grown patches in this region fell by 8.88%. The effect on held manual fibers remains uncertain. One far grid retained four intersections and both fits showed localized changes of at least 90° in face normals. Inspect these neighborhoods before using a candidate surface. No text or ink recovery is claimed.

[MIT](LICENSE) covers this original software. See the [source credits](../reconnect/SOURCES.md) for the external inputs, software and terms. Do not distribute real CT, derived views, meshes or individual results. The only illustration above is simulated.
