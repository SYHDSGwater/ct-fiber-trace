# CT Fiber Trace

**Propose a papyrus fiber between two clicks in raw CT.** Compare a nearby
endpoint, inspect perpendicular slices, pin a correction and export a new
VC3D fiber. The tracer runs on a CPU and reads only local image regions.
It can be used without a GPU, a tracing server or predicted surface normals.

[Try a synthetic example](docs/demo.html) · [Try the review budget](docs/results.html) ·
[Results](study/RESULTS.md) · [How it works](METHOD.md) · [Reproduce](REPRODUCE.md)

The two HTML files work offline. Download them and open them in a browser.
On GitHub, use the **Download raw file** button. The first file has a short
exercise with precomputed paths. The second lets you try different review
orders on measured outcomes. Both have English and Chinese text. For live
tracing and correction on local CT, run the Python viewer below.

![Synthetic papyrus volume with two longitudinal profiles, a cross-section and controls to correct a trace](docs/viewer.png)

## Why this is useful

Following an adjacent strand by mistake can introduce a bad constraint
into an unwrapping fit. If you can identify **two likely endpoints** on the
same fiber, try a local fit and inspect the ambiguous part before committing
to it. If you have two plausible continuations, compare both against the CT.
For a large bend, pin an extra point on the strand and fit shorter spans.
This addresses a local part of the Vesuvius Challenge
[fiber connectivity problem](https://scrollprize.org/2026_open_problems#fibers-as-connectivity-clues).

The evidence comes from the [Vesuvius Challenge](https://scrollprize.org/data_datasets)
and **EduceLab-Scrolls**. On five held-out regions of Scrolls 1 and 5,
the combined mode reduced mean path error from **2.79 to 1.36 voxels** vs a
straight chord on 1,083 central 64-voxel arcs. A training-free version
reached 1.60. Given an equally distant alternative endpoint on a neighboring
annotation, the combined mode preferred the original on **509 of 528**
eligible short links. In a separate test on PHerc. 0332, a scroll absent
from training, it came closer to an omitted VC3D control than a straight
line in **34 of 43** cases.

![Average tracing error, local excursions and paired ranking counts for both arc lengths](docs/overview.png)

**Inspect the whole span.** On 128-voxel arcs the mean error was 2.10,
but 500 of 1,002 estimates strayed more than four voxels at some sampled
position. A strong ranking can still select the wrong neighbor. These
experiments measure geometric agreement and preferences between labeled
links. Sheet identity, time saved by annotators and improvements to
unwrapping or text recovery remain unmeasured.

When comparing two endpoints, the viewer can suggest which to check
first or decline to recommend either. In a [test with the correct
annotation removed](study/SCREEN.md), it withheld a suggestion in 359
of 409 trials. The other 50 would still point you to a wrong annotation.

See the [full comparisons](study/RESULTS.md), including extra-tangent
interpolation, CT baselines, an [SD2 transfer reference](REFERENCE.md),
input noise, simulated corrections and failure cases. The repository includes
the model, training code, aggregate results and experiment settings.
[Recreate individual scores and an offline case browser](REPRODUCE.md#regenerate-the-figures)
on your computer.

**Limited time for checking paths?** On the same 1,002 long arcs, putting
250 ideal corrections at the center of the highest-priority paths reduced
the count with mean error above four from 49 to 21. Uniform selection
would leave 38.3 in expectation. This [exploratory replay](study/RESULTS.md#how-to-spend-a-limited-number-of-clicks)
assumes perfect controls. Try `--order priority` in a local audit to
check paths first, or keep the default order to screen for weak links.

## Start with synthetic data

From the project root in a fresh Python 3.11+ environment, run

```sh
python -m pip install .
python -m ctfiber.viewer --example --learned
```

Alternatively, with NumPy, SciPy and tifffile installed, run the second
line directly from the source directory. The viewer prints a private
`127.0.0.1` link. Open it locally. Use Ctrl+C in the terminal to stop it.

1. Click the profile or use the arrow keys to follow the strand. Switch
   **Overlays** off to see the CT alone.
2. Select **Review point**. Click the center of the intended fiber in the
   cross-section to add a control. Use **Undo** or **Reset** to try again.
3. Reveal the synthetic reference to check the fit. Use **Export VC3D fiber**
   for a new geometry file. The input remains unchanged.

Omit `--learned` for the training-free registration solver. Both modes run
locally. The compact model ships as a checked array archive and uses NumPy
and SciPy for inference. PyTorch is optional for training and comparison.

## Try one real case

Read the [data terms](https://dl.ash2txt.org/LICENSE.txt) before downloading
any scans. This example retrieves one public control file and four verified
level-2 tiles of PHerc. 0332, about 8 MiB of CT. It then hides one interior
control during fitting.

```sh
python tools/transfer_data.py work/transfer --source 0332 --record 4e0786f3c61c6e5aab3c
python tools/replay.py --transfer work/transfer --source 0332 --record 4e0786f3c61c6e5aab3c
```

Inspect the proposed curve first, then reveal the omitted point. The closest
distance should be about **1.79** working voxels, compared with **5.27**
for the chord. This is the median combined error in this collection. The
[walkthrough](docs/WORKFLOW.md) includes a case where the top-ranked
endpoint is wrong.

## Use your data

```sh
python -m ctfiber.example work/example
python -m ctfiber work/example/synthetic.npy work/proposal.json --controls work/example/fibers/fiber-2.json --learned
python -m ctfiber.choose --example --learned --view
```

Replace the example volume with an isotropic ZYX TIFF, NumPy file or local
3D Zarr array. For Zarr install `python -m pip install ".[zarr]"`. For
pyramid levels and cropped data supply the working origin and scale as in
the [coordinate guide](docs/WORKFLOW.md#coordinate-frames). Both the
[Villa Python and VC3D C++ readers](study/INTEROP.md) accepted the 204
test exports, with exact control-to-line indexing. This checks geometry
interchange only. Inspect any proposed curve in its original scan.

```python
from ctfiber.api import trace
from ctfiber.io import open_volume

volume = open_volume("work/example/synthetic.npy")
fit = trace(volume, [16, 54.125, 50.075], [144, 37.850, 44.129], learned=True)
print(fit.points.shape, fit.score, fit.fallback)
```

| Task | Entry point |
|---|---|
| Propose or edit a link with local CT | `ctfiber-view` or `python -m ctfiber.viewer` |
| Trace a control chain into a separate JSON | `ctfiber` or `python -m ctfiber` |
| Rank endpoints sharing a start | `ctfiber-rank` or `python -m ctfiber.choose` |
| Review many existing spans | `ctfiber-audit` or `python -m ctfiber.audit` |
| Check the evidence offline | `python tools/verify_study.py` |

## Credits and scope

This independent research tool builds on the work of the Vesuvius Challenge,
its manual annotators and the VC3D and Lasagna teams. Data used in this
project include the **EduceLab-Scrolls** dataset. See Parsons, S., Parker,
C. S., Chapman, C., Hayashida, M., and Seales, W. B. (2023),
[EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084).
For the newer scans see Angelotti et al.,
[Vesuvius Challenge — CT Scans of Herculaneum Papyri](https://scrollprize.org/data).
See also the [manual fiber archive](https://dl.ash2txt.org/datasets/fiber-skeletons/README.txt)
and [VC3D transfer sources](TRANSFER.md).

The original code and bundled model are offered under the [MIT license](LICENSE).
Third-party data, models and code retain their own terms. Only synthetic
scan imagery is distributed here. Keep local scans, annotations, caches,
review reports and real-data exports private under the
[challenge data terms](https://dl.ash2txt.org/LICENSE.txt).
OpenAI Codex was used extensively for method development, implementation,
experiments and writing. The [protocol and evidence](REPRODUCE.md)
are provided for independent verification.
