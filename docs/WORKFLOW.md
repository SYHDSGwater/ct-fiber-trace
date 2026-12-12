# From two clicks to a reviewed link

Run these commands at the repository root. Start with the
[installation steps](../README.md#start-with-synthetic-data). Use a new
folder for each set of outputs. All distances below refer to **working
array** voxels.

## Learn the controls

Open [the endpoint exercise](demo.html) as a local file. Drag along the
profile to follow the two options through a synthetic scan. Hide overlays
to look at the image alone, then pick a path. It uses two precomputed
registration fits. Nothing is uploaded.

![Synthetic example with two continuations through a CT-like stack](exercise.png)

For the live version, use `python -m ctfiber.choose --example --learned --view`.
The terminal prints a CSV with the alternatives sorted by descending score.
In this synthetic case **End 2** continues along the intended strand. End 1
crosses to a neighboring strand. The mode, naming and score scale differ
from the static exercise. The first click is the same for both options.

Use the selector to compare endpoints or load a new case. **Review point**
moves the cursor to the section of highest internal priority. Check its
neighbors as well. A wrong path can look locally credible. Click a
cross-section to add an interior point or click again on that section to
move it. Keep points at least one voxel apart. Undo and Reset affect the
current proposal. Export it before switching cases.

The two profiles display the transverse coordinates U and V along the
chord. At each station the U profile samples through the proposed V
position and vice versa. The profile therefore changes as the curve
changes. The cross-section is perpendicular to the **original chord**.
Orange reference markers, if available, are withheld from the fit. A
manual path can cross one section more than once. In that case the viewer
draws the projected segments and all intersections with the current plane.
For an omitted control, only the measured point is known. The nearest
distance to the 3D curve can differ from the apparent offset in a slice.

## Trace, rank and review a small collection

Generate the artificial volume once, or use the folder made in the README.

```sh
python -m ctfiber.example work/example
```

First, create one proposal and inspect the same approximate endpoints
from the command line. `--point` is a local position in **Z Y X** order.

```sh
python -m ctfiber work/example/synthetic.npy work/candidate.json --learned --point 16 54.125 50.075 --point 144 37.850 44.129
python -m ctfiber.viewer --volume work/example/synthetic.npy --learned --point 16 54.125 50.075 --point 144 37.850 44.129
```

To compare an alternative, supply one start and at least two ends.

```sh
python -m ctfiber.choose --volume work/example/synthetic.npy --start 16 54.125 50.075 --end 144 38.931 34.138 --end 144 37.850 44.129 --learned --csv work/ranking.csv --view
```

Each option retains its one-based input index. Ties retain their original
order and are flagged in the CSV. Blank scores indicate a lack of usable
evidence. Use several endpoints at **similar** distances. The study tests
two options with exactly equal chord length. All your options may be wrong.
With two comparable endpoints and `--learned`, look for a separate line
above the ranking. The [agreement rule](../study/SCREEN.md) only suggests
where to look first if one endpoint passes both cutoffs, the other fails
both and the model alone agrees. The initial hint applies to the unedited
endpoints. If no endpoint is preferred, the score order is still shown.
Check more of the CT or supply a new point.

To inspect a whole folder, the next two commands build a read-only review
queue and open its traceable links one at a time.

```sh
python -m ctfiber.audit work/example/synthetic.npy work/check work/example/fibers --learned
python -m ctfiber.viewer --volume work/example/synthetic.npy --queue work/check/review.json
```

Open `work/check/report.html` to see unscored links and unreadable files as
well. Expect four scored spans. The deliberately mispaired `mismatch.json`
should appear first with a score near −14.14. Select **Set endpoints** to
replace a bad click. A correction in the interior alone cannot fix an
incorrect endpoint. The queue supplies the original origin, scale, volume
ID and solver choice. Check that you used the very same volume, since the
queue compares the file name and shape without hashing a multi-terabyte scan.

The queue sorts scored links from low to high and lists unscored ones at
the end. Treat its ordering as a convenience. Compare **like lengths and
modes**, especially when short spans use registration and longer spans use
the model. Tagged gaps, invalid clicks and spans longer than 256 are
excluded from live tracing and listed in the report. Flat regions have a
flagged straight proposal. Review reports store positions and local file
names, so keep them with your private data.

## Coordinate frames

The volume is an isotropic 3D array. Use a `.npy` file, a ZYX TIFF or a
specific Zarr array, such as `scan.zarr/2` in a local pyramid. A Zarr group
with several resolutions is ambiguous. Select the correct level yourself.
A compressed TIFF may need to be loaded in full, and some TIFF codecs
require additional packages.

| Item | Meaning |
|---|---|
| `--point`, `--start`, `--end` and Python arrays | Local voxel centers in Z Y X at the working level |
| `--origin` | Position of the crop's first voxel center in the full working array, Z Y X. Default 0 0 0 |
| `--base-step` | Number of level-0 voxels per working voxel. Use 4 for level 2 of a dyadic pyramid with aligned origins |
| `--volume-id` | Expected identifier from the dataset. Validates an explicit input ID and adds a binding to the new output |
| Imported control positions | Stored global X Y Z divided by declared `scale_factor`, assumed 1 if absent, then converted to the working array |
| Exported positions | Global X Y Z in level-0 units. A supplied ID is accompanied by `scale_factor = 1` |

For example, local `(z,y,x) = (2,3,4)` with origin `(10,20,30)` and
base step 4 exports as `(x,y,z) = (136,92,48)`. The mapping assumes
aligned voxel origins and a scalar factor. If the image has an additional
translation, rotation, nonlinear registration or anisotropic voxel spacing,
convert it first. An absent volume ID or scale is not proof that two files
share a grid.

With your own paths substituted, a typical level-2 call is

```sh
python -m ctfiber scan.zarr/2 work/short-link.json --base-step 4 --volume-id 20251211183505 --controls fiber.json --between 2 4 --learned
```

Here the selected input is the second through fourth controls inclusive.
Consecutive chords must be 1–256 voxels. The `--learned` setting applies
the model to chords of 32–154 voxels. For very long spans add verified
intermediate controls. The tracer refuses an explicit `gap` span or a
pair of consecutive `break` controls. Check all other point tags and
scan metadata when selecting input.

Read v1, v3 and v4 controls. Output is an **independent v4 geometry** with
a fresh UUID, a dense `line_points` list and the selected `control_points`.
It does not transfer input notes, classifications, tags, history, IDs of
individual controls or native optimizer provenance. Keep the original.
Use the exported path as a candidate constraint only after visual approval.
The CLI and viewer check that every output control is an exact line vertex
and that their first occurrences are strictly ordered. Split closed loops
or retraced spans into separate open proposals. The
[upstream Python and native C++ readers](../study/INTEROP.md) accepted all
204 test outputs. End-to-end import into a running native VC3D editor
has not been verified.

## Choose a review order

For suspicious endpoint pairs use the default queue. It lists scored pairs
with the lowest support first. To inspect **path quality** between endpoints
you believe are correct, sort by the mean internal review signal instead.

```sh
python -m ctfiber.audit work/example/synthetic.npy work/priorities work/example/fibers --learned --order priority
python -m ctfiber.viewer --volume work/example/synthetic.npy --queue work/priorities/review.json
```

The viewer follows the order in the queue. Unscored pairs still need a
separate look in the report. This order is most useful within a single
method and for comparable span lengths. Use the [offline results](results.html)
to see how two orders performed with a fixed budget of idealized edits.
The study does not estimate the time required for a real correction.

## Inspect hard cases on the archived scans

Read the [data conditions](https://dl.ash2txt.org/LICENSE.txt) and obtain
the [archive](../REPRODUCE.md#archived-skeletons) first. Open each case
separately and stop the local server with Ctrl+C before the next command.

```sh
python tools/replay.py --archive work/fiber-skeletons.zip --cube s5_06494_01994_03994_512 --span 128 --record 658 --compare
python tools/replay.py --archive work/fiber-skeletons.zip --cube s5_07994_01994_05494_512 --span 128 --record 498 --compare
```

**End 1** is the endpoint on the original tree. Tree 658 is a successful
ranking. End 1 scores −6.50 and End 2 scores −19.18. Tree 498 is a
failure. The wrong End 2 scores −3.00 against −4.86 for End 1. Both
pass the study's fixed −6 threshold. Remove `--compare` to inspect the
reference for the correct endpoint. The agreement rule withholds a
suggestion on both examples. In tree 658 even the original misses the
cutoff. In tree 498 both endpoints look good to the combined score.

Now deliberately remove the original option. **Neither endpoint is on
the starting annotation** in the next two examples.

```sh
python tools/replay.py --archive work/fiber-skeletons.zip --cube s1_00497_01497_03997_256 --span 64 --record 40 --compare --neither
python tools/replay.py --archive work/fiber-skeletons.zip --cube s1_00497_01497_03997_256 --span 64 --record 98 --compare --neither
```

Tree 40 gives no recommendation. Both scores fall below the cutoff. On
tree 98 the viewer suggests inspecting End 2 first (−2.02 versus −7.76).
That suggestion points to another annotation even though registration
and the model agree. Remove both flags to see the original path. Look
along the span for the point where you would add a control.

For the largest error in the 128-voxel experiment run

```sh
python tools/replay.py --archive work/fiber-skeletons.zip --cube s5_06494_01994_03994_512 --span 128 --record 1321
```

The mean error for that trace was 11.13 voxels. A simulated exact center
control brought it down to 1.91. Try your own correction before revealing
the reference. To see all high-error cases from one block, replace
`--record 1321` with `--rank tail`. Ranking by error recomputes the scores
on local CT. Allow time for a pass over each eligible span in the block.
You can [build an offline case explorer](../REPRODUCE.md#regenerate-the-figures)
to find other examples, including low-error cases where an extra click
made the path worse.
