# Sheet center refinement for CT Fiber Trace

**Move a fitted papyrus surface closer to the material and inspect exactly what changed.** Starting from a spiral fit and an Atlas band probability, this tool estimates a small radial correction. It exports the original and adjusted surfaces as matched tifxyz grids, plus an offline viewer with textures and XY cuts. The original fit stays intact.

[Open the tutorial in Colab](https://colab.research.google.com/github/SYHDSGwater/ct-fiber-trace/blob/main/reconnect/SheetCenter.ipynb) · [Results and limitations](RESULTS.md) · [Reproduce the study](REPRODUCE.md) · [Use a different fit](METHOD.md#use-a-different-fit)

On PHerc0332, mean distance to the hand traces fell from **4.95 to 3.84 working voxels** on the two FR20 fits. The starting fit determines which sheet and which mesh cell to compare at each of 152,139 points. Each distance is capped at 24 voxels. The mean fell on all 51 lines in each seed. The earlier WC21 fits gave a similar result on the same annotations.

The method preserves the order of the fitted layers. **It cannot fix an incorrect winding assignment.** The angular score has more large steps after the change. Inspect difficult areas before reusing a surface. No ink or text recovery is claimed.

![Synthetic roll with two synchronized surface textures and an XY cut](media/synthetic.png)

*Simulated example with a noisy signal and a deliberately missing region. The image shows the estimated center. Real scan comparisons are generated locally from the public sources below.*

## Try it without scan data

Use Python 3.11–3.13 in an isolated environment. From this directory, run the following commands. Choose a new output directory for each result.

```bash
python -m pip install -r requirements.txt
python -m gaps.sheet_center demo demo-output
```

Open `demo-output/review.html` in a browser. Switch A and B on and off to see where each mesh cuts the scan. Change the slice to inspect neighboring tissue. The synthetic mean error should decrease from about 2.54 to 0.59 voxels. [The notebook](SheetCenter.ipynb) walks through the same exercise.

## Try the Oxford scan

Read the [data terms](https://dl.ash2txt.org/LICENSE.txt), [FR20 notes](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/fr20/README.md) and [Atlas v2 model card](https://huggingface.co/scrollprize/winding_surface_model_v2) first. Use a fresh Linux environment with PyTorch and a CUDA GPU for the band example. The flag `--fetch` permits downloads of third-party source, weights and scan regions. The program checks the pinned code and model files before loading them.

```bash
python -m pip install -r requirements-oxford.txt
python -m delivery.ox_workflow strip-output --cache sheet-cache --fetch --contacts
python -m delivery.ox_inspect strip-output/sheet.npz sheet-cache/ct strip-checks --fetch
```

Open `strip-output/review/review.html` for the matched textures. Open `strip-checks/warnings.html` for areas that get darker, become brighter or have weak CT between the two placements. The exported pair is under `strip-output/surfaces/`. The output coordinates already use full-resolution units.

The default strip samples the central 256 working voxels in height. A cold run on an A100 took 14 minutes 12 seconds with a 6.63 GB input cache while other experiments shared the host. Allow at least 10 GB of disk for the example. For a CPU alternative add `--channel intensity` and choose another destination. This uses a weaker CT-only signal on the same initial fit. The full experiment and resource estimates are in [REPRODUCE.md](REPRODUCE.md).

## Reading the evidence

![Paired changes in mean capped distance to the original hand traces](media/physical.svg)

The band method also raised the official quarter-winding rate by 4.01 percentage points and satisfied patch area by 0.74 points. On 22 held fibers, the rate assigned to the wrong turn was unchanged. The change in physical distance to these fibers was inconclusive. The 51 lines were reused for several comparisons, and WC21 uses the same scan. [The detailed results](RESULTS.md) include the failed primary experiment, every control, the precision fix, the jump counts and the A100 repeat.

Run `python check_release.py` to verify the file list and the main aggregate claims without downloading CT.

The upstream [promotion script](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/eval/promote.py) returned `PROMOTE (geometry route)` in our local runs. The script tests a technical criterion. Project adoption and prize decisions belong to the organizers.

## Integration and scope

- [Fit a dense band volume](gaps/sheet_center.py) or [stream tiles](gaps/leaf_band.py). The estimator runs on a CPU. Supplying the band probabilities is a separate step.
- [Attach the displacement](gaps/leaf_lock.py) to an existing spiral transform. The [method notes](METHOD.md) describe the coordinate convention, bounds and failure cases.
- [Run the paired evaluator](delivery/ox_compare.py) only after creating both full results. It reads the public annotations separately.
- [Review dependencies and provenance](SOURCES.md). These scripts are part of CT Fiber Trace. Run commands from this directory so that Python imports the accompanying modules.

[MIT](LICENSE) applies to the original software here. The repository includes synthetic illustrations and aggregate measurements. Scan data, real meshes, individual scores, third-party software bundles and third-party weights remain with their providers. Keep outputs from real scans private and follow the providers' terms.
