# Provenance and permissions

The real-data experiment used **PHerc0332, scan 20251211183505**, distributed by the Vesuvius Challenge. The CT, annotations, reference fits, official software and Atlas checkpoint come from the resources below. The contribution here is a postprocessor, mesh export and review workflow, and the paired measurements. No new neural network was trained for this correction.

## Published inputs

| Source | Role |
|---|---|
| [Vesuvius Challenge data formats](https://scrollprize.org/data) and [data terms](https://dl.ash2txt.org/LICENSE.txt) | Data access, terms and coordinate conventions |
| [Oxford spiral dataset](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/README.md) | Scan identity, the axis, annotation sets and history of the fits |
| [FR20 reproduction notes](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/fr20/README.md) | Main two starting fits and published scores |
| [WC21 files](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/wc21/) | Earlier two starting fits for a sensitivity check |
| [Winding surface model v2](https://huggingface.co/scrollprize/winding_surface_model_v2/tree/00375ee93f5c7dfdfb1274057b82720e3c5ca010) | Atlas checkpoint with 25,000 steps, loaded in evaluation mode |
| [ScrollPrize Villa](https://github.com/ScrollPrize/villa/tree/728f25be9a086c530cfaed82836b3da0036dc1db) | Source of the Atlas implementation and shared model components |
| [Reference evaluation directory](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/eval/) | Scoring code and published promotion driver |

The working CT is the masked L2 array in the Vesuvius Challenge open-data bucket. The sample spacing is four times the 2.399 µm scan pitch. The [reader](delivery/restart_store.py) checks array metadata, records hashes and distinguishes missing chunks from failed reads. The source path in [the catalog](bench/controls.py) and the working coordinate order matter. No full scan download is required.

We credit the Vesuvius Challenge organizers, the annotation and scanning teams, and the authors of the released fits, model and software. For background on the EduceLab-Scrolls dataset, see [Parsons, Parker, Chapman, Hayashida and Seales (2023), *EduceLab-Scrolls*](https://doi.org/10.48550/arXiv.2304.02084). The scan and fit identifiers above specify the Oxford inputs actually evaluated here.

## Checks and adaptations

The [checkpoint reader](delivery/ox_checkpoint.py) verifies both published files by SHA-256. The [model loader](delivery/ox_model.py) keeps the parameter header and model storage while omitting the large serialized training manifest. It uses tensor-only loading and checks the model-state digest, axis and coordinate frame. [The historical reader](delivery/ox_wc.py) uses independent WC21 file and state pins.

The [source installer](delivery/ox_data.py) verifies the frozen archive and its member inventory before setting up imports. The [Atlas adapter](delivery/phasor_source.py) checks the model and source files, uses population z-scores in place of the native preprocessing helper and loads the released EMA weights. The shared model files are identified by [Git object IDs](winding-reference.json). The band estimator consumes byte band probabilities. It uses no hand-traced line, held fiber or scored graph patch to estimate a shift. The starting fit and the upstream predictor already encode information from their own training and fitting processes.

Baseline and candidate use the same reference scoring functions. [The gate wrapper](delivery/ox_gate.py) runs the verified upstream script after redirecting workstation paths to the local cache. A postprocessed fit is identified by its initial state plus the separate correction. No replacement official checkpoint is created.

## Distribution

The scripts share some support modules with the earlier CT Fiber Trace studies. The commands in [REPRODUCE.md](REPRODUCE.md) and [EXPERIMENTS.md](EXPERIMENTS.md) define the supported paths for this release. The earlier cell-study manifest is preserved as a hash reference because it was an input to the Oxford plans.

The [MIT license](LICENSE) covers the original code in this contribution. The synthetic viewer image was produced with [the example generator](gaps/sheet_center.py) and the geometric phantom. The tables contain aggregate results only. External assets are not relicensed by this project. Check the providers' terms before retrieving or sharing material.

Real review pages include CT imagery. Detailed result directories include scan-space locations and per-annotation measurements. Keep them in a private workspace, separate from any public fork. The public source manifest [SOURCES.json](SOURCES.json) covers the files needed for the notebook's working copy. [CHECKSUMS.sha256](CHECKSUMS.sha256) covers the distribution except for the checksum file itself.
