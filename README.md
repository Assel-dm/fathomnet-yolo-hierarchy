# FathomNet · Hierarchical object detection with YOLO11s

This research fork of Ultralytics studies how taxonomic relationships affect detection and the severity of classification errors. The experiments cover FathomNet FGVC 2025 and Megalodon 2024. The detector predicts both boxes and taxonomic categories. The training code includes native training, hierarchical cross-entropy (HXE) and a soft-label classification term.

[Experiment browser](archive/index.html) · [Run and checkpoint index](archive/runs.csv) · [Evaluation index](archive/evaluations.csv) · [Reports and dataset metadata](archive/coverage.md) · [Release files](archive/assets.csv)

Download the HTML browser and open it locally to filter by group, loss and seed. The archive index CSV files use semicolons. The original FGVC metric tables use commas.

## What was saved

| Group | Checkpoint paths | Scope |
|---|---:|---|
| FGVC historical | 22 | Three native and 19 HXE runs, including parameter sweeps and seeds 42–44 |
| FGVC benchmark | 7 | One native model and six soft-label runs on two training trees, seed 42 |
| Megalodon | 3 | Two native checkpoints and one HXE checkpoint |
| FGVC pilot | 1 | Short O50 pipeline test, excluded from the benchmark |

The count refers to saved best checkpoints. The last logged epoch is reported when available. It cannot establish successful completion by itself. A separate Megalodon folder with arguments only is not counted as a fourth model. Validation summaries are linked by the SHA-256 of their checkpoint to avoid confusing experiments with identical folder names. Unlinked scores are left blank.

## FGVC 2025 benchmark

The 79 categories include labels at different taxonomic ranks. The validation split has 3,241 annotated objects. The seven runs use YOLO11s with 640-pixel input, batch size 16 and up to 100 epochs. The six soft-label variants have auxiliary weight 1. O denotes the original taxonomy and A the adapted taxonomy. The targets are mean probabilities assigned to the true class, not accuracy thresholds.

| Target mass | Original tree | Adapted tree |
|---|---|---|
| 20% | O20 · β = 4.982 | A20 · β = 3.213 |
| 50% | O50 · β = 8.257 | A50 · β = 4.849 |
| 70% | O70 · β = 11.2 | A70 · β = 5.957 |

[Measured target distributions](archive/fgvc/targets.csv) · [Original taxonomy](metadata/taxonomy_fathomnet2025.json) · [Adapted taxonomy](baseline_configs/fgvc25/adapted.json) · [Validation IDs](baseline_configs/fgvc25/val_ids.csv)

### Reading the results

- [Detection and model-specific matches](archive/fgvc/detection.csv) includes native AP and metrics on the annotations matched by each model. Match counts differ across models. A model can have high conditional accuracy while finding fewer objects.
- [Seven-model intersection](archive/fgvc/common_7.csv) compares predictions on the same [405 annotations](archive/fgvc/common_7_ids.csv), about 12.5% of validation. This is a selected subset. It does not measure recognition across all validation objects.
- [50% comparison](archive/fgvc/common_50.csv) and [its annotation IDs](archive/fgvc/common_50_ids.csv) provide a separate comparison. Do not mix the denominators between the two intersections.

The diagnostic matching step uses a confidence threshold of 0.25, matching IoU of 0.5 and class-agnostic NMS at IoU 0.7. Native AP is computed independently. AHD@1 measures hierarchical distance at the first prediction. Lower is better for a fixed taxonomy and set of objects. The offline table uses the original-tree AHD@1. The FGVC metric exports also provide adapted distances.

## Installation

The [recorded software environment](archive/fgvc/environment.json) used Python 3.11.2, PyTorch 2.6.0 with CUDA 12.4, and the local Ultralytics fork. Choose compatible PyTorch and torchvision builds for your system. Run the following in the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m fathomnet_yolo.fgvc_campaign --help
```

The editable install makes the local detector changes available to the training commands. Keep the upstream [license](LICENSE), [citation](CITATION.cff) and [Ultralytics project documentation](README.ultralytics.md) with this fork.

## Replaying a campaign

Prepare the labelled dataset separately. The [preparation utility](fathomnet_yolo/data_prepare.py) describes input and split options. Supply the original split and check the recorded validation IDs when replicating the experiment. A new random split changes the comparison.

The FGVC launcher expects a local yolo11s.pt initialization file and prepared/fathomnet/ containing data.yaml, split_manifest.json, the train and validation image lists, images and YOLO labels. Update absolute paths in data.yaml and the split lists for your machine. The two taxonomy files and the native recipe are included in Git.

```bash
python -m fathomnet_yolo.data_prepare --help
python -m fathomnet_yolo.fgvc_campaign check --out runs/fgvc_replay
python -m fathomnet_yolo.fgvc_campaign run --out runs/fgvc_replay --runs native O20 O50 O70 A20 A50 A70
```

The last command starts training. For a smaller trial use the pilot action. Use a fresh output directory for replays because the historical protocol records the original file paths and environment. The seven-model report is generated by [fgvc_report.py](fathomnet_yolo/fgvc_report.py).

The historical [multi-seed launcher](run_multiseed_lambda1.sh) covers the native baseline and HXE with λ = 1 for four α values and three seeds. It first looks for the original reference run, then uses a [portable copy of its parameters](baseline_configs/fgvc25/hxe_multiseed.yaml). The 22 historical runs additionally include exploratory settings. The Megalodon workflow is separate. See [the sweep utility](fathomnet_yolo/run_megalodon_hxe_sweep.py) for its dataset and baseline requirements.

## Restoring the archive

The [GitHub releases](https://github.com/Assel-dm/fathomnet-yolo-hierarchy/releases) use tag `yolo-stage-2026-v1` for this snapshot once published. The large files stay outside Git. Download SHA256SUMS and the ZIP files together. Run `sha256sum -c SHA256SUMS` from the download directory and extract the desired ZIP files into the same empty working directory. Weights and results use their original relative paths. The pilot has its own ZIP.

The bundles include available training histories, portable text configurations, evaluation summaries, prediction scores, plots and HTML reports. Absolute paths in text exports may be shortened. The checkpoint bytes are preserved. Reference files with a machine-specific protocol describe the original experiment. Restore local dataset paths before starting a new run. The raw datasets, full label directories, resume weights and training batch previews remain outside the release. Only load checkpoints you trust.
