# Landslide detection and prediction using multimodal fusion

B.Tech. project code, results, and report. The completed experiments address landslide detection using Sentinel-2 optical time series and a digital elevation model (DEM) from Sen12Landslides. The broader project includes multimodal fusion and future-event prediction; radar-inclusive fusion and forecasting remain to be evaluated.

Author: Kaustubh Rajesh Upadhya, S20240030379

Mentor: Dr Sumanta Chandra Mishra Sharma

[IEEE project report](paper/report.pdf) · [Experimental protocol](docs/protocol.md) · [Reproduction guide](docs/reproducibility.md) · [Complete results](results/architecture_study/accuracy_cost_comparison.csv)

## Research progression

The project began with landslide detection and prediction using multimodal fusion. Our search for a suitable dataset led to Sen12Landslides, which provides optical imagery, radar observations, terrain, and annotations. We started with the harmonized Sentinel-2 + DEM detection task and compared ConvGRU, U-ConvLSTM, 3D U-Net, and U-TAE. U-TAE's results motivated the controlled architecture study reported here.

The current models use early optical-terrain fusion: the DEM is concatenated with the ten optical bands at each date. The same inputs are used across variants, so the comparison measures architecture effects rather than an isolated modality contribution. The next architecture will combine the partial encoder and spatial bottleneck attention before extending the study to broader fusion and a separately defined prediction task.

## Main findings

We tested 25 new architecture variants against a freshly trained U-TAE control, followed by two separately identified stabilized attention configurations. The combined study has 28 configurations and 84 planned trials. There are 83 evaluated checkpoints; the original eight-head model failed numerically at seed 777 and retains a two-seed descriptive result.

| Configuration | Test IoU (%) | AP (%) | Counted GFLOPs | Synthetic latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| Matched U-TAE control | 47.447 ± 0.847 | 69.006 | 47.414 | 11.929 |
| Spatial attention (`context_attention`) | 48.105 ± 0.879 | 69.735 | 47.514 | 12.016 |
| 3 × 3 spatial context (`context_dw3`) | 47.997 ± 0.441 | 69.941 | 47.423 | 11.927 |
| Partial encoder (`early_partial`) | 47.780 ± 0.531 | 69.764 | 24.953 | 10.913 |

IoU values are mean ± sample standard deviation across seeds 42, 123, and 777. AP is the three-seed mean. The partial encoder reduces counted forward arithmetic by 47.4% and synthetic inference latency by 8.5%. Timing uses one RTX 4000 Ada GPU, FP32, batch one, ten warmups, and 50 timed iterations; it excludes data loading and transfers.

![Accuracy against computation and measured latency](docs/accuracy_cost.png)

The spatial attention model has the highest mean pooled and equal-inventory IoU. The 3 × 3 context model has the highest AP. Improvements vary by seed and inventory. All inventories occur in training, so these results do not demonstrate generalization to unseen geography.

## Data and experiment

The harmonized optical detection split contains 4,988 patches from 13 inventories: 3,192 training, 798 validation, and 998 test patches. Inputs have 15 observations, ten Sentinel-2 bands, and one repeated static DEM channel at 128 × 128 pixels on a resampled 10 m grid. The optical-terrain models do not receive acquisition dates, event metadata, or scene-classification labels.

All architecture trials use fresh same-seed initialization, physical batch 16, AdamW with learning rate 0.001 and weight decay 0.01, weighted BCE plus Dice, a 75-epoch ceiling, and validation-IoU early stopping. Checkpoints are selected by validation IoU. Held-out metrics use FP32, batch four, TF32 disabled, and probability strictly greater than 0.5. Pooled and regional results retain the failed trial and separate the supplemental configurations.

## Repository layout

| Path | Contents |
| --- | --- |
| `utae_variants/` | All 28 tested configurations, deterministic data adapter, fresh-run training, evaluation, and profiling |
| `configs/experiment.json` | Common model, optimization, and input settings |
| `results/architecture_study/` | Per-seed and regional metrics, paired comparisons, cost measurements, checkpoint hashes, and training outcomes |
| `results/historical/` | Original four-model benchmark and separately labeled continuation results |
| `results/dataset/` | Dataset integrity, split counts, and inventory support |
| `results/validation_curves/` | Retained epoch CSVs for the control and three principal candidates |
| `results/qualitative_examples/` | Three fixed visual examples and exact confusion counts |
| `paper/` | IEEE PDF, editable LaTeX, vector figures, table fragments, and plotting source |
| `scripts/` | Pinned upstream setup, selective data download, and result validation |
| `tests/` | Architecture, numerical, initialization, and loss checks |

## Reproduce the paper tables and figures

The numerical checks use Python's standard library and need neither a GPU nor the satellite dataset:

```bash
python3 scripts/validate_results.py
```

To regenerate the figures and tables:

```bash
python3 -m pip install numpy pandas matplotlib pillow
python3 paper/build_assets.py
```

Compile `paper/report.tex` with IEEEtran using pdfLaTeX, `latexmk -pdf`, or Tectonic. The six generated table fragments and nine vector figures are included, so compiling the paper does not require Python or raw data.

## Train and evaluate

Use Python 3.12. Install a PyTorch build appropriate for the available GPU, then install the remaining dependencies. `requirements-lock.txt` records the complete original CUDA 12.4 environment; `requirements.txt` lists the direct dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/setup_upstream.py
python scripts/download_data.py
python -m unittest discover -s tests -v
python -m utae_variants.train --variant context_attention --seed 42
python -m utae_variants.profile --variant early_partial
```

Training writes a new directory under `runs/` and refuses to overwrite an existing run. The publication runner supports fresh comparisons. It does not resume the archived multi-host production queues or claim bitwise replay of their optimizer trajectories.

Evaluate an existing validation-selected checkpoint explicitly:

```bash
python -m utae_variants.evaluate \
  --variant context_attention \
  --checkpoint runs/context_attention/seed_42/epoch_072.ckpt \
  --split test \
  --output runs/context_attention/seed_42/test_metrics.json
```

Replace the checkpoint filename with the best checkpoint recorded in that run's `outcome.json`. Original trained weights and complete satellite arrays are not distributed here. Checkpoint hashes and original validation-selected epochs are retained for traceability. See the [reproduction guide](docs/reproducibility.md) for the distinction between recomputing tables and rerunning training.

## Next experiment

The next goal is to combine the partial-convolution encoder with spatial attention after temporal pooling and immediately before the decoder. The hybrid remains untrained and is not registered as a completed configuration. The report specifies a matched four-cell experiment comparing the control, each individual change, and their combination.

## Sources and citation

The dataset and upstream baselines are from [Sen12Landslides](https://github.com/PaulH97/Sen12Landslides), pinned to commit `590a726d804e9db6b967d0f34e41bbfd8400a1c0`. The dataset is described by [Höhn et al., Scientific Data, 2025](https://doi.org/10.1038/s41597-025-06167-2). U-TAE and L-TAE originate in the work of [Garnot and Landrieu](https://arxiv.org/abs/2107.07933). The partial-convolution experiment is informed by [FasterNet](https://arxiv.org/abs/2303.03667). Full references are in the paper.

[CITATION.cff](CITATION.cff) provides citation metadata for this repository. [NOTICE](NOTICE) records upstream and data attribution.
