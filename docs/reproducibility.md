# Reproduction guide

## Recompute the reported results

`python3 scripts/validate_results.py` checks the retained numerical evidence using the standard library. It verifies all 83 successful runs, the one retained failure, regional/global confusion and support totals, pooled and macro seed summaries, checkpoint records, paired differences, reported rankings, and the proposed hybrid's analytic counts. It also reconciles all 4,988 dataset integrity records with the split and inventory tables and checks the historical FP32 metric summaries.

`python3 paper/build_assets.py` rebuilds six LaTeX table fragments and nine figures from the result CSVs and three retained qualitative examples. Install NumPy, pandas, Matplotlib, and Pillow for this step. Vector PDFs are used in the paper; SVG and 300 dpi PNG exports are also produced locally.

The qualitative examples are the first manifest patch in Chimanimani, Hiroshima, and Thrissur. The selected observation is eight and the seed is 42. Selection is independent of model gains. Their encoded probability masks reproduce the stored binary confusion counts exactly at the displayed threshold. RGB panels use the retained display scaling.

Run a LaTeX compiler inside `paper/`:

```bash
cd paper
tectonic report.tex
```

The included figures and tables are sufficient for compilation without the Python environment or dataset.

## Rerun an architecture experiment

Set up the pinned upstream project with `python scripts/setup_upstream.py`, then download the official optical detection subset with `python scripts/download_data.py`. Raw files are stored below `data/data_harmonized/s2/`. The `tasks` symlink points to the pinned task definitions. Setup refuses an unexpected upstream commit or unrecognized local changes.

`configs/experiment.json` specifies the effective model and training settings. `utae_variants/models.py` retains the original 26 architecture definitions. `factory.py` adds explicit names for the two query-prescaled configurations. No future hybrid is exposed as an evaluated architecture.

The publication training interface is a fresh-run runner with the same architecture, loss, optimizer, augmentation, and checkpoint-selection settings. It writes a new output directory and refuses to replace an existing run. The old deployment, remote assignment, and interrupted-run orchestration are excluded from this release. Consequently, a fresh run is a new comparison, not a bitwise reconstruction of an interrupted historical optimizer trajectory.

## Checkpoint provenance and availability

`results/architecture_study/checkpoints.csv` contains the original selected checkpoint epoch, validation IoU, checkpoint SHA-256, and original configuration SHA-256 for all 83 evaluated runs. Original configuration hashes identify the recorded trial files; the compact public configuration is a reorganized interface and does not claim the same file hash.

The original checkpoints and full satellite arrays are not included. Table and figure reproduction works without them. Inference from an original run requires the corresponding trained weights, checked against the recorded SHA-256. The evaluation command accepts the original `net.*` Lightning state layout and the explicit architecture name.

## Historical cohorts

`results/historical/benchmark_summary.csv` is the original mixed-precision four-model table. `final_global_summary.csv` contains matched FP32 evaluations of the original and separately continued checkpoints. U-ConvLSTM required physical batch eight and accumulation two, failed in FP16, and later completed separate BF16 continuations. U-TAE and 3D U-Net continuations forked from saved best checkpoints because original final-state checkpoints were unavailable.

Those cohorts are contextual evidence. They are not substituted for the fresh architecture-study control. Historical whole-device memory and unequal training durations are not used to claim matched architecture speedups.

## Dependencies and attribution

The recorded experiment used Python 3.12, PyTorch 2.6.0 with CUDA 12.4, Lightning 2.6.6, and the package versions in `requirements-lock.txt`. CPU architecture checks use `python -m unittest discover -s tests -v`; they verify all parameter counts, finite forward/backward passes, temporal order behavior, query-prescaling equivalence in FP32, and initialization/loss behavior. GPU precision stability still requires a real GPU pilot.

Upstream source and the satellite dataset are acquired from their original providers. Read their terms at the linked source locations. This repository preserves the dataset and architecture citations in the report and NOTICE.
