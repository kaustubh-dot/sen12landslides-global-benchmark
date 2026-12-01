# Experimental protocol

The principal experiment compares 25 new U-TAE variants with a matched control. A separate numerical study contains `stabilized16` and `stabilized8`. Original study identifiers are retained in the result CSVs so the two studies cannot be silently combined.

## Inputs and split

Every model receives fifteen chronologically sorted Sentinel-2 observations, ten optical channels, and the existing static DEM, at 128 × 128 pixels. The official harmonized split has 3,192 training, 798 validation, and 998 test patches. All thirteen inventories occur in each split. The models receive no dates, event metadata, region identifiers, scene-classification labels, or target-derived inputs.

The DEM is checked for equality across dates. Spatial flips and 90-degree rotations are applied jointly to images and masks. Training sample order and augmentation are keyed by `(seed, epoch, sample_index)`, independently of model parameter initialization and worker count. Normalization comes from the pinned upstream task files.

## Matched optimization

Paired seeds are 42, 123, and 777. Compatible tensors are copied from an untrained same-seed control, and new tensors retain their declared initialization. No benchmark checkpoint initializes a variant.

The shared settings are physical batch 16, accumulation one, AdamW learning rate 0.001 and weight decay 0.01, mixed FP16, gradient clipping at 1.0, and no scheduler. Weighted BCE uses positive weight five. Dice has weight 0.5 and smoothing one; the combined loss gives each term weight 0.5. Loss reductions execute in FP32 for every configuration.

Training stops at 75 epochs or validation-IoU early stopping with patience 20 and minimum improvement 0.0001. The highest-validation-IoU checkpoint is evaluated. Numerical failures remain failed outcomes; a successful stabilized trial is never inserted into an original failed cohort.

## Held-out inference

The recorded evaluation froze all completed validation-selected checkpoint hashes before held-out inference. Every checkpoint receives the same 998 ordered test patches, with FP32 inference, batch four, TF32 disabled, and no augmentation. A pixel is positive only when its probability exceeds 0.5.

IoU, F1, precision, and recall use pooled confusion counts. AP and AUROC use the corresponding population of pixel probabilities, without averaging batch-level ranking metrics. Regional confusion counts and support reconcile exactly to their global totals. Equal-inventory macro scores first average the thirteen inventory scores within a seed.

Report means and sample standard deviations (`ddof=1`) across completed seeds. Paired differences match each variant to the control at the same seed. The incomplete original eight-head result uses only seeds 42 and 123 and the corresponding two control seeds.

## Computation and timing

Forward arithmetic uses input `[1,15,11,128,128]` and two FLOPs per multiply-accumulate. It counts major convolution, linear, and attention matrix products. It excludes normalization, nonlinearities, softmax, interpolation, elementwise aggregation, memory movement, backward, and optimizer work.

The historical upstream U-TAE executed redundant dummy encoder passes and counted 92.240 GFLOPs. The shared optimized control removes these passes and counts 47.414 GFLOPs. The optimization preserves the current mapping and parameter gradients and is shared across the architecture comparison.

Synthetic inference timing uses one RTX 4000 Ada GPU, untrained weights, FP32, batch one, TF32 disabled, ten warmups, and fifty timed iterations. Allocated memory is PyTorch allocation, not reserved or whole-device memory. These timings exclude loading and transfers and do not establish training speedups.

## Scope and future work

The complete cohort contains 27 three-seed configurations and one two-seed descriptive configuration. There are 84 planned trials and 83 successful checkpoint evaluations. `training_outcomes.csv` preserves the original FP16 attention failure.

All inventories are represented in training. Seed variation does not estimate uncertainty across unseen geography. The selected follow-up candidates were identified after examining the comparison, including test outcomes. A future hybrid therefore needs a fresh confirmatory holdout.

The hybrid will combine `early_partial` encoder operators with the post-pooling `context_attention` block. It has no measured accuracy or latency. A four-cell comparison should retrain the control, partial-only, attention-only, and combined models under one predeclared precision policy and budget.
