# Sheet Metal: ranking and alarm decisions

[繁體中文](sheet_metal.md)

This follow-up analyzes the MVTec AD 2 Sheet Metal `test_public` data. It uses the frozen PatchCore-style and DINOv2 features and normal-data calibration from the three-category study, but takes the **maximum of the equally fused pixel map** as its image alarm score. The main README's 0.905 Sheet Metal AUROC uses a separate image-score fusion. These are different score definitions and should not be subtracted as if they were one method.

## Fixed model and threshold

On the complete changed-light public set, pixel-map fusion reaches **0.958 image AUROC** and **0.468 AU-PRO@5% FPR**. At the threshold selected from original-light normal validation data, it flags 4 of 20 normal images and misses 5 of 75 defect images: **20.0% false alarms** and **6.67% misses**. The 20 normal images come from only **four independent objects**. The [confusion counts](../results/sheet_metal/selected_confusion_matrices.csv) retain the denominators.

![Operating-point tradeoffs](../results/sheet_metal/fewshot_pareto.png)

Moving this model's threshold alone cannot achieve both false-alarm and miss rates of at most 10% on the same public images. That finding uses all public labels as a **retrospective diagnostic**, not as a deployable threshold selection rule.

## Limited-label calibration

The five-shot experiment assigns five defect scenes to support, three to validation, and seven to final test. Every lighting capture of a scene stays in the same partition. Four normal object IDs are split one support, one validation, and two test. All 12 prespecified resamples enter the summary; loss settings and thresholds use validation only.

The map-summary head with focal and ranking loss averages **10.0% false alarms** and **15.0% misses** across the 12 splits. Only **2 of 12** meet both 10% targets. It trades fewer false alarms for more missed defects and does not establish a reliable operating point. These overlapping resamples are not directly comparable to the complete public-set 20.0%/6.67% as independent matched observations. The [method table](../results/sheet_metal/final_method_table.csv), [fold results](../results/sheet_metal/fewshot/fold_metrics.csv), [grouped splits](../results/sheet_metal/fewshot/grouped_splits.csv), and [protocol](../results/sheet_metal/fewshot/protocol.json) provide the evidence.

![Low-false-alarm resampling results](../results/sheet_metal/fewshot_low_fpr_ci.png)

## Lighting held out entirely

A stricter test holds out one lighting condition together with test defect scenes and normal objects. Across five conditions and 12 seeds each, the five-shot head retains **0.957 mean AUROC**, but false alarms rise to **27.5%** and misses to **19.5%**. The 10%/15% result from mixed-light splits therefore does not carry over to unseen lighting. The frozen zero-shot model scores 0.967–0.983 AUROC in each of the five conditions, but each has only four normal images. The [locked protocol](../results/sheet_metal/unseen_lighting/locked_protocol.json), [60 fold results](../results/sheet_metal/unseen_lighting/five_shot_double_holdout_folds.csv), [split manifest](../results/sheet_metal/unseen_lighting/five_shot_split_manifest.csv), and [per-image predictions](../results/sheet_metal/unseen_lighting/five_shot_test_predictions.csv) are published here.

![Errors by held-out lighting](../results/sheet_metal/unseen_lighting/five_shot_double_holdout_by_condition.png)

Each double-holdout fold tests just two normal images, so its false-alarm rate moves in 50-point steps. The 60 folds reuse the same objects; their variation does not represent uncertainty from many independent factory parts.

## Evidence needed before deployment

These are offline public-data results, and the public labels were inspected during research. There is no official private score or production deployment. Estimated sequential Sheet Metal inference takes **0.226 seconds per image** and about **2.81 GB peak CUDA memory**, excluding capture, transfer, and sorting. More independent changed-light normal objects are needed to calibrate the threshold, followed by untouched evaluation of errors and line rate under a locked protocol. The dataset's [CC BY-NC-SA 4.0 terms](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2) also prohibit unlicensed commercial use.

This repository publishes tables, splits, predictions, and plots for auditing. It excludes images, model banks, full anomaly maps, and the local follow-up's third-party dependencies. These files **verify reported results** but do not independently retrain the follow-up model. Run `python scripts/verify_published_results.py` to check the principal counts and grouping rules.
