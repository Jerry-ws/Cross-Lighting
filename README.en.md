# MVTec AD 2 — Industrial anomaly detection under lighting shifts

[繁體中文](README.md)

A detector trained only on normal images under the original lighting can mistake reflections for defects or miss subtle defects under another light. This study measures image ranking, localization, false alarms, and misses for Can, Sheet Metal, and Vial. Preserving aspect ratio and effective resolution makes the clearest difference, while Can remains a failure case.

Across the three categories, the aspect-preserving PatchCore-style baseline raises image AUROC from 0.654 to 0.797; this comparison also increases feature-bank capacity, which is separated in the ablation below. The [Sheet Metal operating-point study](docs/sheet_metal.en.md) addresses a more practical question: its fused model reaches 0.958 AUROC yet flags 20% of changed-light normal images at the fixed threshold. Five-shot calibration reduces mean false alarms to 10% across grouped resamples, at 15% misses, and degrades further on completely unseen lighting. These are different public-data protocols, not production performance.

## Method

```mermaid
flowchart LR
    A[Original-light train/good] --> B[PatchCore-style normal bank]
    A --> C[Frozen DINOv2 normal bank]
    D[validation/good] --> E[Normal-score calibration and threshold]
    B --> F[Anomaly score and map]
    C --> F
    E --> F
    F --> G[Changed-light test_public evaluation]
```

- **PatchCore-style:** a frozen WideResNet-50-2 builds a finite normal feature bank; nearest-neighbor distance yields anomaly scores. This single-backbone, finite-coreset implementation is not the official ensemble.
- **Input geometry:** the square baseline resizes everything to `512×512`. The aspect version fixes height at 512 while retaining width: about `512×1120` for Can, `512×2048` for Sheet Metal, and `512×384` for Vial.
- **DINOv2 and fusion:** a second frozen ViT-S/14 branch scores patches. Both scores and maps are calibrated using only `validation/good` and then combined at fixed 0.5/0.5 weights. Public defect labels do not select per-category fusion weights.
- **Data access:** `train/good` builds the normal bank; `validation/good` sets normal thresholds. Public defect labels and masks are read at evaluation. All lighting captures of one object or scene ID stay grouped.

For each test patch embedding $z$, PatchCore-style scoring takes its nearest normal-bank distance $a(z)=\min_{m\in M}\lVert z-m\rVert_2$. Scores are bilinearly upsampled and Gaussian-smoothed with $\sigma=2$. For fusion, each branch is calibrated on normal validation pixels: $\hat a=\operatorname{clip}((a-q_{50})/(q_{99.5}-q_{50}),0,5)$, with denominator floored at $10^{-8}$. The two calibrated maps are averaged equally. Image scores receive separate validation calibration before equal averaging. DINOv2 maps use $\sigma=4$ smoothing before fusion. Public defect labels do not set these weights.

## Data

This study uses only three of the eight [MVTec AD 2](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2) categories. The [data audit](results/data_audit.json) records:

| Category | Normal train | Normal validation | Public defect images / scenes | Public normal images / objects |
|---|---:|---:|---:|---:|
| Can | 412 | 46 | 90 / 15 | 72 / 12 |
| Sheet Metal | 137 | 19 | 90 / 15 | 24 / 4 |
| Vial | 291 | 41 | 105 / 15 | 35 / 5 |

## Changed-light results

Values are equal-weight category macros. AU-PRO is computed on each method's resized grid using the same procedure. False alarms and misses use thresholds set on normal validation images. See the [method summary](results/summary/final_method_macro.csv) and [category results](results/summary/final_method_by_category.csv).

Image AUROC measures normal-versus-defect image ranking independently of one alarm threshold. AU-PRO@5% FPR measures region overlap for pixel localization over a specified false-positive-rate range. False-alarm and miss rates use a fixed threshold selected on normal validation data and change when that threshold moves.

| Method | Image AUROC ↑ | AU-PRO@5% FPR ↑ | False alarms ↓ | Misses ↓ |
|---|---:|---:|---:|---:|
| Square PatchCore-style 512 | 0.654 | 0.263 | **13.9%** | 63.0% |
| Train-only exposure augmentation | 0.694 | 0.294 | 24.4% | 46.7% |
| Aspect-preserving PatchCore-style h512 | 0.797 | 0.387 | 27.2% | 39.6% |
| Frozen DINOv2, sigma=4 | 0.758 | 0.408 | 25.6% | 41.8% |
| Normal-calibrated equal fusion | **0.798** | **0.472** | 23.9% | **38.5%** |

![Square versus aspect-preserving input](docs/img/direct_generalization_comparison.png)

From square to the best aspect version, image AUROC rises by 0.143. An object-ID clustered bootstrap gives a 95% interval of **[+0.044, +0.251]** in the [paired results](results/summary/paired_bootstrap_square_vs_aspect.csv). This comparison changes more than resizing: at the same 1,024-bank / 16-candidates-per-image capacity, aspect preservation raises AUROC `0.654 → 0.727` and AU-PRO `0.263 → 0.387`; increasing the bank to 2,048 and candidates to 32 brings AUROC to 0.797. See the [capacity ablation](results/summary/capacity_aspect_ablation_macro.csv).

| Category | Square image AUROC | Aspect image AUROC | Aspect AU-PRO |
|---|---:|---:|---:|
| Can | 0.512 | **0.557** | 0.114 |
| Sheet Metal | 0.740 | **0.887** | 0.350 |
| Vial | 0.709 | **0.946** | 0.698 |

Small Can defects compete with print texture and reflections. Its 0.557 image AUROC is a weak result. Equal fusion raises Sheet Metal and Vial to 0.905 and 0.959, but lowers Can to **0.530**. The paired macro AUROC difference from aspect PatchCore is only `+0.001 [-0.028, +0.032]`; fusion mainly changes localization and alarm tradeoffs, without strong evidence of a ranking gain. See the [fusion paired results](results/summary/paired_bootstrap_aspect_vs_fusion.csv).

At the fixed threshold, the equal image-score fusion has these category-level results. Can's false alarms and Vial's misses matter more than the macro alone suggests.

| Category | Image AUROC | False alarms | Misses | Public normal objects |
|---|---:|---:|---:|---:|
| Can | 0.530 | 46.7% | 44.0% | 12 |
| Sheet Metal | 0.905 | 25.0% | 16.0% | 4 |
| Vial | 0.959 | 0% | 55.6% | 5 |

![Cross-method results](docs/img/final_cross_method_comparison.png)

### Alarm threshold versus AUROC

Keeping aspect PatchCore's scores fixed but changing the threshold from the validation 95th percentile to the validation maximum reduces changed-light false alarms from `27.2% → 14.4%` and raises misses from `39.6% → 50.0%`. Image AUROC stays 0.797. The [operating-point table](results/patchcore/operating_points_macro.csv) records both choices.

The later [Sheet Metal study](docs/sheet_metal.en.md) uses the **maximum of the fused pixel map** as its image alarm score, whereas the table above uses image-score fusion. It separately tests the fixed threshold, limited defect-label calibration, and held-out lighting conditions. The two fusion scores are different operating points.

### Target-normal adaptation

In a separate grouped split, one target normal object ID per category and all its lighting captures are reserved for adaptation and removed from evaluation. On the paired held-out set, no adaptation yields image AUROC 0.803 and 25.8% false alarms; target-normal memory yields 0.794 and 16.1%, with worse ranking and more misses. Restricted affine MMD and DANN adapters are nearly identical to no adaptation. In another 20%-object-ID unlabeled-target split, robust Sinkhorn changes false alarms from `25.0% → 19.3%` but misses from `43.8% → 46.9%`. These split-specific results are paired only with their own no-adaptation controls, not directly subtracted from the full-public table. See the [target-normal summary](results/adaptation/few_normal_macro.csv) and [Sinkhorn split manifest](results/adaptation/robust_sinkhorn_split_manifest.json).

## Reproduce

Obtain Can, Sheet Metal, and Vial from the official site, retaining filenames under `data/<category>/train/good/`, `validation/good/`, `test_public/good/`, `test_public/bad/`, and `test_public/ground_truth/bad/`. The completed runs used Windows, Python 3.12, and an RTX 4090; install a PyTorch build suitable for your hardware.

The PatchCore script expects `weights/wide_resnet50_2_imagenet1k_v2.pth`, containing the `state_dict` for [TorchVision `Wide_ResNet50_2_Weights.IMAGENET1K_V2`](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.wide_resnet50_2.html). The DINO script expects the [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) source at `weights/torchhub/hub/facebookresearch_dinov2_main/`; `torch.hub.load(..., pretrained=True)` uses the publisher's ViT-S/14 weights and caches them under `weights/torchhub/`. Neither is redistributed. Initial weight retrieval needs network access; compare versions with the saved [run configuration](results/dino/config.json).

```bash
python -m pip install -r requirements.txt
python scripts/audit_data.py
python scripts/run_patchcore.py --variants raw --size 512 --preserve-aspect --bank-size 2048 --candidates-per-image 32 --out results/patchcore_new
python scripts/run_anomalydino.py --out results/dino_new
python scripts/run_normalized_fusion.py --pc-dir results/patchcore_new --dino-dir results/dino_new --out results/fusion_new
python scripts/paired_bootstrap.py
python -m unittest discover -s tests
```

`run_normalized_fusion.py` reads the trained banks and full anomaly maps from both branches. The published `results/` contains metrics and configuration only, **not enough to rerun fusion alone**. Generate both full branch outputs first, then point `--pc-dir` and `--dino-dir` to them. Dataset images, banks, and maps are excluded due to size and data terms. Saved local environment metadata lists Python 3.12.9, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, NumPy 2.5.5, and anomalib 2.7.1; `requirements.txt` is not a lockfile.

`paired_bootstrap.py` can recompute the reported paired intervals directly from the four published per-image `scores.csv` files. `run_few_normal_adapt.py` and `run_robust_sinkhorn.py` document the adaptation experiments; rerunning them still requires the dataset and PatchCore bank.

To check the published tables, Sheet Metal confusion counts, and grouped splits without images or weights:

```bash
python scripts/verify_published_results.py
python -m unittest discover -s tests
```

## Limits and source

All scores use `test_public`, which was inspected during method development. Official private evaluation requires a complete eight-category submission; this study has no private score. Resized-grid AU-PRO is not identical to the official full-resolution private metric. Sheet Metal has only four public normal objects, making its false-alarm estimate unstable. Can remains unsolved; there was no production deployment. The [MVTec dataset page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2) states CC BY-NC-SA 4.0 terms and disallows unlicensed commercial use. Images are not redistributed here.

Estimated sequential inference for Sheet Metal is 0.226 seconds per image with about 2.81 GB peak CUDA memory. This excludes camera acquisition, transfer, and sorting. Deployment would require more independent normal objects for threshold calibration, an untouched evaluation set, and line-rate and error-cost measurements. See the [compute records](results/fusion/costs.csv).

## Related projects and license

[Cross-Machine](https://github.com/Jerry-ws/Cross-Machine) evaluates unseen machines; [Cross-Bearing](https://github.com/Jerry-ws/Cross-Bearing) evaluates new physical bearings. Original code is released under the [MIT License](LICENSE). MVTec AD 2 images remain under CC BY-NC-SA 4.0; MIT does not cover the source images.
