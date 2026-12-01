"""Normal-validation calibrated fusion of aspect PatchCore and DINOv2 maps.

The two branches are already trained with source-normal images only.  Their
maps are robustly normalized using source validation/good pixels, resized to a
common aspect-preserving grid, and averaged with a fixed 0.5/0.5 weight.  No
public defect label, mask, or per-category weight selection is used.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from run_patchcore import (ROOT, DATA, DEVICE, Extractor, condition, infer as pc_infer,
                           metrics, paths, public_records, read_mask, seed_all)
from run_anomalydino import DinoExtractor, infer as dino_infer

def resize_maps(maps, hw):
    x = torch.from_numpy(np.asarray(maps, dtype=np.float32))[:, None]
    return F.interpolate(x, hw, mode="bilinear", align_corners=False)[:, 0].numpy()


def calibration(maps):
    flat = maps.reshape(-1)
    stride = max(1, int(np.ceil(len(flat) / 2_000_000)))
    sampled = flat[::stride]
    median, high = np.quantile(sampled, [.5, .995])
    return float(median), float(max(high - median, 1e-8))


def normalize(maps, center, scale):
    return np.clip((maps - center) / scale, 0, 5)


def run(pc_dir: Path, dino_dir: Path, out: Path, pc_weights: Path, dino_repo: Path):
    seed_all(42)
    out.mkdir(parents=True, exist_ok=True)
    pc_extractor = Extractor(pc_weights, 512, seed=42)
    dino_extractor = DinoExtractor(dino_repo)
    rows, scores, costs, calibrations = [], [], [], []
    pc_costs = pd.read_csv(pc_dir / "costs.csv").set_index("category")
    dino_costs = pd.read_csv(dino_dir / "costs.csv").set_index("category")
    for cat in ("can", "sheet_metal", "vial"):
        pc_ckpt = torch.load(pc_dir / f"{cat}_raw_bank.pt", map_location="cpu", weights_only=True)
        pc_hw = tuple(pc_ckpt["size"])
        pc_bank = pc_ckpt["bank"].float().to(DEVICE)
        dino_ckpt = torch.load(dino_dir / f"{cat}_memory.pt", map_location="cpu", weights_only=True)
        dino_hw = tuple(dino_ckpt["hw"])
        dino_memory = F.normalize(dino_ckpt["memory"].float().to(DEVICE), dim=1)
        validation = paths(cat, "validation")

        pc_val, _ = pc_infer(pc_extractor, validation, pc_bank, "raw", None, pc_hw, False)
        pc_val_scores = pc_val.reshape(len(pc_val), -1).max(1)
        dino_val, dino_val_scores, _ = dino_infer(dino_extractor, validation, dino_memory, dino_hw)
        dino_val = np.stack([gaussian_filter(x, sigma=4) for x in dino_val])
        dino_val = resize_maps(dino_val, pc_hw)
        pc_center, pc_scale = calibration(pc_val)
        dino_center, dino_scale = calibration(dino_val)
        pc_val_norm = normalize(pc_val, pc_center, pc_scale)
        dino_val_norm = normalize(dino_val, dino_center, dino_scale)
        equal_val = .5 * pc_val_norm + .5 * dino_val_norm
        max_val = np.maximum(pc_val_norm, dino_val_norm)
        pc_score_center, pc_score_scale = calibration(pc_val_scores)
        dino_score_center, dino_score_scale = calibration(dino_val_scores)
        image_equal_val = .5 * normalize(pc_val_scores, pc_score_center, pc_score_scale) + .5 * normalize(
            dino_val_scores, dino_score_center, dino_score_scale)
        pc_alarm = float(np.quantile(pc_val_scores, .95))
        dino_alarm = float(np.quantile(dino_val_scores, .95))

        pc_public = np.load(pc_dir / f"{cat}_raw_public_maps.npz")["maps"].astype(np.float32)
        dino_archive = np.load(dino_dir / f"{cat}_public_maps.npz")
        dino_public = dino_archive["maps"].astype(np.float32)
        dino_public_scores = dino_archive["scores"].astype(np.float32)
        start = time.perf_counter()
        dino_public = np.stack([gaussian_filter(x, sigma=4) for x in dino_public])
        dino_public = resize_maps(dino_public, pc_hw)
        pc_public_norm = normalize(pc_public, pc_center, pc_scale)
        dino_public_norm = normalize(dino_public, dino_center, dino_scale)
        equal_fused = .5 * pc_public_norm + .5 * dino_public_norm
        max_fused = np.maximum(pc_public_norm, dino_public_norm)
        fusion_seconds_per_image = (time.perf_counter() - start) / len(equal_fused)
        pc_public_scores = pc_public.reshape(len(pc_public), -1).max(1)
        image_equal_scores = .5 * normalize(pc_public_scores, pc_score_center, pc_score_scale) + .5 * normalize(
            dino_public_scores, dino_score_center, dino_score_scale)
        methods = {
            "pixel_map_equal_fusion": (equal_fused, equal_fused.reshape(len(equal_fused), -1).max(1),
                                       float(np.quantile(equal_val.reshape(len(equal_val), -1).max(1), .95))),
            "image_score_equal_fusion": (equal_fused, image_equal_scores,
                                          float(np.quantile(image_equal_val, .95))),
            "pixel_map_max_sensitivity": (max_fused, max_fused.reshape(len(max_fused), -1).max(1),
                                           float(np.quantile(max_val.reshape(len(max_val), -1).max(1), .95))),
            "alarm_or": (equal_fused, np.maximum(pc_public_scores / pc_alarm,
                                                  dino_public_scores / dino_alarm), 1.0),
            "alarm_and": (equal_fused, np.minimum(pc_public_scores / pc_alarm,
                                                   dino_public_scores / dino_alarm), 1.0),
        }
        np.savez_compressed(out / f"{cat}_public_maps.npz",
                            equal_maps=equal_fused.astype(np.float16),
                            max_maps=max_fused.astype(np.float16))

        public = public_records(cat)
        public_paths = [x[0] for x in public]
        labels = np.asarray([x[1] for x in public])
        masks = np.asarray([read_mask(mask, pc_hw) if mask else np.zeros(pc_hw, dtype=bool)
                            for _, _, mask in public])
        groups = {"all": np.arange(len(public)),
                  "regular": np.flatnonzero([condition(p) == "regular" for p in public_paths]),
                  "changed": np.flatnonzero([condition(p) != "regular" for p in public_paths])}
        for method, (method_maps, method_scores, threshold) in methods.items():
            for group, ids in groups.items():
                rows.append({"category": cat, "method": method,
                             "group": group, "height": pc_hw[0], "width": pc_hw[1],
                             "threshold": threshold,
                             **metrics(method_maps[ids], masks[ids], labels[ids], threshold,
                                       method_scores[ids])})
            scores.extend({"category": cat, "method": method,
                           "path": str(p.relative_to(DATA)),
                           "object_id": p.stem.split("_", 1)[0], "condition": condition(p),
                           "label_bad": int(y), "score": float(s),
                           "threshold": threshold, "pred_bad": int(s > threshold)}
                          for p, y, s in zip(public_paths, labels, method_scores))
        estimated = (float(pc_costs.loc[cat, "test_seconds_per_image"]) +
                     float(dino_costs.loc[cat, "test_seconds_per_image"]) +
                     fusion_seconds_per_image)
        costs.append({"category": cat,
                      "estimated_sequential_seconds_per_image": estimated,
                      "fusion_only_seconds_per_image": fusion_seconds_per_image,
                      "pc_seconds_per_image": float(pc_costs.loc[cat, "test_seconds_per_image"]),
                      "dino_seconds_per_image": float(dino_costs.loc[cat, "test_seconds_per_image"]),
                      "peak_cuda_gb_sequential": max(float(pc_costs.loc[cat, "peak_cuda_gb"]),
                                                       float(dino_costs.loc[cat, "peak_cuda_gb"]))})
        calibrations.append({"category": cat, "pc_center": pc_center, "pc_scale": pc_scale,
                             "dino_center": dino_center, "dino_scale": dino_scale,
                             "pc_score_center": pc_score_center, "pc_score_scale": pc_score_scale,
                             "dino_score_center": dino_score_center, "dino_score_scale": dino_score_scale,
                             "pc_alarm_val95": pc_alarm, "dino_alarm_val95": dino_alarm,
                             "weight_pc": .5, "weight_dino": .5, "dino_sigma": 4})
        pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
        pd.DataFrame(scores).to_csv(out / "scores.csv", index=False)
        pd.DataFrame(costs).to_csv(out / "costs.csv", index=False)
        pd.DataFrame(calibrations).to_csv(out / "normal_calibration.csv", index=False)
        changed = [r for r in rows if r["category"] == cat and r["group"] == "changed"]
        print(cat, {r["method"]: round(r["image_auroc"], 4) for r in changed}, flush=True)
    (out / "config.json").write_text(json.dumps({
        "branches": ["aspect PatchCore h512", "DINOv2 ViT-S/14 h518 sigma4"],
        "normalization": "validation/good pixel median and q99.5-minus-median",
        "fusion": "fixed equal weight plus predeclared max sensitivity and OR/AND alarms; no public-label tuning",
        "device": DEVICE}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fuse saved PatchCore and DINOv2 outputs.")
    parser.add_argument("--pc-dir", type=Path, default=ROOT / "results/patchcore")
    parser.add_argument("--dino-dir", type=Path, default=ROOT / "results/dino")
    parser.add_argument("--out", type=Path, default=ROOT / "results/fusion_new")
    parser.add_argument("--pc-weights", type=Path,
                        default=ROOT / "weights/wide_resnet50_2_imagenet1k_v2.pth")
    parser.add_argument("--dino-repo", type=Path,
                        default=ROOT / "weights/torchhub/hub/facebookresearch_dinov2_main")
    args = parser.parse_args()
    run(args.pc_dir, args.dino_dir, args.out, args.pc_weights, args.dino_repo)
