"""Separate few-target-normal adaptation experiment on MVTec AD 2.

One public-test *normal object ID* per category is reserved for adaptation.
All its lighting variants are removed from evaluation. No anomalous image or
mask is read by the adapter. This is a different, explicitly non-blind setting
from run_patchcore.py's direct generalization protocol.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_patchcore import (ROOT, DATA, DEVICE, Extractor, anomaly_map, condition,
    image_features, metrics, paths, public_records, read_mask, seed_all, _hw)


class AffineAdapter(nn.Module):
    def __init__(self, bank):
        super().__init__()
        self.register_buffer("mu", bank.mean(0))
        self.register_buffer("sd", bank.std(0).clamp_min(1e-3))
        self.log_scale = nn.Parameter(torch.zeros(bank.shape[1], device=DEVICE))
        self.bias = nn.Parameter(torch.zeros(bank.shape[1], device=DEVICE))

    def forward(self, x):
        return self.mu + self.sd * ((x - self.mu) / self.sd * self.log_scale.exp() + self.bias)

    def penalty(self):
        return self.log_scale.square().mean() + self.bias.square().mean()


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -grad


def mmd_rbf(x, y, bandwidth):
    dxx = torch.cdist(x, x).square()
    dyy = torch.cdist(y, y).square()
    dxy = torch.cdist(x, y).square()
    return sum((torch.exp(-dxx / (bandwidth * scale)).mean() +
                torch.exp(-dyy / (bandwidth * scale)).mean() -
                2 * torch.exp(-dxy / (bandwidth * scale)).mean())
               for scale in (.5, 1., 2.)) / 3


def train_adapter(bank, target, method, steps, seed):
    seed_all(seed)
    adapter = AffineAdapter(bank).to(DEVICE)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=2e-3)
    if method == "dann":
        discriminator = nn.Sequential(nn.Linear(bank.shape[1], 64), nn.ReLU(),
                                      nn.Linear(64, 1)).to(DEVICE)
        optimizer = torch.optim.AdamW(list(adapter.parameters()) +
                                      list(discriminator.parameters()), lr=1e-3)
    else:
        discriminator = None
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        sample = torch.cat([bank[:128], target[:128]])
        dist = torch.pdist(sample).square()
        bandwidth = dist.median().clamp_min(1e-5)
    start = time.perf_counter()
    for _ in range(steps):
        xs = bank[torch.as_tensor(rng.integers(len(bank), size=128), device=DEVICE)]
        xt = target[torch.as_tensor(rng.integers(len(target), size=128), device=DEVICE)]
        fs, ft = adapter(xs), adapter(xt)
        if method == "mmd":
            domain_loss = mmd_rbf(fs, ft, bandwidth)
        else:
            pred_s = discriminator(GradReverse.apply(fs)).squeeze(1)
            pred_t = discriminator(GradReverse.apply(ft)).squeeze(1)
            domain_loss = .5 * (F.binary_cross_entropy_with_logits(pred_s, torch.ones_like(pred_s)) +
                                  F.binary_cross_entropy_with_logits(pred_t, torch.zeros_like(pred_t)))
        loss = domain_loss + 10 * adapter.penalty()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return adapter.eval(), time.perf_counter() - start


@torch.inference_mode()
def extract_all(extractor, ps, size):
    parts = []
    for _, z in image_features(extractor, ps, "raw", None, size, batch=6):
        parts.extend(z.detach())
    return torch.stack(parts)


@torch.inference_mode()
def score_maps(features, bank, size, adapter=None):
    if adapter is not None:
        bank = adapter(bank)
    maps = []
    for batch in features.split(4):
        z = adapter(batch) if adapter is not None else batch
        maps.extend(anomaly_map(z, bank, size, unit=False))
    return np.asarray(maps, dtype=np.float32)


def run(args):
    seed_all(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    extractor = Extractor(args.weights, args.size, seed=args.seed)
    rows, costs, predictions = [], [], []
    for cat in args.categories:
        checkpoint = torch.load(args.banks / f"{cat}_raw_bank.pt", map_location="cpu", weights_only=True)
        size = tuple(checkpoint["size"]) if not isinstance(checkpoint["size"], int) else checkpoint["size"]
        bank = checkpoint["bank"].float().to(DEVICE)
        public = public_records(cat)
        good_ids = sorted({p.stem.split("_", 1)[0] for p, y, _ in public if y == 0})
        adaptation_id = good_ids[args.adaptation_id_index]
        adapt_paths = [p for p, y, _ in public if y == 0 and
                       p.stem.split("_", 1)[0] == adaptation_id and condition(p) != "regular"]
        evaluation = [(p, y, m) for p, y, m in public if
                      not (y == 0 and p.stem.split("_", 1)[0] == adaptation_id)]
        pp = [r[0] for r in evaluation]
        labels = np.asarray([r[1] for r in evaluation])
        masks = np.asarray([read_mask(m, size) if m else
                            np.zeros(_hw(size), dtype=bool) for _, _, m in evaluation])
        val_paths = paths(cat, "validation")
        train_start = time.perf_counter()
        adapt_features = extract_all(extractor, adapt_paths, size)
        val_features = extract_all(extractor, val_paths, size)
        test_features = extract_all(extractor, pp, size)
        extract_seconds = time.perf_counter() - train_start
        rng = np.random.default_rng(args.seed)
        target_flat = adapt_features.reshape(-1, adapt_features.shape[-1])
        pick = rng.choice(len(target_flat), min(4096, len(target_flat)), replace=False)
        target_patches = target_flat[pick]
        adapters = {"mmd": train_adapter(bank, target_patches, "mmd", args.steps, args.seed),
                    "dann": train_adapter(bank, target_patches, "dann", args.steps, args.seed)}
        for method in ("raw_subset", "few_normal_memory", "mmd", "dann"):
            start = time.perf_counter()
            adapter = adapters[method][0] if method in adapters else None
            method_bank = bank
            if method == "few_normal_memory":
                extra = target_patches[rng.choice(len(target_patches), 256, replace=False)]
                method_bank = torch.cat([bank, extra], dim=0)
            val_maps = score_maps(val_features, method_bank, size, adapter)
            threshold = float(np.quantile(val_maps.reshape(len(val_paths), -1).max(1), .95))
            test_maps = score_maps(test_features, method_bank, size, adapter)
            np.savez_compressed(args.out / f"{cat}_{method}_maps.npz", maps=test_maps)
            groups = {"regular": np.flatnonzero([condition(p) == "regular" for p in pp]),
                      "changed": np.flatnonzero([condition(p) != "regular" for p in pp])}
            for group, ids in groups.items():
                rows.append({"category": cat, "method": method, "group": group,
                             "n_target_normal_images": len(adapt_paths),
                             "adaptation_object_id": adaptation_id,
                             "threshold_val95": threshold,
                             **metrics(test_maps[ids], masks[ids], labels[ids], threshold)})
            predictions.extend({"category": cat, "method": method, "path": str(p.relative_to(DATA)),
                                "object_id": p.stem.split("_", 1)[0], "condition": condition(p),
                                "label_bad": int(y), "score": float(a.max()),
                                "pred_bad": int(a.max() > threshold)}
                               for p, y, a in zip(pp, labels, test_maps))
            costs.append({"category": cat, "method": method, "adapt_images": len(adapt_paths),
                          "adapt_train_seconds": adapters[method][1] if method in adapters else 0,
                          "feature_extraction_seconds": extract_seconds,
                          "evaluation_seconds": time.perf_counter() - start,
                          "height": _hw(size)[0], "width": _hw(size)[1],
                          "bank_size": len(method_bank)})
            pd.DataFrame(rows).to_csv(args.out / "metrics.csv", index=False)
            pd.DataFrame(predictions).to_csv(args.out / "scores.csv", index=False)
            pd.DataFrame(costs).to_csv(args.out / "costs.csv", index=False)
            print(cat, method, {g: round(rows[-2+i]["image_auroc"], 3)
                                for i, g in enumerate(groups)}, flush=True)
        for method, (adapter, _) in adapters.items():
            torch.save(adapter.state_dict(), args.out / f"{cat}_{method}_adapter.pt")
    (args.out / "config.json").write_text(json.dumps({**vars(args), "weights": str(args.weights),
        "banks": str(args.banks), "out": str(args.out), "device": DEVICE}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--categories", nargs="+", default=["can", "sheet_metal", "vial"])
    p.add_argument("--weights", type=Path, default=ROOT / "weights/wide_resnet50_2_imagenet1k_v2.pth")
    p.add_argument("--banks", type=Path, default=ROOT / "results/patchcore")
    p.add_argument("--out", type=Path, default=ROOT / "results/few_normal_adapt_new")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--adaptation-id-index", type=int, default=0)
    run(p.parse_args())
