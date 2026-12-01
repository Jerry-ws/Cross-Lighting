"""RoDA-inspired robust Sinkhorn adaptation for the PatchCore feature space.

This is deliberately not labelled as a full RoDA reproduction.  It tests the
paper's relevant core idea under a transparent protocol: a deterministic 20%
set of *unlabelled* target object IDs is reserved for adaptation, all lighting
views of an ID stay together, high-distance target patches are trimmed, and a
small target-only diagonal affine adapter is fitted with entropic Sinkhorn
assignments to source-normal patches.  The reserved IDs are removed from the
held-out evaluation.  Raw and adapted models are compared on exactly the same
held-out images.  Labels and masks are used only after adaptation for metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_patchcore import (ROOT, DATA, DEVICE, Extractor, anomaly_map, condition,
    image_features, metrics, paths, public_records, read_mask, seed_all)


class TargetAffine(nn.Module):
    """Restricted target-only diagonal affine map, initialized as identity."""
    def __init__(self, bank: torch.Tensor):
        super().__init__()
        self.register_buffer("mu", bank.mean(0))
        self.register_buffer("sd", bank.std(0).clamp_min(1e-3))
        self.log_scale = nn.Parameter(torch.zeros(bank.shape[1], device=bank.device))
        self.bias = nn.Parameter(torch.zeros(bank.shape[1], device=bank.device))

    def forward(self, x):
        z = (x - self.mu) / self.sd
        return self.mu + self.sd * (z * self.log_scale.exp() + self.bias)

    def identity_penalty(self):
        return self.log_scale.square().mean() + self.bias.square().mean()


def stable_id_fraction(object_id: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{object_id}".encode()).digest()
    return int.from_bytes(digest[:8], "little") / 2**64


def choose_adapt_ids(records, fraction: float, seed: int):
    """Select IDs without reading labels; guarantee a non-empty proper subset."""
    ids = sorted({p.stem.split("_", 1)[0] for p, _, _ in records})
    ranked = sorted(ids, key=lambda x: stable_id_fraction(x, seed))
    n = min(len(ids) - 1, max(1, int(round(len(ids) * fraction))))
    return set(ranked[:n])


@torch.inference_mode()
def extract(extractor, image_paths, size, batch=4):
    chunks = []
    for _, z in image_features(extractor, image_paths, "raw", None, size, batch=batch):
        chunks.extend(z.cpu())
    return torch.stack(chunks)


def sinkhorn_plan(cost, epsilon=.07, iterations=20):
    """Balanced entropic OT plan; cost rows are target and columns source."""
    log_k = -cost / epsilon
    log_a = torch.full((cost.shape[0],), -np.log(cost.shape[0]), device=cost.device)
    log_b = torch.full((cost.shape[1],), -np.log(cost.shape[1]), device=cost.device)
    u = torch.zeros_like(log_a)
    v = torch.zeros_like(log_b)
    for _ in range(iterations):
        u = log_a - torch.logsumexp(log_k + v[None], dim=1)
        v = log_b - torch.logsumexp(log_k + u[:, None], dim=0)
    return torch.exp(log_k + u[:, None] + v[None])


def fit_adapter(bank, target, args):
    rng = np.random.default_rng(args.seed)
    bank = bank.to(DEVICE).float()
    target = target.to(DEVICE).float()
    # Robust trimming is fixed in advance and based only on distance to source
    # normal memory, never on target labels or masks.
    with torch.no_grad():
        raw_scores = []
        for part in target.split(512):
            raw_scores.append(torch.cdist(part[None], bank[None])[0].min(1).values)
        raw_scores = torch.cat(raw_scores)
        cutoff = torch.quantile(raw_scores, args.keep_fraction)
        kept = target[raw_scores <= cutoff]
    adapter = TargetAffine(bank).to(DEVICE)
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr)
    start = time.perf_counter()
    trace = []
    for step in range(args.steps):
        ti = torch.as_tensor(rng.integers(len(kept), size=args.ot_batch), device=DEVICE)
        si = torch.as_tensor(rng.integers(len(bank), size=args.ot_batch), device=DEVICE)
        xt, xs = kept[ti], bank[si]
        zt = F.normalize(adapter(xt), dim=1)
        zs = F.normalize(xs, dim=1)
        cost = 1 - zt @ zs.T
        with torch.no_grad():
            plan = sinkhorn_plan(cost.detach(), args.epsilon, args.sinkhorn_iters)
            bary = F.normalize((plan / plan.sum(1, keepdim=True).clamp_min(1e-12)) @ zs, dim=1)
        align = (1 - (zt * bary).sum(1)).mean()
        loss = align + args.identity_weight * adapter.identity_penalty()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        if step in (0, args.steps - 1):
            trace.append({"step": step, "loss": float(loss.detach()),
                          "alignment": float(align.detach())})
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return adapter.eval(), {"seconds": time.perf_counter() - start,
                            "n_target_patches": len(target), "n_kept_patches": len(kept),
                            "trim_cutoff": float(cutoff), "trace": trace}


@torch.inference_mode()
def score_maps(features, bank, size, adapter=None):
    bank = bank.to(DEVICE).float()
    maps = []
    for batch in features.split(2):
        z = batch.to(DEVICE)
        if adapter is not None:
            z = adapter(z)
        maps.extend(anomaly_map(z, bank, size, unit=False))
    return np.asarray(maps, dtype=np.float32)


def run(args):
    seed_all(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, score_rows, costs, manifests = [], [], [], []
    extractor = Extractor(args.weights, args.height, seed=args.seed)
    for cat in args.categories:
        ckpt = torch.load(args.banks / f"{cat}_raw_bank.pt", map_location="cpu", weights_only=True)
        size = tuple(ckpt["size"]) if not isinstance(ckpt["size"], int) else ckpt["size"]
        bank = ckpt["bank"].float().to(DEVICE)
        public = public_records(cat)
        adapt_ids = choose_adapt_ids(public, args.adapt_fraction, args.seed)
        adapt_paths = [p for p, _, _ in public if p.stem.split("_", 1)[0] in adapt_ids]
        heldout = [(p, y, m) for p, y, m in public if p.stem.split("_", 1)[0] not in adapt_ids]
        eval_paths = [r[0] for r in heldout]
        labels = np.asarray([r[1] for r in heldout])
        masks = np.asarray([read_mask(m, size) if m else np.zeros(size, dtype=bool)
                            for _, _, m in heldout])
        start = time.perf_counter()
        adapt_f = extract(extractor, adapt_paths, size)
        eval_f = extract(extractor, eval_paths, size)
        val_paths = paths(cat, "validation")
        val_f = extract(extractor, val_paths, size)
        extraction_seconds = time.perf_counter() - start
        flat = adapt_f.reshape(-1, adapt_f.shape[-1])
        rng = np.random.default_rng(args.seed)
        chosen = rng.choice(len(flat), min(args.max_target_patches, len(flat)), replace=False)
        adapter, info = fit_adapter(bank, flat[chosen], args)
        raw_val = score_maps(val_f, bank, size)
        threshold = float(np.quantile(raw_val.reshape(len(val_paths), -1).max(1), .95))
        for method, fitted in (("heldout_no_adapt", None), ("robust_sinkhorn", adapter)):
            start = time.perf_counter()
            maps = score_maps(eval_f, bank, size, fitted)
            image_scores = maps.reshape(len(maps), -1).max(1)
            np.savez_compressed(args.out / f"{cat}_{method}_maps.npz",
                                maps=maps.astype(np.float16), scores=image_scores)
            groups = {"regular": np.flatnonzero([condition(p) == "regular" for p in eval_paths]),
                      "changed": np.flatnonzero([condition(p) != "regular" for p in eval_paths])}
            for group, ids in groups.items():
                rows.append({"category": cat, "method": method, "group": group,
                             "adapt_fraction": args.adapt_fraction,
                             "n_adapt_ids": len(adapt_ids), "n_adapt_images": len(adapt_paths),
                             "threshold_source_val95": threshold,
                             **metrics(maps[ids], masks[ids], labels[ids], threshold,
                                       image_scores[ids])})
            score_rows.extend({"category": cat, "method": method,
                               "path": str(p.relative_to(DATA)),
                               "object_id": p.stem.split("_", 1)[0],
                               "condition": condition(p), "label_bad": int(y),
                               "score": float(s), "pred_bad": int(s > threshold)}
                              for p, y, s in zip(eval_paths, labels, image_scores))
            costs.append({"category": cat, "method": method,
                          "height": size[0], "width": size[1],
                          "feature_extraction_seconds": extraction_seconds,
                          "adapt_train_seconds": info["seconds"] if fitted is not None else 0,
                          "evaluation_seconds": time.perf_counter() - start,
                          "peak_cuda_gb": float(torch.cuda.max_memory_allocated()/1e9)
                          if torch.cuda.is_available() else 0})
        manifests.append({"category": cat, "adapt_ids": sorted(adapt_ids),
                          "adapt_paths": [str(p.relative_to(DATA)) for p in adapt_paths],
                          "heldout_ids": sorted({p.stem.split('_', 1)[0] for p in eval_paths}),
                          "adapter_diagnostics": info})
        torch.save(adapter.state_dict(), args.out / f"{cat}_target_adapter.pt")
        pd.DataFrame(rows).to_csv(args.out / "metrics.csv", index=False)
        pd.DataFrame(score_rows).to_csv(args.out / "scores.csv", index=False)
        pd.DataFrame(costs).to_csv(args.out / "costs.csv", index=False)
        (args.out / "split_manifest.json").write_text(json.dumps(manifests, indent=2), encoding="utf-8")
        current = [r for r in rows if r["category"] == cat and r["group"] == "changed"]
        print(cat, {r["method"]: round(r["image_auroc"], 4) for r in current}, flush=True)
    config = {**vars(args), "out": str(args.out), "weights": str(args.weights),
              "banks": str(args.banks), "device": DEVICE,
              "claim": "RoDA-inspired robust Sinkhorn core; not full RoDA reproduction"}
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--categories", nargs="+", default=["can", "sheet_metal", "vial"])
    p.add_argument("--weights", type=Path, default=ROOT / "weights/wide_resnet50_2_imagenet1k_v2.pth")
    p.add_argument("--banks", type=Path, default=ROOT / "results/patchcore")
    p.add_argument("--out", type=Path, default=ROOT / "results/robust_sinkhorn_h512")
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--adapt-fraction", type=float, default=.2)
    p.add_argument("--keep-fraction", type=float, default=.8)
    p.add_argument("--max-target-patches", type=int, default=4096)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--ot-batch", type=int, default=128)
    p.add_argument("--epsilon", type=float, default=.07)
    p.add_argument("--sinkhorn-iters", type=int, default=20)
    p.add_argument("--identity-weight", type=float, default=10.)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=42)
    run(p.parse_args())
