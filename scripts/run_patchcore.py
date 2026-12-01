"""Frozen WideResNet-50-2 PatchCore-style benchmark on MVTec AD 2.

Only train/good builds the memory bank. Validation/good sets the image alarm
threshold. Public test data is read only in evaluation; masks never train or
calibrate the model. The implementation is deliberately labelled PatchCore-
style: single backbone and finite greedy coreset, not the official ensemble.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter, label as connected_components
from sklearn.metrics import average_precision_score, roc_auc_score
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGENET_MEAN = np.array([.485, .456, .406], dtype=np.float32)
IMAGENET_STD = np.array([.229, .224, .225], dtype=np.float32)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def paths(category, split, kind="good"):
    return sorted((DATA / category / split / kind).glob("*.png"))


def _hw(size):
    return (size, size) if isinstance(size, int) else tuple(size)


def read_image(path, size):
    height, width = _hw(size)
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32) / 255


def read_mask(path, size):
    height, width = _hw(size)
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((width, height), Image.Resampling.NEAREST)) > 0


def reference_luma(train_paths, size):
    vals = []
    for p in train_paths:
        rgb = read_image(p, size)
        gray = rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)
        vals.append((float(gray.mean()), float(gray.std())))
    return np.median(np.asarray(vals), axis=0)


def transform(image, variant, reference):
    if variant == "luma":
        gray = image @ np.array([.2126, .7152, .0722], dtype=np.float32)
        mu, sd = float(gray.mean()), max(float(gray.std()), 1e-3)
        ref_mu, ref_sd = reference
        image = np.clip((image - mu) * (ref_sd / sd) + ref_mu, 0, 1)
    return (image - IMAGENET_MEAN) / IMAGENET_STD


class Extractor:
    def __init__(self, weights_path, size, projection_dim=256, seed=42):
        net = wide_resnet50_2(weights=None).to(DEVICE).eval()
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        net.load_state_dict(state)
        self.net = net
        self.activations = {}
        net.layer2.register_forward_hook(lambda m, i, o: self.activations.__setitem__("l2", o))
        net.layer3.register_forward_hook(lambda m, i, o: self.activations.__setitem__("l3", o))
        gen = torch.Generator().manual_seed(seed)
        self.projection = (torch.randn((1536, projection_dim), generator=gen) /
                           projection_dim**.5).to(DEVICE)
        self.size = size

    @torch.inference_mode()
    def get(self, images):
        x = torch.from_numpy(np.stack(images).transpose(0, 3, 1, 2)).float().to(DEVICE)
        self.net(x)
        a = F.avg_pool2d(self.activations["l2"], 3, stride=1, padding=1)
        b = F.avg_pool2d(self.activations["l3"], 3, stride=1, padding=1)
        b = F.interpolate(b, a.shape[-2:], mode="bilinear", align_corners=False)
        z = torch.cat([a, b], dim=1).permute(0, 2, 3, 1).contiguous()
        n, h, w, d = z.shape
        z = (z.reshape(-1, d) @ self.projection).reshape(n, h, w, -1)
        return z


def image_features(extractor, image_paths, variant, ref, size, batch=8):
    for start in range(0, len(image_paths), batch):
        ps = image_paths[start:start + batch]
        ims = [transform(read_image(p, size), variant, ref) for p in ps]
        yield ps, extractor.get(ims)


def coreset(candidates, bank_size, seed):
    """Greedy k-center on a fixed, train-only random candidate subset."""
    x = candidates.float().to(DEVICE)
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(x)))]
    min_d = ((x - x[chosen[0]])**2).sum(1)
    for _ in range(min(bank_size, len(x)) - 1):
        j = int(min_d.argmax().item())
        chosen.append(j)
        min_d = torch.minimum(min_d, ((x - x[j])**2).sum(1))
    return x[chosen].contiguous()


def fit_bank(extractor, ps, variant, ref, size, candidates_per_image, bank_size, seed, unit,
             augment=False):
    rng = np.random.default_rng(seed)
    chunks = []
    start = time.perf_counter()
    for batch_paths, z in image_features(extractor, ps, variant, ref, size):
        views = [z]
        if augment:
            augmented = []
            for p in batch_paths:
                rgb = read_image(p, size)
                gamma = rng.uniform(.65, 1.45)
                gain = rng.uniform(.7, 1.3)
                augmented.append(transform(np.clip(rgb**gamma * gain, 0, 1), "raw", ref))
            views.append(extractor.get(augmented))
        for view in views:
            view = view.reshape(len(view), -1, view.shape[-1])
            for v in view:
                ids = rng.choice(len(v), min(candidates_per_image, len(v)), replace=False)
                chunks.append(v[ids].half().cpu())
    candidates = torch.cat(chunks)
    if unit:
        candidates = F.normalize(candidates.float(), dim=1)
    bank = coreset(candidates, bank_size, seed)
    return bank, time.perf_counter() - start, len(candidates)


@torch.inference_mode()
def anomaly_map(z, bank, size, unit):
    n, h, w, d = z.shape
    patches = z.reshape(-1, d).float()
    if unit:
        patches = F.normalize(patches, dim=1)
    # cdist can over-allocate on GPUs; process at most one feature map per chunk.
    scores = []
    for chunk in patches.split(h * w):
        scores.append(torch.cdist(chunk.unsqueeze(0), bank.unsqueeze(0))[0].min(1).values)
    lo = torch.cat(scores).reshape(n, 1, h, w)
    maps = F.interpolate(lo, _hw(size), mode="bilinear", align_corners=False)
    return np.stack([gaussian_filter(x, sigma=2) for x in maps[:, 0].cpu().numpy()])


def infer(extractor, ps, bank, variant, ref, size, unit):
    maps = []
    start = time.perf_counter()
    for _, z in image_features(extractor, ps, variant, ref, size):
        maps.extend(anomaly_map(z, bank, size, unit))
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return np.asarray(maps, dtype=np.float32), (time.perf_counter() - start) / len(ps)


def condition(path):
    return path.stem.split("_", 1)[1]


def public_records(category):
    out = []
    for kind in ("good", "bad"):
        for p in paths(category, "test_public", kind):
            mask = DATA / category / "test_public" / "ground_truth" / "bad" / f"{p.stem}_mask.png"
            if kind == "bad" and not mask.exists():
                raise FileNotFoundError(mask)
            out.append((p, int(kind == "bad"), mask if kind == "bad" else None))
    return out


def sampled_values(maps, masks, anomalous, max_pixels=2_000_000):
    """Deterministic, label-stratified pixel sample for bounded-memory metrics."""
    counts = [int((m if anomalous else ~m).sum()) for m in masks]
    stride = max(1, int(np.ceil(sum(counts) / max_pixels)))
    values = [a[m if anomalous else ~m].ravel()[::stride]
              for a, m in zip(maps, masks) if (m if anomalous else ~m).any()]
    return np.concatenate(values) if values else np.empty(0, dtype=np.float32)


def au_pro(maps, masks, fpr_limit=.05, steps=100):
    """Pixel-grid AU-PRO using thresholds from normal-pixel quantiles."""
    normal = sampled_values(maps, masks, anomalous=False)
    thresholds = np.quantile(normal, np.linspace(1, 1 - fpr_limit, steps))
    regions = []
    for a, m in zip(maps, masks):
        cc, n = connected_components(m)
        for j in range(1, n + 1):
            regions.append(a[cc == j])
    if not regions:
        return np.nan
    normal.sort()
    fpr = (len(normal) - np.searchsorted(normal, thresholds, side="right")) / len(normal)
    pro = np.asarray([np.mean([(r > t).mean() for r in regions]) for t in thresholds])
    order = np.argsort(fpr)
    return float(np.trapezoid(pro[order], fpr[order]) / fpr_limit)


def metrics(maps, masks, labels, threshold, image_scores=None):
    scores = (maps.reshape(len(maps), -1).max(1) if image_scores is None
              else np.asarray(image_scores))
    labels = np.asarray(labels)
    result = {"n_images": len(labels), "n_bad": int(labels.sum()),
              "image_auroc": float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else np.nan,
              "image_ap": float(average_precision_score(labels, scores)) if labels.sum() else np.nan,
              "false_alarm_rate": float((scores[labels == 0] > threshold).mean()) if (labels == 0).any() else np.nan,
              "miss_rate": float((scores[labels == 1] <= threshold).mean()) if (labels == 1).any() else np.nan}
    normal_pixels = sampled_values(maps, masks, anomalous=False)
    anomalous_pixels = sampled_values(maps, masks, anomalous=True)
    if len(anomalous_pixels) and len(normal_pixels):
        yy = np.r_[np.zeros(len(normal_pixels), dtype=np.uint8),
                   np.ones(len(anomalous_pixels), dtype=np.uint8)]
        ss = np.r_[normal_pixels, anomalous_pixels]
        result["pixel_auroc"] = float(roc_auc_score(yy, ss))
        result["pixel_ap"] = float(average_precision_score(yy, ss))
        result["au_pro_005"] = au_pro(maps, masks, .05)
    else:
        result["pixel_auroc"] = result["pixel_ap"] = result["au_pro_005"] = np.nan
    return result


def run(args):
    seed_all(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    extractor = Extractor(args.weights, args.size, seed=args.seed)
    all_scores, all_metrics, costs = [], [], []
    for cat in args.categories:
        train = paths(cat, "train")
        val = paths(cat, "validation")
        public = public_records(cat)
        input_size = args.size
        if args.preserve_aspect:
            with Image.open(train[0]) as sample:
                source_width, source_height = sample.size
            target_width = int(round((args.size * source_width / source_height) / 32) * 32)
            input_size = (args.size, max(32, target_width))
        pp = [r[0] for r in public]
        labels = np.asarray([r[1] for r in public])
        masks = np.asarray([read_mask(r[2], input_size) if r[2] else
                            np.zeros(_hw(input_size), dtype=bool) for r in public])
        ref = reference_luma(train, input_size)
        for variant in args.variants:
            unit = variant == "unit"
            preprocess = "luma" if variant == "luma" else "raw"
            bank, fit_seconds, n_candidates = fit_bank(extractor, train, preprocess, ref,
                input_size, args.candidates_per_image, args.bank_size, args.seed, unit,
                augment=variant == "aug")
            torch.save({"bank": bank.cpu(), "category": cat, "variant": variant,
                        "size": input_size, "reference_luma": ref.tolist(), "seed": args.seed},
                       args.out / f"{cat}_{variant}_bank.pt")
            val_maps, val_sec = infer(extractor, val, bank, preprocess, ref, input_size, unit)
            threshold = float(np.quantile(val_maps.reshape(len(val), -1).max(1), .95))
            test_maps, test_sec = infer(extractor, pp, bank, preprocess, ref, input_size, unit)
            np.savez_compressed(args.out / f"{cat}_{variant}_public_maps.npz", maps=test_maps)
            groups = {"all": np.arange(len(public)),
                      "regular": np.flatnonzero([condition(p) == "regular" for p in pp]),
                      "changed": np.flatnonzero([condition(p) != "regular" for p in pp])}
            groups.update({c: np.flatnonzero([condition(p) == c for p in pp])
                           for c in sorted(set(map(condition, pp)))})
            for group, ids in groups.items():
                row = {"category": cat, "variant": variant, "group": group,
                       "threshold_val95": threshold,
                       **metrics(test_maps[ids], masks[ids], labels[ids], threshold)}
                all_metrics.append(row)
            all_scores.extend({"category": cat, "variant": variant,
                               "path": str(p.relative_to(DATA)), "condition": condition(p),
                               "object_id": p.stem.split("_", 1)[0], "label_bad": int(y),
                               "score": float(a.max()), "threshold_val95": threshold,
                               "pred_bad": int(a.max() > threshold)}
                              for p, y, a in zip(pp, labels, test_maps))
            costs.append({"category": cat, "variant": variant,
                          "height": _hw(input_size)[0], "width": _hw(input_size)[1],
                          "bank_size": len(bank), "n_candidates": n_candidates,
                          "fit_seconds": fit_seconds, "val_seconds_per_image": val_sec,
                          "test_seconds_per_image": test_sec,
                          "peak_cuda_gb": float(torch.cuda.max_memory_allocated()/1e9) if DEVICE == "cuda" else 0})
            pd.DataFrame(all_metrics).to_csv(args.out / "metrics.csv", index=False)
            pd.DataFrame(all_scores).to_csv(args.out / "scores.csv", index=False)
            pd.DataFrame(costs).to_csv(args.out / "costs.csv", index=False)
            print(cat, variant, {k: round(all_metrics[-len(groups)+i]["image_auroc"], 3)
                                  for i, k in enumerate(groups)}, flush=True)
    (args.out / "config.json").write_text(json.dumps({**vars(args), "out": str(args.out),
        "weights": str(args.weights), "device": DEVICE}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--categories", nargs="+", default=["can", "sheet_metal", "vial"])
    p.add_argument("--variants", nargs="+", default=["raw", "luma", "unit"])
    p.add_argument("--weights", type=Path, default=ROOT / "weights" / "wide_resnet50_2_imagenet1k_v2.pth")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--preserve-aspect", action="store_true",
                   help="Use --size as height and round the original-aspect width to a multiple of 32")
    p.add_argument("--candidates-per-image", type=int, default=16)
    p.add_argument("--bank-size", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "patchcore_512")
    run(p.parse_args())
