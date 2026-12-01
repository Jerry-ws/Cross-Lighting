"""DINOv2 nearest-neighbour anomaly baseline for MVTec AD 2.

This follows AnomalyDINO's official core choices: DINOv2 ViT-S/14 last-layer
patch tokens, resize the smaller edge to a 14-multiple (518 in this run), L2-normalized cosine distance,
and the mean of the largest 1% patch distances as image score. To keep a full
three-category run tractable without FAISS on Windows, a fixed train-only
reservoir memory is used instead of storing every normal patch. No public-test
label or mask affects the memory, threshold, or hyperparameters.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("TORCH_HOME", str(ROOT / "weights/torchhub"))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter

from run_patchcore import DATA, DEVICE, condition, metrics, paths, public_records, seed_all

MEAN = torch.tensor([.485, .456, .406]).view(3, 1, 1)
STD = torch.tensor([.229, .224, .225]).view(3, 1, 1)


def target_hw(path, smaller_edge=448, patch=14):
    with Image.open(path) as image:
        width, height = image.size
    scale = smaller_edge / min(height, width)
    height, width = int(round(height * scale)), int(round(width * scale))
    return height - height % patch, width - width % patch


def load_image(path, hw):
    height, width = hw
    with Image.open(path) as image:
        arr = np.asarray(image.convert("RGB").resize((width, height), Image.Resampling.BICUBIC),
                         dtype=np.float32) / 255
    x = torch.from_numpy(arr).permute(2, 0, 1)
    return (x - MEAN) / STD


def load_mask(path, hw):
    height, width = hw
    with Image.open(path) as image:
        return np.asarray(image.convert("L").resize((width, height), Image.Resampling.NEAREST)) > 0


class DinoExtractor:
    def __init__(self, repo):
        self.model = torch.hub.load(str(repo), "dinov2_vits14", source="local",
                                    pretrained=True).to(DEVICE).eval()

    @torch.inference_mode()
    def extract(self, image_paths, hw, batch=4):
        for start in range(0, len(image_paths), batch):
            selected = image_paths[start:start + batch]
            images = torch.stack([load_image(p, hw) for p in selected]).to(DEVICE)
            tokens = self.model.get_intermediate_layers(images, n=1)[0]
            yield selected, F.normalize(tokens.float(), dim=-1)


def build_memory(extractor, image_paths, hw, per_image, bank_size, seed):
    rng = np.random.default_rng(seed)
    candidates = []
    start = time.perf_counter()
    for _, tokens in extractor.extract(image_paths, hw):
        for image_tokens in tokens:
            ids = rng.choice(len(image_tokens), min(per_image, len(image_tokens)), replace=False)
            candidates.append(image_tokens[ids].half().cpu())
    candidates = torch.cat(candidates)
    ids = rng.choice(len(candidates), min(bank_size, len(candidates)), replace=False)
    memory = F.normalize(candidates[ids].float().to(DEVICE), dim=1)
    return memory, len(candidates), time.perf_counter() - start


@torch.inference_mode()
def score_tokens(tokens, memory, grid, hw):
    batch, n, dim = tokens.shape
    flat = tokens.reshape(-1, dim)
    distances = []
    for chunk in flat.split(4096):
        best_similarity = torch.full((len(chunk),), -1., device=DEVICE)
        for bank_chunk in memory.split(4096):
            best_similarity = torch.maximum(best_similarity, (chunk @ bank_chunk.T).max(1).values)
        distances.append((1 - best_similarity).clamp(0, 2))
    distances = torch.cat(distances).reshape(batch, n)
    top = max(1, int(n * .01))
    image_scores = distances.topk(top, dim=1).values.mean(1).cpu().numpy()
    low = distances.reshape(batch, 1, *grid)
    maps = F.interpolate(low, hw, mode="bilinear", align_corners=False)[:, 0].cpu().numpy().astype(np.float32)
    return maps, image_scores


def infer(extractor, image_paths, memory, hw):
    grid = (hw[0] // 14, hw[1] // 14)
    maps, scores = [], []
    start = time.perf_counter()
    for _, tokens in extractor.extract(image_paths, hw):
        a, s = score_tokens(tokens, memory, grid, hw)
        maps.extend(a)
        scores.extend(s)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return np.asarray(maps), np.asarray(scores), (time.perf_counter() - start) / len(image_paths)


def run(args):
    seed_all(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    extractor = DinoExtractor(args.repo)
    rows, predictions, costs = [], [], []
    for category in args.categories:
        train = paths(category, "train")
        validation = paths(category, "validation")
        public = public_records(category)
        public_paths = [r[0] for r in public]
        labels = np.asarray([r[1] for r in public])
        hw = target_hw(train[0], args.resolution)
        masks = np.asarray([load_mask(mask, hw) if mask else np.zeros(hw, dtype=bool)
                            for _, _, mask in public])
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        memory, candidates, fit_seconds = build_memory(extractor, train, hw,
            args.candidates_per_image, args.bank_size, args.seed)
        torch.save({"memory": memory.half().cpu(), "category": category, "hw": hw,
                    "seed": args.seed, "model": "dinov2_vits14"},
                   args.out / f"{category}_memory.pt")
        validation_maps, validation_scores, val_time = infer(extractor, validation, memory, hw)
        threshold = float(np.quantile(validation_scores, .95))
        public_maps, public_scores, test_time = infer(extractor, public_paths, memory, hw)
        np.savez_compressed(args.out / f"{category}_public_maps.npz",
                            maps=public_maps.astype(np.float16), scores=public_scores)
        groups = {"all": np.arange(len(public)),
                  "regular": np.flatnonzero([condition(p) == "regular" for p in public_paths]),
                  "changed": np.flatnonzero([condition(p) != "regular" for p in public_paths])}
        groups.update({name: np.flatnonzero([condition(p) == name for p in public_paths])
                       for name in sorted(set(map(condition, public_paths)))})
        for sigma in args.sigmas:
            evaluated_maps = (public_maps if sigma == 0 else
                              np.stack([gaussian_filter(x, sigma=sigma) for x in public_maps]))
            for group, ids in groups.items():
                rows.append({"category": category,
                             "method": f"dinov2_vits14_reservoir_sigma{sigma:g}",
                             "sigma": sigma, "group": group, "height": hw[0], "width": hw[1],
                             "threshold_val95": threshold,
                             **metrics(evaluated_maps[ids], masks[ids], labels[ids], threshold,
                                       public_scores[ids])})
        predictions.extend({"category": category, "path": str(p.relative_to(DATA)),
                            "object_id": p.stem.split("_", 1)[0], "condition": condition(p),
                            "label_bad": int(y), "score": float(score),
                            "threshold_val95": threshold, "pred_bad": int(score > threshold)}
                           for p, y, score in zip(public_paths, labels, public_scores))
        costs.append({"category": category, "height": hw[0], "width": hw[1],
                      "bank_size": len(memory), "candidate_patches": candidates,
                      "fit_seconds": fit_seconds, "val_seconds_per_image": val_time,
                      "test_seconds_per_image": test_time,
                      "peak_cuda_gb": float(torch.cuda.max_memory_allocated()/1e9)
                      if DEVICE == "cuda" else 0})
        pd.DataFrame(rows).to_csv(args.out / "metrics.csv", index=False)
        pd.DataFrame(predictions).to_csv(args.out / "scores.csv", index=False)
        pd.DataFrame(costs).to_csv(args.out / "costs.csv", index=False)
        recent = [r for r in rows if r["category"] == category and r["sigma"] == args.sigmas[0]]
        print(category, {r["group"]: round(r["image_auroc"], 3) for r in recent
                         if r["group"] in ("regular", "changed")}, flush=True)
    (args.out / "config.json").write_text(json.dumps({**vars(args), "repo": str(args.repo),
        "out": str(args.out), "device": DEVICE}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--categories", nargs="+", default=["can", "sheet_metal", "vial"])
    parser.add_argument("--repo", type=Path,
        default=ROOT / "weights/torchhub/hub/facebookresearch_dinov2_main")
    parser.add_argument("--resolution", type=int, default=518)
    parser.add_argument("--candidates-per-image", type=int, default=64)
    parser.add_argument("--bank-size", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sigmas", nargs="+", type=float, default=[0, 2, 4])
    parser.add_argument("--out", type=Path, default=ROOT / "results/dino")
    run(parser.parse_args())
