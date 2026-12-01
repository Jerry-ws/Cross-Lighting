"""Object-ID clustered bootstrap for paired image-AUROC comparisons.

All lighting captures of one object ID are resampled together.  This measures
public-test sampling uncertainty, not untouched-test validity.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def arrays(frame, category):
    f = frame[(frame.category == category) & (frame.condition != "regular")]
    out = {}
    for label in (0, 1):
        subset = f[f.label_bad == label]
        ids = sorted(subset.object_id.unique())
        conditions = sorted(subset.condition.unique())
        scores = np.stack([subset[subset.object_id == i].set_index("condition")
                           .loc[conditions, "score"].to_numpy() for i in ids])
        out[label] = scores
    return out


def auc(sample, good_idx, bad_idx):
    good = sample[0][good_idx].ravel()
    bad = sample[1][bad_idx].ravel()
    return roc_auc_score(np.r_[np.zeros(len(good)), np.ones(len(bad))], np.r_[good, bad])


def compare(left, right, left_name, right_name, filename, seed=42):
    rng = np.random.default_rng(seed)
    categories = ("can", "sheet_metal", "vial")
    samples, records = {}, []
    for cat in categories:
        a, b = arrays(left, cat), arrays(right, cat)
        assert a[0].shape == b[0].shape and a[1].shape == b[1].shape
        delta = []
        for _ in range(2000):
            gi = rng.integers(len(a[0]), size=len(a[0]))
            bi = rng.integers(len(a[1]), size=len(a[1]))
            delta.append(auc(b, gi, bi) - auc(a, gi, bi))
        samples[cat] = np.asarray(delta)
        records.append({"category": cat, f"{left_name}_auroc": auc(a, np.arange(len(a[0])), np.arange(len(a[1]))),
                        f"{right_name}_auroc": auc(b, np.arange(len(b[0])), np.arange(len(b[1]))),
                        "delta": float(np.mean(delta)),
                        "delta_ci_025": float(np.quantile(delta, .025)),
                        "delta_ci_975": float(np.quantile(delta, .975)),
                        "n_good_ids": len(a[0]), "n_bad_ids": len(a[1])})
    macro = np.mean(np.stack([samples[c] for c in categories]), axis=0)
    records.append({"category": "macro",
                    f"{left_name}_auroc": np.mean([r[f"{left_name}_auroc"] for r in records]),
                    f"{right_name}_auroc": np.mean([r[f"{right_name}_auroc"] for r in records]),
                    "delta": float(macro.mean()),
                    "delta_ci_025": float(np.quantile(macro, .025)),
                    "delta_ci_975": float(np.quantile(macro, .975)),
                    "n_good_ids": sum(r["n_good_ids"] for r in records),
                    "n_bad_ids": sum(r["n_bad_ids"] for r in records)})
    out = pd.DataFrame(records)
    out.to_csv(RESULTS / filename, index=False)
    print(filename)
    print(out.round(4).to_string(index=False))


def main():
    square = pd.read_csv(RESULTS / "square/scores.csv")
    square = square[square.variant.eq("raw")]
    aug = pd.read_csv(RESULTS / "aug/scores.csv")
    aspect = pd.read_csv(RESULTS / "patchcore/scores.csv")
    aspect = aspect[aspect.variant.eq("raw")]
    fusion = pd.read_csv(RESULTS / "fusion/scores.csv")
    fusion = fusion[fusion.method.eq("image_score_equal_fusion")]
    compare(square, aug, "square_raw", "exposure_aug", "paired_bootstrap_raw_vs_aug.csv")
    compare(square, aspect, "square_raw", "aspect", "paired_bootstrap_square_vs_aspect.csv")
    compare(aspect, fusion, "aspect", "fusion", "paired_bootstrap_aspect_vs_fusion.csv")


if __name__ == "__main__":
    main()
