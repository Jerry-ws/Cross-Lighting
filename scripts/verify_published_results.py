"""Check published aggregate claims against the small CSV evidence bundle.

This audits saved outputs; it does not retrain models or validate unseen data.
"""

import csv
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
SHEET = ROOT / "results" / "sheet_metal"


def rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close(actual, expected, label, tolerance=1e-8):
    if abs(actual - expected) > tolerance:
        raise AssertionError(f"{label}: {actual} != {expected}")


def ids(value):
    return set(value.split("|"))


def check_three_categories():
    macro = {r["display_method"]: r for r in rows(ROOT / "results/summary/final_method_macro.csv")}
    category = rows(ROOT / "results/summary/final_method_by_category.csv")
    for method, item in macro.items():
        matches = [r for r in category if r["display_method"] == method]
        if {r["category"] for r in matches} != {"can", "sheet_metal", "vial"}:
            raise AssertionError(f"missing category for {method}")
        for metric in ("image_auroc", "au_pro_005", "false_alarm_rate", "miss_rate"):
            close(mean(float(r[metric]) for r in matches), float(item[metric]), f"{method} {metric}")


def check_sheet_metal():
    table = {r["method"]: r for r in rows(SHEET / "final_method_table.csv")}
    champion = table["Frozen PatchCore+DINO champion"]
    counts = rows(SHEET / "selected_confusion_matrices.csv")[0]
    tn, fp, fn, tp = (int(counts[key]) for key in ("tn", "fp", "fn", "tp"))
    if (tn, fp, fn, tp) != (16, 4, 5, 70):
        raise AssertionError("zero-shot confusion counts changed")
    close(fp / (tn + fp), float(champion["fpr"]), "zero-shot FPR")
    close(fn / (fn + tp), float(champion["fnr"]), "zero-shot FNR")
    close(float(champion["image_auroc"]), 0.958, "zero-shot AUROC")

    selected = [r for r in rows(SHEET / "fewshot/fold_metrics.csv")
                if r["shots"] == "5" and r["method"] == "focal_rank"
                and r["selection_objective"] == "val_fpr_le_10_min_fnr"]
    if len(selected) != 12:
        raise AssertionError("expected 12 five-shot folds")
    close(mean(float(r["fpr"]) for r in selected), 0.10, "five-shot FPR")
    close(mean(float(r["fnr"]) for r in selected), 0.15, "five-shot FNR")
    success = sum(float(r["fpr"]) <= .10 + 1e-9 and float(r["fnr"]) <= .10 + 1e-9
                  for r in selected)
    if success != 2:
        raise AssertionError(f"five-shot success count: {success}")
    for split in rows(SHEET / "fewshot/grouped_splits.csv"):
        for prefix in ("bad", "normal"):
            support = ids(split[f"support_{prefix}"])
            validation = ids(split[f"val_{prefix}"])
            test = ids(split[f"test_{prefix}"])
            if support & validation or support & test or validation & test:
                raise AssertionError(f"overlapping {prefix} IDs in few-shot split")


def check_unseen_lighting():
    folder = SHEET / "unseen_lighting"
    protocol = json.loads((folder / "locked_protocol.json").read_text(encoding="utf-8"))
    conditions = set(protocol["conditions"])
    zero = rows(folder / "zero_shot_loco_folds.csv")
    if {r["condition"] for r in zero} != conditions or len(zero) != 5:
        raise AssertionError("zero-shot condition coverage changed")
    if any(int(r["n_normal"]) != 4 or int(r["n_bad"]) != 15 for r in zero):
        raise AssertionError("zero-shot condition counts changed")
    folds = rows(folder / "five_shot_double_holdout_folds.csv")
    splits = rows(folder / "five_shot_split_manifest.csv")
    if len(folds) != 60 or len(splits) != 60:
        raise AssertionError("expected 60 double-holdout folds")
    for metric, expected in (("fpr", .275), ("fnr", .19523809523809524),
                             ("image_auroc", .9571428571428572)):
        close(mean(float(r[metric]) for r in folds), expected, f"unseen-lighting {metric}")
    for split in splits:
        if split["heldout_condition"] in ids(split["train_conditions"]):
            raise AssertionError("held-out lighting used in training")
        for prefix in ("bad", "normal"):
            support = ids(split[f"support_{prefix}"])
            validation = ids(split[f"val_{prefix}"])
            test = ids(split[f"test_{prefix}"])
            if support & validation or support & test or validation & test:
                raise AssertionError(f"overlapping {prefix} IDs in double holdout")


def main():
    check_three_categories()
    check_sheet_metal()
    check_unseen_lighting()
    print("Published tables, confusion counts, and grouped splits verified.")


if __name__ == "__main__":
    main()
