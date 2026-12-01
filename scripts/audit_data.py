"""Audit category counts, repeated lighting conditions, and public masks."""
from pathlib import Path
import json
from collections import Counter, defaultdict
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent / "data"
CATEGORIES = ("can", "sheet_metal", "vial")


def audit():
    output = {}
    for category in CATEGORIES:
        base = ROOT / category
        train = sorted((base / "train/good").glob("*.png"))
        val = sorted((base / "validation/good").glob("*.png"))
        records = {}
        for kind in ("good", "bad"):
            ps = sorted((base / "test_public" / kind).glob("*.png"))
            by_cond = defaultdict(set)
            for p in ps:
                object_id, cond = p.stem.split("_", 1)
                by_cond[cond].add(object_id)
            records[kind] = {"total": len(ps), "conditions": {c: len(ids) for c, ids in by_cond.items()},
                             "paired_ids": all(ids == next(iter(by_cond.values())) for ids in by_cond.values())}
            if kind == "bad":
                missing = [str(p) for p in ps if not
                           (base / "test_public/ground_truth/bad" / f"{p.stem}_mask.png").exists()]
                records[kind]["missing_masks"] = missing
        output[category] = {"train_good": len(train), "validation_good": len(val),
                            "original_size": Image.open(train[0]).size, "public": records,
                            "private_count": len(list((base / "test_private").glob("*.png"))),
                            "private_mixed_count": len(list((base / "test_private_mixed").glob("*.png")))}
    return output


if __name__ == "__main__":
    summary = audit()
    (Path(__file__).resolve().parent.parent / "results/data_audit.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
