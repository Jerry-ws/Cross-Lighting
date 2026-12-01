"""Check grouped object IDs in the published adaptation manifest."""
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class PublishedSplitTest(unittest.TestCase):
    def test_lighting_conditions_stay_with_adapt_objects(self):
        splits = json.loads((ROOT / "results/adaptation/robust_sinkhorn_split_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual({row["category"] for row in splits}, {"can", "sheet_metal", "vial"})
        for row in splits:
            adapt = set(row["adapt_ids"])
            heldout = set(row["heldout_ids"])
            self.assertTrue(adapt)
            self.assertTrue(heldout)
            self.assertFalse(adapt & heldout)
            for path in row["adapt_paths"]:
                object_id = Path(path.replace("\\", "/")).stem.split("_", 1)[0]
                self.assertIn(object_id, adapt)


if __name__ == "__main__":
    unittest.main()
