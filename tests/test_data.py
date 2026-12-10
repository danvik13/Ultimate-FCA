import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pslime.data import frozen_splits


class SplitTests(unittest.TestCase):
    def test_duplicates_stay_together_and_manifest_corruption_is_rejected(self):
        groups = np.repeat(np.arange(100), 2)
        first = np.arange(0, 200, 2)
        y = (groups % 2).astype(int)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            saved, _ = frozen_splits(root, y, groups, first, "synthetic")
            for name in ["train", "validation", "test"]:
                rows = saved["rows"][name]
                self.assertEqual(len(rows), 2 * len(saved["groups"][name]))
            frozen_splits(root, y, groups, first, "synthetic")
            path = root / "data/processed/splits_v1.json"
            saved["rows"]["train"].append(saved["rows"]["test"][0])
            path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "row/group assignment mismatch"):
                frozen_splits(root, y, groups, first, "synthetic")
