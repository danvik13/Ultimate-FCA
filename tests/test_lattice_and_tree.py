"""Unit tests for Local Concept Lattice navigation and Local Decision Tree explainer."""

import unittest

import numpy as np

from pslime.intervals import Box
from pslime.lattice import LocalConceptLattice
from pslime.tree_explainer import extract_tree_path, fit_local_tree


class LatticeAndTreeTests(unittest.TestCase):
    def test_lattice_construction_and_order_navigation(self):
        # 3 nested boxes: tight, medium, wide
        b_tight = Box(np.array([2.0, 2.0]), np.array([3.0, 3.0]))
        b_med = Box(np.array([1.0, 1.0]), np.array([4.0, 4.0]))
        b_wide = Box(np.array([0.0, 0.0]), np.array([5.0, 5.0]))
        boxes = [b_tight, b_med, b_wide]

        context_x = np.array(
            [
                [2.5, 2.5],  # in all 3
                [1.5, 1.5],  # in med & wide
                [0.5, 0.5],  # in wide only
                [6.0, 6.0],  # in none
            ],
            dtype=np.float32,
        )
        context_y = np.array([1, 1, 0, 0])
        anchor = np.array([2.5, 2.5], dtype=np.float32)

        lattice = LocalConceptLattice.from_boxes(boxes, context_x, context_y, anchor, target=1)
        self.assertEqual(len(lattice.concepts), 3)

        # Covering edges: tight -> med -> wide
        # Generalize: tight -> [med]
        upper_tight = lattice.generalize(0)
        self.assertEqual(len(upper_tight), 1)
        self.assertEqual(upper_tight[0].concept_id, 1)

        # Specialize: wide -> [med]
        lower_wide = lattice.specialize(2)
        self.assertEqual(len(lower_wide), 1)
        self.assertEqual(lower_wide[0].concept_id, 1)

        # Purity check:
        # tight has 1 point (class 1) -> purity 1.0, cov 0.25
        # med has 2 points (both class 1) -> purity 1.0, cov 0.50
        # wide has 3 points (2 class 1, 1 class 0) -> purity 2/3, cov 0.75
        c_tight = lattice.concepts[0]
        c_med = lattice.concepts[1]
        c_wide = lattice.concepts[2]
        self.assertEqual(c_tight.purity, 1.0)
        self.assertEqual(c_tight.coverage, 0.25)
        self.assertEqual(c_med.purity, 1.0)
        self.assertEqual(c_med.coverage, 0.50)
        self.assertAlmostEqual(c_wide.purity, 2.0 / 3.0)

        # Optimal selection at tau=0.9, min_support=1 -> should pick c_med (cov 0.50 vs 0.25)
        best = lattice.select_optimal_explanation(tau=0.90, min_support=1)
        self.assertIsNotNone(best)
        self.assertEqual(best.concept_id, 1)

    def test_tree_explainer_extracts_matching_path(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(100, 3)).astype(np.float32)
        # Class 1 if x[0] > 0 and x[1] > 0
        y = ((x[:, 0] > 0) & (x[:, 1] > 0)).astype(int)
        anchor = np.array([1.0, 1.0, 0.5], dtype=np.float32)

        result = fit_local_tree(x, y, anchor, target=1, max_depth=3)
        self.assertEqual(result["max_depth"], 3)
        self.assertTrue(result["supports_target"])
        self.assertFalse(result["abstained"])

        box = result["rule"]
        self.assertTrue(box.extent(anchor[None, :])[0])
        self.assertTrue(box.bounds > 0)

    def test_tree_explainer_directional_float32_threshold_rounding(self):
        from sklearn.tree import DecisionTreeClassifier

        # Adjacent float32 values where midpoint float64 threshold would round upward if cast naively
        v = np.nextafter(np.float32(2), np.float32(np.inf))
        w = np.nextafter(v, np.float32(np.inf))
        x = np.array([[v], [w]], dtype=np.float32)
        tree = DecisionTreeClassifier().fit(x, [0, 1])
        for anchor in x:
            box, leaf = extract_tree_path(tree, anchor)
            # Extracted box must strictly contain its anchor
            self.assertTrue(
                box.extent(anchor[None, :])[0], f"Box failed to contain own anchor {anchor}"
            )
            # Extracted box extent on x must exactly match the leaf assignments
            leaf_mask = tree.apply(x) == leaf
            box_mask = box.extent(x)
            np.testing.assert_array_equal(box_mask, leaf_mask)


if __name__ == "__main__":
    unittest.main()
