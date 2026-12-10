import unittest

import numpy as np

from pslime.intervals import Box, candidates, cover_edges, reduce_bounds


class IntervalTests(unittest.TestCase):
    def setUp(self):
        self.rows = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 3.0]])

    def test_meet_algebra_and_empty_identity(self):
        a, b, c = [Box.hull(self.rows[i : i + 1]) for i in range(3)]
        empty = Box.hull(self.rows[:0])
        pairs = [
            (a.meet(b), b.meet(a)),
            (a.meet(a), a),
            (a.meet(b).meet(c), a.meet(b.meet(c))),
            (a.meet(empty), a),
        ]
        for left, right in pairs:
            np.testing.assert_array_equal(left.lower, right.lower)
            np.testing.assert_array_equal(left.upper, right.upper)

    def test_closure_and_extent_by_exhaustive_subsets(self):
        for mask in range(16):
            selected = np.array([bool(mask & (1 << i)) for i in range(4)])
            box = Box.hull(self.rows[selected])
            closed = box.closure(self.rows)
            np.testing.assert_array_equal(box.lower, closed.lower)
            np.testing.assert_array_equal(box.upper, closed.upper)
            self.assertTrue(np.all(box.extent(self.rows)[selected]))
            for other_mask in range(16):
                extended = selected | np.array([bool(other_mask & (1 << i)) for i in range(4)])
                larger = Box.hull(self.rows[extended])
                self.assertTrue(larger.contains_box(box))

    def test_reduction_preserves_extent_but_can_change_unseen_region(self):
        context = np.array([[0.0, 0.0], [1.0, 1.0]])
        box = Box.hull(context[:1])
        forward = reduce_bounds(box, context, range(4))
        reverse = reduce_bounds(box, context, reversed(range(4)))
        for rule in [forward, reverse]:
            np.testing.assert_array_equal(rule.extent(context), box.extent(context))
            self.assertTrue(rule.extent(context[:1])[0])
        # Both retain the first row, exclude the second, but disagree off-context.
        probe = np.array([[0.0, 2.0], [2.0, 0.0]])
        self.assertFalse(np.array_equal(forward.extent(probe), reverse.extent(probe)))

    def test_fragment_is_closed_anchor_containing_and_edges_are_covers(self):
        boxes = candidates(self.rows, np.array([1, 1, 0, 0]), 1, np.random.default_rng(1), cap=32)
        edges = cover_edges(boxes)
        self.assertLessEqual(len(boxes), 32)
        for box in boxes:
            self.assertTrue(box.extent(self.rows[:1])[0])
            np.testing.assert_array_equal(box.closure(self.rows).lower, box.lower)
            np.testing.assert_array_equal(box.closure(self.rows).upper, box.upper)
        for i, j in edges:
            self.assertTrue(boxes[j].contains_box(boxes[i]))
            for k in set(range(len(boxes))) - {i, j}:
                self.assertFalse(
                    boxes[k].contains_box(boxes[i]) and boxes[j].contains_box(boxes[k])
                )


if __name__ == "__main__":
    unittest.main()
