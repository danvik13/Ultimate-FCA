"""Closed interval descriptions; meet is the coordinatewise enclosing hull.

Description order is reverse geometric inclusion. Extents use inclusive bounds.
An empty extent has the bottom (empty) geometric box as its description.
Reduced rules are generators, not necessarily closed pattern intents.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Box:
    lower: np.ndarray
    upper: np.ndarray

    @classmethod
    def hull(cls, rows):
        rows = np.asarray(rows)
        if len(rows) == 0:
            return cls(np.full(rows.shape[1], np.inf), np.full(rows.shape[1], -np.inf))
        return cls(rows.min(axis=0), rows.max(axis=0))

    def meet(self, other):
        return Box(np.minimum(self.lower, other.lower), np.maximum(self.upper, other.upper))

    def extent(self, rows):
        return np.all((rows >= self.lower) & (rows <= self.upper), axis=1)

    def closure(self, rows):
        return Box.hull(rows[self.extent(rows)])

    def contains_box(self, other):
        if np.any(other.lower > other.upper):
            return True
        return bool(np.all(self.lower <= other.lower) and np.all(self.upper >= other.upper))

    @property
    def bounds(self):
        return int(np.isfinite(self.lower).sum() + np.isfinite(self.upper).sum())

    @property
    def features(self):
        return int((np.isfinite(self.lower) | np.isfinite(self.upper)).sum())

    def serial(self):
        # None means unbounded; bottom is never exported as an explanation.
        return {
            "lower": [float(v) if np.isfinite(v) else None for v in self.lower],
            "upper": [float(v) if np.isfinite(v) else None for v in self.upper],
            "atomic_bounds": self.bounds,
            "features": self.features,
        }


def reduce_bounds(box, context, order):
    """Greedily delete bounds without changing the construction extent.

    This existing technique is a baseline. Different orders may yield different
    regions outside the finite context. No evaluation data enter this operation.
    """
    target = box.extent(context)
    lower, upper = box.lower.copy(), box.upper.copy()
    d = len(lower)
    for bound in order:
        trial_lower, trial_upper = lower.copy(), upper.copy()
        if bound < d:
            trial_lower[bound] = -np.inf
        else:
            trial_upper[bound - d] = np.inf
        trial = Box(trial_lower, trial_upper)
        if np.array_equal(trial.extent(context), target):
            lower, upper = trial_lower, trial_upper
    return Box(lower, upper)


def candidates(context, labels, target, rng, cap=128):
    """Bounded sampled closed-box fragment containing context[0] (anchor).

    Full context is deliberately included; remaining seeds use target-labelled
    rows. This is a sampled fragment, not a complete lattice or an exhaustive
    interval miner. At most `cap` seed boxes are attempted.
    """
    eligible = np.flatnonzero(labels == target)
    boxes, seen = [], set()
    sizes = (1, 2, 4, 8, 16, 32, 64, 128)
    for i in range(cap):
        if i == 0:
            box = Box.hull(context)
        elif i == 1:
            box = Box.hull(context[:1])
        else:
            ids = rng.choice(
                eligible, min(sizes[(i - 2) % len(sizes)], len(eligible)), replace=False
            )
            box = Box.hull(np.vstack([context[0], context[ids]]))
        key = (box.lower.tobytes(), box.upper.tobytes())
        if key not in seen:
            seen.add(key)
            boxes.append(box)
    return boxes


def cover_edges(boxes):
    """Hasse edges in the sampled closed-box order, specific -> general.

    Edges can skip concepts absent from this fragment.
    """
    n = len(boxes)
    order = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            order[i, j] = i != j and boxes[j].contains_box(boxes[i])
    edges = []
    for i, j in zip(*np.nonzero(order)):
        if not np.any(order[i] & order[:, j]):
            edges.append([int(i), int(j)])
    return edges
