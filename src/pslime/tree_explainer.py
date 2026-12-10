"""Local Decision Tree explainer for float32 tabular data.

Extracts the exact decision branch leading to the leaf containing anchor x0
as an interval Box, enabling complexity-matched comparison with interval pattern rules.
"""

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from .intervals import Box


def extract_tree_path(tree: DecisionTreeClassifier, anchor: np.ndarray) -> tuple[Box, int]:
    """Extract exact sklearn decision tree path as an interval Box with directional float32 rounding."""
    d = len(anchor)
    lower = np.full(d, -np.inf, dtype=np.float32)
    upper = np.full(d, np.inf, dtype=np.float32)
    node = 0
    while tree.tree_.children_left[node] != tree.tree_.children_right[node]:
        j = tree.tree_.feature[node]
        t = tree.tree_.threshold[node]
        t_f32 = np.float32(t)
        # Directional rounding: ensure float32 boundary preserves exact float64 threshold semantics
        left_upper = np.nextafter(t_f32, -np.inf) if t_f32 > t else t_f32
        right_lower = np.nextafter(t_f32, np.inf) if t_f32 <= t else t_f32

        if anchor[j] <= t:
            upper[j] = min(upper[j], left_upper)
            node = tree.tree_.children_left[node]
        else:
            lower[j] = max(lower[j], right_lower)
            node = tree.tree_.children_right[node]
    return Box(lower, upper), node


def fit_local_tree(
    context_x: np.ndarray,
    context_y: np.ndarray,
    anchor: np.ndarray,
    target: int,
    max_depth: int = 3,
    min_samples_leaf: int = 5,
    random_state: int = 20261104,
) -> dict:
    """Fits local CART tree on context and extracts the anchor path box."""
    tree = DecisionTreeClassifier(
        max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=random_state
    )
    tree.fit(context_x, context_y)
    box, leaf = extract_tree_path(tree, anchor)

    # Check if leaf predicts the target class
    leaf_pred = int(tree.predict(anchor[None, :])[0])
    supports_target = leaf_pred == target

    return {
        "method": f"local_tree_depth_{max_depth}",
        "max_depth": max_depth,
        "leaf_id": int(leaf),
        "supports_target": supports_target,
        "abstained": not supports_target,
        "bounds_count": box.bounds,
        "features_count": box.features,
        "box": box.serial(),
        "rule": box,
    }
