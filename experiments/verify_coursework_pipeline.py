"""Exercise data loading, model fitting, concept construction and a local tree on one anchor."""

import subprocess
import sys
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from pslime.data import SEED, frozen_splits, load_data
from pslime.intervals import Box
from pslime.lattice import LocalConceptLattice
from pslime.paths import ROOT
from pslime.tree_explainer import fit_local_tree


def main():
    print("=" * 80)
    print("COURSEWORK PIPELINE SMOKE CHECK (ONE ANCHOR)")
    print("=" * 80)

    # 1. Dataset Loading
    t0 = time.perf_counter()
    x, y, groups, first, digest = load_data(ROOT)
    splits, splits_digest = frozen_splits(ROOT, y, groups, first, digest)
    print(f"[1/7] Data loading complete: {len(x)} rows, 10 continuous predictors.")
    print(f"      Dataset SHA-256: {digest[:16]}... Splits SHA-256: {splits_digest[:16]}...")

    # 2. Random Forest Fitting
    train_rows = splits["rows"]["train"]
    val_rows = splits["rows"]["validation"]
    x_tr = x[train_rows].astype(np.float32)
    y_tr = y[train_rows]
    x_val = x[val_rows].astype(np.float32)
    y_val = y[val_rows]

    rf = RandomForestClassifier(n_estimators=50, max_depth=8, random_state=SEED).fit(x_tr, y_tr)
    val_acc = rf.score(x_val, y_val)
    print(f"[2/7] Black-box Random Forest fitted on {len(x_tr)} rows.")
    print(f"      Validation Accuracy: {val_acc * 100:.2f}%")
    assert val_acc > 0.80, f"Unexpectedly low validation accuracy: {val_acc}"

    # 3. Neighborhood Generation around Anchor
    anchor_idx = splits["rows"]["pilot_anchors"][0]
    anchor = x[anchor_idx].astype(np.float32)
    target = int(rf.predict([anchor])[0])

    rng = np.random.default_rng(SEED)
    noise = rng.normal(0, 0.2, size=(200, 10)).astype(np.float32)
    train_std = np.std(x_tr, axis=0)
    train_std = np.where(train_std > 0, train_std, 1.0)
    local_neighborhood = anchor + noise * train_std
    # Ensure anchor is included in context
    context_x = np.vstack([anchor[None, :], local_neighborhood])
    context_y = rf.predict(context_x)
    print(
        f"[3/7] Local neighborhood generated: {len(context_x)} points around anchor (row {anchor_idx}, target {target})."
    )

    # 4. Interval Pattern Structure Concept Mining
    # Generate candidate boxes by taking pairwise meets (bounding boxes) with nearest neighbors
    dists = np.linalg.norm((context_x - anchor) / train_std, axis=1)
    nearest_indices = np.argsort(dists)[1:31]  # 30 nearest neighbors
    candidate_boxes = [
        Box(np.minimum(anchor, context_x[i]), np.maximum(anchor, context_x[i]))
        for i in nearest_indices
    ]
    # Add anchor point box
    candidate_boxes.insert(0, Box(anchor.copy(), anchor.copy()))

    lattice = LocalConceptLattice.from_boxes(
        candidate_boxes, context_x, context_y, anchor, target=target
    )
    print(
        f"[4/7] Interval Pattern Structure lattice constructed: {len(lattice.concepts)} concepts."
    )
    assert len(lattice.concepts) > 0, "No lattice concepts constructed!"

    # 5. Concept Scoring & Selection (Pure vs Alpha-Weak Concepts)
    all_concepts = list(lattice.concepts.values())
    pure_concepts = [c for c in all_concepts if c.purity == 1.0]
    weak_concepts = [c for c in all_concepts if c.purity >= 0.85]
    print("[5/7] Concept filtering:")
    print(f"      Pure concepts (purity=1.0): {len(pure_concepts)}")
    print(f"      Alpha-weak concepts (purity>=0.85): {len(weak_concepts)}")

    best_pure = lattice.select_optimal_explanation(tau=1.0, min_support=1)
    best_weak = lattice.select_optimal_explanation(tau=0.85, min_support=1)
    print(
        f"      Optimal pure explanation: concept {best_pure.concept_id if best_pure else 'None'} "
        f"(coverage={best_pure.coverage:.3f}, support={best_pure.support_n if best_pure else 0})"
    )
    print(
        f"      Optimal weak explanation: concept {best_weak.concept_id if best_weak else 'None'} "
        f"(coverage={best_weak.coverage:.3f}, purity={best_weak.purity if best_weak else 0:.3f})"
    )

    # 6. Comparison with Local Decision Tree Baseline
    tree_res = fit_local_tree(context_x, context_y, anchor, target=target, max_depth=3)
    tree_box = tree_res["rule"]
    tree_in_box = tree_box.extent(context_x)
    tree_cov = float(np.mean(tree_in_box))
    tree_purity = float(np.mean(context_y[tree_in_box] == target)) if np.any(tree_in_box) else 0.0

    print("[6/7] Baseline Local Decision Tree fitted (max_depth=3):")
    print(f"      Tree Rule Bounds Count: {tree_res['bounds_count']}")
    print(f"      Tree Rule Coverage: {tree_cov:.3f}")
    print(f"      Tree Rule Purity: {tree_purity:.3f}")
    print(f"      Tree Rule Contains Anchor: {tree_box.extent(anchor[None, :])[0]}")
    assert tree_box.extent(anchor[None, :])[0], "Tree rule must contain the anchor!"

    # 7. Unit Test Suite Execution
    print("[7/7] Running unit test suite via pytest...")
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/"],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    print(res.stdout)
    if res.returncode != 0:
        print(f"ERROR: Pytest failed with return code {res.returncode}!")
        print(res.stderr)
        sys.exit(1)

    elapsed = time.perf_counter() - t0
    print("=" * 80)
    print(f"COURSEWORK PIPELINE SMOKE PASSED IN {elapsed:.2f}s.")
    print("=" * 80)


if __name__ == "__main__":
    main()
