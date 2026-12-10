"""Reproducible exploratory OSDA deliverables. No formal-forest claims."""

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler

from pslime.data import FEATURES, SEED, frozen_splits, load_data
from pslime.intervals import Box, candidates, reduce_bounds
from pslime.lattice import LocalConceptLattice
from pslime.neighborhoods import donor_interpolation
from pslime.paths import ARTIFACTS, ROOT
from pslime.tree_explainer import fit_local_tree

OUT = ARTIFACTS / "coursework_v1"


def scores(mask, labels, target):
    n, covered = len(labels), int(mask.sum())
    correct = int(np.sum(labels[mask] == target))
    return {
        "reference_n": n,
        "covered_n": covered,
        "correct_n": correct,
        "coverage": covered / n if n else None,
        "agreement": correct / covered if covered else None,
        "correct_mass": correct / n if n else None,
        "incorrect_mass": (covered - correct) / n if n else None,
        "insufficient_support": covered < 20,
    }


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def diagram(lattice, path):
    """SVG induced order; rank levels increase with support; all nodes shown."""
    cs = sorted(lattice.concepts.values(), key=lambda c: (c.support_n, c.concept_id))
    pos = {c.concept_id: (80 + i % 6 * 140, 60 + i // 6 * 85) for i, c in enumerate(cs)}
    height = 100 + ((len(cs) + 5) // 6) * 85
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="920" height="{height}" viewBox="0 0 920 {height}">',
        '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L8,3 z" fill="#999"/></marker></defs>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="15" y="22">Induced concept fragment: arrows specific to general; labels ID / support / purity</text>',
    ]
    for u, v in lattice.edges_up:
        a, b = pos[u], pos[v]
        lines.append(
            f'<path d="M{a[0]},{a[1]} L{b[0]},{b[1]}" stroke="#999" fill="none" marker-end="url(#arrow)"/>'
        )
    for c in cs:
        a, b = pos[c.concept_id]
        lines += [
            f'<rect x="{a - 58}" y="{b - 15}" width="120" height="35" rx="5" fill="#e0f2fe" stroke="#0369a1"/>',
            f'<text x="{a - 52}" y="{b + 6}" font-size="12">{c.concept_id} / {c.support_n} / {c.purity:.2f}</text>',
        ]
    lines.append("</svg>")
    path.write_text("\n".join(lines))


def main():
    tick = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    x, y, groups, first, raw_hash = load_data(ROOT)
    splits, split_hash = frozen_splits(ROOT, y, groups, first, raw_hash)
    train = np.array(splits["rows"]["train"])
    # Five fixed examples; exposed test partition is never described as fresh.
    anchors = sorted(first[np.array(splits["groups"]["test"])].tolist())[:5]
    scaler = StandardScaler().fit(x[train])
    z = scaler.transform(x).astype(np.float32)
    model = RandomForestClassifier(n_estimators=50, max_depth=8, random_state=SEED, n_jobs=1).fit(
        z[train], y[train]
    )
    val = np.array(splits["rows"]["validation"])
    pred = model.predict(z[val])
    model_metrics = {
        "partition": "validation; exploratory and historically exposed",
        "roc_auc": float(roc_auc_score(y[val], model.predict_proba(z[val])[:, 1])),
        "balanced_accuracy": float(balanced_accuracy_score(y[val], pred)),
        "class_metrics": classification_report(y[val], pred, output_dict=True),
    }
    unique_train = first[np.array(splits["groups"]["train"])]
    config = {
        "status": "exploratory coursework demonstration; no confirmation or publication endorsement",
        "anchor_rows": anchors,
        "seeds": [0, 1, 2],
        "model": model.get_params(),
        "scale_fit_rows": "train only",
        "donor_count": 128,
        "construction_draws": 256,
        "selection_draws": 256,
        "evaluation_draws": 512,
        "candidate_cap": 48,
        "generator_reduction": "fixed forward bounds order0..19, applied after selection, never selected against original by evaluation",
        "selection_min_covered": 10,
        "selection_precision": 0.9,
        "data_sha256": raw_hash,
        "splits_sha256": split_hash,
        "features": FEATURES,
        "exposure": "The frozen test split was historically unblinded. Five deterministic examples satisfy coursework illustration only.",
        "sampling": "Independent random streams conditional on a shared local training-donor pool; convex interpolation is a diagnostic, not a physical plausibility guarantee.",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
    }
    save(
        "training_eda.json",
        {
            "feature_order": FEATURES,
            "train_n": len(train),
            "training_quantiles": {
                f: np.quantile(x[train, j], [0.05, 0.5, 0.95]).tolist()
                for j, f in enumerate(FEATURES)
            },
            "note": "5th/50th/95th percentiles; skew and differing scales motivate train-only standardization; dependence remains",
        },
    )
    save("config.json", config)  # frozen before neighborhood/model explanation outcomes
    save("model_validation.json", model_metrics)
    records = []
    for row in anchors:
        a = z[row]
        target = int(model.predict(a[None])[0])
        donor_ids = unique_train[
            np.argsort(np.linalg.norm(z[unique_train] - a, axis=1), kind="stable")[:128]
        ]
        per_anchor = []
        for seed in [0, 1, 2]:
            start = time.perf_counter()
            streams = [np.random.default_rng(SEED + row * 100 + seed * 5 + k) for k in range(4)]
            cx, cx_meta = donor_interpolation(z[donor_ids], 256, streams[0])
            sx, sx_meta = donor_interpolation(z[donor_ids], 256, streams[1])
            ex, ex_meta = donor_interpolation(z[donor_ids], 512, streams[2])
            cx = np.vstack([a, cx])
            cy, sy, ey = model.predict(cx), model.predict(sx), model.predict(ex)
            boxes = candidates(cx, cy, target, streams[3], cap=48)
            # Include nested target-neighbor hulls to illustrate order navigation.
            near = np.argsort(np.linalg.norm(cx - a, axis=1), kind="stable")
            boxes += [Box.hull(cx[near[:n]]) for n in [2, 4, 8, 16, 32, 64, 128]]
            dedup = {}
            for b in boxes:
                closed = b.closure(cx)
                assert np.array_equal(closed.lower, b.lower) and np.array_equal(
                    closed.upper, b.upper
                )
                assert b.extent(a[None])[0]
                dedup[(b.lower.tobytes(), b.upper.tobytes())] = b
            boxes = list(dedup.values())
            lattice = LocalConceptLattice.from_boxes(boxes, cx, cy, a, target)
            selected = {}
            for name, tau in [("pure", 1.0), ("weak", 0.85)]:
                eligible = []
                for c in lattice.concepts.values():
                    m = scores(c.box.extent(sx), sy, target)
                    if c.purity >= tau and m["covered_n"] >= 10 and m["agreement"] >= 0.9:
                        eligible.append((c, m))
                eligible.sort(key=lambda p: (-p[1]["coverage"], p[0].bounds_count, p[0].concept_id))
                if not eligible:
                    selected[name] = {
                        "status": "abstain",
                        "reason": "no candidate meets frozen construction/selection gates",
                    }
                    continue
                c, m = eligible[0]
                generator = reduce_bounds(c.box, cx, range(20))
                assert np.array_equal(generator.extent(cx), c.box.extent(cx))
                selected[name] = {
                    "status": "selected",
                    "concept_id": c.concept_id,
                    "box": c.box.serial(),
                    "construction_purity": c.purity,
                    "generator": {
                        "role": "nonclosed extent-equivalent generator; fixed forward order, not evaluation-selected",
                        "box": generator.serial(),
                        "construction_extent_equal": True,
                        "evaluation": scores(generator.extent(ex), ey, target),
                    },
                    "selection": m,
                    "evaluation": scores(c.box.extent(ex), ey, target),
                    "more_general": lattice.upper_covers[c.concept_id],
                    "more_specific": lattice.lower_covers[c.concept_id],
                }
            tr = fit_local_tree(cx, cy, a, target, max_depth=3, random_state=SEED + seed)
            tree_rule = tr.pop("rule")
            tr["evaluation"] = (
                scores(tree_rule.extent(ex), ey, target) if tr["supports_target"] else None
            )
            concepts = [
                {
                    "id": c.concept_id,
                    "box": c.box.serial(),
                    "extent_indices": c.extent_indices,
                    "purity": c.purity,
                    "support": c.support_n,
                }
                for c in lattice.concepts.values()
            ]
            rec = {
                "anchor_row": row,
                "seed": seed,
                "target_blackbox": target,
                "true_label": int(y[row]),
                "selected": selected,
                "tree": tr,
                "concept_count": len(concepts),
                "elapsed_seconds": time.perf_counter() - start,
                "pseudo_label_queries": len(cx) + len(sx) + len(ex) + 1,
            }
            bundle = dict(
                rec,
                concepts=concepts,
                edges_specific_to_general=lattice.edges_up,
                anchor_scaled=a.tolist(),
                scaler_mean=scaler.mean_.tolist(),
                scaler_scale=scaler.scale_.tolist(),
                donor_rows=donor_ids.tolist(),
                construction_x=cx.tolist(),
                construction_y=cy.tolist(),
                selection_x=sx.tolist(),
                selection_y=sy.tolist(),
                evaluation_x=ex.tolist(),
                evaluation_y=ey.tolist(),
                sampling_metadata={
                    "construction": cx_meta,
                    "selection": sx_meta,
                    "evaluation": ex_meta,
                },
            )
            save(f"anchor_{row}_seed_{seed}.json", bundle)
            if seed == 0:
                diagram(lattice, OUT / f"order_{row}.svg")
                (OUT / f"order_{row}.mmd").write_text(lattice.export_mermaid_diagram(max_nodes=100))
            per_anchor.append((rec, selected.get("weak")))
            records.append(rec)
        # Stability of chosen weak-box membership on fixed seed0 evaluation rows.
        fixed = np.array(
            json.loads((OUT / f"anchor_{row}_seed_0.json").read_text())["evaluation_x"]
        )
        masks = []
        for rec, weak in per_anchor:
            if weak["status"] == "selected":
                masks.append(
                    Box(np.array(weak["box"]["lower"]), np.array(weak["box"]["upper"])).extent(
                        fixed
                    )
                )
        pairs = []
        for i, u in enumerate(masks):
            for v in masks[i + 1 :]:
                union = int((u | v).sum())
                pairs.append(
                    {
                        "jaccard": float((u & v).sum() / union) if union else None,
                        "disagreement": float(np.mean(u != v)),
                    }
                )
        save(
            f"stability_{row}.json",
            {
                "anchor_row": row,
                "selected_seeds": len(masks),
                "total_seeds": 3,
                "fixed_reference": "seed0 evaluation; post-selection stability diagnostic only",
                "pairwise_membership": pairs,
            },
        )
    save("results.json", records)
    save(
        "manifest.json",
        {
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "files": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(OUT.iterdir())
                if p.is_file() and p.name != "manifest.json"
            },
            "elapsed_seconds": time.perf_counter() - tick,
        },
    )
    print(
        json.dumps(
            {
                "anchors": anchors,
                "records": len(records),
                "validation": model_metrics,
                "elapsed_seconds": time.perf_counter() - tick,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
