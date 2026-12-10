"""Frozen descriptive coursework experiment; no novelty or continuous validity claim."""

import argparse
import hashlib
import json
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from pslime.data import FEATURES, SEED, frozen_splits, load_data
from pslime.intervals import Box, candidates
from pslime.lattice import LocalConceptLattice
from pslime.paths import ARTIFACTS, ROOT
from pslime.tree_explainer import extract_tree_path

OUT = ARTIFACTS / "coursework_v2"
ANCHORS = [2, 10, 12, 16, 26]
REGIMES = ["actual", "interpolation", "marginal"]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rng(row, seed, role, regime):
    return np.random.default_rng(np.random.SeedSequence([SEED, row, seed, role, regime]))


def seedvalue(row, seed, role, regime):
    return int(np.random.SeedSequence([SEED, row, seed, role, regime]).generate_state(1)[0])


def distances(x, a):
    return np.sqrt(np.square(x.astype(np.float64) - a.astype(np.float64)).sum(axis=1))


def weights(x, a, h):
    return np.exp(-np.square(distances(x, a) / h))


def interpolate(pool, n, stream):
    ia = stream.integers(len(pool), size=n)
    ib = stream.integers(len(pool) - 1, size=n)
    ib += ib >= ia
    t = stream.uniform(0.1, 0.9, n)
    return ((1 - t[:, None]) * pool[ia] + t[:, None] * pool[ib]).astype(np.float32), {
        "a_positions": ia.tolist(),
        "b_positions": ib.tolist(),
        "coefficients": t.tolist(),
    }


def serialbox(b):
    return b.serial()


def frombox(b):
    return Box(
        np.array([-np.inf if q is None else q for q in b["lower"]]),
        np.array([np.inf if q is None else q for q in b["upper"]]),
    )


def metrics(mask, y, target, w):
    n = len(y)
    k = int(mask.sum())
    correct = int(np.sum(y[mask] == target))
    total = float(w.sum())
    covered = float(w[mask].sum())
    squares = float(np.square(w[mask]).sum())
    cw = float(w[mask & (y == target)].sum())
    return {
        "reference_n": n,
        "covered_n": k,
        "correct_n": correct,
        "incorrect_n": k - correct,
        "coverage": k / n if n else None,
        "agreement": correct / k if k else None,
        "correct_mass": correct / n if n else None,
        "incorrect_mass": (k - correct) / n if n else None,
        "weight_total": total,
        "covered_weight": covered,
        "correct_weight": cw,
        "weighted_coverage": covered / total if total else None,
        "weighted_agreement": cw / covered if covered else None,
        "covered_ess": covered**2 / squares if squares else None,
        "support_lt20": k < 20,
        "weighted_support_lt20": covered**2 / squares < 20 if squares else True,
    }


def gate(m, on):
    return bool(
        m["covered_n"] >= 10
        and (
            m["covered_ess"] is not None
            and m["covered_ess"] >= 10
            and m["weighted_agreement"] >= 0.9
            if on
            else m["agreement"] >= 0.9
        )
    )


def usage():
    d = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            d[line.split(":")[0]] = int(line.split()[1]) * 1024
    if max(d.values()) > 2 * 1024**3:
        raise RuntimeError("resident memory cap exceeded")
    return d


def fixtures():
    m = metrics(np.array([True, True, False]), np.array([1, 0, 1]), 1, np.array([1.0, 0.5, 0.25]))
    assert m["covered_ess"] == 1.8 and m["weighted_agreement"] == 2 / 3 and m["coverage"] == 2 / 3
    zero = metrics(np.zeros(3, dtype=bool), np.array([1, 0, 1]), 1, np.ones(3))
    assert zero["agreement"] is None and not gate(zero, False) and not gate(zero, True)
    a = Box(np.array([0.0, 1.0]), np.array([1.0, 2.0]))
    b = Box(np.array([-1.0, 2.0]), np.array([2.0, 3.0]))
    assert a.meet(b).contains_box(a) and a.meet(b).contains_box(b)
    return {"weighted_arithmetic_ess": m, "zero_support": zero, "meet": True}


class Labels:
    def __init__(self, model):
        self.model = model
        self.cache = {}
        self.events = []

    def query(self, x, stage):
        x = np.asarray(x, dtype=np.float32)
        keys = [r.tobytes() for r in x]
        missing = list(dict.fromkeys(k for k in keys if k not in self.cache))
        start = time.perf_counter()
        if missing:
            xx = np.array([np.frombuffer(k, dtype=np.float32) for k in missing])
            yy = self.model.predict(xx)
            self.cache.update(zip(missing, map(int, yy)))
        self.events.append(
            {
                "stage": stage,
                "logical_rows": len(x),
                "new_unique_vector_queries": len(missing),
                "cache_hits": len(x) - len(missing),
                "native_predict_calls": int(bool(missing)),
                "query_seconds": time.perf_counter() - start,
            }
        )
        return np.array([self.cache[k] for k in keys])


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    x, y, groups, first, rawhash = load_data(ROOT)
    splits, splithash = frozen_splits(ROOT, y, groups, first, rawhash)
    train = np.array(splits["rows"]["train"])
    scaler = StandardScaler().fit(x[train])
    z = scaler.transform(x).astype(np.float32)
    unique_train = np.sort(first[np.array(splits["groups"]["train"])])
    geometry = {}
    for row in ANCHORS:
        ds = distances(z[unique_train], z[row])
        ids = unique_train[np.lexsort((unique_train, ds))[:256]]
        h = float(distances(z[ids], z[row])[-1])
        assert h > 0
        g = {"donor_rows": ids.tolist(), "radius": h}
        for role in ["selection", "evaluation"]:
            refs = np.sort(first[np.array(splits["groups"][role])])
            refs = refs[distances(z[refs], z[row]) <= h]
            g[role + "_rows"] = refs.tolist()
            assert not set(groups[refs]) & set(groups[ids]) and groups[row] not in groups[refs]
        assert not set(groups[g["selection_rows"]]) & set(groups[g["evaluation_rows"]])
        geometry[str(row)] = g
    model = RandomForestClassifier(n_estimators=50, max_depth=8, random_state=SEED, n_jobs=1)
    config = {
        "status": "exploratory exposed coursework; no publication novelty or superiority claim",
        "anchors": ANCHORS,
        "seeds": [0, 1, 2],
        "regimes": REGIMES,
        "weighting": ["OFF", "ON"],
        "methods": ["pure", "weak", "tree"],
        "model": model.get_params(),
        "raw_sha256": rawhash,
        "split_sha256": splithash,
        "geometry": geometry,
        "features": FEATURES,
        "rng": "SeedSequence([20261104,row,seed,role,regime]); construction10 candidates20 diagnostic30(regime0) tree40",
        "candidate_attempt_cap": 55,
        "kernel": "exp(-(float64 L2 distance / fixed training radius)^2)",
        "gate": "OFF covered>=10 rawagreement>=.9; ON covered>=10 coveredESS>=10 weightedagreement>=.9; raw construction pure1 weak.85",
        "limits": {
            "generation_seconds": 900,
            "bank_seconds": 120,
            "gate_seconds": 360,
            "resident_bytes": 2 * 1024**3,
        },
        "panel_rows": [2, 12, 26],
        "panel_regime": "actual",
        "panel_seed": 0,
        "source_hashes": {str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__).resolve()]},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
        },
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "precision": "stored float32; float64 geometry accumulation; native sklearn predictions",
    }
    cp = OUT / "frozen_config.json"
    if cp.exists():
        old = read(cp)
        assert old == config, "Frozen configuration/source differs; version correction required"
    else:
        save(cp, config)
        save(OUT / "prelabel_fixtures.json", fixtures())
    return x, y, z, groups, first, splits, scaler, model, config


def pointbank(row, z, x, labels, g, scaler):
    ids = np.array([row] + g["donor_rows"])
    coords = z[ids]
    yy = labels.query(coords, f"pointbank_{row}")
    target = int(yy[0])
    ds = np.abs(coords.astype(np.float64) - coords[0].astype(np.float64)).sum(axis=1)
    opp = np.flatnonzero(yy != target)
    opposite = int(opp[np.lexsort((ids[opp], ds[opp]))[0]]) if len(opp) else None
    same = np.flatnonzero((yy == target) & np.any(coords != coords[0], axis=1))
    same = int(same[np.argmin(ids[same])]) if len(same) else None

    def item(i):
        if i is None:
            return {"status": "NOT_FOUND_IN_BANK"}
        return {
            "status": "FOUND_IN_BANK",
            "bank_position": i,
            "raw_row": int(ids[i]),
            "l1_distance": float(ds[i]),
            "changed_features": [FEATURES[j] for j in np.flatnonzero(coords[i] != coords[0])],
            "original_unit_anchor": x[row].tolist(),
            "original_unit_comparison": x[ids[i]].tolist(),
        }

    save(
        OUT / f"pointbank_{row}.json",
        {
            "rows": ids.tolist(),
            "x": coords.tolist(),
            "labels": yy.tolist(),
            "l1_distances": ds.tolist(),
            "opposite_prediction_computed_minimum": item(opposite),
            "same_prediction_comparison": item(same),
            "scope": "fixed finite bank; no global/causal/segment/feature-irrelevance guarantee",
        },
    )


def process_bank(row, seed, regime, z, labels, config):
    start = time.perf_counter()
    rid = REGIMES.index(regime)
    a = z[row]
    g = config["geometry"][str(row)]
    h = g["radius"]
    pool = z[g["donor_rows"]]
    s = rng(row, seed, 10, rid)
    if regime == "actual":
        xx = pool.copy()
        meta = {"donor_positions": list(range(256))}
    elif regime == "interpolation":
        xx, meta = interpolate(pool, 256, s)
    else:
        positions = s.integers(256, size=(256, 10))
        xx = pool[positions, np.arange(10)[None, :]]
        meta = {"coordinate_donor_positions": positions.tolist()}
    cx = np.vstack([a, xx]).astype(np.float32)
    cy = labels.query(cx, f"{row}_{seed}_{regime}_construction")
    target = int(cy[0])
    sx = z[g["selection_rows"]]
    ex = z[g["evaluation_rows"]]
    sy = labels.query(sx, f"{row}_selection")
    ey = labels.query(ex, f"{row}_evaluation")
    dx, dm = interpolate(pool, 512, rng(row, seed, 30, 0))
    dy = labels.query(dx, f"{row}_{seed}_shared_diagnostic")
    cw = weights(cx, a, h)
    sw = weights(sx, a, h)
    ew = weights(ex, a, h)
    dw = weights(dx, a, h)
    bt = time.perf_counter()
    boxes = candidates(cx, cy, target, rng(row, seed, 20, rid), cap=48)
    near = np.lexsort((np.arange(len(cx)), distances(cx, a)))
    boxes.extend(Box.hull(cx[near[:n]]) for n in [2, 4, 8, 16, 32, 64, 128])
    dedup = {}
    for b in boxes:
        closed = b.closure(cx)
        assert (
            np.array_equal(closed.lower, b.lower)
            and np.array_equal(closed.upper, b.upper)
            and b.extent(a[None])[0]
        )
        dedup.setdefault((b.lower.tobytes(), b.upper.tobytes()), b)
    lattice = LocalConceptLattice.from_boxes(list(dedup.values()), cx, cy, a, target)
    assert len(lattice.concepts) <= 55
    concepts = []
    for c in lattice.concepts.values():
        concepts.append(
            {
                "id": c.concept_id,
                "box": c.box.serial(),
                "extent_indices": c.extent_indices,
                "construction_purity": c.purity,
                "construction_support": c.support_n,
                "selection": metrics(c.box.extent(sx), sy, target, sw),
                "evaluation": metrics(c.box.extent(ex), ey, target, ew),
            }
        )
    build_seconds = time.perf_counter() - bt
    requests = []
    trees = {}
    for on in [False, True]:
        arm = "ON" if on else "OFF"
        for method, tau in [("pure", 1.0), ("weak", 0.85)]:
            st = time.perf_counter()
            eligible = [
                c for c in concepts if c["construction_purity"] >= tau and gate(c["selection"], on)
            ]
            eligible.sort(
                key=lambda c: (
                    -c["selection"]["weighted_coverage" if on else "coverage"],
                    c["box"]["atomic_bounds"],
                    c["box"]["features"],
                    c["id"],
                )
            )
            req = {
                "anchor_row": row,
                "seed": seed,
                "regime": regime,
                "weighting": arm,
                "method": method,
                "eligible_candidate_ids": [c["id"] for c in eligible],
                "status": "selected" if eligible else "abstain",
                "reason": None
                if eligible
                else "no candidate passes frozen construction and selection gates",
            }
            if eligible:
                c = eligible[0]
                b = frombox(c["box"])
                req.update(
                    concept_id=c["id"],
                    box=c["box"],
                    construction_purity=c["construction_purity"],
                    selection=c["selection"],
                    evaluation=c["evaluation"],
                    diagnostic=metrics(b.extent(dx), dy, target, dw),
                )
            req["select_evaluate_seconds"] = time.perf_counter() - st
            requests.append(req)
        st = time.perf_counter()
        tree = DecisionTreeClassifier(
            max_depth=3, min_samples_leaf=5, random_state=seedvalue(row, seed, 40, rid)
        )
        tree.fit(cx, cy, sample_weight=cw if on else None)
        box, leaf = extract_tree_path(tree, a)
        leaf_pred = int(tree.predict(a[None])[0])
        supports = leaf_pred == target
        for arr in [cx, sx, ex, dx]:
            assert np.array_equal(box.extent(arr), tree.apply(arr) == leaf), (
                "tree path float32 membership mismatch"
            )
        sm = metrics(box.extent(sx), sy, target, sw)
        selected = supports and gate(sm, on)
        requests.append(
            {
                "anchor_row": row,
                "seed": seed,
                "regime": regime,
                "weighting": arm,
                "method": "tree",
                "status": "selected" if selected else "abstain",
                "reason": None
                if selected
                else (
                    "anchor leaf class differs from target"
                    if not supports
                    else "tree fails frozen selection gate"
                ),
                "box": box.serial(),
                "supports_target": supports,
                "selection": sm,
                "evaluation": metrics(box.extent(ex), ey, target, ew) if selected else None,
                "diagnostic": metrics(box.extent(dx), dy, target, dw) if selected else None,
                "leaf_id": int(leaf),
                "leaf_prediction": leaf_pred,
                "select_evaluate_seconds": time.perf_counter() - st,
            }
        )
        trees[arm] = {
            "children_left": tree.tree_.children_left.tolist(),
            "children_right": tree.tree_.children_right.tolist(),
            "features": tree.tree_.feature.tolist(),
            "thresholds": tree.tree_.threshold.tolist(),
            "values": tree.tree_.value.tolist(),
            "classes": tree.classes_.tolist(),
            "leaf_id": int(leaf),
            "sample_weights": cw.tolist() if on else np.ones(len(cx)).tolist(),
            "random_state": seedvalue(row, seed, 40, rid),
            "path_box": box.serial(),
        }
        with (OUT / f"tree_{row}_{seed}_{regime}_{arm}.pickle").open("wb") as f:
            pickle.dump(tree, f)
    rec = {
        "anchor_row": row,
        "seed": seed,
        "regime": regime,
        "target": target,
        "radius": h,
        "donor_rows": g["donor_rows"],
        "construction_x": cx.tolist(),
        "construction_y": cy.tolist(),
        "construction_weights": cw.tolist(),
        "construction_metadata": meta,
        "construction_duplicate_vectors": len(cx) - len(np.unique(cx, axis=0)),
        "selection_rows": g["selection_rows"],
        "selection_x": sx.tolist(),
        "selection_y": sy.tolist(),
        "selection_weights": sw.tolist(),
        "evaluation_rows": g["evaluation_rows"],
        "evaluation_x": ex.tolist(),
        "evaluation_y": ey.tolist(),
        "evaluation_weights": ew.tolist(),
        "diagnostic_x": dx.tolist(),
        "diagnostic_y": dy.tolist(),
        "diagnostic_weights": dw.tolist(),
        "diagnostic_metadata": dm,
        "rng": {
            "namespace": [SEED, row, seed],
            "construction_role": 10,
            "candidate_role": 20,
            "diagnostic_role": 30,
            "regime_id": rid,
            "diagnostic_regime_id": 0,
        },
        "concepts": concepts,
        "edges_specific_to_general": lattice.edges_up,
        "requests": requests,
        "trees": trees,
        "candidate_attempts": 55,
        "candidate_unique": len(concepts),
        "build_seconds": build_seconds,
        "elapsed_seconds": time.perf_counter() - start,
        "memory": usage(),
    }
    if rec["elapsed_seconds"] > 120:
        raise RuntimeError("per-bank cap exceeded")
    save(OUT / f"bank_{row}_{seed}_{regime}.json", rec)
    return rec


def summarize():
    banks = [read(p) for p in sorted(OUT.glob("bank_*.json"))]
    requests = [q for b in banks for q in b["requests"]]
    save(OUT / "requests.json", requests)
    stability = []
    paired = []
    for row in ANCHORS:
        for regime in REGIMES:
            for method in ["pure", "weak", "tree"]:
                for arm in ["OFF", "ON"]:
                    qs = {
                        q["seed"]: q
                        for q in requests
                        if (q["anchor_row"], q["regime"], q["method"], q["weighting"])
                        == (row, regime, method, arm)
                    }
                    pairs = []
                    for i, j in [(0, 1), (0, 2), (1, 2)]:
                        qi, qj = qs.get(i), qs.get(j)
                        eligible = bool(qi and qj and qi["status"] == qj["status"] == "selected")
                        p = {
                            "seeds": [i, j],
                            "eligible": eligible,
                            "statuses": [
                                qi["status"] if qi else "not_run",
                                qj["status"] if qj else "not_run",
                            ],
                        }
                        if eligible:
                            b = next(b for b in banks if b["anchor_row"] == row)
                            x = np.array(b["evaluation_x"], dtype=np.float32)
                            u = frombox(qi["box"]).extent(x)
                            v = frombox(qj["box"]).extent(x)
                            un = int((u | v).sum())
                            p.update(
                                jaccard=float((u & v).sum() / un) if un else None,
                                membership_disagreement=float(np.mean(u != v)),
                            )
                        pairs.append(p)
                    stability.append(
                        {
                            "anchor_row": row,
                            "regime": regime,
                            "method": method,
                            "weighting": arm,
                            "eligible_pairs": sum(p["eligible"] for p in pairs),
                            "possible_pairs": 3,
                            "pairs": pairs,
                        }
                    )
                for seed in [0, 1, 2]:
                    qs = {
                        q["weighting"]: q
                        for q in requests
                        if (q["anchor_row"], q["seed"], q["regime"], q["method"])
                        == (row, seed, regime, method)
                    }
                    if len(qs) < 2:
                        continue
                    ok = all(q["status"] == "selected" for q in qs.values())
                    p = {
                        "anchor_row": row,
                        "seed": seed,
                        "regime": regime,
                        "method": method,
                        "statuses": {a: q["status"] for a, q in qs.items()},
                        "both_selected": ok,
                    }
                    if ok:
                        p["ON_minus_OFF"] = {
                            key: (
                                qs["ON"]["evaluation"][key] - qs["OFF"]["evaluation"][key]
                                if qs["ON"]["evaluation"][key] is not None
                                and qs["OFF"]["evaluation"][key] is not None
                                else None
                            )
                            for key in [
                                "coverage",
                                "agreement",
                                "covered_n",
                                "covered_ess",
                                "weighted_agreement",
                            ]
                        }
                    paired.append(p)
    save(OUT / "stability.json", stability)
    save(OUT / "paired_weights.json", paired)
    return {
        "banks": len(banks),
        "arms": len(banks) * 2,
        "requests": len(requests),
        "selected": sum(q["status"] == "selected" for q in requests),
        "abstain": sum(q["status"] == "abstain" for q in requests),
    }


def run(mode="gate"):
    tick = time.perf_counter()
    x, y, z, groups, first, splits, scaler, model, config = prepare()
    setup_start = time.perf_counter()
    model.fit(z[splits["rows"]["train"]], y[splits["rows"]["train"]])
    labels = Labels(model)
    val = np.array(splits["rows"]["validation"])
    pred = model.predict(z[val])
    vm = {
        "roc_auc": float(roc_auc_score(y[val], model.predict_proba(z[val])[:, 1])),
        "balanced_accuracy": float(balanced_accuracy_score(y[val], pred)),
        "class_metrics": classification_report(y[val], pred, output_dict=True),
    }
    old = read(ARTIFACTS / "coursework_v1/model_validation.json")
    vm["matches_v1_metrics"] = all(
        vm[k] == old[k] for k in ["roc_auc", "balanced_accuracy", "class_metrics"]
    )
    assert vm["matches_v1_metrics"]
    save(OUT / "model_validation.json", vm)
    for row in ANCHORS:
        pointbank(row, z, x, labels, config["geometry"][str(row)], scaler)
    tasks = (
        [(26, 0, r) for r in REGIMES]
        if mode == "gate"
        else [(row, seed, r) for row in ANCHORS for seed in [0, 1, 2] for r in REGIMES]
    )
    setup_seconds = time.perf_counter() - setup_start
    created = []
    retained = []
    for row, seed, r in tasks:
        path = OUT / f"bank_{row}_{seed}_{r}.json"
        if path.exists():
            retained.append(path.name)
            continue
        if time.perf_counter() - tick > (360 if mode == "gate" else 900):
            raise RuntimeError("generation wall cap exceeded")
        process_bank(row, seed, r, z, labels, config)
        created.append(path.name)
    summary = summarize()
    summary.update(
        mode=mode,
        created_banks=created,
        retained_banks=retained,
        setup_seconds=setup_seconds,
        elapsed_seconds=time.perf_counter() - tick,
        memory=usage(),
        query_events=labels.events,
        query_totals={
            key: sum(e[key] for e in labels.events)
            for key in [
                "logical_rows",
                "new_unique_vector_queries",
                "cache_hits",
                "native_predict_calls",
            ]
        },
        predictive_diagnostic_calls={
            "predict_calls": 1,
            "predict_proba_calls": 1,
            "rows_each": len(val),
        },
        note="Native model refitted reproducibly for this session; saved gate banks retained without regeneration; events charge actual session calls. Point banks repeated across sessions are charged separately.",
    )
    save(OUT / f"{mode}_run.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["gate", "full"], default="gate")
    args = p.parse_args()
    try:
        run(args.mode)
    except Exception as exc:
        save(OUT / f"{args.mode}_interrupted.json", {"error": repr(exc), "memory": usage()})
        raise
