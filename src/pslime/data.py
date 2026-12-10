"""Frozen group-stratified partitions with no duplicate-vector leakage."""

import hashlib
import json

import numpy as np
from sklearn.model_selection import train_test_split

FEATURES = [
    "fLength",
    "fWidth",
    "fSize",
    "fConc",
    "fConc1",
    "fAsym",
    "fM3Long",
    "fM3Trans",
    "fAlpha",
    "fDist",
]
SEED = 20261104


def load_data(root):
    path = root / "data/raw/magic04.data"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    audit = json.loads((root / "data/raw/magic_integrity.json").read_text())
    if digest != audit["sha256_data"]:
        raise ValueError("Raw data differs from integrity audit")
    raw = np.loadtxt(path, delimiter=",", dtype=str)
    x, y = raw[:, :10].astype(float), (raw[:, 10] == "g").astype(int)
    if not np.isfinite(x).all() or not set(raw[:, 10]) <= {"g", "h"}:
        raise ValueError("Invalid data")
    _unique, first, groups = np.unique(x, axis=0, return_index=True, return_inverse=True)
    if not np.array_equal(y, y[first][groups]):
        raise ValueError("Conflicting labels in a feature group")
    return x, y, groups, first, digest


def frozen_splits(root, y, groups, first, digest):
    path = root / "data/processed/splits_v1.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["data_sha256"] != digest or saved["seed"] != SEED:
            raise ValueError("Frozen split mismatch")
    else:
        ids = np.arange(len(first))
        train, other = train_test_split(ids, test_size=0.4, random_state=SEED, stratify=y[first])
        val, test = train_test_split(
            other, test_size=0.5, random_state=SEED + 1, stratify=y[first][other]
        )
        anchors, refs = train_test_split(
            val, test_size=0.8, random_state=SEED + 2, stratify=y[first][val]
        )
        selection, evaluation = train_test_split(
            refs, test_size=0.5, random_state=SEED + 3, stratify=y[first][refs]
        )
        saved = {
            "seed": SEED,
            "data_sha256": digest,
            "policy": "Stratified unique-vector groups; retain all original rows per group. Validation roles disjoint by group.",
            "groups": {
                name: sorted(map(int, ids))
                for name, ids in [
                    ("train", train),
                    ("validation", val),
                    ("test", test),
                    ("pilot_anchors", anchors),
                    ("selection", selection),
                    ("evaluation", evaluation),
                ]
            },
        }
        saved["rows"] = {
            name: np.flatnonzero(np.isin(groups, ids)).tolist()
            for name, ids in saved["groups"].items()
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(saved, indent=2) + "\n")
    for family in [("train", "validation", "test"), ("pilot_anchors", "selection", "evaluation")]:
        sets = [set(saved["groups"][name]) for name in family]
        assert all(not a & b for i, a in enumerate(sets) for b in sets[i + 1 :])
        assert set.union(*sets) == (
            set(range(len(first))) if family[0] == "train" else set(saved["groups"]["validation"])
        )
    for name, group_ids in saved["groups"].items():
        expected_rows = np.flatnonzero(np.isin(groups, group_ids)).tolist()
        if saved["rows"][name] != expected_rows:
            raise ValueError(f"Frozen row/group assignment mismatch: {name}")
    return saved, hashlib.sha256(path.read_bytes()).hexdigest()
