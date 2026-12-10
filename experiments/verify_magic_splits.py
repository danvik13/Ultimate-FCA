"""Verification script for MAGIC dataset splits and duplicate-group isolation.

Audits:
1. Raw data SHA-256 against magic_integrity.json.
2. Deduplicated groups vs raw rows.
3. Verification of 0 duplicate-group leakage across main partitions (train, validation, test).
4. Verification of mutual disjointness among pilot roles (pilot_anchors, selection, evaluation).
5. Output written to artifacts/data_checks/magic_splits_verification.json.
"""

import json

import numpy as np

from pslime.data import SEED, frozen_splits, load_data
from pslime.paths import ARTIFACTS, ROOT


def verify_splits():
    out_dir = ARTIFACTS / "data_checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "magic_splits_verification.json"

    # 1. Load data & verify SHA-256
    x, y, groups, first, digest = load_data(ROOT)
    audit = json.loads((ROOT / "data/raw/magic_integrity.json").read_text())
    assert digest == audit["sha256_data"], "Data SHA-256 mismatch!"

    # 2. Frozen splits
    splits, splits_digest = frozen_splits(ROOT, y, groups, first, digest)

    # 3. Duplicate groups audit
    # Find all groups with count > 1
    group_counts = np.bincount(groups)
    duplicate_group_ids = np.where(group_counts > 1)[0]
    total_duplicate_groups = len(duplicate_group_ids)
    total_duplicate_rows = int(np.sum(group_counts[duplicate_group_ids]))

    # Verify duplicate groups containment
    main_partitions = ["train", "validation", "test"]
    partition_groups = {p: set(splits["groups"][p]) for p in main_partitions}
    partition_rows = {p: set(splits["rows"][p]) for p in main_partitions}

    # Cross-partition group leakage
    leakage = {
        f"{p1}_{p2}": len(partition_groups[p1] & partition_groups[p2])
        for i, p1 in enumerate(main_partitions)
        for p2 in main_partitions[i + 1 :]
    }

    # Duplicate groups cross-partition leakage
    dup_leakage = {}
    for i, p1 in enumerate(main_partitions):
        for p2 in main_partitions[i + 1 :]:
            cross_dups = (partition_groups[p1] & partition_groups[p2]) & set(duplicate_group_ids)
            dup_leakage[f"{p1}_{p2}"] = len(cross_dups)

    # Check that each duplicate group is entirely contained in one partition
    group_to_partition = {}
    for p in main_partitions:
        for g in partition_groups[p]:
            group_to_partition[g] = p

    split_clean = True
    for g in duplicate_group_ids:
        rows_in_g = np.where(groups == g)[0]
        # Check that all rows belong to the same partition
        partitions_for_rows = {
            p for r in rows_in_g for p in main_partitions if r in partition_rows[p]
        }
        if len(partitions_for_rows) != 1:
            split_clean = False

    # 4. Role Disjointness in Validation Split
    roles = ["pilot_anchors", "selection", "evaluation"]
    role_groups = {r: set(splits["groups"][r]) for r in roles}
    role_rows = {r: set(splits["rows"][r]) for r in roles}

    role_overlap_groups = {
        f"{r1}_{r2}": len(role_groups[r1] & role_groups[r2])
        for i, r1 in enumerate(roles)
        for r2 in roles[i + 1 :]
    }
    role_overlap_rows = {
        f"{r1}_{r2}": len(role_rows[r1] & role_rows[r2])
        for i, r1 in enumerate(roles)
        for r2 in roles[i + 1 :]
    }

    all_roles_disjoint = all(count == 0 for count in role_overlap_groups.values()) and all(
        count == 0 for count in role_overlap_rows.values()
    )

    # Role union check against validation
    role_group_union = set.union(*role_groups.values())
    val_group_set = partition_groups["validation"]
    roles_cover_val = role_group_union == val_group_set

    # Compile report
    report = {
        "status": "PASS" if (split_clean and all_roles_disjoint and roles_cover_val) else "FAIL",
        "data_sha256": digest,
        "splits_sha256": splits_digest,
        "seed": SEED,
        "dataset_statistics": {
            "total_rows": len(x),
            "unique_feature_vectors": len(first),
            "duplicate_groups_count": total_duplicate_groups,
            "duplicate_rows_count": total_duplicate_rows,
        },
        "partition_sizes": {
            p: {"rows": len(splits["rows"][p]), "groups": len(splits["groups"][p])}
            for p in main_partitions
        },
        "role_sizes": {
            r: {"rows": len(splits["rows"][r]), "groups": len(splits["groups"][r])} for r in roles
        },
        "cross_partition_group_leakage": leakage,
        "duplicate_group_cross_leakage": dup_leakage,
        "duplicate_groups_cleanly_contained": split_clean,
        "role_group_overlaps": role_overlap_groups,
        "role_row_overlaps": role_overlap_rows,
        "roles_mutually_disjoint": all_roles_disjoint,
        "roles_cover_validation_exactly": roles_cover_val,
    }

    out_file.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    assert report["status"] == "PASS", "Split verification failed!"
    print(f"\nVerification artifact saved to {out_file}")


if __name__ == "__main__":
    verify_splits()
