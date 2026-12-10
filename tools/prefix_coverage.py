"""Count extents and measure coverage as row 26 gains nearest training neighbors."""

import argparse
import itertools
import json
from hashlib import sha256
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank_directory", type=Path, help="Completed coursework_v2 output")
    directory = parser.parse_args().bank_directory
    bank_path = directory / "bank_26_0_actual.json"
    root = Path(__file__).resolve().parents[1]
    split_path = root / "data/processed/splits_v1.json"
    bank = json.loads(bank_path.read_bytes())
    roles = json.loads(split_path.read_bytes())["rows"]
    assert (bank["anchor_row"], bank["regime"], bank["seed"]) == (26, "actual", 0)

    reference_rows = bank["evaluation_rows"]
    assert len(reference_rows) == len(set(reference_rows)) == 35
    assert set(reference_rows) <= set(roles["evaluation"])
    assert not set(reference_rows) & (set(bank["selection_rows"]) | set(bank["donor_rows"]) | {26})

    points = bank["construction_x"]
    anchor = points[0]
    distances = [sum((v - a) ** 2 for v, a in zip(row, anchor, strict=True)) for row in points[1:]]
    assert distances == sorted(distances)
    assert abs(distances[-1] ** 0.5 - bank["radius"]) < 1e-12
    assert all(
        sum((v - a) ** 2 for v, a in zip(row, anchor, strict=True)) <= bank["radius"] ** 2
        for row in bank["evaluation_x"]
    )

    matching_rows = {
        row_id
        for row_id, y in zip(reference_rows, bank["evaluation_y"], strict=True)
        if y == bank["target"]
    }

    sweep = []
    for count in range(len(points)):
        cols = list(zip(*points[: count + 1]))
        ranges = [(min(col), max(col)) for col in cols]
        covered = [
            row_id
            for row_id, row in zip(reference_rows, bank["evaluation_x"], strict=True)
            if all(lo <= v <= hi for v, (lo, hi) in zip(row, ranges, strict=True))
        ]
        sweep.append(
            {
                "neighbors": count,
                "covered_rows": covered,
                "matches": len(matching_rows.intersection(covered)),
            }
        )

    assert all(
        set(a["covered_rows"]) <= set(b["covered_rows"]) for a, b in itertools.pairwise(sweep)
    )
    first_covered = next(item["neighbors"] for item in sweep if item["covered_rows"])

    # Every interval extent is an intersection of per-feature lower and upper
    # threshold masks. Represent each extent by an integer bit mask.
    if first_covered > 17:
        raise ValueError("Full extent enumeration is bounded to the verified 18-point context.")
    core = points[: first_covered + 1]
    extents = {0, (1 << len(core)) - 1}
    for column in zip(*core):
        for bound in set(column):
            lower = sum(1 << i for i, value in enumerate(column) if value >= bound)
            upper = sum(1 << i for i, value in enumerate(column) if value <= bound)
            for mask in (lower, upper):
                extents.update(extent & mask for extent in list(extents))

    result = {
        "source_sha256": {
            path.name: sha256(path.read_bytes()).hexdigest() for path in (bank_path, split_path)
        },
        "evaluation_radius": bank["radius"],
        "evaluation_rows": reference_rows,
        "first_nonzero_neighbors": first_covered,
        "concepts_at_first_nonzero": len(extents),
        "prefix_results": sweep,
    }
    output = directory / "row_26_prefix_coverage.json"
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
