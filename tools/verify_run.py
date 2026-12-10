"""Verify every recorded empirical output and print the completed stage counts."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    root = parser.parse_args().run_directory.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if not manifest["success"] or not manifest["sha256"] or not manifest["groups"]:
        raise ValueError(f"Incomplete run in {root}")
    for name, digest in manifest["sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Path outside the run directory: {name}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
    for group, records in manifest["groups"].items():
        if not records or any(
            stage["return_code"] != 0 or stage["log"] not in manifest["sha256"] for stage in records
        ):
            raise ValueError(f"Incomplete stage records in {group}")
        print(f"{group}: {len(records)} completed stages")
    print(f"Verified {len(manifest['sha256'])} file digests.")


if __name__ == "__main__":
    main()
