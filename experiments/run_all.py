"""Reproduce the empirical studies and their checks in a fresh artifact directory."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stages(out):
    def script(name, *args):
        return ["experiments/" + name + ".py", *args]

    return {
        "coursework": [
            script("verify_magic_splits"),
            script("build_coursework_bundle"),
            script("coursework_v2/pipeline", "--mode", "gate"),
            script("coursework_v2/pipeline", "--mode", "full"),
            ["tools/prefix_coverage.py", str(out / "coursework_v2")],
            script("verify_coursework_pipeline"),
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Fresh directory (default: timestamped artifacts/run-...)"
    )
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent independent study groups")
    parser.add_argument(
        "--group",
        action="append",
        choices=stages(ROOT),
        help="Run only this group (repeatable). By default all groups run.",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = (args.output or ROOT / "artifacts" / f"run-{stamp}").resolve()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("The experimental checks require assertions to be enabled.")
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Choose a fresh output directory. {out} already exists.")
    print(f"Experiment outputs: {out}", flush=True)
    (out / "logs").mkdir()
    (out / "reports").mkdir()
    env = dict(
        os.environ,
        PSLIME_ARTIFACTS=str(out),
        PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT / "experiments")]),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )

    def group(item):
        name, commands = item
        records = []
        for i, command in enumerate(commands, 1):
            log = out / "logs" / f"{name}-{i:02}.log"
            start = time.monotonic()
            print(f"[{name}] {' '.join(command)}", flush=True)
            with log.open("w") as stream:
                code = subprocess.run(
                    [sys.executable, *command],
                    cwd=ROOT,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                ).returncode
            records.append(
                {
                    "arguments": command,
                    "seconds": time.monotonic() - start,
                    "return_code": code,
                    "log": str(log.relative_to(out)),
                }
            )
            progress = out / "logs" / f"{name}-stages.json"
            temporary = progress.with_suffix(".tmp")
            temporary.write_text(json.dumps(records, indent=2) + "\n")
            temporary.replace(progress)
            if code:
                print(f"[{name}] failed. See {log}", file=sys.stderr, flush=True)
                break
        return name, records

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        commands = stages(out)
        selected = dict.fromkeys(args.group or commands)
        results = dict(executor.map(group, ((name, commands[name]) for name in selected)))
    success = all(
        stage["return_code"] == 0 for group_records in results.values() for stage in group_records
    )
    files = {
        str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob("*"))
        if p.is_file()
    }
    manifest = {
        "success": success,
        "groups": results,
        "sha256": files,
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "scipy", "scikit-learn")},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
