"""Filesystem locations shared by the experiment entry points."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = Path(os.environ.get("PSLIME_ARTIFACTS", ROOT / "artifacts")).expanduser().resolve()
