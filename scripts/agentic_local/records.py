"""Campaign paths and atomic JSON receipts shared by the scorer and coordinator."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

PLAN = Path("configs/campaigns/agentic-local-2026-12-08/plan.json")
CONFIG = json.loads(PLAN.read_text())
ROOT = Path("runs") / CONFIG["run_method"]
ARCHIVE = ROOT / "e20_lineage"
PARENT = ROOT / "e20_parent_train"


def read(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, value) -> None:
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(value, tmp, indent=2, allow_nan=False, ensure_ascii=False)
        tmp.write("\n")
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)
