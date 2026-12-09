"""Fit the declared 20-cell conventional control, then assess frozen winners."""

import itertools
import tempfile
from pathlib import Path

import numpy as np
from records import ARCHIVE, CONFIG, PARENT, ROOT, read, write_json
from score import score

from cars.training import sha256


def run_once(source: Path, phase: str, run_id: str) -> Path:
    dest = ROOT / run_id
    if not dest.exists():
        return score(source, phase, run_id)
    if sha256(source) != sha256(dest / "program.py") or not any(
        (dest / name).is_file() for name in ("summary.json", "invalid.json")
    ):
        raise RuntimeError(f"Incomplete or conflicting run {dest}")
    return dest


def grid() -> None:
    base = (PARENT / "program.py").read_text()
    incumbent = PARENT
    cells = []
    values = CONFIG["comparison"]
    for speed, gain in itertools.product(values["target_speed"], values["steer_gain"]):
        source = base.replace("target = 60.0", f"target = {speed:.1f}").replace(
            "steer = steer_ref", f"steer = clip({gain:.1f} * steer_ref, -1.0, 1.0)"
        )
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "control.py"
            path.write_text(source)
            run = run_once(path, "selection", f"e20_grid_v{speed}_g{round(10 * gain)}")
        result = read(run / "summary.json")
        cells.append(
            {
                "speed": speed,
                "gain": gain,
                "run_id": run.name,
                "return": result["return"],
            }
        )
        if result["return"] > read(incumbent / "summary.json")["return"]:
            incumbent = run
    write_json(ARCHIVE / "grid.json", {"incumbent": incumbent.name, "cells": cells})


def assessment() -> None:
    progress = read(ARCHIVE / "progress.json")
    if progress["completed"] != CONFIG["iterations"]:
        raise RuntimeError("The mutation campaign is incomplete")
    selection = {
        "parent": PARENT.name,
        "grid": read(ARCHIVE / "grid.json")["incumbent"],
        "mutator": progress["incumbent"],
    }
    manifest = {
        label: {"run_id": rid, "sha256": sha256(ROOT / rid / "program.py")}
        for label, rid in selection.items()
    }
    frozen = ARCHIVE / "assessment_freeze.json"
    if frozen.exists():
        if read(frozen) != manifest:
            raise ValueError("Frozen assessment changed")
    else:
        write_json(frozen, manifest)
    runs = {
        label: run_once(ROOT / rid / "program.py", "assessment", f"e20_dev_{label}")
        for label, rid in selection.items()
    }
    episodes = {k: read(p / "episodes.json") for k, p in runs.items()}
    seeds = read(runs["parent"] / "seeds.json")
    count = CONFIG["assessment_development_episodes"]
    if len(seeds) != count:
        raise RuntimeError("Reference assessment incomplete")
    metrics = {}
    for key, path in runs.items():
        actual_seeds = read(path / "seeds.json")
        if actual_seeds != seeds[: len(actual_seeds)]:
            raise RuntimeError("Assessment seeds differ")
        if (path / "invalid.json").exists():
            metrics[key] = {
                "invalid": read(path / "invalid.json")["reason"],
                "complete_episodes": len(episodes[key]),
            }
        else:
            if len(actual_seeds) != count or len(episodes[key]) != count:
                raise RuntimeError("Incomplete assessment")
            metrics[key] = read(path / "summary.json")
    report = {"freeze": manifest, "metrics": metrics, "paired": {}}
    for other in ("parent", "grid"):
        if "invalid" in metrics["mutator"] or "invalid" in metrics[other]:
            continue
        diff = np.array(
            [
                a["return"] - b["return"]
                for a, b in zip(episodes["mutator"], episodes[other], strict=True)
            ]
        )
        rng = np.random.default_rng(20261208)
        interval = np.quantile(
            rng.choice(diff, (10000, len(diff))).mean(axis=1), [0.025, 0.975]
        )
        report["paired"][other] = {
            "return_difference": float(diff.mean()),
            "descriptive_track_bootstrap_95": interval.tolist(),
            "wins": int(sum(diff > 0)),
            "ties": int(sum(diff == 0)),
            "losses": int(sum(diff < 0)),
        }
    write_json(ARCHIVE / "assessment.json", report)
    print(report, flush=True)
