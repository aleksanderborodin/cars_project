"""Entrypoint for the separately authorized 20-round local code-evolution pilot."""

import argparse
import fcntl
import json
import platform
import sys
from contextlib import contextmanager
from pathlib import Path

from compare import assessment, grid, run_once
from evolve import evolve, verified_runtime
from records import ARCHIVE, CONFIG, PARENT, PLAN, ROOT, read, write_json
from result_view import results_sheet
from score import load_controller

from cars.env.partitions import Partitions, TrainingStream
from cars.training import sha256

LOCK = PLAN.with_name("launch-lock.json")


def identities():
    sources = [
        *sorted(Path("src/cars").rglob("*.py")),
        *sorted(Path(__file__).parent.resolve().glob("*.py")),
        PLAN,
        PLAN.with_name("parent.py"),
        PLAN.with_name("runtime.json"),
        Path("uv.lock"),
        Path("pyproject.toml"),
    ]
    return {str(p.resolve().relative_to(Path.cwd())): sha256(p) for p in sources}


def preflight():
    cli = verified_runtime()
    if read(LOCK) != identities():
        raise RuntimeError("Campaign sources differ from the prepared source lock")
    if (
        CONFIG["iterations"] != 20
        or CONFIG["mutator_model"] != "gpt-6.2-sol"
        or CONFIG["reasoning_effort"] != "high"
    ):
        raise RuntimeError("Incorrect mutator settings")
    controller = load_controller(PLAN.with_name("parent.py").read_text())
    if controller(60.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 25.0) != (
        0.1,
        0.0,
        0.0,
    ):
        raise RuntimeError("Parent controller smoke test failed")
    train = TrainingStream(CONFIG["train_stream_seed"])
    seeds = {train.sample() for _ in range(CONFIG["selection_train_episodes"])}
    dev = Partitions().seeds("development", CONFIG["assessment_development_episodes"])
    if seeds.intersection(dev) or len(seeds) != CONFIG["selection_train_episodes"]:
        raise RuntimeError("Track panels overlap")
    return {
        "model": CONFIG["mutator_model"],
        "reasoning": CONFIG["reasoning_effort"],
        "cli": str(cli),
        "version": CONFIG["cli"],
        "source_files": len(read(LOCK)),
        "python": sys.version.split()[0],
        "host": platform.machine(),
        "selection_tracks": len(seeds),
        "assessment_tracks": len(dev),
        "iterations": CONFIG["iterations"],
        "production_directory_exists": ROOT.exists(),
    }


@contextmanager
def campaign_lock():
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def report():
    final = read(ARCHIVE / "assessment.json")
    lines = [
        "# Agentic CarRacing controller evolution",
        "",
        "One lineage, six training tracks for selection, 20 development tracks for paired assessment.",
        "",
        "| Assessment arm | Frozen source | Mean return | Finished / 20 |",
        "|---|---|---:|---:|",
    ]
    for key, metrics in final["metrics"].items():
        if "invalid" in metrics:
            lines.append(
                f"| {key} | {final['freeze'][key]['run_id']} | invalid after {metrics['complete_episodes']} episodes | unavailable |"
            )
            continue
        lines.append(
            f"| {key} | {final['freeze'][key]['run_id']} | {metrics['return']:.2f} | {round(20 * metrics['success'])} |"
        )
    for key, pair in final["paired"].items():
        lo, hi = pair["descriptive_track_bootstrap_95"]
        lines.append(
            f"\nMutator minus {key}: {pair['return_difference']:+.2f}, descriptive paired-track 95% interval [{lo:.2f}, {hi:.2f}]."
        )
    lines += [
        "",
        "| Round | Incumbent before mutation | Training return | Hypothesis |",
        "|---:|---|---:|---|",
    ]
    for i in range(1, 21):
        row = read(ARCHIVE / f"round_{i:02d}" / "outcome.json")
        fitness = f"{row['summary']['return']:.2f}" if row["summary"] else "invalid"
        lines.append(
            f"| {i} | {row['incumbent_before']} | {fitness} | {row['hypothesis'].replace('|', '/').replace(chr(10), ' ')} |"
        )
    # Include interrupted scorer attempts in the resource accounting when a cost receipt exists.
    costs = [read(p) for p in ROOT.glob("*/cost.json")] + [
        read(p) for p in (ROOT / "attempts").rglob("cost.json")
    ]
    calls = [read(p) for p in ARCHIVE.glob("round_*/attempt_*/call.json")]
    lines += [
        "",
        f"Recorded cost: {sum(c['native_frames'] for c in costs):,} native frames, {sum(c['decisions'] for c in costs):,} environment decisions and zero simulated physics steps.",
        f"{len(calls)} mutator calls have timing receipts ({sum(c['seconds'] for c in calls) / 60:.1f} minutes). Incomplete attempts without receipts can add unmeasured cost.",
        "",
        CONFIG["limits"],
    ]
    (ARCHIVE / "results.md").write_text("\n".join(lines) + "\n")


def run():
    ready = preflight()
    with campaign_lock():
        ARCHIVE.mkdir(exist_ok=True)
        binding = ARCHIVE / "launch.json"
        if binding.exists():
            if read(binding)["sources"] != read(LOCK):
                raise RuntimeError("Launch identity changed")
        else:
            write_json(binding, {"ready": ready, "sources": read(LOCK), "plan": CONFIG})
        run_once(PLAN.with_name("parent.py"), "selection", PARENT.name)
        grid()
        evolve(CONFIG["iterations"])
        assessment()
        report()
        results_sheet(ARCHIVE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["check", "status", "run"], nargs="?", default="check"
    )
    command = parser.parse_args().command
    if command == "run":
        run()
    elif command == "check":
        print(json.dumps(preflight(), indent=2))
    else:
        progress = ARCHIVE / "progress.json"
        print(
            json.dumps(
                {
                    "started": (ARCHIVE / "launch.json").exists(),
                    "mutation_progress": read(progress) if progress.exists() else None,
                    "assessment_complete": (ARCHIVE / "results.md").exists(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
