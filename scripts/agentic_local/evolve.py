"""Twenty mutation turns in one pinned Codex thread, with host-side selection."""

import hashlib
import json
import subprocess
import time
from pathlib import Path
from uuid import UUID

from records import ARCHIVE, CONFIG, PARENT, PLAN, ROOT, read, write_json
from score import score

from cars.training import sha256

NATIVE_ROOT = (Path("runs/codex-runtimes") / CONFIG["runtime_sha256"]).resolve()
SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "string"} for k in ("hypothesis", "source")},
    "required": ["hypothesis", "source"],
    "additionalProperties": False,
}


def verified_runtime():
    manifest = read(NATIVE_ROOT / "manifest.json")
    expected = read(PLAN.with_name("runtime.json"))
    canonical = json.dumps(
        expected, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    if hashlib.sha256(canonical).hexdigest() != CONFIG[
        "runtime_sha256"
    ] or manifest != {**expected, "sha256": CONFIG["runtime_sha256"]}:
        raise RuntimeError("Runtime differs from campaign pin")
    for name, value in expected["files"].items():
        if sha256(NATIVE_ROOT / name) != value["sha256"]:
            raise RuntimeError("Native executable digest mismatch")
    cli = NATIVE_ROOT / "bin/codex"
    if subprocess.check_output([cli, "--version"], text=True).strip() != CONFIG["cli"]:
        raise RuntimeError("CLI version mismatch")
    return cli


def prompt_for(round_no, incumbent, archive):
    history = []
    for row in archive:
        if row["run_id"] != incumbent and row is not archive[-1]:
            continue
        record = dict(row)
        if row.get("summary"):
            record["summary"] = {
                k: row["summary"][k]
                for k in ("return", "success", "speed", "gas", "brake")
            }
        record["source"] = (ROOT / row["run_id"] / "program.py").read_text()
        history.append(record)
    return f"""You are the sole code mutator for a simulation-only Gymnasium CarRacing experiment.
Mutation turn {round_no} of {CONFIG["iterations"]} in one continuing Codex thread. Remember prior hypotheses and use the measured feedback below. Return JSON with hypothesis and a complete Python function.
The host scores this code for mean official return on the same six train tracks. Final development scores are unavailable.
Use only supplied evidence. No tools, file access or outside data. Do not encode episode or track identity.
Your program must differ from previously evaluated source. Start with the incumbent or any archived parent. State which and why.
Frozen predictor: local road centreline in vehicle coordinates from a 30 m mask. Shared inputs:
v=forward velocity m/s, lateral=left velocity, yaw=angular velocity rad/s; three previous applied actions; steer_ref=standard speed-dependent pure-pursuit steer (negative means left); near,mid,far=lateral road-centre offsets in metres, interpolated at 7,15,25 m forward (constant endpoint when unavailable); reach=last visible reconstructed path forward distance. No memory except previous action. Required return tuple: steer in [-1,1], gas and brake in [0,1]. No reward shaping.
Use EXACT signature as incumbent, one def, no annotations, imports, recursion, loops, collections other than the return tuple, or attribute access. Numeric variables, arithmetic, if/else, comparisons and calls to abs/min/max/clip/atan/atan2/sqrt/sin/cos/tanh/exp/copysign/hypot/log1p/radians allowed; pow only with literal exponent 0..4. Keep code clear. A genuine algorithm change encouraged; 1600 AST nodes maximum.
Choose your own hypothesis and patch. The experimenter does not supply mutations. Metrics are real. No imagined feedback.
Incumbent {incumbent}; current incumbent and last scored submission (aggregate return, success fraction, observed forward speed and mean gas/brake):
{json.dumps(history, ensure_ascii=False)}
"""


def propose(cli, folder, prompt):
    prompt_path = folder / "prompt.txt"
    if prompt_path.exists() and prompt_path.read_text() != prompt:
        raise RuntimeError("Prompt changed on restart")
    prompt_path.write_text(prompt)
    target = folder / "proposal.json"
    state = folder.parent / "thread.json"
    # Recover the original ID even if the host stopped during the first turn.
    ids = set()
    if state.exists():
        ids.add(read(state)["thread_id"])
    for log in folder.glob("attempt_*/events.jsonl"):
        for line in log.read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "thread.started":
                ids.add(str(UUID(event["thread_id"])))
    if len(ids) > 1:
        raise RuntimeError("Multiple threads recorded for one persistent campaign")
    thread_id = next(iter(ids), None)
    if folder.name != "round_01" and not thread_id:
        raise RuntimeError(
            "Previous mutation thread is missing; refusing to start a new one"
        )
    if target.exists():
        if not state.exists() or read(folder / "thread.json")["thread_id"] != thread_id:
            raise RuntimeError("Unbound saved proposal")
        return read(target)
    attempt_dir = folder / f"attempt_{len(list(folder.glob('attempt_*'))) + 1:02d}"
    attempt_dir.mkdir()
    cwd = (folder.parent / "mutator-work").resolve()
    cwd.mkdir(exist_ok=True)
    schema = Path(cwd) / "schema.json"
    write_json(schema, SCHEMA)
    result = (attempt_dir / "reply.json").resolve()
    args = [
        str(cli),
        "exec",
        "--sandbox",
        "read-only",
        *(["resume"] if thread_id else []),
        "--ignore-user-config",
        "--ignore-rules",
        "--skip-git-repo-check",
        "--model",
        CONFIG["mutator_model"],
        "-c",
        'model_reasoning_effort="high"',
        "-c",
        'web_search="disabled"',
        "-c",
        "project_doc_max_bytes=0",
        "--disable",
        "shell_tool",
        "--disable",
        "unified_exec",
        "--disable",
        "apps",
        "--disable",
        "plugins",
        "--disable",
        "multi_agent",
        "--output-schema",
        str(schema),
        "-o",
        str(result),
        "--json",
        *([thread_id] if thread_id else []),
        "-",
    ]
    start = time.monotonic()
    with (
        (attempt_dir / "events.jsonl").open("w") as out,
        (attempt_dir / "stderr.log").open("w") as err,
    ):
        call = subprocess.run(
            args,
            input=prompt,
            text=True,
            cwd=cwd,
            stdout=out,
            stderr=err,
            timeout=1800,
            check=False,
        )
    write_json(
        attempt_dir / "call.json",
        {
            "cli": CONFIG["cli"],
            "model": CONFIG["mutator_model"],
            "reasoning": "high",
            "exit_code": call.returncode,
            "seconds": time.monotonic() - start,
        },
    )
    if call.returncode or not result.is_file():
        raise RuntimeError(f"Native mutator failed; see {attempt_dir}")
    events = [
        json.loads(line)
        for line in (attempt_dir / "events.jsonl").read_text().splitlines()
        if line.strip()
    ]
    reported_ids = {
        str(UUID(e["thread_id"])) for e in events if e["type"] == "thread.started"
    }
    if len(reported_ids) != 1 or thread_id and reported_ids != {thread_id}:
        raise RuntimeError("Returned Codex thread differs from the intended session")
    actual = reported_ids.pop()
    if not state.exists():
        write_json(state, {"thread_id": actual})
    write_json(
        folder / "thread.json",
        {
            "thread_id": actual,
            "requested_resume": thread_id,
            "attempt": attempt_dir.name,
        },
    )
    usage = [
        e["usage"] for e in events if e["type"] == "turn.completed" and "usage" in e
    ]
    disallowed = [
        e.get("item", {}).get("type")
        for e in events
        if e["type"] in ("item.started", "item.completed")
        and e.get("item", {}).get("type")
        not in ("agent_message", "reasoning", "plan", "todo_list")
    ]
    if not usage or disallowed:
        raise RuntimeError(f"Unverified or tool-using proposal: {attempt_dir}")
    write_json(attempt_dir / "usage.json", usage)
    response = read(result)
    if set(response) != {"hypothesis", "source"} or not all(
        isinstance(v, str) and v for v in response.values()
    ):
        raise RuntimeError("Incomplete native response")
    write_json(target, response)
    return response


def evolve(rounds: int):
    cli = verified_runtime()
    ARCHIVE.mkdir(exist_ok=True)
    plan_path = ARCHIVE / "config.json"
    if plan_path.exists() and read(plan_path) != CONFIG:
        raise RuntimeError("Frozen plan mismatch")
    if not plan_path.exists():
        write_json(plan_path, CONFIG)
    history = [
        {
            "run_id": PARENT.name,
            "hypothesis": "Unmodified constant-speed pursuit",
            "summary": read(PARENT / "summary.json"),
        }
    ]
    incumbent = history[0]
    for i in range(1, rounds + 1):
        folder = ARCHIVE / f"round_{i:02d}"
        folder.mkdir(exist_ok=True)
        record = folder / "outcome.json"
        if record.exists():
            row = read(record)
            if (
                row["incumbent_before"] != incumbent["run_id"]
                or sha256(ROOT / row["run_id"] / "program.py") != row["sha256"]
                or row["sha256"] != sha256(folder / "program.py")
            ):
                raise RuntimeError("Archived lineage mismatch")
            if row["summary"] is not None and row["summary"] != read(
                ROOT / row["run_id"] / "summary.json"
            ):
                raise RuntimeError("Archived fitness mismatch")
        else:
            proposal = propose(cli, folder, prompt_for(i, incumbent["run_id"], history))
            candidate = folder / "program.py"
            if candidate.exists() and candidate.read_text() != proposal["source"]:
                raise RuntimeError("Frozen proposal changed")
            candidate.write_text(proposal["source"])
            run_id = f"e20_mut_{i:02d}"
            score_path = ROOT / run_id
            row = {
                "round": i,
                "run_id": run_id,
                "incumbent_before": incumbent["run_id"],
                "hypothesis": proposal["hypothesis"],
                "sha256": sha256(candidate),
                "summary": None,
            }
            if (
                score_path.exists()
                and sha256(score_path / "program.py") != row["sha256"]
            ):
                raise RuntimeError("Scored program mismatch")
            if not score_path.exists():
                score(candidate, "selection", run_id)
            if (score_path / "invalid.json").exists():
                row["error"] = read(score_path / "invalid.json")["reason"]
            else:
                row["summary"] = read(score_path / "summary.json")
            if any(
                sha256(ROOT / r["run_id"] / "program.py") == row["sha256"]
                for r in history
            ):
                row.update(summary=None, error="Duplicate source")
            write_json(record, row)
        if (
            row.get("summary")
            and row["summary"]["return"] > incumbent["summary"]["return"]
        ):
            incumbent = row
        history.append(row)
        print(
            f"Round {i}: {row['run_id']} = {row['summary'] and round(row['summary']['return'], 2)}; incumbent {incumbent['run_id']}",
            flush=True,
        )
        write_json(
            ARCHIVE / "progress.json",
            {"completed": i, "incumbent": incumbent["run_id"]},
        )
