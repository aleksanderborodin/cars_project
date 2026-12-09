"""Offline qualification of the math interface and full campaign bookkeeping."""

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def pilot(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/agentic_local"
    monkeypatch.syspath_prepend(str(path))
    return importlib.import_module("campaign")


def test_controller_contract(pilot):
    from score import features, load_controller

    from cars.env.protocol import ProtocolConfig

    src = pilot.PLAN.with_name("parent.py").read_text()
    cfg = ProtocolConfig()
    obs = {
        "road": np.zeros((cfg.size, cfg.size)),
        "visible": np.ones((cfg.size, cfg.size)),
        "ego": np.array([25.0, 0.0, 0.0]),
        "previous_action": np.zeros(3),
    }
    obs["road"][:, 28:33] = 1
    result = load_controller(src)(*features(obs, cfg))
    assert np.allclose(result, [0.0, 0.65, 0.0])
    with pytest.raises(ValueError):
        load_controller(src.replace("target = 60.0", "target = __import__('os')"))
    with pytest.raises(ValueError):
        load_controller(src.replace("target = 60.0", "target = previous_gas.real"))


def test_twenty_rounds_resume_and_assess(pilot, monkeypatch, tmp_path):
    import compare
    import evolve
    from records import read, write_json

    root = tmp_path / "runs"
    archive = root / "e20_lineage"
    parent = root / "e20_parent_train"
    archive.mkdir(parents=True)
    source = pilot.PLAN.with_name("parent.py")
    parent_src = source.read_text()
    calls = []

    def mock_score(source, phase, name):
        dest = root / name
        dest.mkdir()
        (dest / "program.py").write_text(source.read_text())
        fitness = float(source.read_text().split("target = ")[1].splitlines()[0])
        summary = dict.fromkeys(
            ("success", "speed", "gas", "brake", "progress", "offroad"), 0.0
        )
        summary["return"] = fitness
        write_json(dest / "summary.json", summary)
        write_json(dest / "episodes.json", [{"return": fitness}] * 20)
        write_json(dest / "seeds.json", list(range(20)))
        write_json(dest / "cost.json", {"native_frames": 0, "decisions": 0})
        return dest

    def mock_propose(cli, folder, prompt):
        n = int(folder.name[-2:])
        assert '"progress":' not in prompt and '"offroad":' not in prompt
        calls.append(n)
        return {
            "source": parent_src.replace("60.0", f"{60 + n}.0"),
            "hypothesis": "Synthetic variant.",
        }

    for mod in (pilot, compare, evolve):
        for key, val in (("ROOT", root), ("ARCHIVE", archive), ("PARENT", parent)):
            monkeypatch.setattr(mod, key, val, raising=False)
    monkeypatch.setattr(evolve, "verified_runtime", lambda: Path("fixture"))
    monkeypatch.setattr(evolve, "propose", mock_propose)
    monkeypatch.setattr(evolve, "score", mock_score)
    monkeypatch.setattr(compare, "score", mock_score)
    mock_score(source, "selection", parent.name)
    compare.grid()
    evolve.evolve(3)
    with pytest.raises(RuntimeError, match="incomplete"):
        compare.assessment()
    evolve.evolve(20)
    evolve.evolve(20)
    assert calls == list(range(1, 21))
    compare.assessment()
    pilot.report()
    pilot.results_sheet(archive)
    assert (archive / "results.html").read_text().count("Synthetic variant") == 20
    assert read(archive / "assessment_freeze.json")["mutator"]["run_id"] == "e20_mut_20"
    assert (
        read(archive / "assessment.json")["paired"]["grid"]["return_difference"] == 5.0
    )
    assert "Synthetic variant" in (archive / "results.md").read_text()

    # A frozen program can fail on a new observation. Keep its failure visible
    # without replacing it, inventing a score or dropping it from the table.
    failed = root / "e20_dev_mutator"
    (failed / "summary.json").unlink()
    write_json(failed / "invalid.json", {"reason": "nonfinite action"})
    write_json(failed / "episodes.json", [])
    write_json(failed / "seeds.json", [0])
    compare.assessment()
    pilot.report()
    pilot.results_sheet(archive)
    assert read(archive / "assessment.json")["paired"] == {}
    assert "Ошибка управления" in (archive / "results.html").read_text()


def test_score_publishes_replayable_run_and_preserves_invalid_program(
    pilot, monkeypatch, tmp_path
):
    import score
    from gymnasium import spaces
    from records import read

    class FixtureEnv:
        def __init__(self, protocol, split, seed):
            self.track_seeds = []
            self.action_space = spaces.Box(
                np.array([-1, 0, 0], np.float32), np.ones(3, np.float32)
            )
            self.last_metrics = {
                "return": 2.5,
                "success": False,
                "progress": 0.1,
                "steps": 4,
                "off_track_steps": 0,
            }

        def reset(self):
            self.track_seeds.append(len(self.track_seeds))
            obs = {
                "ego": np.zeros(3),
                "previous_action": np.zeros(3),
                "road": np.zeros((61, 61)),
                "visible": np.ones((61, 61)),
            }
            return obs, {}

        def step(self, action):
            return {}, 2.5, False, True, {"native_frames": 4}

        def close(self):
            pass

    monkeypatch.setattr(score, "DrivingEnv", FixtureEnv)
    monkeypatch.setattr(score, "ROOT", tmp_path / "fixture")
    src = pilot.PLAN.with_name("parent.py")
    run = score.score(src, "selection", "valid")
    assert read(run / "summary.json")["return"] == 2.5
    assert len(read(run / "seeds.json")) == 6
    assert read(run / "cost.json")["native_frames"] == 24
    assert (run / "source" / pilot.PLAN).exists()
    assert read(run / "config.json")["settings"]["source_sha256"] == pilot.sha256(
        run / "program.py"
    )
    with pytest.raises(FileExistsError):
        score.score(src, "selection", "valid")
    bad = tmp_path / "invalid.py"
    bad.write_text(
        src.read_text().replace("return steer, gas, brake", "return 2, gas, brake")
    )
    failed = score.score(bad, "selection", "invalid")
    assert (failed / "invalid.json").exists()
    assert not (failed / "summary.json").exists()
    assert read(failed / "episodes.json") == []


def test_persistent_native_mutator_resumes_exact_thread(pilot, monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace
    import evolve

    thread_id = "12345678-2222-4333-8444-555555555555"
    calls = []

    def fixture_call(args, *, stdout, **kwargs):
        calls.append(args)
        result = Path(args[args.index("-o") + 1])
        result.write_text(json.dumps({"hypothesis": "fixture", "source": "fixture"}))
        for event in (
            {"type": "thread.started", "thread_id": thread_id},
            {"type": "turn.completed", "usage": {"input_tokens": 8}},
        ):
            stdout.write(json.dumps(event) + "\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(evolve.subprocess, "run", fixture_call)
    for i in [1, 2]:
        folder = tmp_path / f"round_{i:02d}"
        folder.mkdir()
        evolve.propose(Path("fixture-cli"), folder, "feedback")
        assert evolve.read(folder / "thread.json")["thread_id"] == thread_id
    assert "resume" not in calls[0]
    assert "--ephemeral" not in calls[0]
    assert "resume" in calls[1] and thread_id == calls[1][-2]
    evolve.propose(Path("fixture-cli"), folder, "feedback")
    assert len(calls) == 2
