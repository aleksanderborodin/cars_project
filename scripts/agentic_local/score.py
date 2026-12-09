"""Score a math-only local controller on one of the pilot's two fixed panels."""

import argparse
import ast
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from records import PLAN, ROOT, write_json

from cars.env.protocol import DrivingEnv, ProtocolConfig
from cars.planning.local import centreline, extend
from cars.research.artifacts import begin_run
from cars.training import sha256


class InvalidController(ValueError):
    """Candidate failed validation or returned an invalid action."""


ARGS = [
    "v",
    "lateral",
    "yaw",
    "previous_steer",
    "previous_gas",
    "previous_brake",
    "steer_ref",
    "near",
    "mid",
    "far",
    "reach",
]
FUNCTIONS = {
    key: getattr(math, key)
    for key in (
        "atan",
        "atan2",
        "sqrt",
        "sin",
        "cos",
        "tanh",
        "exp",
        "copysign",
        "hypot",
        "log1p",
        "radians",
    )
}
FUNCTIONS.update(abs=abs, min=min, max=max, clip=lambda v, lo, hi: min(max(v, lo), hi))
NODES = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Assign,
    ast.Return,
    ast.If,
    ast.IfExp,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Call,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Eq,
    ast.NotEq,
    ast.Tuple,
    ast.Expr,
    ast.AugAssign,
)


def load_controller(source: str):
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("Expected one drive function")
    fn = tree.body[0]
    if (
        fn.name != "drive"
        or [p.arg for p in fn.args.args] != ARGS
        or fn.decorator_list
        or fn.args.defaults
        or fn.args.vararg
        or fn.args.kwarg
        or fn.args.kwonlyargs
        or fn.args.posonlyargs
        or fn.returns
        or any(p.annotation for p in fn.args.args)
    ):
        raise ValueError("Unsupported function signature")
    nodes = list(ast.walk(tree))
    if len(nodes) > 1600:
        raise ValueError("Program exceeds the node budget")
    for node in nodes:
        if (
            not isinstance(node, NODES)
            or isinstance(node, ast.FunctionDef)
            and node is not fn
        ):
            raise ValueError(f"Unsupported syntax: {type(node).__name__}")
        if isinstance(node, ast.Call) and (
            not isinstance(node.func, ast.Name)
            or node.func.id not in FUNCTIONS
            or node.keywords
        ):
            raise ValueError("Only declared math primitives can be called")
        if isinstance(node, ast.Name) and (
            node.id.startswith("_")
            or isinstance(node.ctx, ast.Store)
            and node.id in FUNCTIONS
        ):
            raise ValueError("Reserved name")
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and not (
                fn.body
                and isinstance(fn.body[0], ast.Expr)
                and fn.body[0].value is node
            )
        ):
            raise ValueError("Strings only allowed as a function docstring")
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (float, int))
            and not -1e8 <= node.value <= 1e8
        ):
            raise ValueError("Numeric literal out of bounds")
        if isinstance(node, ast.Tuple) and not any(
            isinstance(n, ast.Return) and n.value is node and len(node.elts) == 3
            for n in nodes
        ):
            raise ValueError("Tuple only allowed as the returned three actions")
        if isinstance(node, ast.Constant) and not isinstance(
            node.value, (int, float, str)
        ):
            raise InvalidController("Unsupported constant")
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Pow)
            and (
                not isinstance(node.right, ast.Constant)
                or type(node.right.value) not in (int, float)
                or not 0 <= node.right.value <= 4
            )
        ):
            raise ValueError("Use literal exponents between zero and four")
    for node in nodes:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            node.value = float(node.value)
    scope = {"__builtins__": {}, **FUNCTIONS}
    exec(compile(tree, "<frozen-controller>", "exec", optimize=2), scope)  # noqa: S102 - validated numeric AST
    return scope["drive"]


def features(obs, protocol):
    path = centreline(obs, protocol)
    ref = extend(path)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ref, axis=0), axis=1))]
    nearest = np.argmin(np.sum(ref**2, axis=1))
    v, lateral, yaw = map(float, obs["ego"])
    j = min(len(ref) - 1, np.searchsorted(arc, arc[nearest] + 4 + 0.22 * max(v, 0)))
    forward, left = ref[j]
    steer = -np.arctan(8 * left / max(forward**2 + left**2, 1.0))
    offsets = np.interp([7.0, 15.0, 25.0], path[:, 0], path[:, 1])
    return (
        v,
        lateral,
        yaw,
        *map(float, obs["previous_action"]),
        float(np.clip(steer, -1, 1)),
        *map(float, offsets),
        float(path[-1, 0]),
    )


def score(source: Path, phase: str, run_id: str):
    cfg = json.loads(PLAN.read_text())
    protocol = ProtocolConfig()
    train = phase == "selection"
    split = "train" if train else "development"
    count = cfg[
        "selection_train_episodes" if train else "assessment_development_episodes"
    ]
    if phase not in ("selection", "assessment"):
        raise ValueError("Invalid phase")
    final = ROOT / run_id
    if final.exists():
        raise FileExistsError(final)
    attempts = ROOT / "attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=run_id + "-", dir=attempts))
    root = begin_run(
        cfg["run_method"],
        run_id,
        protocol,
        {
            "partition": split,
            "phase": phase,
            "episodes": count,
            "stream_seed": cfg["train_stream_seed"],
            "source_sha256": sha256(source),
            "plan": cfg,
            "replay": "Use the frozen score.py, PLAN and program.py with a new run ID and the same phase.",
        },
        runs_dir=stage,
    )
    shutil.copyfile(source, root / "program.py")
    shutil.copyfile(__file__, root / "score.py")
    shutil.copyfile(Path(__file__).with_name("records.py"), root / "records.py")
    dest = root / "source" / PLAN
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PLAN, dest)
    rows = []
    env = DrivingEnv(protocol, split, seed=cfg["train_stream_seed"])
    start = time.monotonic()
    frames = decisions = 0
    try:
        try:
            drive = load_controller((root / "program.py").read_text())
        except (ValueError, SyntaxError) as error:
            raise InvalidController(str(error)) from error
        for episode in range(count):
            obs, _ = env.reset()
            samples = []
            while True:
                inputs = features(obs, protocol)
                try:
                    act = np.asarray(drive(*inputs), dtype=np.float32)
                except (ArithmeticError, TypeError, NameError, ValueError) as error:
                    raise InvalidController(str(error)) from error
                if not env.action_space.contains(act):
                    raise InvalidController("Action outside official bounds")
                samples.append((inputs[0], *act))
                obs, _, term, trunc, info = env.step(act)
                frames += info["native_frames"]
                decisions += 1
                if term or trunc:
                    break
            metrics = env.last_metrics
            rows.append(
                {
                    "episode": episode,
                    "return": metrics["return"],
                    "success": metrics["success"],
                    "progress": metrics["progress"],
                    "frames": metrics["steps"],
                    "offroad": metrics["off_track_steps"],
                    **dict(
                        zip(
                            ("speed", "steer", "gas", "brake"),
                            np.mean(samples, axis=0).tolist(),
                        )
                    ),
                }
            )
        result = {
            key: float(np.mean([row[key] for row in rows]))
            for key in (
                "return",
                "success",
                "progress",
                "offroad",
                "speed",
                "gas",
                "brake",
            )
        }
        write_json(root / "summary.json", result)
    except InvalidController as error:
        write_json(root / "invalid.json", {"reason": str(error)})
    finally:
        write_json(root / "seeds.json", env.track_seeds)
        write_json(root / "episodes.json", rows)
        write_json(
            root / "cost.json",
            {
                "native_frames": frames,
                "decisions": decisions,
                "internal_steps": 0,
                "wall_s": time.monotonic() - start,
            },
        )
        env.close()
    root.rename(final)
    return final


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("phase", choices=["selection", "assessment"])
    p.add_argument("run_id")
    a = p.parse_args()
    print(score(a.source, a.phase, a.run_id))
