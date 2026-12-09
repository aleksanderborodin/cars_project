"""Render one documented development replay for the defense, without changing inputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from gymnasium.envs.box2d.car_racing import CarRacing
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/agentic_local"))
from score import features, load_controller  # noqa: E402

from cars.env.protocol import DrivingEnv, ProtocolConfig  # noqa: E402

RUNS = ROOT / "runs/agentic_local_20_continuous"
WIDTH, HEIGHT = 1200, 750


def record(destination: Path, episode: int) -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    sides = ("parent", "mutator")
    freeze = json.loads((RUNS / "e20_lineage/assessment_freeze.json").read_text())
    envs = [DrivingEnv(ProtocolConfig(), "development") for _ in sides]
    dirs = [RUNS / f"e20_dev_{side}" for side in sides]
    saved = [json.loads((path / "episodes.json").read_text())[episode - 1] for path in dirs]
    seed_lists = [json.loads((path / "seeds.json").read_text()) for path in dirs]
    assert seed_lists[0] == seed_lists[1]
    assert all(row["episode"] == episode - 1 for row in saved)
    assert all(hashlib.sha256((path / "program.py").read_bytes()).hexdigest() == freeze[side]["sha256"]
               for side, path in zip(sides, dirs))
    drivers = [load_controller((path / "program.py").read_text()) for path in dirs]
    font_dir = Path.home() / ".local/share/fonts/kiln"
    fonts = [ImageFont.truetype(font_dir / name, size) for name, size in (
        ("IBMPlexSansCondensed-SemiBold.ttf", 37), ("IBMPlexMono-Regular.ttf", 17),
        ("IBMPlexSansCondensed-SemiBold.ttf", 25), ("IBMPlexMono-Regular.ttf", 14),
    )]
    observations = []
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        for env in envs:
            env.index = episode - 1
            obs, _ = env.reset()
            assert env.track_seeds == [seed_lists[0][episode - 1]]
            observations.append(obs)
        sims = [env._sim.unwrapped for env in envs]  # evaluator-only camera, never an input

        def frame(step: int) -> bytes:
            ink, secondary, panel, rule, ember = "#16130f", "#605a52", "#f2f1ef", "#d1cdc6", "#e84c14"
            image = Image.new("RGB", (WIDTH, HEIGHT), "white")
            draw = ImageDraw.Draw(image)
            draw.rectangle((22, 20, WIDTH - 23, HEIGHT - 21), outline=ink, width=2)
            draw.text((44, 40), "KILN · CARRACING / ДЕМОНСТРАЦИЯ", font=fonts[3], fill=secondary)
            draw.text((44, 69), "Одна трасса, два контроллера", font=fonts[0], fill=ink)
            draw.text((44, 118), f"ТРАССА №{episode} · СРАВНЕНИЕ КОНТРОЛЛЕРОВ", font=fonts[1], fill=secondary)
            labels = ("Исходный контроллер", "Контроллер раунда 17")
            for i, (sim, env, label) in enumerate(zip(sims, envs, labels)):
                x = 44 + 564 * i
                pic = Image.fromarray(CarRacing._render(sim, "rgb_array"))
                pic.thumbnail((522, 318), Image.Resampling.LANCZOS)
                draw.rounded_rectangle((x, 168, x + 546, 614), radius=16, fill=panel,
                                       outline=ember if i == 1 else rule, width=2)
                px, py = x + (546 - pic.width) // 2, 224
                image.paste(pic, (px, py))
                draw.rectangle((px + 9, py + 9, px + 130, py + 34), fill="white", outline=ink)
                draw.text((px + 15, py + 12), "SIM ROLLOUT", font=fonts[3], fill=ink)
                draw.text((x + 12, 181), label, font=fonts[2], fill=ink)
                if env.done:
                    status = "Финиш" if env.last_metrics["success"] else "Без финиша"
                    outcome = f'{status} · {env.last_metrics["return"]:.2f} балла'
                else:
                    outcome = "Заезд продолжается"
                draw.text((x + 12, 558), outcome.replace(".", ","), font=fonts[2], fill=ink)
            seconds = f"{min(step * .08, 20):.1f}".replace(".", ",")
            draw.line((44, 643, WIDTH - 44, 643), fill=rule)
            draw.text((44, 661), f"Время симуляции: {seconds} с", font=fonts[1], fill=secondary)
            return image.tobytes()

        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{WIDTH}x{HEIGHT}", "-r", "25/2", "-i", "-", "-vf", "fps=25", "-pix_fmt", "yuv420p",
               "-c:v", "libx264", "-crf", "21", "-movflags", "+faststart", str(destination)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
            assert writer.stdin is not None
            writer.stdin.write(frame(0))
            step = 0
            while not all(env.done for env in envs):
                step += 1
                for i, env in enumerate(envs):
                    if not env.done:
                        action = np.asarray(drivers[i](*features(observations[i], env.config)), dtype=np.float32)
                        observations[i], *_ = env.step(action)
                writer.stdin.write(frame(step))
            for env, row in zip(envs, saved):
                assert env.last_metrics["success"] == row["success"]
                assert env.last_metrics["steps"] == row["frames"]
                assert env.last_metrics["return"] == row["return"]
                assert env.last_metrics["off_track_steps"] == row["offroad"]
            writer.stdin.write(frame(step) * 35)
            writer.stdin.close()
            if writer.wait() != 0:
                raise RuntimeError("ffmpeg failed")
        for row in saved:
            print(f"Verified: {row['return']:.2f}, finish={row['success']}, frames={row['frames']}, offroad={row['offroad']}")
    finally:
        for env in envs:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--episode", type=int, default=15, choices=range(1, 21))
    args = parser.parse_args()
    record(args.output, args.episode)
