"""Record a three-controller development replay for the original Kiln 3D scene."""
import argparse
import csv
from dataclasses import fields
import json
from pathlib import Path
import sys

import numpy as np

from paired20 import EVOLUTION, ROOT, SUMMARY, load, sha
from cars.env.protocol import DrivingEnv, ProtocolConfig
from cars.planning.policy_search import PolicyPhysicsSearch, PolicySearchConfig
from cars.research.recurrent import RecurrentDriver

sys.path.insert(0, str(ROOT/'scripts/agentic_local'))
from score import features, load_controller  # noqa: E402


def replay():
    episode = 14  # Already used in the course presentation.
    baseline = EVOLUTION/'e20_dev_mutator'
    frozen = load(baseline/'config.json')
    config = ProtocolConfig(**frozen['protocol'])
    track_seed = load(baseline/'seeds.json')[episode]
    conditions = [r for r in load(SUMMARY)['conditions'] if r['seed'] == 0]
    specs = {r['condition']: r for r in conditions if r['condition'] in {'direct', 'search21'}}
    assert sha(baseline/'program.py') == frozen['settings']['source_sha256']
    drive = load_controller((baseline/'program.py').read_text())
    saved = load(baseline/'episodes.json')[episode]
    arms = [('evo', 'Раунд 17', lambda obs: np.asarray(drive(*features(obs, config)), dtype=np.float32),
             (saved['return'], saved['frames'], saved['success'], saved['offroad']))]
    for key, label in [('direct', 'PPO 0'), ('search21', 'PPO 0 + поиск 21')]:
        folder = Path(specs[key]['evaluation'])
        data = load(folder/'config.json')
        assert data['protocol'] == frozen['protocol']
        driver = data['settings']['driver']
        actor = driver.get('actor', driver)
        checkpoint = Path(actor['checkpoint'])
        assert sha(checkpoint/'model.zip') == actor['checkpoint_sha256']
        if key == 'direct':
            obj = RecurrentDriver(checkpoint)
        else:
            settings = PolicySearchConfig(**{f.name: driver[f.name] for f in fields(PolicySearchConfig) if f.name in driver})
            obj = PolicyPhysicsSearch(checkpoint, config, settings)
        with (folder/'metrics.csv').open(newline='') as file:
            saved = next(r for r in csv.DictReader(file) if int(r['track_seed']) == track_seed)
        arms.append(('rl' if key == 'direct' else 'plan', label, obj.act,
                     (float(saved['return']), int(saved['steps']), saved['success'] == 'True', int(saved['off_track_steps']))))
    logs, geom = {}, None
    for key, label, act, expected in arms:
        env = DrivingEnv(config, 'development')
        try:
            env.index = episode
            obs, _ = env.reset()
            assert env.track_seeds[-1] == track_seed
            sim = env._sim.unwrapped  # Geometry and poses are for the replay camera, not the controller.
            road = sim.track_info
            if geom is None:
                geom = road
            else:
                assert np.array_equal(geom.centre, road.centre)
            raw = {k: [] for k in ('t','x','y','v','head','slip','reward')}
            frames = 0
            total = 0.0
            while True:
                hull = sim.car.hull
                x, y = map(float, hull.position)
                vx, vy = map(float, hull.linearVelocity)
                body = -(float(hull.angle) + np.pi/2)
                v = float(np.hypot(vx, vy))
                head = float(np.arctan2(-vy, vx)) if v > .2 else body
                slip = float((body-head+np.pi) % (2*np.pi) - np.pi)
                for field, value in zip(raw, (frames/50, x, -y, v, head, slip, total)):
                    raw[field].append(value)
                if env.done:
                    break
                obs, reward, _, _, info = env.step(act(obs))
                total += reward
                frames += info['native_frames']
            m = env.last_metrics
            assert (m['steps'], m['success'], m['off_track_steps']) == expected[1:], (key, m, expected)
            assert abs(m['return']-expected[0]) < 1e-8 and abs(m['return']-total) < 1e-8
            print(f'{label}: {total:.2f}, {frames} frames, finish={m["success"]}', flush=True)
            logs[key] = {**raw, 'name': label, 'lap': frames/50, 'finish': m['success'], 'score': m['return'], 'hits': []}
        finally:
            env.close()
    c = geom.centre.copy(); c[:, 1] *= -1
    low, high = c.min(axis=0), c.max(axis=0)
    centre = (low+high)/2
    scale = float(min(1530/(high-low)[0], 875/(high-low)[1]))
    xy = (c-centre)*scale + [800,480]
    n = np.column_stack((-np.sin(geom.tangent), -np.cos(geom.tangent)))
    w = float(geom.half_width[0]*scale)
    for run in logs.values():
        run['x'] = ((np.asarray(run['x'])-centre[0])*scale+800).tolist()
        run['y'] = ((np.asarray(run['y'])-centre[1])*scale+480).tolist()
        run['v'] = (np.asarray(run['v'])*scale).tolist()
    return {'center': xy.tolist(), 'left': (xy+n*w).tolist(), 'right': (xy-n*w).tolist(),
            'N': n.tolist(), 'width': 2*w, 'curv': (-geom.curvature/scale).tolist(),
            'kerb': (abs(geom.curvature)>.019).astype(int).tolist(), 'runs': logs, 'main': 'evo',
            'meta': {'episode': 15, 'split': 'development', 'protocol': config.identifier, 'track_seed': track_seed}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = replay()
    with args.output.open('x') as file:
        json.dump(data, file, ensure_ascii=False, separators=(',', ':'))
