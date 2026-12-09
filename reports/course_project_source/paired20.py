"""Join frozen local CarRacing outcomes by the 20 evolution assessment track IDs."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORTS = ROOT / 'reports'
EVOLUTION = ROOT / 'runs/agentic_local_20_continuous'
SUMMARY = REPORTS / 'paper_search_2026-10-30/summary.json'
PROTOCOL = 'local-v1-3efff3317ff2'
LABELS = {'direct': 'Прямое управление', 'fixed': 'Постоянная поправка',
          'search7': 'Поиск · 7 вариантов', 'search21': 'Поиск · 21 вариант',
          'random7': 'Случайный выбор · 7 вариантов', 'random21': 'Случайный выбор · 21 вариант'}


def load(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_csv(p):
    with p.open(newline='') as file:
        return list(csv.DictReader(file))


def check_config(p):
    cfg = load(p)
    assert cfg['protocol_id'] == PROTOCOL
    assert cfg['settings']['partition'] == 'development'
    return cfg['partition_sha256']


def matched(rows, seeds, partition_hash):
    assert all(row['protocol_id'] == PROTOCOL and row['partition'] == 'development'
               and row['partition_sha256'] == partition_hash for row in rows)
    by_seed = {int(row['track_seed']): row for row in rows}
    assert len(by_seed) == len(rows) and set(seeds) <= by_seed.keys()
    result = []
    for seed in seeds:
        row = by_seed[seed]
        assert row['success'] in {'True', 'False'}
        result.append((float(row['return']), row['success'] == 'True'))
    return result


def compute():
    seeds = load(EVOLUTION / 'e20_dev_mutator/seeds.json')
    assert len(seeds) == len(set(seeds)) == 20
    ph = check_config(EVOLUTION/'e20_dev_mutator/config.json')
    ppo, other, raw = {}, {}, {}
    for key, label in [('parent', 'Исходный контроллер'), ('grid', 'Подбор параметров по сетке'),
                       ('mutator', 'Эволюция · раунд 17')]:
        run = EVOLUTION/f'e20_dev_{key}'
        assert check_config(run/'config.json') == ph
        track_ids = load(run/'seeds.json')
        episodes = load(run/'episodes.json')
        assert len(track_ids) == len(episodes) == 20 and set(track_ids) == set(seeds)
        assert [r['episode'] for r in episodes] == list(range(20))
        b = dict(zip(track_ids, episodes))
        raw[key] = [(b[s]['return'], b[s]['success']) for s in seeds]
        other[key] = {'label': label, 'results': raw[key]}
    for spec in load(SUMMARY)['conditions']:
        folder = Path(spec['evaluation'])
        assert sha(folder/'metrics.csv') == spec['metrics_sha256']
        assert sha(folder/'config.json') == spec['config_sha256']
        raw[f"ppo{spec['seed']}_{spec['condition']}"] = matched(read_csv(folder/'metrics.csv'), seeds, ph)
    for key in LABELS:
        ppo[key] = []
        for seed in range(3):
            names = [f'{key}_s{i}' for i in range(3)] if key.startswith('random') else [key]
            ppo[key].append([raw[f'ppo{seed}_{name}'] for name in names])

    diag = REPORTS/'sequence_comparison_2026-10-29/episodes.csv'
    rows = read_csv(diag)
    for name, label in [('colored', 'PPO 0 · коррелированная выборка'), ('icem', 'PPO 0 · iCEM')]:
        raw[name] = matched([r for r in rows if r['condition'] == name], seeds, ph)
        other[name] = {'label': label, 'results': raw[name]}
    prov = REPORTS/'objective_alignment_2026-10-30/provenance.json'
    for path, hashes in load(prov)['evaluations'].items():
        folder = Path(path)
        if not folder.name.startswith('objective_') or folder.name.endswith('_scale1'):
            continue
        assert all(sha(folder/name) == digest for name,digest in hashes.items())
        key = folder.name.replace('objective_20261030_', '')
        seed, scale = key.split('_')
        raw[key] = matched(read_csv(folder/'metrics.csv'), seeds, ph)
        label = f'PPO {seed[1:]} · поиск 7, ' + ('¼ штрафов' if scale == 'scale025' else 'без штрафов')
        other[key] = {'label': label, 'results': raw[key]}
    return {'tracks': seeds, 'partition_sha256': ph, 'ppo': ppo, 'other': other, 'raw': raw}


def stat(episodes):
    return mean(r for r, _ in episodes), sum(f for _, f in episodes)


def main():
    data = compute()
    (HERE/'paired20.json').write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':'))+'\n')
    for key, episodes in data['raw'].items():
        score, finishes = stat(episodes)
        print(f'{key:22s} {score:8.2f} {finishes:2d}/20')
    print(f"{len(data['tracks'])} exact track IDs, {len(data['raw'])} conditions")


if __name__ == '__main__':
    main()
