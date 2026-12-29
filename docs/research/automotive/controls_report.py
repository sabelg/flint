"""Collect completed controls and assert that C/D and the image-hull experiment use identical splits."""
import json
from pathlib import Path

from controls_sfm import BASE, OUT, write_json


def load(path):
    return json.loads(path.read_text())


def contributing_cameras(path):
    if not path.exists():
        return 0
    lines = [line for line in path.read_text().splitlines() if not line.startswith('#')]
    return sum(any(int(point_id) >= 0 for point_id in line.split()[2::3]) for line in lines[1::2])


def models(models):
    rows = [{'poses': m['registered'], 'points': m['points'], 'px': m['mean_reprojection_px'],
             'pose_rmse_m': m.get('sim3_center_rmse')} for m in models]
    return sorted(rows, key=lambda m: -m['poses'])


def optional_models(path):
    return models(load(path)['automatic']) if path.exists() else None


def native_controls():
    runs = []
    for path in sorted(OUT.glob('*/*/result.json')):
        data = load(path)
        if 'configuration' not in data:
            continue
        config, db, fixed = data['configuration'], data['db'], data['fixed'] or {}
        runs.append({'dataset': data['dataset'], 'masked': config['masked'], 'guided': config['guided'],
                     'matcher': config['matcher'], 'inputs': len(db['keypoints']), 'pairs': db['verified_pairs'],
                     'matches': db['verified_observations'], 'automatic': models(data['automatic']),
                     'fixed_points': fixed.get('points'), 'fixed_px': fixed.get('mean_reprojection_px'),
                     'seconds': round(sum(cmd['seconds'] for cmd in data['commands']), 2),
                     'report': str(path.relative_to(BASE))})
    return runs


def vehicle_controls():
    runs = []
    for family in ('honda', 'honda-scene'):
        paths = sorted((OUT/family).glob('*/*/result.json'), key=lambda p: int(p.parent.name))
        for path in paths:
            data = load(path)
            fixed, db, work = data['fixed'] or {}, data['db'], path.parent
            shared = load(path.parents[1]/'shared.json')
            original = load(BASE/f"experiments/capture-honda/recon/{data['n']}/metrics.json")
            assert set(data['names']) == {Path(n).name for n in original['training']}
            assert set(data['held_out']) == {v['image'] for v in original['held_out']}
            runs.append({'family': family, 'n': data['n'], 'verified_pairs': db['verified_pairs'],
                         'verified_matches': db['verified_observations'], 'fixed_points': fixed.get('points'),
                         'fixed_px': fixed.get('mean_reprojection_px'),
                         'contributing_known_cameras': contributing_cameras(work/'fixed-txt/images.txt'),
                         'automatic_known_K': models(data['automatic']),
                         'blind': optional_models(work/'blind/result.json'),
                         'global_blind': optional_models(work/'blind/global/result.json'),
                         'global_known_K': optional_models(work/'global/result.json'),
                         'known_and_auto_seconds': round(sum(c['seconds'] for c in data['commands']), 2),
                         'shared_extraction_matching_seconds': round(sum(c['seconds'] for c in shared['timings']), 2),
                         'report': str(path.relative_to(BASE))})
    return runs


if __name__ == '__main__':
    summary = {'controls_ABE': native_controls(), 'controls_CD': vehicle_controls()}
    for key in ('48','blind-48','stereo','scan'):
        metrics = BASE/f'experiments/capture-honda/validation/{key}.json'
        if metrics.exists():
            summary.setdefault('held_out_meshes', {})[key] = {k:v for k,v in load(metrics).items() if k != 'views'}
    write_json(OUT/'summary.json', summary)
