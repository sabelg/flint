"""Compare training counts on identical held-out cameras using the same solver budget."""
import argparse
import json
import re
import hashlib
from pathlib import Path

from gaussian import prepare, train, evaluate


def benchmark(cameras, hulls, brush, dest, steps):
    results=[]
    camera_hash=hashlib.sha256(cameras.read_bytes()).hexdigest()
    for n in (6,12,24,48,96,134):
        experiment=dest/str(n)
        hull=hulls/str(n)/'hull.ply'
        if not hull.exists():
            raise FileNotFoundError(hull)
        report=experiment/f'quality-{steps}.json'
        if not report.exists():
            prepare(cameras,hull,experiment,512,True)
            train(experiment,brush,steps,75000)
            evaluate(experiment,steps)
        split=json.loads((experiment/'split.json').read_text())
        if split['capture_sha256'] != camera_hash or split['seed_hull_sha256'] != hashlib.sha256(hull.read_bytes()).hexdigest():
            raise ValueError(f'Cached inputs have changed for {experiment}. Use a new output directory.')
        if len(split['train'])!=n:
            raise ValueError(f'{experiment} contains a different number of training images.')
        command=json.loads((experiment/'command.json').read_text())
        export_pattern=command[command.index('--export-name')+1]
        checkpoint=experiment/'exports'/export_pattern.replace('{iter}',str(steps))
        with checkpoint.open('rb') as f:
            header=f.read(1024).split(b'end_header')[0].decode()
        gaussians=int(re.search(r'element vertex (\d+)',header)[1])
        log=(experiment/'brush.log').read_text()
        seconds=re.search(r'([.0-9]+) real\s+', log)
        footprint=re.search(r'(\d+)\s+peak memory footprint',log)
        timing = experiment/'timing.json'
        elapsed = json.loads(timing.read_text())['elapsed_seconds'] if timing.is_file() else None
        if seconds:
            elapsed = float(seconds[1])
        results.append(dict(views=n,held_out=split['held_out'],gaussians=gaussians,
                            training_seconds=elapsed,
                            peak_footprint_bytes=int(footprint[1]) if footprint else None,
                            **json.loads(report.read_text())['mean']))
    if len({tuple(row['held_out']) for row in results})!=1:
        raise ValueError('Holdout mismatch across experiments.')
    held_out=results[0]['held_out']
    for row in results:
        del row['held_out']
    summary={'configuration':'Equal step budget. Farthest-direction subsets, known poses, each seed uses only its own views; larger sets have fewer mean passes per photo. One outdoor vehicle, interpolated test views.', 'resolution':512,'steps':steps,'seed_points':16000,'seed':42,'held_out':held_out,'results':results}
    (dest/'comparison.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['cameras','hulls','brush','dest']:
        p.add_argument(key,type=Path)
    p.add_argument('--steps',type=int,default=750)
    benchmark(**vars(p.parse_args()))
