"""Summarize repeated paired walking tests. Keep the raw time series alongside this file."""
import json
from math import ceil
from pathlib import Path
from statistics import median
import sys


def summarize(out):
    runs = [json.loads(p.read_text()) for p in sorted((out/'runs').glob('*/stream-comparison.json'))]
    if not runs or any(run['errors'] or len(run['rows']) != 512 for run in runs):
        raise ValueError('expected 128 paths per layout per build')
    if len({run['chrome'] for run in runs}) != 1:
        raise ValueError('Chrome version changed')
    result = {'chrome': runs[0]['chrome'], 'runs': len(runs), 'measurements': []}
    for mode in ['desktop', 'touch emulation']:
        paths = {}
        for variant in ['previous', 'full']:
            stats = [next(s for s in r['stats'] if s['mode']==mode and s['trial']==variant) for r in runs]
            rows = [q for r in runs for q in r['rows'] if q['mode']==mode and q['trial']==variant]
            if any(len(q['gpu'])!=24 or q['internal']!=stats[0]['output'] or q['moving'] or q['reused'] for q in rows):
                raise ValueError('inconsistent motion quality')
            by_id = {}
            for r in rows:
                by_id.setdefault(r['id'], []).append(r['elapsed'])
            if len(by_id)!=128 or any(len(v)!=len(runs) for v in by_id.values()):
                raise ValueError('expected one sample per path per run')
            paths[variant] = {i: median(samples) for i,samples in by_id.items()}
            gpu = sorted(t for r in rows for t in r['gpu'])
            metrics = dict(mode=mode, trial=variant, output=stats[0]['output'], frames=len(gpu),
                           allFrameP99Ms=gpu[ceil(.99*len(gpu))-1], allFrameP95Ms=gpu[ceil(.95*len(gpu))-1])
            for key in ('medianMs','p95CaseMs','medianGpuMs','p95GpuFrameMs','p95WaitMs'):
                values=[r[key] for r in stats]
                metrics[key] = dict(median=median(values), minimum=min(values), maximum=max(values), runs=values)
            if variant=='full':
                metrics['fasterPathsByMedianElapsed']=sum(paths['full'][i]<v for i,v in paths['previous'].items())
                metrics['failures']=sum(r['cache']['failures'] for r in stats)
                metrics['peakPages']=max(r['cache']['peak'] for r in stats)
            result['measurements'].append(metrics)
    return result


if __name__ == '__main__':
    dest=Path(sys.argv[1])
    report=summarize(dest)
    (dest/'repeated.json').write_text(json.dumps(report,indent=2)+'\n')
    for r in report['measurements']:
        print(r['mode'],r['trial'],r['frames'])
        for key in ['medianMs','medianGpuMs','p95GpuFrameMs','p95WaitMs']:
            print(key,*(round(r[key][k],4) for k in ('median','minimum','maximum')))
        print('all p99',r['allFrameP99Ms'], 'faster paths',r.get('fasterPathsByMedianElapsed'), 'failures',r.get('failures'))
