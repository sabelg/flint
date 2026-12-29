"""Summarize Chrome Viz, application-tick timing and WebGPU runs independently."""
import collections
import gzip
import json
import math
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('build/golf/pacing')


def stats(a):
    a = sorted(a)
    if not a:
        return None
    return dict(n=len(a), mean=statistics.mean(a), p95=a[math.ceil(len(a)*.95)-1],
                p99=a[math.ceil(len(a)*.99)-1], worst=a[-1],
                overBudget=sum(v > 1000/60 for v in a), over25=sum(v > 25 for v in a))


def analyze(paths):
    frames = [v for path in paths for v in path['frames']]
    result = {key: stats([f[key] for f in frames]) for key in
              ['cpu', 'lag', 'complete', 'dt', 'gpu', 'main', 'grade', 'glowAndGap', 'shadow', 'reflection']
              if key in frames[0]}
    result['walkCPU'] = stats([f['cpu'] for f in frames if not f['look']])
    result['lookCPU'] = stats([f['cpu'] for f in frames if f['look']])
    result['newPages'] = sum(f['pages'] for f in [p['frames'][-1] for p in paths])
    if 'gpu' in frames[0]:
        for key, filt in [('walking', lambda f: not f['look']),('looking',lambda f:f['look']),
                          ('shadowUpdate',lambda f:f['sun'] or f['fine']),
                          ('steadyShadow',lambda f:not f['sun'] and not f['fine']),
                          ('mirrored',lambda f:f['mirrors']>0),('noMirror',lambda f:not f['mirrors'])]:
            result[key] = stats([f['gpu'] for f in frames if filt(f)])
    if 'present' in paths[0]:
        gaps = [b-a for path in paths for a,b in zip(path['present'],path['present'][1:])]
        result['viz'] = stats(gaps)
        result['hz'] = 1000/result['viz']['mean']
        # Segment by the closest input phase in time. Display feedback can
        # trail input by a frame or more at the single motion transition.
        for look in [False, True]:
            durations = [b-a for p in paths for a,b in zip(p['present'],p['present'][1:])
                         if (a >= p['frames'][len(p['frames'])//2-1]['t']) == look]
            result['vizLook' if look else 'vizWalk'] = stats(durations)
    return result


def correlate(path):
    # All timestamps in the trace are in the same monotonic clock domain.
    with gzip.open(root / (path['tag']+'.json.gz')) as src:
        events = json.load(src)['traceEvents']
    origin = next(e['ts'] for e in events if e['name']=='flint-start')
    kinds = {'WebGPU':'webgpu','CommandBufferStub::PerformWork':'maintenance',
             'SkiaOutputSurfaceImplOnGpu::SwapBuffers':'swap',
             'SkiaOutputSurfaceImplOnGpu::FinishPaintRenderPass':'paint'}
    tasks = [(e['ts']-origin, e['ts']-origin+e['dur'], kinds[e['name']], e.get('tdur'))
             for e in events if e['name'] in kinds and e.get('dur',0)>=8000]
    rows = []
    for a,b in zip(path['present'],path['present'][1:]):
        if b-a <= 25:
            continue
        # Require at least 8 ms of actual overlap within the presentation gap.
        seen = [(kind,(hi-lo)/1000,td/1000 if td is not None else None) for lo,hi,kind,td in tasks
                if min(hi,b*1000)-max(lo,a*1000)>=8000]
        rows.append(dict(route=path['id'],layout=path['layout'],start=a,gap=b-a,tasks=seen))
    return rows


def report(name):
    data=json.loads((root / (name+'.json')).read_text())
    assert not data['errors']
    paths=data['paths']
    table={'all':analyze(paths)}
    for layout in dict.fromkeys(p['layout'] for p in paths):
        batch = [p for p in paths if p['layout']==layout]
        table[layout] = analyze(batch)
        table[layout]['size'] = batch[0]['size']
        table[layout]['routes'] = {p['name']:analyze([q for q in batch if q['id']==p['id']]) for p in batch}
        s=table[layout]
        print(name,layout, 'CPU p95 %.2f max %.2f'%(s['cpu']['p95'],s['cpu']['worst']),
              'rAF gaps',s['dt']['over25'], 'late submit',s['complete']['overBudget'],
              'Viz %.2f Hz p95 %.2f p99 %.2f max %.2f >25 %d/%d'%(
               s['hz'],s['viz']['p95'],s['viz']['p99'],s['viz']['worst'],s['viz']['over25'],s['viz']['n'])
              if 'viz' in s else 'GPU p95 %.2f max %.2f'%(s['gpu']['p95'],s['gpu']['worst']))
    if data.get('paired'):
        # Keep pooling within variants. Never count a route change as a frame.
        for variant in (False, True):
            subset=[p for p in paths if p['merge']==variant]
            key = 'merged' if variant else 'baseline'
            item=table[key]={'all':analyze(subset)}
            for layout in dict.fromkeys(p['layout'] for p in subset):
                batch=[p for p in subset if p['layout']==layout]
                item[layout]=analyze(batch)
                item[layout]['byRound']=[analyze([p for p in batch if p['round']==r])
                                         for r in sorted(set(p['round'] for p in batch))]
            for layout in item:
                s=item[layout]
                print(key,layout, '%.2f Hz, %d/%d over 25 ms, p95 %.2f, p99 %.2f'%(
                    s['hz'],s['viz']['over25'],s['viz']['n'],s['viz']['p95'],s['viz']['p99']))
    if data['trace'] and not data.get('lite'):
        rows=[r for p in paths for r in correlate(p)]
        table['gaps']=rows
        counts=collections.Counter(t for row in rows for t in set(x[0] for x in row['tasks']))
        print(name,'overlap >=8ms',sum(bool(r['tasks']) for r in rows),'of',len(rows),dict(counts))
    (root/(name+'-summary.json')).write_text(json.dumps(table,indent=2)+'\n')


if __name__ == '__main__':
    for key in sys.argv[2:] or ['visible','clear','cost','paired']:
        report(key)
