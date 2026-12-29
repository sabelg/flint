"""Compare released and candidate frame delivery without equating callbacks to scanout.

Usage: python3 summarize_webgpu.py BUILD/qa PRIOR_PROFILE
The first directory holds paced, input, trace, day, winter, previous and current.
The second holds live and live-gestures from the earlier production test.
"""
import json
import math
import statistics
import sys
from pathlib import Path

from diagnose_pacing import frame_stats, pct


def read(file):
    data = json.loads(file.read_text())
    if isinstance(data, dict) and data.get("errors"):
        raise ValueError(f"{file} reported {data['errors']}")
    return data


def intervals(times):
    return [b-a for a,b in zip(times, times[1:])]


def collect(root, key, inputs=False):
    report = read(root / key / ("pointers.json" if inputs else "metrics.json"))
    if not inputs and (report['trace'] or report['gpuTimers'] or report['controls']):
        raise ValueError("Use the uninstrumented run for frame intervals")
    by_mode = {}
    for r in report['rows' if inputs else 'paths']:
        assert r['backend'] == 'webgpu'
        if inputs:
            assert all(item['ok'] for item in r['trace'])
            times = [item['t'] for item in r['trace']]
        else:
            times = r['sample']['times']
        mode = r.get('mode', 'touch' if r.get('mobile') else 'desktop')
        group = by_mode.setdefault(mode, dict(routes={}, gaps=[], dimensions=r['dimensions'], totals={}))
        assert group['dimensions'] == r['dimensions']
        gaps = intervals(times)
        group['gaps'].extend(gaps)
        group['routes'][r['id']] = frame_stats(gaps)
        for field,value in r.get('sample', {}).get('delta', {}).items():
            group['totals'][field] = group['totals'].get(field, 0) + value
    for item in by_mode.values():
        assert set(item['routes']) == {0, 2, 3, 215}
        item.update(frame_stats(item.pop('gaps')))
    return by_mode


def parity(path):
    images = [(row['width']*row['height'], frame)
              for row in read(path)['rows'] for frame in row['frameset'] if frame['variant']=='candidate']
    return dict(images=len(images), pixels=sum(n for n,_ in images),
                changed=sum(f['changed'] for _,f in images), over5=sum(f['over5'] for _,f in images),
                maxChannel=max(f['peak'] for _,f in images))


def pass_costs(root):
    paths = {}
    for group in ['previous', 'current']:
        data = read(root/group/'stages.json')
        paths[group] = {(r['layout'], r['id']):r for r in data['paths']}
    assert set(paths['previous']) == set(paths['current']) and len(paths['current']) == 16
    paired = {}
    for key,r in paths['current'].items():
        old = paths['previous'][key]
        assert r['meta'] == old['meta']
        assert len(r['samples']) == len(old['samples']) == 198
        for a,b in zip(old['samples'], r['samples']):
            assert a['pos'] == b['pos'] and a['yaw'] == b['yaw']
            paired.setdefault(key[0], []).append((a,b))
    result = {}
    for mode, pairs in paired.items():
        entry = result[mode] = {}
        for j,name in enumerate(['previous', 'current']):
            frames = [pair[j] for pair in pairs]
            times = [s['span'] for s in frames]
            entry[name] = dict(n=len(times), gpu95=pct(times), gpu50=pct(times,.5),
                overBudget=sum(ms>1000/60 for ms in times), js95=pct([s['js'] for s in frames]),
                meanPassMs={passname:round(statistics.mean(s['gpu'].get(passname,0) for s in frames),4)
                            for passname in ['reflection','opaque','coverage','post']})
    return result


def summarize(root, prior):
    display = read(root/'display.json')
    assert display['initial']==display['restored'] and math.isclose(display['active']['hz'],60,abs_tol=.2)
    results = dict(display=display['active'], baseline=collect(prior,'live'), paced=collect(root,'paced'),
                   oldInput=collect(prior,'live-gestures',True), gestures=collect(root,'input',True),
                   day=parity(root/'day/pixels.json'), winter=parity(root/'winter/pixels.json'),
                   replay=pass_costs(root))
    for mode,item in results['paced'].items():
        assert item['dimensions']==results['baseline'][mode]['dimensions']
        counts=item['totals']
        assert counts['specialized'] and counts['bindHits'] and counts['rejected']
    traces = read(root/'trace/pacing.json')
    assert all('viz' in row for row in traces)
    results['displayFeedback'] = {r['case']:r['viz'] for r in traces}
    (root/'measurements.json').write_text(json.dumps(results,indent=2)+'\n')
    for mode,after in results['paced'].items():
        old = results['baseline'][mode]
        print(mode, 'FPS', old['hz'], after['hz'], 'late', old['over25'], after['over25'],
              'input', results['gestures'][mode]['hz'], 'GPU p95', results['replay'][mode]['current']['gpu95'])


if __name__ == '__main__':
    summarize(Path(sys.argv[1]), Path(sys.argv[2]))
