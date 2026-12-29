"""Join Chrome swaps to Wayland outcomes by ID. No timestamps across routes.

The old Display::FrameDisplayed event can include failure notifications. Keep
that series separate for comparison. A display trace ID can have more than
one reporter (forks, main and impl updates). Never count it more than once.
"""
import argparse
import collections
import gzip
import json
from pathlib import Path

from analyze_pacing import stats


def read_trace(root, path):
    with gzip.open(root / (path['tag'] + '.json.gz')) as fp:
        events = json.load(fp)['traceEvents']
    start, end = [next(e for e in events if e['name'] == 'flint-' + key)
                  for key in ['start', 'end']]
    lo, hi = start['ts'], end['ts']
    draws, surfaces, page = {}, {}, set()
    reporters = collections.defaultdict(set)
    backend, feedback, ready, waits, received = {}, {}, {}, {}, {}
    flags = {}
    for e in events:
        name, ts, args = e['name'], e['ts'], e['args']
        g = args.get('chrome_graphics_pipeline', {})
        key = g.get('display_trace_id')
        if g.get('step') == 'STEP_SUBMIT_COMPOSITOR_FRAME' and e['pid'] == start['pid']:
            page.add(g['surface_frame_trace_id'])
        if g.get('step') == 'STEP_SURFACE_AGGREGATION':
            surfaces[key] = set(g.get('aggregated_surface_frame_trace_ids', []))
        if g.get('step') == 'STEP_DRAW_AND_SWAP' and lo <= ts < hi:
            assert key is not None and key not in draws
            draws[key] = ts
        if g.get('step') == 'STEP_BACKEND_SEND_BUFFER_SWAP':
            backend[key] = (e['pid'], g['backend_frame_id'])
            received[key] = ts
        if name == 'PipelineReporter' and e['ph'] == 'b' and e['pid'] == start['pid']:
            info = args['frame_reporter']
            if 'display_trace_id' in info:
                reporters[info['display_trace_id']].add(info['state'])
        if name == 'CreateFrameCallback':
            ready[e['pid'], args['cb_owner_frame_id']] = ts
        if name == 'WaylandFrameManager::HandleFeedback':
            waits[e['pid'], e['tid']] = (ts, ts + e['dur'], args['discarded'])
        if name == 'StoreFeedback':
            handle = waits.get((e['pid'], e['tid']))
            if handle and handle[0] <= ts <= handle[1]:
                frame = (e['pid'], args['frame_id'])
                flags[frame] = args['feedback_flags']
                assert bool(flags[frame] & 16) == handle[2]
                feedback[frame] = handle[2]
    assert draws and page and surfaces, 'Graphics pipeline events missing'
    # Other windows (including Chrome's transient fullscreen notification)
    # can have independent Wayland surfaces during this exact time range.
    draws = {k: t for k, t in draws.items() if surfaces.get(k, set()) & page}
    assert draws, 'No visible swaps from the profiled page'
    rows = []
    for key, ts in sorted(draws.items(), key=lambda x: x[1]):
        states = reporters[key]
        known = None
        if 'STATE_PRESENTED_ALL' in states or 'STATE_PRESENTED_PARTIAL' in states:
            known = False
        elif 'STATE_DROPPED' in states:
            known = True
        frame = backend.get(key)
        discarded = feedback.get(frame)
        row = dict(ms=(ts-lo)/1000, display=str(key), backend=frame[1] if frame else None,
                   reporterDropped=known, waylandDiscarded=discarded, flags=flags.get(frame))
        if frame in ready:
            row['backendToCallback'] = (ready[frame]-received[key])/1000
            row['drawToCallback'] = (ready[frame]-ts)/1000
        rows.append(row)
    return rows


def summarize(paths):
    ticks = [t for p in paths for t in p['frames']]
    rows = [d for p in paths for d in p['swaps']]
    outcomes = [d for d in rows if d['waylandDiscarded'] is not None]
    compared = [d for d in outcomes if d['reporterDropped'] is not None]
    result = {key: stats([f[key] for f in ticks if f.get(key) is not None]) for key in
              ('dt','cpu','complete','lag','gpu','main','grade','reflection','shadow','glowAndGap','queueMs')
              if any(f.get(key) is not None for f in ticks)}
    result.update(dict(routes=len(paths), swaps=len(rows),
        dispatch=stats([t for p in paths for t in p.get('dispatch',[])]),
        afterDispatch=stats([t for p in paths for t in p.get('afterDispatch',[])]),
        moveAge=stats([t[0] for p in paths for t in p.get('pairs',[])]),
        rawAge=stats([t[1] for p in paths for t in p.get('pairs',[])]),
        rawFresher=sum(t[0]>t[1] for p in paths for t in p.get('pairs',[])),
        pointerToSample=stats([t for p in paths for t in p.get('ages',[])]),
        rawFeedback=stats([b-a for p in paths for a,b in zip(p.get('present',[]),p.get('present',[])[1:])]),
        reported=sum(d['reporterDropped'] is not None for d in rows),
        dropped=sum(d['reporterDropped'] is True for d in rows),
        wayland=len(outcomes), zeroCopy=sum(bool(d['flags'] & 8) for d in outcomes),
        discarded=sum(d['waylandDiscarded'] for d in outcomes),
        compared=len(compared), mismatch=sum(d['waylandDiscarded'] != d['reporterDropped'] for d in compared),
        deferred=sum(p['queue']['deferred'] for p in paths),
        recovered=sum(p['queue']['recovered'] for p in paths),
        expired=sum(p['queue']['expired'] for p in paths),
        backendWait=stats([d['backendToCallback'] for d in rows if 'backendToCallback' in d]),
        backendOver16=sum(d.get('backendToCallback',0)>16.67 for d in rows),
        drawWait=stats([d['drawToCallback'] for d in rows if 'drawToCallback' in d])))
    for motion, look in [('walk',False),('turn',True)]:
        subset = [t for t in ticks if t['look']==look]
        result[motion] = {k:stats([t[k] for t in subset if t.get(k) is not None]) for k in ['dt','gpu','cpu'] if k in result}
        group = [s for p in paths for s in p['swaps'] if
                 (s['ms']>=p.get('turnAt',p['frames'][len(p['frames'])//2-1]['t']))==look]
        result[motion].update(swaps=len(group), measured=sum(d['waylandDiscarded'] is not None for d in group),
                              discarded=sum(d['waylandDiscarded'] is True for d in group))
    return result


def analyze(root, name):
    run = json.loads((root / (name + '.json')).read_text())
    assert not run['errors'] and run['onscreen']
    out = {}
    for path in run['paths']:
        assert path['distance'] > 0 and not path['queue']['failed']
        path['swaps'] = read_trace(root, path) if run['trace'] else []
    if run['trace']:
        (root / (name + '-swaps.json')).write_text(json.dumps({p['tag']:p['swaps'] for p in run['paths']}))
    for layout, variant in dict.fromkeys((p['layout'],p.get('variant')) for p in run['paths']):
        paths = [p for p in run['paths'] if (p['layout'],p.get('variant')) == (layout,variant)]
        key = layout + ('-'+variant if variant else '')
        group = out[key] = summarize(paths)
        group['completeWayland'] = bool(group['swaps'] and group['wayland'] == group['swaps'])
        if run.get('feedback') and not group['completeWayland']:
            print('INCOMPLETE Wayland coverage. Exclude from presentation comparisons.', name, key)
        group['byRoute'] = {p['tag']:summarize([p]) for p in paths}
        group['byRound'] = [summarize([p for p in paths if p['round']==i])
                            for i in sorted(set(p['round'] for p in paths))]
        print(name, key, 'ticks',group['dt']['n'],'raf>25',group['dt']['over25'],
              'p95 CPU',round(group['cpu']['p95'],2),
              'GPU %.2f/%.2f'%(group['gpu']['p95'],group['gpu']['worst']) if 'gpu'in group else
              'raw>25 %d, dropped %d/%d, discarded %d/%d, disagreed %d, expired %d'%(
              group['rawFeedback']['over25'],group['dropped'],group['reported'],group['discarded'],
              group['wayland'],group['mismatch'],group['expired']))
    (root / (name + '-feedback.json')).write_text(json.dumps(out,indent=1)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('runs',nargs='+')
    opts=parser.parse_args()
    for run in opts.runs:
        analyze(opts.root,run)
