"""Attribute Aspen frame intervals using the renderer clock, queue admission and Chrome trace.
Run with two directories, the original release QA root and the current audit root.
"""
import gzip
import json
from pathlib import Path
from collections import defaultdict
from statistics import median, mean
import sys

from diagnose_pacing import pct, frame_stats


def load(path):
    info = json.loads(path.read_text())
    if info.get('errors'):
        raise ValueError(info['errors'])
    return info['paths']


def trace_details(filename, mark, a, b):
    with gzip.open(filename) as f:
        events = json.load(f)['traceEvents']
    start, = [e for e in events if e['name']=='flint-start']
    origin = start['ts'] - 1000*mark
    x, y = origin+1000*a['end'], origin+1000*b['start']
    def overlap(e):
        return max(0, min(y,e['ts']+e['dur'])-max(x,e['ts']))
    sources = {'swap':'SkiaOutputSurfaceImplOnGpu::SwapBuffers',
               'service':'WebGPU', 'maintenance':'CommandBufferStub::PerformWork'}
    result = {}
    for key,label in sources.items():
        matches = [e for e in events if e['name']==label and e.get('dur') and overlap(e)>0]
        if not matches:
            continue
        e=max(matches,key=overlap)
        result[key]=dict(overlapMs=round(overlap(e)/1000,3), durationMs=e['dur']/1000,
                         threadMs=e.get('tdur',0)/1000)
    return result


def scan(root):
    groups = {}
    for r in load(root/'metrics.json'):
        assert r['backend']=='webgpu'
        s = r['sample']
        rows = groups.setdefault(r['mode'], [])
        variant = s.get('variant')
        ticks = s.get('ticks')
        if ticks:
            accepted = [(i,t) for i,t in enumerate(ticks) if t['accepted']]
            assert [t['frame'] for _,t in accepted]==s['ids']
            assert [t['stamp'] for _,t in accepted]==s['times']
            assert all('done' in t for _,t in accepted)
        for i,(before,after) in enumerate(zip(s['times'],s['times'][1:])):
            interval=after-before
            record=dict(route=r['id'],mode=r['mode'],round=r['round'],index=i+1,
                        ms=round(interval,3),at=round(after-s['times'][0],3),
                        frame=s['ids'][i+1],routeFull=s['delta']['backpressure'])
            if variant:
                record['variant']=variant
            if ticks:
                (j,a),(k,b)=accepted[i:i+2]
                record.update(blocked=sum(t.get('accepted') is False for t in ticks[j+1:k]),
                              clockSkipped=sum(not t['due'] for t in ticks[j+1:k]),
                              priorJS=round(a['end']-a['start'],3),
                              priorDepth=a['depth'], startLag=round(b['start']-after,3),
                              completion=round(a['done']-a['end'],3),
                              priorFinishLag=round(a['end']-a['stamp'],3))
                name=r['mode']+'-'+str(r['id'])+('-r'+str(r['round']) if r['round'] else '')
                file=root/(name+'.json.gz')
                if interval>25 and file.exists():
                    record['events']=trace_details(file,s['mark'],a,b)
            rows.append(record)
    return groups


def report(rows):
    stats=frame_stats([r['ms'] for r in rows])
    if 'blocked' not in rows[0]:
        return stats
    def group(items):
        if not items:
            return dict(n=0)
        return dict(n=len(items),blocked=sum(x['blocked']>0 for x in items),
                    clock=sum(x['clockSkipped']>0 for x in items),
                    js50=round(median(x['priorJS'] for x in items),3),
                    js95=pct([x['priorJS'] for x in items]), jsMax=max(x['priorJS'] for x in items),
                    done50=round(median(x['completion'] for x in items),3),
                    doneOver25=sum(x['completion']>25 for x in items),
                    overrun=sum(x['priorFinishLag']>1000/60 for x in items))
    stats['late']=group([r for r in rows if r['ms']>25])
    stats['normal']=group([r for r in rows if r['ms']<=25])
    return stats


def cpu_report(path):
    groups={}
    for r in load(path):
        groups.setdefault(r['layout'],[]).extend(r['samples'])
    result={}
    for mode,items in groups.items():
        def costs(rows):
            names=('candidate','pack','upload','reflectFilter','prepare','opaque','reflection','submission')
            return {k:round(mean(t['cpu'].get(k,0) for t in rows),4) for k in names}
        slow=sorted(items,key=lambda t:t['js'],reverse=True)[:round(len(items)*.05)]
        result[mode]=dict(frames=len(items),cpu50=pct([t['js'] for t in items],.5),
            cpu95=pct([t['js'] for t in items]),cpu99=pct([t['js'] for t in items],.99),
            gpu95=pct([t['span'] for t in items]),
            rebuilds=sum(bool(t.get('rebuild')) for t in items),slow=len(slow),
            slowRebuilt=sum(bool(t.get('rebuild')) for t in slow),mean=costs(items),tail=costs(slow),
            validated=sum(t.get('validated',0) for t in items))
    return result


def compare_arms(out):
    # Both directions for every route. The second block switches every
    # implementation assignment to balance route and exposure order.
    pairs=defaultdict(dict)
    samples=defaultdict(list)
    frames=defaultdict(list)
    for block in ['trial','complement']:
        paths=load(out/block/'metrics.json')
        assert len(paths)==32
        for path in paths:
            key=path['mode'],path['id'],path['round']
            variant=path['sample']['variant']
            assert variant not in pairs[key] and path['backend']=='webgpu'
            pairs[key][variant]=path
            t=path['sample']['times']
            assert len(t)>1 and path['sample']['displacement']>.02 and path['sample']['yawSpan']>.1
            for mode in [path['mode'],'all']:
                samples[mode,variant].extend(b-a for a,b in zip(t,t[1:]))
                frames[mode,variant].extend(s['js'] for s in path['sample']['cpu'])
    assert len(pairs)==32
    summary={}
    for (mode,variant),times in samples.items():
        assert len(times)>0
        rows=frames[mode,variant]
        result=summary.setdefault(mode,{})
        result[variant]=dict(**frame_stats(times), js95=pct(rows),js50=pct(rows,.5),js99=pct(rows,.99))
    for mode,record in summary.items():
        chosen=[v for key,v in pairs.items() if mode in ['all',key[0]]]
        assert all(set(v)=={'js','mojo'} and v['js']['dimensions']==v['mojo']['dimensions'] for v in chosen)
        record['n']=len(chosen)
        record['cpu95Wins']=sum(v['mojo']['cpu95']<v['js']['cpu95'] for v in chosen)
        record['fewerLongGaps']=sum(v['mojo']['late']<v['js']['late'] for v in chosen)
        record['moreLongGaps']=sum(v['mojo']['late']>v['js']['late'] for v in chosen)
    return summary


if __name__=='__main__':
    prior,out=map(Path,sys.argv[1:])
    data={}
    for key,root in [('original',prior/'paced'),('audit',out/'audit'),('trace',out/'traced')]:
        if not (root/'metrics.json').exists():
            continue
        groups=scan(root)
        rows=[r for group in groups.values() for r in group]
        data[key]=dict(all=report(rows),byMode={k:report(g) for k,g in groups.items() if g},
                       gaps=[r for r in rows if r['ms']>25])
    for key in ['old','new','mojo','validate']:
        if (out/key/'stages.json').exists():
            data[key]=cpu_report(out/key/'stages.json')
    if (out/'complement/metrics.json').exists():
        data['paired']=compare_arms(out)
    if (out/'parity/pixels.json').exists():
        visual=json.loads((out/'parity/pixels.json').read_text())
        assert not visual['errors']
        pairs=[(r['width']*r['height'],f) for r in visual['rows'] for f in r['frameset']]
        data['parity']=dict(images=len(pairs),pixels=sum(n for n,f in pairs),changed=sum(f['changed'] for n,f in pairs),
                            peak=max(f['peak'] for n,f in pairs))
    (out/'summary.json').write_text(json.dumps(data,indent=2)+'\n')
