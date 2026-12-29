"""Join Chromium and Flint data, keeping callback, display and GPU times separate."""
from bisect import bisect_left, bisect_right
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import statistics
import sys


def pct(values, quantile=.95):
    a = sorted(x for x in values if x is not None)
    return round(a[math.ceil(len(a)*quantile)-1], 3) if a else None


def frame_stats(gaps):
    return dict(intervals=len(gaps), hz=round(1000/statistics.mean(gaps), 3) if gaps else None,
                p95=pct(gaps), p99=pct(gaps, .99), longest=pct(gaps, 1), over25=sum(g>25 for g in gaps),
                over50=sum(g>50 for g in gaps), over100=sum(g>100 for g in gaps))


def scheduler_windows(file, tasks, start, end):
    """Bracket long GPU-process tasks by monotonic /proc samples on Linux.

    Counts include activity just outside the task. The remainder is reported
    as unaccounted time because sampled counters cannot prove a blocking cause.
    """
    if not file.exists():
        return []
    raw = json.load(gzip.open(file))
    times = [p[0] for p in raw["samples"]]
    if times[0] > start or times[-1] < end:
        raise ValueError("Trace and scheduler samples do not share a time window")
    index = {t["tid"]: i+1 for i,t in enumerate(raw["tasks"])}
    result = []
    for name, events in tasks.items():
        for event in events:
            if event["dur"] < 8000 or event["tid"] not in index:
                continue
            a = bisect_right(times, event["ts"]) - 1
            b = bisect_left(times, event["ts"] + event["dur"])
            if a < 0 or b >= len(times):
                continue
            slot = index[event["tid"]]
            before, after = (raw["samples"][i][slot] for i in (a,b))
            if not before or not after:
                continue
            span = (times[b]-times[a])/1000
            cpu, wait = ((after[i]-before[i])/1e6 for i in (0,1))
            result.append(dict(kind=name, tid=event["tid"], task=event["dur"]/1000,
                at=(event["ts"]-start)/1000, taskCpu=event.get("tdur",0)/1000,
                window=span, cpu=cpu, runnable=wait, unaccounted=span-cpu-wait))
    return result


def summarize_capture(directory):
    rows=[]
    info=json.loads((directory/'metrics.json').read_text())
    if info['errors']:
        raise RuntimeError(info['errors'])
    for path in info['paths']:
        mode=path['mode']
        name=f"{mode}-{path['id']}"
        if path.get("round"):
            name+=f"-r{path['round']}"
        sample=path['sample']
        times=sample['times']
        cpu=sample.get('cpu',[])
        result=dict(case=name, resolution=path['dimensions'], callbacks=frame_stats([b-a for a,b in zip(times,times[1:])]),
                    gpu95=pct(sample['gpu']), gpu_max=pct(sample['gpu'],1))
        if cpu:
            if len(cpu)!=len(times) or any(c['frame']!=n for c,n in zip(cpu,sample['ids'])):
                raise ValueError('Misaligned CPU samples')
            result['cpu']={k:[pct([c[k] for c in cpu]),pct([c[k] for c in cpu],1)] for k in cpu[0] if k!='frame'}
        file=directory/(name+'.json.gz')
        if file.exists():
            events=json.load(gzip.open(file))['traceEvents']
            start,=[e['ts'] for e in events if e['name']=='flint-start']
            end,=[e['ts'] for e in events if e['name']=='flint-end']
            selected=[e for e in events if start<=e['ts']<=end]
            tracks={}
            for e in selected:
                if e['name']=='Display::FrameDisplayed' and e['ph'] in ('I','i'):
                    tracks.setdefault((e['pid'],e['tid']),set()).add(e['ts'])
            if len(tracks)!=1:
                raise ValueError('Expected one display track')
            stamps=sorted(next(iter(tracks.values())))
            long=[(a,b) for a,b in zip(stamps,stamps[1:]) if b-a>25000]
            result['viz']=frame_stats([(b-a)/1000 for a,b in zip(stamps,stamps[1:])])
            # This is browser service time. Nested flush events describe the
            # same operation, so do not add them to the WebGPU parent.
            spans=[e for e in selected if e['name']=='WebGPU' and e.get('dur')]
            result['service']={'p95':pct([e['dur']/1000 for e in spans]),
                'longest':pct([e['dur']/1000 for e in spans],1),
                'over16':sum(e['dur']>16667 for e in spans)}
            # Keep service, maintenance and presentation separate, even when
            # their intervals intersect. Include events crossing the markers.
            tasks={key:[e for e in events if e['name']==label and e.get('dur')
                        and e['ts']<end and e['ts']+e['dur']>start]
                   for key,label in [('webgpu','WebGPU'),('maintenance','CommandBufferStub::PerformWork'),
                                     ('swap','SkiaOutputSurfaceImplOnGpu::SwapBuffers')]}
            result['scheduler']=scheduler_windows(directory/(name+'.sched.json.gz'),tasks,start,end)
            result['late']=[]
            for a,b in long:
                def overlap(e):
                    return max(0,min(b,e['ts']+e['dur'])-max(a,e['ts']))
                record=dict(at=round((a-start)/1000,2),gap=(b-a)/1000)
                for key,entries in tasks.items():
                    event=max(entries,key=overlap,default=None)
                    duration=overlap(event) if event else 0
                    record['overlapping_'+key]=duration/1000
                    if duration and 'tdur' in event:
                        # tdur is thread CPU time for the entire event.
                        record[key+'_task_cpu']=event['tdur']/1000
                result['late'].append(record)
            result['reporters']=dict(Counter(e['args']['frame_reporter']['state'] for e in selected
                if e['name']=='PipelineReporter' and 'frame_reporter' in e['args']))
        rows.append(result)
    return rows


def stages(file):
    rows=[]
    data=json.loads(file.read_text())
    if data['errors']:
        raise RuntimeError(data['errors'])
    for path in data['paths']:
        samples=path['samples']
        slow=sorted(samples,key=lambda s:s['span'])[-20:]
        hist=[s['span'] for s in samples]
        means=lambda lst,field:{k:round(statistics.mean(s[field].get(k,0) for s in lst),3)
                                for k in sorted(set().union(*(s[field] for s in lst)))}
        rows.append(dict(case=path['layout']+'-'+str(path['id']),round=path['round'],n=len(hist),
                    gpu50=pct(hist,.5),gpu95=pct(hist),cpu95=pct([s['js'] for s in samples]),
                    over_budget=sum(v>1000/60 for v in hist),slow20=means(slow,'gpu'),
                    mean_cpu=means(samples,'cpu'),pipelines=sum(s['created'] for s in samples)))
    return rows


if __name__=='__main__':
    for arg in sys.argv[1:]:
        root=Path(arg)
        result=stages(root/'stages.json') if (root/'stages.json').exists() else summarize_capture(root)
        (root/'pacing.json').write_text(json.dumps(result,indent=2)+'\n')
        for r in result:
            if 'viz' in r:
                v=r['viz']
                print(r['case'],v['hz'],v['over25'],v['longest'],'WebGPU max',r['service']['longest'],'GPU p95',r['gpu95'])
            elif 'gpu50' in r:
                print(r['case'],r['gpu50'],r['gpu95'],r['over_budget'])
