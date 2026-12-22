"""Summarize fixed-quality replays and live callbacks without mixing their clocks."""
import json
from math import ceil
from pathlib import Path
from statistics import mean
import sys


def pct(values, q=.95):
    return round(sorted(values)[ceil(q*len(values))-1], 3)


def read(source):
    data = json.loads(source.read_text())
    if data.get("errors"):
        raise RuntimeError(data["errors"])
    return data


def summarize(paths, field, select):
    by_mode = {}
    for p in paths:
        key = p[field]
        by_mode.setdefault(key, []).append(p)
    return {mode: select(group) for mode, group in by_mode.items()}


def stages(rows):
    frames = [s for p in rows for s in p["samples"]]
    spans = [s["span"] for s in frames]
    cpu = [s["js"] for s in frames]
    return dict(frames=len(frames), gpu95=pct(spans), gpu99=pct(spans,.99),
                gpuOverBudget=sum(t > 1000/60 for t in spans),
                cpu95=pct(cpu), cpuMean=round(mean(cpu),3),
                bytesPerFrame=round(mean(s["traffic"] for s in frames)),
                verified=sum(s.get("checked",0) for s in frames),
                cpuPhases={k:round(mean(s["cpu"].get(k,0) for s in frames),3)
                           for k in ("candidate","pack","upload","reflectFilter")})


def live(rows):
    gaps, cpu = [], []
    for p in rows:
        t = p["sample"]["times"]
        intervals = [b-a for a,b in zip(t,t[1:])]
        if len(intervals) != p["frames"] or any(x<=0 for x in intervals):
            raise ValueError("Invalid frame series")
        gaps.extend(intervals)
        cpu.extend(s["js"] for s in p["sample"]["cpu"])
    counters = {k:sum(p["sample"]["delta"].get(k,0) for p in rows)
                for k in ("workerHits","workerMisses","workerJobs","viewHits","viewTests",
                          "backpressure","expired","recovered","unobservedRetries",
                          "receiverSaved","receiverTight","occlusionCandidates")}
    return dict(intervals=len(gaps), fps=round(1000/mean(gaps),2), late=sum(t>25 for t in gaps),
                p95=pct(gaps), p99=pct(gaps,.99), longest=pct(gaps,1),
                over50=sum(t>50 for t in gaps), over100=sum(t>100 for t in gaps),
                cpu95=pct(cpu) if cpu else None, counters=counters)


def compare_gpu(root):
    # Pose-matched replay is independent of physical callback cadence.
    combined={"old": [], "new": []}
    pairs=0
    for suffix in ("", "-b"):
        files=[root/("gpu-"+version+suffix)/"stages.json" for version in combined]
        if not all(f.exists() for f in files):
            continue
        runs=[]
        for file in files:
            run=read(file)
            paths={(p["layout"],p["id"]):p for p in run["paths"]}
            if len(paths)!=16 or len(paths)!=len(run["paths"]):
                raise ValueError("Incomplete replay "+str(file))
            runs.append(paths)
        before,after=runs
        if before.keys()!=after.keys():
            raise ValueError("Replay route mismatch")
        for key in before:
            a,b=before[key],after[key]
            if a["meta"]!=b["meta"] or len(a["samples"])!=len(b["samples"]):
                raise ValueError("Quality mismatch in "+str(key))
            for x,y in zip(a["samples"],b["samples"]):
                if any(x[k]!=y[k] for k in ("pos","yaw","i")):
                    raise ValueError("Camera mismatch in "+str(key))
                pairs+=1
            combined["old"].append(a)
            combined["new"].append(b)
    if not pairs:
        return None
    result={"matched":pairs}
    for version,rows in combined.items():
        result[version]=dict(**summarize(rows,"layout",stages),all=stages(rows))
    return result


def main(root):
    answer = {}
    for source in sorted(root.glob("*/stages.json")):
        data = read(source)
        answer[source.parent.name] = summarize(data["paths"],"layout",stages)
    for source in sorted(root.glob("*/metrics.json")):
        data = read(source)
        answer[source.parent.name] = dict(**summarize(data["paths"],"mode",live),all=live(data["paths"]))
    # Alternating blocks retain route-level and repeat-level data.
    for version in ("old","new"):
        files=[root/(version+"-"+key)/"metrics.json" for key in ("a","b")]
        if not all(file.exists() for file in files):
            continue
        blocks=[read(file) for file in files]
        if any(b.get("canvasOnly") or b["trace"] or b["gpuTimers"] for b in blocks):
            raise ValueError("Mixed diagnostic and uninstrumented blocks")
        routes=[sorted((p["mode"],p["id"],p["dimensions"],p["preset"]) for p in b["paths"]) for b in blocks]
        if routes[0]!=routes[1] or len(routes[0])!=16:
            raise ValueError("Mismatched routes")
        paths=[p for b in blocks for p in b["paths"]]
        for p in paths:
            ticks=p["sample"].get("ticks")
            if ticks is not None:
                refused=sum(t.get("accepted") is False or t.get("retry",False) for t in ticks)
                if refused!=p["sample"]["delta"]["backpressure"]:
                    raise ValueError("Admission counts outside measurement window")
        answer[version+"-combined"]=dict(**summarize(paths,"mode",live),all=live(paths))
    for source in sorted(root.glob("*/pixels.json")):
        paths = read(source)["rows"]
        frames = [f for p in paths for f in p["frameset"]]
        answer[source.parent.name] = dict(pairs=len(frames),pixels=sum(
            p["width"]*p["height"]*len(p["frameset"]) for p in paths),changed=sum(
            f["changed"] for f in frames),peak=max(f["peak"] for f in frames),
            over5=sum(f["over5"] for f in frames))
        if any("hdrDiff" in f for f in frames):
            culls=[f["culling"] for f in frames if f.get("culling")]
            answer[source.parent.name].update(
                hdrChannelsChanged=sum(f["hdrDiff"] for f in frames),
                alphaTagsChanged=sum(f["alphaDiff"] for f in frames),
                tested=sum(f["tested"] for f in culls),
                rejected=sum(f["tested"]-f["kept"] for f in culls),
                maxReceiverTight=max(f["cropped"] for f in frames))
    for source in sorted(root.glob("*/pointers.json")):
        rows = read(source)["rows"]
        answer[source.parent.name] = {}
        for mode in dict.fromkeys(r["mode"] for r in rows):
            subset = [r for r in rows if r["mode"]==mode]
            gaps = [b["t"]-a["t"] for r in subset for a,b in zip(r["trace"],r["trace"][1:])]
            answer[source.parent.name][mode] = dict(intervals=len(gaps), fps=round(1000/mean(gaps),2),
                late=sum(t>25 for t in gaps), p95=pct(gaps),p99=pct(gaps,.99))
    if (comparison:=compare_gpu(root)):
        answer["matched-replays"]=comparison
    (root/"summary.json").write_text(json.dumps(answer,indent=2)+"\n")
    for key in answer:
        if "all" in answer[key]:
            print(key,answer[key]["all"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
