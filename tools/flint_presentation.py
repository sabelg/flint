"""Summarize Chromium display feedback or Android Perfetto FrameTimeline data.

GPU timestamps and animation callbacks are intentionally excluded.
"""
import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys

def intervals(stamps):
    stamps = sorted(set(stamps))
    gaps = sorted((b-a)/1e6 for a, b in zip(stamps, stamps[1:]))
    if not gaps:
        return {"events": len(stamps), "hz": None, "p95_ms": None}
    return {"events": len(stamps), "hz": 1000*len(gaps)/sum(gaps),
            "p95_ms": gaps[math.ceil(.95*len(gaps))-1],
            "over25ms": sum(t>25 for t in gaps)}

def chrome(events):
    def marks(name):
        return [e["ts"] for e in events if e.get("name")==name]
    start, = marks("flint-start")
    end, = marks("flint-end")
    if end <= start:
        raise ValueError("Invalid capture boundaries")
    # A single visible tab can have several PipelineReporters per display
    # frame. Use only one Viz display track, never count each layer as a frame.
    tracks = {}
    for e in events:
        if e.get("name")=="Display::FrameDisplayed" and e.get("ph") in ("I","i") and start<=e["ts"]<=end:
            tracks.setdefault((e["pid"],e["tid"]),[]).append(e["ts"]*1000)
    return {"source":"Chromium Viz display feedback",
            "tracks":[dict(pid=p,tid=t,**intervals(v)) for (p,t),v in tracks.items()]}

def capture_android(path, seconds, serial):
    adb = ["adb"] + (["-s",serial] if serial else [])
    sdk = int(subprocess.check_output(adb+["shell","getprop","ro.build.version.sdk"]))
    if sdk < 31:
        raise ValueError("Android 12 or newer required for FrameTimeline")
    cfg = ('buffers { size_kb: 16384 fill_policy: RING_BUFFER }\n'
           'data_sources { config { name: "android.surfaceflinger.frametimeline" } }\n'
           f'duration_ms: {seconds*1000}\n')
    # A raw shell keeps stdin available for the config and stdout binary.
    raw = subprocess.run(adb+["shell","-T","perfetto","--txt","-c","-","-o","-"],
                         input=cfg.encode(), capture_output=True, check=True, timeout=seconds+20)
    if not raw.stdout:
        raise RuntimeError(raw.stderr.decode(errors="replace"))
    path.write_bytes(raw.stdout)

def android_sql(package):
    if not re.fullmatch(r"[A-Za-z0-9_.]+",package):
        raise ValueError("Bad package name")
    # Android app slice ends are GPU completion times. Match them to the
    # compositor's display token before computing presentation intervals.
    return f"""
    WITH frames AS (
      SELECT f.*,p.name AS proc FROM actual_frame_timeline_slice f
      JOIN process p USING(upid) WHERE f.dur>0
    ), display AS (
      SELECT display_frame_token,MAX(ts+dur) AS present_ns FROM frames
      WHERE proc='/system/bin/surfaceflinger' AND display_frame_token>0
      GROUP BY display_frame_token
    )
    SELECT f.layer_name, f.surface_frame_token, f.present_type, f.jank_type, d.present_ns
    FROM frames f LEFT JOIN display d USING(display_frame_token)
    WHERE (f.proc='{package}' OR f.proc LIKE '{package}:%') AND f.layer_name IS NOT NULL
    ORDER BY d.present_ns
    """

def android(rows):
    layers = {}
    for row in rows:
        layer = layers.setdefault(row["layer_name"],dict(times=[],dropped=0,unmatched=0,janky=0))
        if "drop" in row["present_type"].lower():
            layer["dropped"]+=1
            continue
        if not row["present_ns"].isdigit():
            layer["unmatched"]+=1
            continue
        layer["times"].append(int(row["present_ns"]))
        layer["janky"]+=row["jank_type"] not in ("None","[NULL]","")
    for layer in layers.values():
        layer.update(intervals(layer.pop("times")))
    return {"source":"Android SurfaceFlinger FrameTimeline","layers":layers}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace",type=Path)
    parser.add_argument("--android",action="store_true")
    parser.add_argument("--capture",type=int,metavar="SECONDS")
    parser.add_argument("--serial")
    parser.add_argument("--package",default="com.android.chrome")
    parser.add_argument("--processor",default="trace_processor_shell")
    args=parser.parse_args()
    if args.android or args.capture:
        if args.capture:
            capture_android(args.trace,args.capture,args.serial)
        result=subprocess.check_output([args.processor,"-Q",android_sql(args.package),str(args.trace)],text=True)
        summary=android(csv.DictReader(io.StringIO(result)))
    else:
        with (gzip.open if args.trace.suffix==".gz" else open)(args.trace,"rt") as file:
            summary=chrome(json.load(file)["traceEvents"])
    print(json.dumps(summary,indent=2))
    return 0 if any(v["hz"] for v in (summary["layers"].values() if "layers" in summary else summary["tracks"])) else 2

if __name__=="__main__":
    sys.exit(main())
