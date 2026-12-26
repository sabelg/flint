"""Measure each artwork pass on Flint's native JIT and interpreter."""
import argparse
import json
import os
import platform
import statistics
import subprocess
from pathlib import Path


def measure_scene(bench, module, expected):
    tiers = {name: {"timesNs": [], "loadNs": [], "jitCalls": 0, "fallbackCalls": 0}
             for name in ("native", "interpreter")}
    for iteration in range(4):
        order = ["reverse"] if iteration % 2 else []
        run = subprocess.run([bench, module, str(expected), *order], text=True,
                             capture_output=True, timeout=120)
        if run.returncode:
            raise ValueError(run.stderr.strip() or run.stdout.strip() or str(run.returncode))
        for line in run.stdout.splitlines():
            kind, enabled, *parts = line.split()
            tier = tiers["native" if enabled == "True" else "interpreter"]
            if kind == "sample":
                tier["timesNs"].append(int(parts[0]))
            elif kind == "calls":
                tier["jitCalls"] += int(parts[0])
                tier["fallbackCalls"] += int(parts[1])
            elif kind == "load":
                tier["arch"] = parts[0]
                tier["loadNs"].append(int(parts[1]))
    for tier in tiers.values():
        if len(tier["timesNs"]) != 44:
            raise ValueError("Incomplete sample series")
        tier["medianNs"] = statistics.median(tier["timesNs"])
    if tiers["native"]["jitCalls"] != 48 or tiers["native"]["fallbackCalls"] != 0:
        raise ValueError("Native JIT dispatch count mismatch")
    return dict(**tiers, speedup=tiers["interpreter"]["medianNs"] / tiers["native"]["medianNs"])


def run(directory, bench, cpu):
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
    scenes = json.loads((directory / "scenes.json").read_text())
    report = {"platform": platform.platform(), "cpu": cpu, "samplesPerTier": 44,
              "launches": 4, "scenes": {}, "callbacks": {}}
    for name, scene in scenes.items():
        result = dict(scene)
        if "module" in scene:
            try:
                result.update(measure_scene(bench, directory / scene["module"], scene["expected"]))
            except (ValueError, subprocess.TimeoutExpired) as error:
                result["error"] = str(error)
        report["scenes"][name] = result
    custom = directory / "gallery.json"
    report["standalone"] = {}
    if custom.is_file():
        for name, sample in json.loads(custom.read_text()).items():
            result = dict(sample)
            if "module" in sample:
                try:
                    result.update(measure_scene(bench, directory / sample["module"], sample["expected"]))
                except (ValueError, subprocess.TimeoutExpired) as error:
                    result["error"] = str(error)
            report["standalone"][name] = result
    for path in sorted((directory / "callbacks").glob("*.wasm")):
        args = ["startup"] if path.stem in ("harbor-keep", "saltcrown") else []
        proc = subprocess.run([bench, path, *args], capture_output=True, text=True, timeout=30)
        report["callbacks"][path.stem] = {"exit": proc.returncode, "log": proc.stdout.strip(),
                                          "error": proc.stderr.strip()}
    (directory / "native-results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(len(report["scenes"]), "scenes,", len(report["callbacks"]), "original callbacks")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("bench", type=Path)
    cli.add_argument("--cpu", type=int, help="Pin both tiers to this Linux logical CPU")
    args = cli.parse_args()
    run(args.directory.resolve(), args.bench.resolve(), args.cpu)
