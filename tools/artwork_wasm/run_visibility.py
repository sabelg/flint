"""Compare native Mojo with Flint's JIT on captures made by capture.py (Linux)."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from statistics import median

from native_scene import sections

LAUNCHES = 4
PAIRS = 11


def measure(bench, module, scene, min_draws):
    # Amortize the timer calls even for single-draw pages. Both paths repeat
    # the whole pass, including its output checks, once per iteration.
    repeats = (min_draws + scene["bounds"] - 1) // scene["bounds"]
    batches = []
    calls = 0
    for launch in range(LAUNCHES):
        first = "jit" if launch % 2 else "mojo"
        args = [bench, module, str(scene["bounds"]), str(scene["expected"]), str(repeats), first]
        lines = subprocess.check_output(args, text=True, timeout=120).splitlines()
        if len(lines) != PAIRS + 1:
            raise ValueError(f"Incomplete run for {module}")
        for line in lines[:-1]:
            tag, *values = line.split()
            sample = list(map(int, values))
            if tag != "pair" or len(sample) != 4 or min(sample) <= 0:
                raise ValueError(f"Invalid sample for {module}: {line}")
            batches.append(sample)
        tag, jit, fallback, arch = lines[-1].split()
        if tag != "calls" or int(jit) != repeats * (PAIRS + 1) or int(fallback) != 0:
            raise ValueError(f"Unexpected JIT dispatch for {module}: {lines[-1]}")
        calls += int(jit)
    mojo, jit, wall_mojo, wall_jit = [median(column) / repeats for column in zip(*batches)]
    return dict(scene, arch=arch, passesPerBatch=repeats, batchNs=batches,
                jitCalls=calls, fallbackCalls=0, mojoCpuNs=mojo, jitCpuNs=jit,
                mojoWallNs=wall_mojo, jitWallNs=wall_jit, nativeSpeedup=jit / mojo,
                wallSpeedup=wall_jit / wall_mojo)


def run(directory, bench, cpu, min_draws, output):
    os.sched_setaffinity(0, {cpu})
    captures = json.loads((directory / "scenes.json").read_text())
    template_code = dict(sections((directory / "template.wasm").read_bytes()))[10]
    scenes = {}
    for name, scene in captures.items():
        module = directory / scene["module"]
        data = module.read_bytes()
        if dict(sections(data))[10] != template_code:
            raise ValueError(f"Visibility code differs from the capture template in {name}")
        scenes[name] = measure(bench, module, scene, min_draws)
        scenes[name]["moduleSha256"] = hashlib.sha256(data).hexdigest()
    results = scenes.values()
    report = dict(
        platform=platform.platform(), logicalCpu=cpu, launches=LAUNCHES,
        minDrawsPerBatch=min_draws,
        warmupBatchesPerLaunch=1, measuredPairsPerLaunch=PAIRS,
        batchColumns=["mojoCpuNs", "jitCpuNs", "mojoWallNs", "jitWallNs"],
        wasmCodeSha256=hashlib.sha256(template_code).hexdigest(),
        exports=len(scenes), draws=sum(s["bounds"] for s in results),
        visible=sum(s["expected"] for s in results),
        jitCallsIncludingWarmups=sum(s["jitCalls"] for s in results),
        jitCallsMeasured=sum(s["passesPerBatch"] * LAUNCHES * PAIRS for s in results),
        fallbackCalls=sum(s["fallbackCalls"] for s in results),
        medianNativeSpeedup=median(s["nativeSpeedup"] for s in results),
        medianWallSpeedup=median(s["wallSpeedup"] for s in results),
    )
    print(json.dumps(report, indent=2))
    output.write_text(json.dumps(dict(report, scenes=scenes), indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, help="Directory of trusted local captures")
    cli.add_argument("bench", type=Path, help="Compiled compare_visibility.mojo")
    cli.add_argument("--cpu", type=int, required=True, help="Linux logical CPU for both paths")
    cli.add_argument("--min-draws", type=int, default=4096, help="Minimum draw tests per batch")
    cli.add_argument("--output", type=Path, help="JSON output (defaults to visibility-comparison.json in directory)")
    args = cli.parse_args()
    if args.min_draws < 1:
        cli.error("--min-draws must be positive")
    run(args.directory.resolve(), args.bench.resolve(), args.cpu, args.min_draws,
        args.output or args.directory / "visibility-comparison.json")
