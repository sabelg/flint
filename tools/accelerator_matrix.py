#!/usr/bin/env python3
"""Compile Flint's GPU modules for accelerators this machine does not have.

    python3 tools/accelerator_matrix.py                 every GPU test, one card per family
    python3 tools/accelerator_matrix.py -t gfx1100 watery prisma

Compiling proves that a kernel exists for the card: no missing instruction, type or intrinsic. It
does not run anything; only the card itself can prove results. Exit status 1 if anything fails.
`mojo build --print-supported-accelerators` lists the names `-t` takes.
"""

import argparse
import concurrent.futures
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
# NVIDIA Ampere and Blackwell, AMD Instinct MI300, RDNA3 and RDNA4, Apple M1 and M4.
TARGETS = ["sm_80", "sm_120", "gfx942", "gfx1100", "gfx1201", "apple-m1", "apple-m4"]


def gpu_tests():
    """The tests that import a module with GPU kernels, or a wrapper of one."""
    modules = {"flint.ml.map_anything_net", "flint.ml.moonshine", "flint.ml.magenta_rt", "enqueue_function["}
    for path in (ROOT / "src").rglob("*.mojo"):
        if "enqueue_function[" in path.read_text():
            modules.add(".".join(path.relative_to(ROOT / "src").with_suffix("").parts))
    use = re.compile("|".join(re.escape(m) + r"(?![\w.])" for m in sorted(modules)))
    return sorted(p for p in (ROOT / "tests").glob("test_*.mojo") if use.search(p.read_text()))


def free_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return 1e9


def build(mojo, test, target, out, need_gb):
    while free_gb() < need_gb:
        time.sleep(3)
    exe = pathlib.Path(out) / f"{test.stem}.{target}"
    cmd = [mojo, "build", str(test), "-I", "src", "-I", "tests", "-O1", "--fp-mode", "contract=off"]
    cmd += ["--target-accelerator", target, "-o", str(exe)]
    if sys.platform != "win32":
        cmd += ["-Xlinker", "-lm"] + (["-Xlinker", "-ldl"] if sys.platform.startswith("linux") else [])
    run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, errors="replace")
    exe.unlink(missing_ok=True)
    text = run.stdout + run.stderr
    lines = [x for x in text.splitlines() if "error:" in x or "ERROR" in x or "unsupported" in x]
    return test.stem, target, run.returncode == 0, (lines or text.splitlines()[-1:] or [""])[0][:200]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tests", nargs="*", help="parts of test names; all GPU tests if none")
    ap.add_argument("-t", "--target", action="append", help="accelerator, repeatable")
    ap.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 5))
    ap.add_argument("--need-gb", type=float, default=14, help="free memory to wait for before each build")
    ap.add_argument("--mojo", default=os.environ.get("MOJO_BIN", "mojo"))
    args = ap.parse_args()
    tests = [t for t in gpu_tests() if not args.tests or any(a in t.stem for a in args.tests)]
    if not tests:
        sys.exit("No GPU test matches")
    failed = 0
    with tempfile.TemporaryDirectory() as out, concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(build, args.mojo, t, a, out, args.need_gb) for t in tests for a in args.target or TARGETS]
        for job in concurrent.futures.as_completed(jobs):
            name, target, ok, why = job.result()
            failed += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {target:9} {name}{'' if ok else '  ' + why}", flush=True)
    print(f"{len(jobs) - failed} of {len(jobs)} compiled")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
