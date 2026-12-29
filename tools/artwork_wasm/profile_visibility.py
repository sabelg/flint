"""Measure the stock backend and cumulative AArch64 codegen experiments."""
import argparse
import hashlib
import json
import os
import platform
import random
import re
import struct
import subprocess
import tempfile
from pathlib import Path
from statistics import median

from build_profile import CODE_HASH
from native_scene import sections

MODES = ["stock", "direct FP stack loads/stores", "FP expression registers",
         "fused checked loads", "FP local registers", "integer registers", "branch forwarding"]
LAUNCHES = 4
PAIRS = 11


def sample(bench, module, scene, repeats, launch, mode, action):
    first = "mojo" if launch % 2 == 0 else "jit"
    cmd = [bench, module, str(scene["bounds"]), str(scene["expected"]),
           str(repeats), first, str(mode), action]
    lines = subprocess.check_output(cmd, text=True, timeout=60).splitlines()
    pairs = [list(map(int, line.split()[1:3])) for line in lines if line.startswith("pair ")]
    calls = repeats * (PAIRS + 1)
    if len(pairs) != PAIRS or min(map(min, pairs)) <= 0 or lines[-2] != f"calls {calls} 0 aarch64":
        raise ValueError(f"Bad dispatch or sampling for {module} in mode {mode}")
    tag, fuel, size = lines[-1].split()
    if tag != "meta" or int(fuel) <= 0:
        raise ValueError("Missing fuel consumption")
    return pairs, int(fuel), int(size)


def measure(bench, module, scene, dump=None, empty=False):
    repeats = 16384 if empty else (4095 + scene["bounds"]) // scene["bounds"]
    modes = [0] if empty else list(range(len(MODES)))
    results = [{"batchCpuNs": []} for _ in modes]
    rng = random.Random(42)
    for launch in range(LAUNCHES):
        rng.shuffle(modes)
        for mode in modes:
            action = "empty" if empty else "run"
            if dump and launch == 0:
                action = dump / f"jit-{mode}.bin"
            pairs, fuel, size = sample(bench, module, scene, repeats, launch, mode, action)
            row = results[mode]
            if row.setdefault("fuel", fuel) != fuel or row.setdefault("codeBytes", size) != size:
                raise ValueError("Inconsistent compilation or execution")
            row["batchCpuNs"].extend(pairs)
    if len({r["fuel"] for r in results}) != 1:
        raise ValueError(f"Fuel changed on {module}")
    for r in results:
        native, jit = [median(x) / repeats for x in zip(*r["batchCpuNs"])]
        r.update(nativeNs=native, jitNs=jit, vsNative=jit / native,
                 speedup=results[0].get("jitNs", jit) / jit)
    return dict(bounds=0 if empty else scene["bounds"], visible=0 if empty else scene["expected"],
                repeats=repeats, modes=results)


def loop_counts(out, mode):
    """Walk one successful non-exiting plane iteration in the emitted code."""
    binary = out / f"jit-{mode}.bin"
    asm = subprocess.check_output(["objdump", "-D", "-b", "binary", "-m", "aarch64",
                                   "--no-show-raw-insn", binary], text=True)
    (out / f"jit-{mode}.asm").write_text(asm)
    instructions = {}
    for line in asm.splitlines():
        match = re.match(r"\s*([0-9a-f]+):\s+(\S+)\s*(.*)", line)
        if match:
            instructions[int(match[1], 16)] = (match[2], match[3].split("//")[0].strip())
    start = max(addr for addr, (op, args) in instructions.items()
                if op == "subs" and args.startswith("x25,"))
    pc = start
    path = []
    while True:
        op, args = instructions[pc]
        path.append((op, args))
        if op in ("b", "b.ge", "b.ls"):
            pc = int(args, 16)  # successful fuel and memory checks
        else:
            if op.startswith("b.") or op in ("ret", "cbnz", "bl", "blr"):
                raise ValueError(f"Unrecognized plane control flow: {op} {args}")
            pc += 4  # both cbz conditions fall through for an accepted plane
        if pc == start:
            break
        if len(path) > len(instructions):
            raise ValueError("Expected a plane loop")
    if sum(op == "b.ls" for op, _ in path) != 4 or sum(op == "cbz" for op, _ in path) != 2:
        raise ValueError("Unexpected plane path")
    return dict(instructions=len(path), valueStack=sum("[x24" in a for _, a in path),
                localFrame=sum("[x23" in a for _, a in path),
                gpFpMoves=sum(op == "fmov" and "x" in a for op, a in path),
                checkedLoads=sum(op == "b.ls" for op, _ in path))


def native_loop(out):
    """Count the same path in Mojo's compiled time_mojo, stopping at its backedge."""
    asm = subprocess.check_output(["objdump", "-d", "--no-show-raw-insn",
                                   out / "profile-visibility"], text=True)
    fn = asm.split("<profile_visibility::time_mojo(", 1)[1].split("\n\n", 1)[0]
    fn = re.sub(r"<.*?>", "", fn)
    (out / "native.asm").write_text(fn)
    end = re.search(r"\s+([0-9a-f]+):\s+b\.pl\s+([0-9a-f]+)", fn)
    if not end:
        raise ValueError("Inspect the new native loop before comparing its code")
    last, first = (int(addr, 16) for addr in end.groups())
    path = [op for addr, op in re.findall(r"\s+([0-9a-f]+):\s+(\S+)", fn)
            if first <= int(addr, 16) <= last]
    if [op for op in path if op.startswith("b")] != ["b.eq", "b.pl"]:
        raise ValueError("Unexpected native control flow")
    return len(path)


def negative_control(bench, module, scene):
    """Swap two expected flags in a temporary copy without changing the total."""
    data = bytearray(module.read_bytes())
    offset = len(data) - scene["bounds"] * 152 + 144
    flags = [struct.unpack_from("<d", data, offset + i * 152)[0] for i in range(scene["bounds"])]
    if sum(flags) != scene["expected"]:
        raise ValueError("Unexpected reference total")
    for value in (0., 1.):
        struct.pack_into("<d", data, offset + flags.index(value) * 152, 1. - value)
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "swapped.wasm"
        bad.write_bytes(data)
        for mode in range(len(MODES)):
            cmd = [bench, bad, str(scene["bounds"]), str(scene["expected"]), "1", "jit", str(mode), "run"]
            p = subprocess.run(cmd, text=True, capture_output=True, timeout=30)
            if p.returncode == 0 or "Flint JIT visibility mismatch" not in p.stderr:
                raise ValueError(f"Failed negative control in mode {mode}")


def run(directory, cpu):
    os.sched_setaffinity(0, {cpu})
    out = directory / "profile"
    bench = out / "profile-visibility"
    captures = json.loads((directory / "scenes.json").read_text())
    check = captures["09-living-worlds.html"]
    negative_control(bench, directory / check["module"], check)
    rows = {}
    for name, scene in captures.items():
        module = directory / scene["module"]
        data = module.read_bytes()
        if hashlib.sha256(dict(sections(data))[10]).hexdigest() != CODE_HASH:
            raise ValueError(f"Unexpected kernel on {name}")
        rows[name] = measure(bench, module, scene, out if name == "school.html" else None)
        rows[name]["sha256"] = hashlib.sha256(data).hexdigest()
    scene = captures["school.html"]
    empty = measure(bench, directory / scene["module"], scene, empty=True)
    summary = []
    for index, mode in enumerate(MODES):
        entries = [row["modes"][index] for row in rows.values()]
        summary.append(dict(mode=mode, vsNative=median(e["vsNative"] for e in entries),
                            speedup=median(e["speedup"] for e in entries),
                            codeBytes=entries[0]["codeBytes"], plane=loop_counts(out, index)))
    report = dict(platform=platform.platform(), cpu=cpu, launches=LAUNCHES,
                  measuredPairsPerLaunch=PAIRS, warmupPairsPerLaunch=1,
                  batchColumns=["nativeCpuNs", "jitCpuNs"], wasmCodeSha256=CODE_HASH,
                  measuredCallsPerMode=sum(r["repeats"] for r in rows.values()) * LAUNCHES * PAIRS,
                  fallbacks=0, empty=empty, nativePlaneInstructions=native_loop(out),
                  swappedMaskRejected=len(MODES), summary=summary, scenes=rows)
    (out / "profile.json").write_text(json.dumps(report, separators=(",", ":")) + "\n")
    print("Empty pass (ns)", empty["modes"][0]["jitNs"])
    for r in summary:
        print(r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cpu", required=True, type=int)
    args = parser.parse_args()
    run(args.directory.resolve(), args.cpu)
