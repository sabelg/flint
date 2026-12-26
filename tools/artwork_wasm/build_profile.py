"""Build an isolated, visibility-only AArch64 JIT experiment. Changes no engine files."""
import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

from native_scene import HERE, Reader, sections

CODE_HASH = "4b18182a9c63cc4390f3d89016af0529a62ca68279cf942b35b47867f425fedb"


def edit(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Unexpected source for {before!r}. Use Flint c83a072.")
    return source.replace(before, after)


def build(src, directory):
    output = directory / "profile"
    output.mkdir(exist_ok=True)
    code = dict(sections((directory / "template.wasm").read_bytes()))[10]
    if hashlib.sha256(code).hexdigest() != CODE_HASH:
        raise ValueError("This experiment is specific to the original visibility template")
    reader = Reader(code)
    if reader.uint() != 1 or reader.uint() != len(code) - reader.pos:
        raise ValueError("Expected a single visibility function")
    locals_ = []
    for _ in range(reader.uint()):
        count, kind = reader.uint(), reader.byte()
        locals_.extend([kind] * count)
    body = list(code[reader.pos:])
    arm = (src / "flint/wasm_jit/arm64.mojo").read_text()
    hook = (HERE / "profile_fp.mojo.inc").read_text()
    arm = edit(arm, "def _compile_arm64_func(", hook + """

def _compile_arm64_func(""")
    arm = edit(arm, "    var saved_pc = e.pc()", """    from std.sys import argv
    var mode: Int
    try:
        mode = Int(String(argv()[6]))
    except:
        return False
    var profile = _ProfileStack(mode)
    var saved_pc = e.pc()""")
    # Reject any other function before emitting experimental code.
    arm = edit(arm, "    # 1. Function Prologue", f"""    if profile.mode < 0 or profile.mode > 6 or n_params != 0 or n_results != 1:
        return False
    var expected_body: List[UInt8] = {body}
    var expected_locals: List[UInt8] = {locals_}
    if fb.code != expected_body or fb.local_types != expected_locals:
        return False

    # 1. Function Prologue""")
    arm = edit(arm, "    # 2. Single-pass structured Wasm bytecode -> ARM64 codegen", """
    if profile.mode >= 4:
        for idx in range(n_locals):
            var reg = profile.local_reg(idx)
            if reg != 0:
                e.fmov_d_from_x(reg, _XZR)
            if profile.mode >= 5 and fb.local_types[idx] == WASM_VT_I32:
                e.mov_w(profile.int_reg(idx), _XZR)
    # 2. Single-pass structured Wasm bytecode -> ARM64 codegen""")
    arm = edit(arm, "        # Structured control flow must still be parsed cleanly when unreachable", """
        if profile.mode > 0:
            if not is_dead and profile.lower(e, op, code, pc, fb.local_types, depth, trap_exit_word):
                continue
            if not (profile.mode >= 6 and op == 0x0D and profile.ints == 1 and profile.cached == 0):
                profile.flush(e)
        # Stock control flow, trap paths, bounds checks and fuel accounting follow.""")
    arm = edit(arm, """            _emit_pop_x(e, _R0)
            depth -= 1
            var p_skip = e.cbz_w(_R0, 0)""", """            var condition = profile.int_pop(e, _R0)
            depth -= 1
            var p_skip = e.cbz_w(condition, 0)""")
    runner = (HERE / "compare_visibility.mojo").read_text()
    runner = edit(runner, "if len(cli) != 6:", "if len(cli) != 8:")
    runner = edit(runner, "from flint.platform.os import read_bytes", "from flint.platform.os import read_bytes, write_bytes")
    runner = edit(runner, "    # One warmup batch, then 11 paired batches with alternating order.", '''
    if String(cli[7]) == "empty":
        header[] = 0
        expected = 0
    elif String(cli[7]) != "run":
        if not write_bytes(String(cli[7]), vm.jit_module.code_bytes):
            raise Error("Could not write JIT disassembly input")
    ''')
    runner += '    print("meta", vm.last_fuel_used, len(vm.jit_module.code_bytes))\n'
    # Use a temporary import root. Only the private emitter and runner differ.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for pkg in ("flint", "flint/wasm_jit"):
            (root / pkg).mkdir()
            for path in (src / pkg).iterdir():
                if path.name not in ("wasm_jit", "arm64.mojo"):
                    (root / pkg / path.name).symlink_to(path)
        (root / "flint/wasm_jit/arm64.mojo").write_text(arm)
        (root / "profile_visibility.mojo").write_text(runner)
        subprocess.run(["pixi", "run", "mojo", "build", str(root / "profile_visibility.mojo"),
                        "-I", str(root), "-I", str(HERE), "-O3", "--fp-mode", "contract=off",
                        "--Werror", "-o", str(output / "profile-visibility")], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("src", type=Path, help="Flint c83a072 src directory")
    cli.add_argument("directory", type=Path, help="Original Stage3D captures")
    args = cli.parse_args()
    build(args.src.resolve(), args.directory.resolve())
