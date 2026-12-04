"""Compile a freestanding Mojo frame callback for the offline sketch viewer."""
import argparse
import ctypes as C
import ctypes.util
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TRIPLE = b"wasm32-unknown-unknown"
SCENE_IMPORTS = (
    "flint_crossfade_clip flint_set_clip_rate flint_set_rotation flint_set_position flint_set_scale flint_set_color "
    "flint_key_down flint_pointer_down flint_pointer_x flint_pointer_y "
    "flint_set_emission flint_set_surface flint_create_mesh flint_set_vertex "
    "flint_set_triangle flint_mesh_vertex_count flint_vertex_component flint_remove_mesh "
    "flint_copy_material flint_set_uv flint_set_vertex_color flint_pointer_ray "
    "flint_add_point_light flint_set_point_light flint_remove_point_light flint_set_sun_shadow flint_set_spot_shadow flint_set_spot_pose flint_set_spot_radiance flint_set_controls flint_find_draw flint_group_control flint_orbit_controls "
    "flint_set_positions flint_set_uvs flint_set_vertex_colors flint_set_triangles flint_pick_ray "
    "flint_create_texture flint_clone_albedo_texture flint_set_albedo_texture flint_texture_extent "
    "flint_fill_texture_rect flint_write_texture_region flint_remove_texture"
).split()
MATH_IMPORTS = "sin cos tan asin acos atan atan2 pow exp exp2 expm1 log log2 log10 log1p fmod hypot fmin fmax".split()


def load_llvm():
    library = os.environ.get("FLINT_WEB_LLVM")
    if not library:
        for major in range(24, 19, -1):
            library = ctypes.util.find_library(f"LLVM-{major}")
            if library:
                break
    if not library:
        raise ValueError("Web export requires libLLVM 20–24 with WebAssembly support. "
                         "Set FLINT_WEB_LLVM to the shared library path.")
    return C.CDLL(library)


class WasmBackend:
    """Use LLVM's C API at build time. The distributed HTML needs only a browser."""

    def __init__(self):
        self.lib = load_llvm()
        ptr, string, integer = C.c_void_p, C.c_char_p, C.c_int
        out_ptr, out_msg = C.POINTER(ptr), C.POINTER(string)
        for part in ("TargetInfo", "Target", "TargetMC", "AsmPrinter"):
            self.bind("LLVMInitializeWebAssembly" + part, None)()
        self.bind("LLVMGetTargetFromTriple", integer, string, out_ptr, out_msg)
        self.bind("LLVMCreateTargetMachine", ptr, ptr, string, string, string, integer, integer, integer)
        self.bind("LLVMCreateTargetDataLayout", ptr, ptr)
        self.bind("LLVMContextCreate", ptr)
        self.bind("LLVMCreateMemoryBufferWithMemoryRangeCopy", ptr, string, C.c_size_t, string)
        self.bind("LLVMParseIRInContext", integer, ptr, ptr, out_ptr, out_msg)
        self.bind("LLVMVerifyModule", integer, ptr, integer, out_msg)
        self.bind("LLVMDisposeMessage", None, ptr)
        self.bind("LLVMDisposeModule", None, ptr)
        self.bind("LLVMSetTarget", None, ptr, string)
        self.bind("LLVMSetModuleDataLayout", None, ptr, ptr)
        self.bind("LLVMGetNamedFunction", ptr, ptr, string)
        self.bind("LLVMIsDeclaration", integer, ptr)
        self.bind("LLVMGlobalGetValueType", ptr, ptr)
        self.bind("LLVMPrintTypeToString", ptr, ptr)
        self.bind("LLVMGetFunctionCallConv", C.c_uint, ptr)
        self.bind("LLVMCreatePassBuilderOptions", ptr)
        self.bind("LLVMDisposePassBuilderOptions", None, ptr)
        self.bind("LLVMRunPasses", ptr, ptr, string, ptr, ptr)
        self.bind("LLVMGetErrorMessage", ptr, ptr)
        self.bind("LLVMDisposeErrorMessage", None, ptr)
        self.bind("LLVMTargetMachineEmitToFile", integer, ptr, ptr, string, integer, out_msg)
        target, message = ptr(), string()
        if self.lib.LLVMGetTargetFromTriple(TRIPLE, C.byref(target), C.byref(message)):
            raise ValueError(self.take_message(message))
        # LLVMCodeGenLevelAggressive, default relocation and code model.
        self.machine = self.lib.LLVMCreateTargetMachine(target, TRIPLE, b"generic", b"+bulk-memory", 3, 0, 0)
        self.layout = self.lib.LLVMCreateTargetDataLayout(self.machine)
        self.context = self.lib.LLVMContextCreate()

    def bind(self, name, result, *arguments):
        function = getattr(self.lib, name)
        function.restype, function.argtypes = result, arguments
        return function

    def take_message(self, message):
        text = C.string_at(message).decode()
        self.lib.LLVMDisposeMessage(message)
        return text

    def object(self, source, output, *, callback=False):
        # LLVM 24 prints round-trippable short decimal f32 constants. Older
        # IR readers demand that their decimal be exact. Use the diagnostic's
        # precise token location so f64 operands and string data are untouched.
        lines = source.splitlines(keepends=True)
        while True:
            data = "".join(lines).encode()
            buffer = self.lib.LLVMCreateMemoryBufferWithMemoryRangeCopy(data, len(data), b"Flint browser module")
            module, message = C.c_void_p(), C.c_char_p()
            if not self.lib.LLVMParseIRInContext(self.context, buffer, C.byref(module), C.byref(message)):
                break
            diagnostic = self.take_message(message)
            location = re.match(r"Flint browser module:(\d+):(\d+): error: (?:floating point constant invalid for type|expected value token)", diagnostic)
            if not location:
                raise ValueError(diagnostic)
            row, col = (int(value) - 1 for value in location.groups())
            # LLVM reports byte offsets, including in front of UTF-8 symbols.
            prefix = lines[row].encode()[:col].decode()
            col = len(prefix)
            literal = re.match(r"f0x[0-9A-Fa-f]{8}\b|[+-](?:inf|qnan)\b|-?\d+\.\d+(?:[Ee][-+]?\d+)?", lines[row][col:])
            if not literal:
                raise ValueError(diagnostic)
            token = literal[0].replace("qnan", "nan")
            bits = (bytes.fromhex(token[3:]) if token.startswith("f0x")
                    else struct.pack(">f", float(token)))
            value, = struct.unpack(">f", bits)
            exact = "0x" + struct.pack(">d", value).hex().upper()
            lines[row] = prefix + exact + lines[row][col + literal.end():]
        try:
            self.emit(module, output, callback)
        finally:
            self.lib.LLVMDisposeModule(module)

    def emit(self, module, output, callback):
        message = C.c_char_p()
        self.lib.LLVMSetTarget(module, TRIPLE)
        self.lib.LLVMSetModuleDataLayout(module, self.layout)
        # Report incompatible IR before the optimization pipeline can abort.
        invalid = self.lib.LLVMVerifyModule(module, 2, C.byref(message))
        diagnostic = self.take_message(message) if message else ""
        if invalid:
            raise ValueError(diagnostic)
        if callback:
            frame = self.lib.LLVMGetNamedFunction(module, b"flint_frame")
            if (not frame or self.lib.LLVMIsDeclaration(frame) or self.lib.LLVMGetFunctionCallConv(frame)
                    or self.take_message(self.lib.LLVMPrintTypeToString(
                        self.lib.LLVMGlobalGetValueType(frame))) != "void (float, float)"):
                raise ValueError('Export flint_frame(dt: Float32, time: Float32) with abi("C") and no return value.')
        options = self.lib.LLVMCreatePassBuilderOptions()
        error = self.lib.LLVMRunPasses(module, b"default<O2>", self.machine, options)
        self.lib.LLVMDisposePassBuilderOptions(options)
        if error:
            message = self.lib.LLVMGetErrorMessage(error)
            diagnostic = C.string_at(message).decode()
            self.lib.LLVMDisposeErrorMessage(message)
            raise ValueError(diagnostic)
        if self.lib.LLVMTargetMachineEmitToFile(self.machine, module, os.fsencode(output), 1, C.byref(message)):
            raise ValueError(self.take_message(message))


def portable_ir(text):
    # Ask Mojo to lower for ILP32 with 64-bit alignment. Native CPU attributes
    # must not reach the WebAssembly instruction selector. Only edit attribute
    # groups, never user string constants.
    if 'target triple = "x86_64-unknown-linux-gnux32"' not in text or 'p:32:32' not in text:
        raise ValueError("Mojo did not emit the required 32-bit pointer layout.")
    lines = []
    original = text.splitlines()
    used_trap = False
    for index, line in enumerate(original):
        # Optional unwraps and bounds failures can report to native stderr before
        # trapping. Preserve the trap in Wasm, where no file descriptors exist.
        if (line.lstrip().startswith('call void @"std::os::os::_abort_report[') and index + 1 < len(original)
                and original[index + 1].strip().startswith("call void @llvm.trap()")):
            continue
        # The failed branch of a checked Mojo array access invokes this helper
        # solely to abort with a formatted diagnostic. Retain bounds checks.
        if line.lstrip().startswith('call void @"std::builtin::debug_assert::_debug_assert_fail_format['):
            lines.append("  call void @llvm.trap()")
            used_trap = True
            continue
        # LLVM 24 changed the signature of these optional stack-liveness hints.
        # Omitting them preserves storage lifetime on older code generators.
        if re.match(r'^\s*(?:declare|(?:(?:tail|notail) )?call) void @llvm\.lifetime\.(?:start|end)\.p\d+\(', line):
            continue
        if line.startswith("attributes #"):
            line = re.sub(r'"target-(?:cpu|features)"="[^"]*"', '', line)
            # Optional optimizer hint introduced after LLVM 20.
            line = re.sub(r'\bnocreateundeforpoison\b', '', line)
            line = re.sub(r'\{\s*\}', '{ "target-cpu"="generic" }', line)
        if re.search(r'\basm\s+(?:sideeffect\s+)?"|@llvm\.(?:x86|aarch64)\.', line):
            raise ValueError("The callback uses native assembly or a CPU-specific intrinsic.")
        lines.append(line)
    if used_trap and not any(line.startswith("declare void @llvm.trap()") for line in lines):
        lines.append("declare void @llvm.trap()")
    return "\n".join(lines) + "\n"


def compile_callback(mojo, source, destination):
    source = source.resolve(strict=True)
    backend = WasmBackend()
    with tempfile.TemporaryDirectory(prefix="flint-sketch-wasm-") as tmp:
        work = Path(tmp)
        ir = work / "callback.ll"
        subprocess.run([mojo, "build", source, "-I", ROOT / "src", "-I", source.parent, "-O3",
                        "--fp-mode", "contract=off", "--Werror", "--target-triple", "x86_64-unknown-linux-gnux32",
                        "--target-cpu", "x86-64", "--emit", "llvm", "-o", ir], check=True)
        backend.object(portable_ir(ir.read_text()), work / "callback.o", callback=True)
        backend.object(Path(__file__).with_name("sketch_state.ll").read_text(), work / "state.o")
        allowed = SCENE_IMPORTS + MATH_IMPORTS + [name + "f" for name in MATH_IMPORTS]
        (work / "imports").write_text("\n".join(allowed) + "\n")
        subprocess.run([Path(mojo).resolve().with_name("lld"), "-flavor", "wasm", "--no-entry",
                        "--export=flint_frame", "--export-if-defined=flint_control",
                        "--export-if-defined=flint_read", "--export-memory", "--fatal-warnings", "--strip-all",
                        f"--allow-undefined-file={work / 'imports'}", work / "callback.o", work / "state.o",
                        "-o", destination], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mojo")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        compile_callback(args.mojo, args.source, args.destination)
    except (AttributeError, OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"[Flint Web Runtime] {error}")
