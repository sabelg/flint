"""Browser entry points of the Mojo to WGSL compiler (built by `build_wasm.py`)."""

from std.collections import List
from flint.render.mojo_shader_bundle import compile_wgsl_body_to_spirv
from flint.render.mojo_shader_linker import link_mojo_shader_modules
from flint.render.mojo_to_wgsl import compile_mojo_shader_to_wgsl
from flint.render.mojo_wgsl_report import compile_report_json


def _read(address: Int32, size: Int32) -> String:
    if size <= 0:
        return String("")
    var p = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(address))
    return String(unsafe_from_utf8=Span(unsafe_ptr=p, length=Int(size)))


def _write(data: Span[UInt8, _], address: Int32, capacity: Int32) -> Int32:
    """Copies `data` out and returns its size. A size above `capacity` means nothing was copied."""
    if len(data) <= Int(capacity):
        var p = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(address))
        for i in range(len(data)):
            p[unsafe_offset=i] = data[i]
    return Int32(len(data))


@export("flint_wgsl_compile")
def flint_wgsl_compile(src: Int32, size: Int32, level: Int32, out_ptr: Int32, out_cap: Int32) abi("C") -> Int32:
    """Links shader library imports, compiles UTF-8 Mojo and writes a JSON report. Returns its byte count."""
    return _write(compile_report_json(_read(src, size), Int(level)), out_ptr, out_cap)


@export("flint_wgsl_spirv")
def flint_wgsl_spirv(src: Int32, size: Int32, level: Int32, stage: Int32, out_ptr: Int32, out_cap: Int32) abi("C") -> Int32:
    """Compiles Mojo and lowers one stage (0 vertex, 1 fragment, 2 compute) to SPIR-V 1.5.

    Returns its byte count, 0 when the shader is refused or has no such stage."""
    var linked = link_mojo_shader_modules(_read(src, size))
    if not linked.ok:
        return 0
    var r = compile_mojo_shader_to_wgsl(linked.linked_mojo, Int(level))
    var name = String("vertex") if stage == 0 else String("fragment") if stage == 1 else String("compute")
    var found = False
    for e in r.entry_points:
        found = found or e.startswith(name + ":")
    if not r.ok or not found:
        return 0
    var lowered = compile_wgsl_body_to_spirv(
        name,
        r.wgsl,
        r.uniforms_emitted + r.storage_emitted,
        r.primary_uniform_bytes,
        r.uses_texture_sampler and stage == 1,
        r.uses_workgroup_mem,
    )
    var data = List[UInt8](capacity=len(lowered[0]) * 4)
    for word in lowered[0]:
        for shift in range(0, 32, 8):
            data.append(UInt8((word >> UInt32(shift)) & 0xFF))
    return _write(data, out_ptr, out_cap)
