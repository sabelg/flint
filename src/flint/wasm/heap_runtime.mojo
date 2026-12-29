"""Heap for freestanding `wasm32` modules that use `String` and `List` (`flint.wasm.heap_runtime`).

Mojo's collections call `KGEN_CompilerRT_AlignedAlloc` and `KGEN_CompilerRT_AlignedFree`. Link this
module's object next to such a module (`sketch_wasm.compile_library`) and it needs no host imports.
Memory grows on demand. Freed blocks are reused by power-of-two size class.
"""

from std.collections.string.string_span import _get_kgen_string
from std.sys.intrinsics import llvm_intrinsic

comptime _PAGE: Int = 65536
comptime _HEADER: Int = 16
comptime _STATE_WORDS: Int = 64  # [0] next free address, [1..31] free list heads by size class


@no_inline
def _state() -> Pointer[Int32, MutAnyOrigin]:
    # Never inlined: each inlined copy would reserve a separate global.
    comptime Words = Array[Int32, _STATE_WORDS]
    comptime zeros = Words(fill=0)
    return Pointer[Words, MutAnyOrigin](
        kgen_pointer=__mlir_op.`pop.global_alloc`[
            name=_get_kgen_string["flint_heap_state"](),
            count=Int(1).__mlir_index__(),
            alignment=Int(16).__mlir_index__(),
            initializer=zeros,
            _type=Pointer[Words, MutAnyOrigin]._mlir_kgen_pointer_type,
        ]()
    ).unsafe_bitcast[Int32]()


@always_inline
def _word(address: Int) -> Pointer[Int32, MutAnyOrigin]:
    return Pointer[Int32, MutAnyOrigin](unsafe_from_address=address)


@always_inline
def _byte(address: Int) -> Pointer[UInt8, MutAnyOrigin]:
    return Pointer[UInt8, MutAnyOrigin](unsafe_from_address=address)


def _take(size: Int, align: Int) -> Int:
    """Bumps the heap top, growing linear memory when needed. Traps when the browser refuses."""
    var s = _state()
    var have = Int(llvm_intrinsic["llvm.wasm.memory.size.i32", Int32](Int32(0))) * _PAGE
    if s[unsafe_offset=0] == 0:
        s[unsafe_offset=0] = Int32(have)  # start after the module's own data and stack
    var start = (Int(s[unsafe_offset=0]) + align - 1) & ~(align - 1)
    var end = start + size
    if size < 0 or end < start:
        llvm_intrinsic["llvm.trap", NoneType]()
    if end > have:
        var pages = (end - have + _PAGE - 1) // _PAGE
        # Grow by 4 MiB more than asked, so that small allocations rarely grow memory.
        if llvm_intrinsic["llvm.wasm.memory.grow.i32", Int32](Int32(0), Int32(pages + 64)) < 0:
            if llvm_intrinsic["llvm.wasm.memory.grow.i32", Int32](Int32(0), Int32(pages)) < 0:
                llvm_intrinsic["llvm.trap", NoneType]()
    s[unsafe_offset=0] = Int32(end)
    return start


@export("KGEN_CompilerRT_AlignedAlloc")
def aligned_alloc(align: Int32, size: Int32) abi("C") -> Pointer[UInt8, MutAnyOrigin]:
    if align > 16:
        # Rare: keeps its own header slot and is never reused (size class 0).
        var a = Int(align)
        var p = _take(Int(size) + a, a) + a
        _word(p - 4)[] = 0
        return _byte(p)
    var cls = 4
    while cls < 31 and (1 << cls) < Int(size):
        cls += 1
    var s = _state()
    var head = s[unsafe_offset=cls]
    if head != 0:
        s[unsafe_offset=cls] = _word(Int(head))[]
        return _byte(Int(head))
    var p = _take((1 << cls) + _HEADER, 16) + _HEADER
    _word(p - 4)[] = Int32(cls)
    return _byte(p)


@export("KGEN_CompilerRT_AlignedFree")
def aligned_free(block: Pointer[UInt8, MutAnyOrigin]) abi("C"):
    var address = Int(block)
    if address == 0:
        return
    var cls = Int(_word(address - 4)[])
    if cls == 0:
        return
    var s = _state()
    _word(address)[] = s[unsafe_offset=cls]
    s[unsafe_offset=cls] = Int32(address)


@export("flint_heap_alloc")
def flint_heap_alloc(size: Int32) abi("C") -> Pointer[UInt8, MutAnyOrigin]:
    """Reserves `size` bytes, 16-byte aligned, for data the page passes in."""
    return aligned_alloc(16, size)


@export("flint_heap_free")
def flint_heap_free(block: Pointer[UInt8, MutAnyOrigin]) abi("C"):
    aligned_free(block)


@export("__multi3")
def multi3(
    result: Pointer[UInt64, MutAnyOrigin], a_lo: UInt64, a_hi: UInt64, b_lo: UInt64, b_hi: UInt64
) abi("C"):
    """128-bit multiply, which LLVM calls on wasm32."""
    var mask = UInt64(0xFFFFFFFF)
    var low = (a_lo & mask) * (b_lo & mask)
    var mid = (a_lo >> 32) * (b_lo & mask) + (low >> 32)
    var mid2 = (a_lo & mask) * (b_lo >> 32) + (mid & mask)
    result[unsafe_offset=0] = (mid2 << 32) | (low & mask)
    result[unsafe_offset=1] = (
        (a_lo >> 32) * (b_lo >> 32) + (mid >> 32) + (mid2 >> 32) + a_lo * b_hi + a_hi * b_lo
    )
