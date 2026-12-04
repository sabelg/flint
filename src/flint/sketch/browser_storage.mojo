"""Persistent byte storage for a freestanding sketch, owned by its WASM instance."""
from std.ffi import external_call

comptime CAPACITY = 512 * 1024

def persistent_bytes() -> Span[UInt8, MutAnyOrigin]:
    var address = external_call["flint_persistent_bytes", Pointer[UInt8, MutAnyOrigin]]()
    return Span(unsafe_ptr=address, length=CAPACITY)
