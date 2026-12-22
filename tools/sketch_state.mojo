"""Per-instance zero-initialized storage linked into a direct wasm32 sketch."""

from std.collections.string.string_span import _get_kgen_string
from flint.sketch.browser_storage import CAPACITY
from flint.sketch.prop_physics import PROP_SLOTS, PROP_WORDS


def _storage[name: StaticString, size: Int]() -> Pointer[UInt8, MutAnyOrigin]:
    # The state regions are whole KiB. Nest the constant arrays so constructing
    # the large scratch initializer doesn't require one compile-time step per byte.
    comptime assert size % 1024 == 0
    comptime Block = Array[UInt64, 128]
    comptime Buffer = Array[Block, size // 1024]
    comptime zeros = Buffer(fill=Block(fill=0))
    var p = Pointer[Buffer, MutAnyOrigin](
        kgen_pointer=__mlir_op.`pop.global_alloc`[
            name=_get_kgen_string[name](),
            count=Int(1).__mlir_index__(),
            alignment=Int(16).__mlir_index__(),
            initializer=zeros,
            _type=Pointer[Buffer, MutAnyOrigin]._mlir_kgen_pointer_type,
        ]()
    )
    return p.unsafe_bitcast[UInt8]()


@export("flint_state_slots")
def state_slots() abi("C") -> Pointer[Float32, MutAnyOrigin]:
    return _storage["sketch_slots", 256 * 4]().unsafe_bitcast[Float32]()


@export("flint_prop_words")
def prop_words() abi("C") -> Pointer[Float32, MutAnyOrigin]:
    return _storage["sketch_props", PROP_SLOTS * PROP_WORDS * 4]().unsafe_bitcast[Float32]()


@export("flint_persistent_bytes")
def persistent_bytes() abi("C") -> Pointer[UInt8, MutAnyOrigin]:
    return _storage["sketch_bytes", CAPACITY]()
