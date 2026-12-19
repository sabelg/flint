"""Small freestanding scalar and nested-storage probes for a native wasm32 backend."""
from std.sys import align_of, size_of


@fieldwise_init
struct Entry(Copyable, Movable):
    var tag: UInt8
    var value: Int64


@fieldwise_init
struct Packet(Copyable, Movable):
    var x: Int32
    var items: Array[Entry, 2]


@export("scale")
def scale(x: Int32, factor: Int32) abi("C") -> Int32:
    return x * factor + 3


@export("pointer_size")
def pointer_size() abi("C") -> Int32:
    return Int32(size_of[Pointer[UInt8, MutAnyOrigin]]())


@export("packet_size")
def packet_size() abi("C") -> Int32:
    return Int32(size_of[Packet]())


@export("packet_alignment")
def packet_alignment() abi("C") -> Int32:
    return Int32(align_of[Packet]())


@export("items_offset")
def items_offset() abi("C") -> Int32:
    return Int32(reflect[Packet].field_offset[index=1]())


@export("update_packet")
def update_packet(address: Int, delta: Int64) abi("C") -> Int:
    if address == 0:
        return 0
    var p = Pointer[Packet, MutAnyOrigin](unsafe_from_address=address)
    p[].items[1].value += delta + Int64(p[].x) + Int64(p[].items[0].tag)
    return Int(p)


@export("checked_item")
def checked_item(index: Int) abi("C") -> Int32:
    var values = Array[Int32, 2](fill=17)
    values[1] = 23
    return values[index]
