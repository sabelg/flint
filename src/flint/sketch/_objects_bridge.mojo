"""Lightweight public hit result and C-ABI scene object operations for live sketches."""
from flint.core.math import Vec2, Vec3


struct StageHit(Copyable, ImplicitlyCopyable, Movable):
    """Closest mesh hit. The point and face normal are in world coordinates."""

    var handle: Int
    var point: Vec3
    var normal: Vec3
    var distance: Float32

    var uv: Vec2
    var has_uv: Bool
    var face_index: Int
    var instance_index: Int

    def __init__(out self, handle: Int = -1, point: Vec3 = Vec3(), normal: Vec3 = Vec3(), distance: Float32 = 0):
        self.handle = handle
        self.point = point
        self.normal = normal
        self.distance = distance
        self.uv = Vec2()
        self.has_uv = False
        self.face_index = -1
        self.instance_index = -1

    def hit(self) -> Bool:
        return self.handle >= 0


@fieldwise_init
struct SketchObjectsBridge(Copyable, ImplicitlyCopyable, Movable):
    var name_of: def(Int, Int, Pointer[UInt8, MutAnyOrigin], Int) thin abi("C") -> Int
    var set_name: def(Int, Int, Pointer[UInt8, ImmutAnyOrigin], Int) thin abi("C") -> Int32
    var find: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int) thin abi("C") -> Int
    var parent_of: def(Int, Int) thin abi("C") -> Int
    var children: def(Int, Int, Pointer[Int, MutAnyOrigin], Int) thin abi("C") -> Int
    var position: def(Int, Int, Pointer[Vec3, MutAnyOrigin]) thin abi("C") -> None
    var rotation: def(Int, Int, Pointer[Vec3, MutAnyOrigin]) thin abi("C") -> None
    var scale: def(Int, Int, Pointer[Vec3, MutAnyOrigin]) thin abi("C") -> None
    var world_position: def(Int, Int, Pointer[Vec3, MutAnyOrigin]) thin abi("C") -> None
    var visible: def(Int, Int) thin abi("C") -> Int32
    var set_visible: def(Int, Int, Int32) thin abi("C") -> Int32
    var reparent: def(Int, Int, Int) thin abi("C") -> Int32
    var remove: def(Int, Int) thin abi("C") -> Int32
    var state_get: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Float32) thin abi("C") -> Float32
    var state_set: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Float32) thin abi("C") -> None
    var pointer_x: def(Int) thin abi("C") -> Float32
    var pointer_y: def(Int) thin abi("C") -> Float32
    var pointer_clicked: def(Int, Int) thin abi("C") -> Int32
    var pointer_down: def(Int, Int) thin abi("C") -> Int32
    var key_pressed: def(Int, Int) thin abi("C") -> Int32
    var key_down: def(Int, Int) thin abi("C") -> Int32
    var pick: def(Int, Float32, Float32, Pointer[StageHit, MutAnyOrigin]) thin abi("C") -> None
