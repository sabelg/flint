"""Target-portable `SketchBehavior`, `TypedStateSlot[T]`, `TypedStateSchema`, and `BehaviorScene` (`flint.sketch.behavior`).

Replaces manual numeric register indexing (`state_get(0..255)`) with automatic
naturally-aligned typed byte layouts over either:
- WebAssembly linear memory (`flint.sketch.browser_storage.persistent_bytes()`), or
- Native `Stage3D` persistent state bytes (`stage.get_state_bytes()` / `set_state_bytes()`).

When instantiated with `is_browser=True` (`BehaviorScene[True]`, `SketchBehavior.begin_browser()`),
all native `Stage3D` and heap-allocating paths are eliminated at compile time so the
same behavior logic compiles cleanly to freestanding WebAssembly (`tools/sketch_wasm.py`).
"""
from std.math import isfinite, max, min
from std.sys import align_of, size_of
from flint.core.math import Vec3
from flint.devtools.tweaks import TweakPanel
from flint.render.material_graph import MAT_FLAG_EMISSIVE_BLOOM, MaterialAsset
from flint.render.plugin import MeshRendererComponent
from flint.render.render_world import ScalableRenderer
from flint.render.stage_material import StageMaterial
from flint.sketch.browser import (
    crossfade_clip as _browser_crossfade_clip,
    find_draw as _browser_find_draw,
    key_down as _browser_key_down,
    orbit_controls as _browser_orbit_controls,
    pointer_down as _browser_pointer_down,
    pointer_x as _browser_pointer_x,
    pointer_y as _browser_pointer_y,
    seek_clip as _browser_seek_clip,
    set_clip_rate as _browser_set_clip_rate,
    set_color as _browser_set_color,
    set_emission as _browser_set_emission,
    set_position as _browser_set_position,
    set_rotation as _browser_set_rotation,
    set_scale as _browser_set_scale,
    set_surface as _browser_set_surface,
)
from flint.sketch.browser_storage import CAPACITY as BROWSER_STORAGE_CAPACITY, persistent_bytes
from flint.sketch.stage import Stage3D

comptime BEHAVIOR_STATE_MAGIC: UInt32 = 0x48424B53  # "SKBH"
comptime BEHAVIOR_STATE_VERSION: UInt32 = 1
comptime BEHAVIOR_HEADER_BYTES: Int = 16

# Reserved tail inside `browser_storage.persistent_bytes()` (512 KiB):
# - [0 .. BEHAVIOR_USER_STATE_LIMIT): typed behavior state payload (504 KiB)
# - [BEHAVIOR_VIS_TABLE_OFFSET .. BEHAVIOR_CONTROL_TABLE_OFFSET): draw visibility & saved scale (256 * 16 B = 4 KiB)
# - [BEHAVIOR_CONTROL_TABLE_OFFSET .. CAPACITY): UI control override table (256 * 8 B = 2 KiB + 2 KiB slack)
comptime BEHAVIOR_MAX_CONTROLS: Int = 256
comptime BEHAVIOR_MAX_VIS_HANDLES: Int = 256
comptime BEHAVIOR_CONTROL_TABLE_OFFSET: Int = BROWSER_STORAGE_CAPACITY - 4096
comptime BEHAVIOR_VIS_TABLE_OFFSET: Int = BEHAVIOR_CONTROL_TABLE_OFFSET - (BEHAVIOR_MAX_VIS_HANDLES * 16)
comptime BEHAVIOR_USER_STATE_LIMIT: Int = BEHAVIOR_VIS_TABLE_OFFSET


@always_inline
def _align_up(offset: Int, alignment: Int) -> Int:
    var a = alignment if alignment > 1 else 1
    var rem = offset % a
    return offset if rem == 0 else offset + (a - rem)


@always_inline
def _fnv32_mix(h: UInt32, v: UInt32) -> UInt32:
    var x = h ^ v
    return x * UInt32(16777619)


@always_inline
def _read_u32_at(base_addr: Int, offset: Int) -> UInt32:
    var p = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=base_addr + offset)
    return (
        UInt32(p[unsafe_offset=0])
        | (UInt32(p[unsafe_offset=1]) << 8)
        | (UInt32(p[unsafe_offset=2]) << 16)
        | (UInt32(p[unsafe_offset=3]) << 24)
    )


@always_inline
def _write_u32_at(base_addr: Int, offset: Int, value: UInt32):
    var p = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=base_addr + offset)
    p[unsafe_offset=0] = UInt8(value & 0xFF)
    p[unsafe_offset=1] = UInt8((value >> 8) & 0xFF)
    p[unsafe_offset=2] = UInt8((value >> 16) & 0xFF)
    p[unsafe_offset=3] = UInt8((value >> 24) & 0xFF)


@always_inline
def _read_f32_at(base_addr: Int, offset: Int) -> Float32:
    var bits = _read_u32_at(base_addr, offset)
    var p = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=bits)))
    return p.unsafe_bitcast[Float32]()[unsafe_offset=0]


@always_inline
def _write_f32_at(base_addr: Int, offset: Int, value: Float32):
    var tmp = value
    var p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=tmp)))
    _write_u32_at(base_addr, offset, p.unsafe_bitcast[UInt32]()[unsafe_offset=0])


@fieldwise_init
struct TypedStateSlot[T: ImplicitlyCopyable & Deinitable](Copyable, ImplicitlyCopyable, Movable):
    """Compile-time typed handle to a field inside a `TypedStateSchema` byte buffer."""

    var offset: Int
    var byte_size: Int
    var field_index: Int


struct TypedStateSchema(Copyable, ImplicitlyCopyable, Movable):
    """Automatic naturally-aligned typed field allocator replacing manual `0..255` register indices."""

    var total_bytes: Int
    var field_count: Int
    var schema_hash: UInt32

    def __init__(out self):
        self.total_bytes = BEHAVIOR_HEADER_BYTES
        self.field_count = 0
        self.schema_hash = UInt32(2166136261)

    def alloc[T: ImplicitlyCopyable & Deinitable](mut self) -> TypedStateSlot[T]:
        var sz = size_of[T]()
        var al = align_of[T]()
        var off = _align_up(self.total_bytes, al)
        var idx = self.field_count
        self.total_bytes = off + sz
        self.field_count += 1
        self.schema_hash = _fnv32_mix(self.schema_hash, UInt32(off))
        self.schema_hash = _fnv32_mix(self.schema_hash, UInt32(sz))
        self.schema_hash = _fnv32_mix(self.schema_hash, UInt32(al))
        return TypedStateSlot[T](off, sz, idx)

    def f32(mut self) -> TypedStateSlot[Float32]:
        return self.alloc[Float32]()

    def f64(mut self) -> TypedStateSlot[Float64]:
        return self.alloc[Float64]()

    def i32(mut self) -> TypedStateSlot[Int32]:
        return self.alloc[Int32]()

    def i64(mut self) -> TypedStateSlot[Int64]:
        return self.alloc[Int64]()

    def u32(mut self) -> TypedStateSlot[UInt32]:
        return self.alloc[UInt32]()

    def flag(mut self) -> TypedStateSlot[Bool]:
        return self.alloc[Bool]()

    def vec3(mut self) -> TypedStateSlot[Vec3]:
        return self.alloc[Vec3]()

    def aligned_total_bytes(self) -> Int:
        return _align_up(self.total_bytes, 16)


# ============================================================================
# Browser Control & Visibility Tables (inside WASM `persistent_bytes()`)
# ============================================================================

def browser_apply_control(control_id: Int, value: Float32):
    """Stores a browser UI `flint_control(key, value)` override for `BehaviorScene[True].tweak_*`."""
    if control_id < 0 or control_id >= BEHAVIOR_MAX_CONTROLS or not isfinite(value):
        return
    var mem = persistent_bytes()
    var base = Int(mem.unsafe_ptr())
    var off = BEHAVIOR_CONTROL_TABLE_OFFSET + control_id * 8
    _write_u32_at(base, off, UInt32(1))
    _write_f32_at(base, off + 4, value)


def browser_read_control(control_id: Int, default: Float32 = 0.0) -> Float32:
    """Reads the latest browser UI control override, or `default` if not yet written."""
    if control_id < 0 or control_id >= BEHAVIOR_MAX_CONTROLS:
        return default
    var mem = persistent_bytes()
    var base = Int(mem.unsafe_ptr())
    var off = BEHAVIOR_CONTROL_TABLE_OFFSET + control_id * 8
    if _read_u32_at(base, off) == 0:
        return default
    var v = _read_f32_at(base, off + 4)
    return v if isfinite(v) else default


def browser_clear_controls():
    """Clears all stored browser control overrides."""
    var mem = persistent_bytes()
    var base = Int(mem.unsafe_ptr())
    for i in range(BEHAVIOR_MAX_CONTROLS):
        var off = BEHAVIOR_CONTROL_TABLE_OFFSET + i * 8
        _write_u32_at(base, off, UInt32(0))
        _write_u32_at(base, off + 4, UInt32(0))


def _browser_record_scale(handle: Int, scale: Vec3):
    if handle < 0 or handle >= BEHAVIOR_MAX_VIS_HANDLES:
        return
    var mem = persistent_bytes()
    var base = Int(mem.unsafe_ptr())
    var off = BEHAVIOR_VIS_TABLE_OFFSET + handle * 16
    var flags = _read_u32_at(base, off) | UInt32(2)  # bit 1: scale recorded
    _write_u32_at(base, off, flags)
    _write_f32_at(base, off + 4, scale.x)
    _write_f32_at(base, off + 8, scale.y)
    _write_f32_at(base, off + 12, scale.z)


def _browser_set_visible(handle: Int, visible: Bool):
    if handle < 0:
        return
    if handle >= BEHAVIOR_MAX_VIS_HANDLES:
        if visible:
            _browser_set_scale(handle, Float32(1.0), Float32(1.0), Float32(1.0))
        else:
            _browser_set_scale(handle, Float32(0.0), Float32(0.0), Float32(0.0))
        return
    var mem = persistent_bytes()
    var base = Int(mem.unsafe_ptr())
    var off = BEHAVIOR_VIS_TABLE_OFFSET + handle * 16
    var flags = _read_u32_at(base, off)
    var has_scale = (flags & UInt32(2)) != 0
    if visible:
        _write_u32_at(base, off, flags & ~UInt32(1))
        if has_scale:
            _browser_set_scale(
                handle,
                _read_f32_at(base, off + 4),
                _read_f32_at(base, off + 8),
                _read_f32_at(base, off + 12),
            )
        else:
            _browser_set_scale(handle, Float32(1.0), Float32(1.0), Float32(1.0))
    else:
        _write_u32_at(base, off, flags | UInt32(1))
        _browser_set_scale(handle, Float32(0.0), Float32(0.0), Float32(0.0))


# ============================================================================
# Unified `BehaviorScene[is_browser]` Facade
# ============================================================================

struct BehaviorScene[is_browser: Bool = False](Copyable, ImplicitlyCopyable, Movable):
    """Unified portable scene control facade targeting `Stage3D` (native) or `flint.sketch.browser` (WASM)."""

    var _stage_addr: Int

    def __init__(out self, stage_addr: Int = 0):
        self._stage_addr = stage_addr

    @staticmethod
    def browser() -> BehaviorScene[True]:
        return BehaviorScene[True](0)

    @staticmethod
    def native(mut stage: Stage3D) -> BehaviorScene[False]:
        return BehaviorScene[False](Int(Pointer(to=stage)))

    @always_inline
    def _stage_ptr(self) -> Pointer[Stage3D, MutAnyOrigin]:
        return Pointer[Stage3D, MutAnyOrigin](unsafe_from_address=self._stage_addr)

    def find(self, name: StaticString, index: Int = 0) -> Int:
        comptime if Self.is_browser:
            return _browser_find_draw(name, index)
        else:
            if self._stage_addr == 0:
                return -1
            return self._stage_ptr()[unsafe_offset=0].find(String(name), index)

    def set_pos(mut self, handle: Int, pos: Vec3):
        comptime if Self.is_browser:
            _browser_set_position(handle, pos.x, pos.y, pos.z)
        else:
            if self._stage_addr != 0:
                self._stage_ptr()[unsafe_offset=0].set_pos(handle, pos)

    def set_rot(mut self, handle: Int, rot_deg: Vec3):
        comptime if Self.is_browser:
            _browser_set_rotation(handle, rot_deg.x, rot_deg.y, rot_deg.z)
        else:
            if self._stage_addr != 0:
                self._stage_ptr()[unsafe_offset=0].set_rot(handle, rot_deg)

    def set_scale(mut self, handle: Int, scale: Vec3):
        comptime if Self.is_browser:
            _browser_record_scale(handle, scale)
            if handle >= 0 and handle < BEHAVIOR_MAX_VIS_HANDLES:
                var base = Int(persistent_bytes().unsafe_ptr())
                var flags = _read_u32_at(base, BEHAVIOR_VIS_TABLE_OFFSET + handle * 16)
                if (flags & UInt32(1)) != 0:
                    return
            _browser_set_scale(handle, scale.x, scale.y, scale.z)
        else:
            if self._stage_addr != 0:
                self._stage_ptr()[unsafe_offset=0].set_scale(handle, scale)

    def set_visible(mut self, handle: Int, visible: Bool):
        comptime if Self.is_browser:
            _browser_set_visible(handle, visible)
        else:
            if self._stage_addr != 0:
                _ = self._stage_ptr()[unsafe_offset=0].set_visible(handle, visible)

    def _existing_material_asset(mut self, handle: Int, fallback_color: Vec3) -> MaterialAsset:
        ref st = self._stage_ptr()[unsafe_offset=0]
        var entity = st.entity_of(handle)
        var comp = st.app.world.get_ptr[MeshRendererComponent](entity)
        var ren_opt = st.app.resources.get_ptr[ScalableRenderer]()
        if comp and ren_opt:
            var mid = comp.value()[unsafe_offset=0].material_id
            ref ren = ren_opt.value()[unsafe_offset=0]
            if mid >= 0 and mid < len(ren.materials):
                return ren.materials[mid].copy()
        return MaterialAsset(base_color=fallback_color, roughness=Float32(0.45), metallic=Float32(0.0))

    def set_color(mut self, handle: Int, rgb: Vec3):
        comptime if Self.is_browser:
            _browser_set_color(handle, rgb.x, rgb.y, rgb.z)
        else:
            if self._stage_addr != 0:
                var asset = self._existing_material_asset(handle, rgb)
                asset.base_color = rgb
                var mat = StageMaterial(asset)
                _ = self._stage_ptr()[unsafe_offset=0].set_material(handle, mat)

    def set_emission(mut self, handle: Int, rgb: Vec3):
        comptime if Self.is_browser:
            _browser_set_emission(handle, rgb.x, rgb.y, rgb.z)
        else:
            if self._stage_addr != 0:
                var asset = self._existing_material_asset(handle, Vec3(1.0, 1.0, 1.0))
                asset.emissive = rgb
                if rgb.x > Float32(0.0) or rgb.y > Float32(0.0) or rgb.z > Float32(0.0):
                    asset.flags = asset.flags | MAT_FLAG_EMISSIVE_BLOOM
                else:
                    asset.flags = asset.flags & ~MAT_FLAG_EMISSIVE_BLOOM
                var mat = StageMaterial(asset)
                _ = self._stage_ptr()[unsafe_offset=0].set_material(handle, mat)

    def set_surface(mut self, handle: Int, roughness: Float32, metallic: Float32):
        var r = max(Float32(0.0), min(Float32(1.0), roughness)) if isfinite(roughness) else Float32(0.5)
        var m = max(Float32(0.0), min(Float32(1.0), metallic)) if isfinite(metallic) else Float32(0.0)
        comptime if Self.is_browser:
            _browser_set_surface(handle, r, m)
        else:
            if self._stage_addr != 0:
                var asset = self._existing_material_asset(handle, Vec3(1.0, 1.0, 1.0))
                asset.roughness = r
                asset.metallic = m
                var mat = StageMaterial(asset)
                _ = self._stage_ptr()[unsafe_offset=0].set_material(handle, mat)

    def crossfade_clip(
        mut self,
        handle: Int,
        name: StaticString,
        seconds: Float32 = 0.25,
        loop: Bool = True,
    ) -> Bool:
        comptime if Self.is_browser:
            return _browser_crossfade_clip(handle, name, seconds, loop)
        else:
            if self._stage_addr == 0:
                return False
            return self._stage_ptr()[unsafe_offset=0].crossfade_clip(handle, String(name), seconds, loop)

    def seek_clip(mut self, handle: Int, seconds: Float32) -> Bool:
        comptime if Self.is_browser:
            return _browser_seek_clip(handle, seconds)
        else:
            if self._stage_addr == 0:
                return False
            return self._stage_ptr()[unsafe_offset=0].seek_clip(handle, seconds)

    def set_clip_rate(mut self, handle: Int, rate: Float32) -> Bool:
        comptime if Self.is_browser:
            return _browser_set_clip_rate(handle, rate)
        else:
            if self._stage_addr == 0:
                return False
            return self._stage_ptr()[unsafe_offset=0].set_clip_rate(handle, rate)

    def orbit_controls(mut self, enabled: Bool = True):
        comptime if Self.is_browser:
            if enabled:
                _browser_orbit_controls()
        else:
            if self._stage_addr != 0:
                self._stage_ptr()[unsafe_offset=0].set_camera_controls(enabled)

    def tweak_float(
        mut self,
        name: StaticString,
        control_id: Int,
        default: Float32,
        min_value: Float32,
        max_value: Float32,
        step: Float32 = 0.0,
    ) -> Float32:
        var lo = min(min_value, max_value)
        var hi = max(min_value, max_value)
        comptime if Self.is_browser:
            var raw = browser_read_control(control_id, default)
            return max(lo, min(hi, raw))
        else:
            if self._stage_addr == 0:
                return max(lo, min(hi, default))
            ref st = self._stage_ptr()[unsafe_offset=0]
            var key = String(name)
            _ = st.tweak_number(key, default, lo, hi, step)
            return st.tweak_get(key)

    def tweak_bool(
        mut self,
        name: StaticString,
        control_id: Int,
        default: Bool = False,
    ) -> Bool:
        comptime if Self.is_browser:
            var def_f = Float32(1.0) if default else Float32(0.0)
            return browser_read_control(control_id, def_f) >= Float32(0.5)
        else:
            if self._stage_addr == 0:
                return default
            ref st = self._stage_ptr()[unsafe_offset=0]
            var key = String(name)
            _ = st.tweak_toggle(key, default)
            return st.tweak_on(key)

    def tweak_choice(
        mut self,
        name: StaticString,
        control_id: Int,
        default: Int = 0,
        count: Int = 2,
    ) -> Int:
        var hi = max(0, count - 1)
        var safe_def = max(0, min(hi, default))
        comptime if Self.is_browser:
            var raw = Int(browser_read_control(control_id, Float32(safe_def)) + Float32(0.5))
            return max(0, min(hi, raw))
        else:
            if self._stage_addr == 0:
                return safe_def
            ref st = self._stage_ptr()[unsafe_offset=0]
            var key = String(name)
            var tw_opt = st.app.resources.get_ptr[TweakPanel]()
            if tw_opt and tw_opt.value()[unsafe_offset=0].find(key) >= 0:
                return max(0, min(hi, st.tweak_get_int(key)))
            var opts = List[String](capacity=hi + 1)
            for i in range(hi + 1):
                opts.append("option_" + String(i))
            _ = st.tweak_choice(key, opts^, safe_def)
            return max(0, min(hi, st.tweak_get_int(key)))

    def key_down(self, code: Int) -> Bool:
        comptime if Self.is_browser:
            return _browser_key_down(code)
        else:
            if self._stage_addr == 0:
                return False
            return self._stage_ptr()[unsafe_offset=0].key_down(code)

    def pointer_down(self) -> Bool:
        comptime if Self.is_browser:
            return _browser_pointer_down()
        else:
            if self._stage_addr == 0:
                return False
            return self._stage_ptr()[unsafe_offset=0].pointer_down(0)

    def pointer_x(self) -> Float32:
        comptime if Self.is_browser:
            return _browser_pointer_x()
        else:
            if self._stage_addr == 0:
                return Float32(-1.0)
            return self._stage_ptr()[unsafe_offset=0].pointer_x()

    def pointer_y(self) -> Float32:
        comptime if Self.is_browser:
            return _browser_pointer_y()
        else:
            if self._stage_addr == 0:
                return Float32(-1.0)
            return self._stage_ptr()[unsafe_offset=0].pointer_y()


# ============================================================================
# `SketchBehavior`: Zero-Allocation Typed State Binding Over Native & WASM
# ============================================================================

struct SketchBehavior(Copyable, ImplicitlyCopyable, Movable):
    """Binds a `TypedStateSchema` onto either WASM linear memory or native `Stage3D` state bytes.

    Call `begin_browser()` in WASM or `begin_native(stage, scratch)` / `commit_native(stage, scratch)`
    on native `Stage3D` (or `begin_bytes(buf)` directly in tests). Returns `True` on the first frame
    (or after a schema layout change) so the sketch initializes default field values once.
    """

    var schema: TypedStateSchema
    var _base_addr: Int
    var _capacity: Int

    def __init__(out self, schema: TypedStateSchema):
        self.schema = schema
        self._base_addr = 0
        self._capacity = 0

    def _validate_or_init_header(mut self) -> Bool:
        var required = self.schema.aligned_total_bytes()
        if self._base_addr == 0 or self._capacity < required:
            return False
        var magic = _read_u32_at(self._base_addr, 0)
        var ver = _read_u32_at(self._base_addr, 4)
        var total = _read_u32_at(self._base_addr, 8)
        var shash = _read_u32_at(self._base_addr, 12)
        if (
            magic == BEHAVIOR_STATE_MAGIC
            and ver == BEHAVIOR_STATE_VERSION
            and Int(total) == required
            and shash == self.schema.schema_hash
        ):
            return False
        var p = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=self._base_addr)
        for i in range(required):
            p[unsafe_offset=i] = UInt8(0)
        _write_u32_at(self._base_addr, 0, BEHAVIOR_STATE_MAGIC)
        _write_u32_at(self._base_addr, 4, BEHAVIOR_STATE_VERSION)
        _write_u32_at(self._base_addr, 8, UInt32(required))
        _write_u32_at(self._base_addr, 12, self.schema.schema_hash)
        return True

    def is_bound(self) -> Bool:
        return self._base_addr != 0 and self._capacity >= self.schema.aligned_total_bytes()

    def begin_browser(mut self) -> Bool:
        """Binds directly to WASM `persistent_bytes()`. Returns `True` when first initialized."""
        var required = self.schema.aligned_total_bytes()
        if required > BEHAVIOR_USER_STATE_LIMIT:
            self._base_addr = 0
            self._capacity = 0
            return False
        var mem = persistent_bytes()
        self._base_addr = Int(mem.unsafe_ptr())
        self._capacity = BEHAVIOR_USER_STATE_LIMIT
        return self._validate_or_init_header()

    def begin_bytes(mut self, mut buf: List[UInt8]) -> Bool:
        """Binds to a caller-owned `List[UInt8]` buffer. Returns `True` when first initialized."""
        var required = self.schema.aligned_total_bytes()
        if len(buf) < required:
            buf.resize(required, UInt8(0))
        self._base_addr = Int(buf.unsafe_ptr())
        self._capacity = len(buf)
        return self._validate_or_init_header()

    def begin_native(mut self, stage: Stage3D, mut scratch: List[UInt8]) -> Bool:
        """Loads `stage.get_state_bytes()` into `scratch` and binds typed slots. Returns `True` on first init."""
        scratch = stage.get_state_bytes()
        return self.begin_bytes(scratch)

    def commit_native(self, mut stage: Stage3D, scratch: List[UInt8]):
        """Persists updated typed state bytes back to `Stage3D` (surviving hot-reloads)."""
        stage.set_state_bytes(scratch)

    def reset(mut self):
        """Re-zeros the bound typed state buffer so the next `begin_*` re-initializes defaults."""
        if not self.is_bound():
            return
        var required = self.schema.aligned_total_bytes()
        var p = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=self._base_addr)
        for i in range(required):
            p[unsafe_offset=i] = UInt8(0)

    def get[T: ImplicitlyCopyable & Deinitable](self, slot: TypedStateSlot[T], default: T) -> T:
        """Reads a typed field from the bound state buffer (alignment-safe byte copy)."""
        var sz = size_of[T]()
        if (
            self._base_addr == 0
            or slot.offset < BEHAVIOR_HEADER_BYTES
            or slot.byte_size != sz
            or slot.offset + sz > self._capacity
        ):
            return default
        var out = default
        var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=out)))
        var src = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=self._base_addr + slot.offset)
        for i in range(sz):
            dst[unsafe_offset=i] = src[unsafe_offset=i]
        return out

    def set[T: ImplicitlyCopyable & Deinitable](self, slot: TypedStateSlot[T], value: T):
        """Writes a typed field into the bound state buffer (alignment-safe byte copy)."""
        var sz = size_of[T]()
        if (
            self._base_addr == 0
            or slot.offset < BEHAVIOR_HEADER_BYTES
            or slot.byte_size != sz
            or slot.offset + sz > self._capacity
        ):
            return
        var tmp = value
        var src = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=tmp)))
        var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=self._base_addr + slot.offset)
        for i in range(sz):
            dst[unsafe_offset=i] = src[unsafe_offset=i]


def browser_behavior_scene() -> BehaviorScene[True]:
    """Creates a freestanding WASM `BehaviorScene[True]` targeting `flint.sketch.browser`."""
    return BehaviorScene[True].browser()


def native_behavior_scene(mut stage: Stage3D) -> BehaviorScene[False]:
    """Creates a native `BehaviorScene[False]` targeting `stage`."""
    return BehaviorScene[False].native(stage)

