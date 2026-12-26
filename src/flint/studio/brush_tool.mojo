"""Tactile Viewport Brush Suite (`flint.studio.brush_tool`).

Implements `VHUD_TOOL_BRUSH` with 4 unified direct-manipulation 3D viewport brushes:
  1. `BRUSH_MODE_FOLIAGE`: deterministic surface-aligned Poisson foliage scatter brush.
  2. `BRUSH_MODE_DECAL`: surface-normal-aligned decal stamp brush with scroll rotation.
  3. `BRUSH_MODE_SDF`: smooth CSG carve/add brush appending `SdfGraph` smooth union/subtract ops.
  4. `BRUSH_MODE_AI_LASSO`: 3D AI-region lasso tool emitting tight world bounding regions &
     contained `editor_id`s directly to MCP v2 agents (`brush.get_ai_region`).
"""
from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt
from max.gpu.host import DeviceContext
from flint.app.engine_app import Resource
from flint.assets.json_write import json_quote
from flint.core.math import Vec3
from flint.ml.vk_interop import SharedGpuBuffer
from flint.procedural.brush_level import (
    BrushAuditOverlaySummary,
    BrushLevel,
    audit_brush_sightline_and_clearance,
    import_quake_map_brushes,
)
from flint.procedural.sdf import SdfGraph
from flint.procedural.sdf_gpu import (
    SDF_BRICK_CELLS,
    SDF_BRUSH_ADD,
    SDF_BRUSH_SUBTRACT,
    SDF_GPU_VERT_FLOATS,
    GpuSdfVolume,
    SdfZeroReadbackDescriptor,
)
from flint.render.font import SdfFont
from flint.platform.vulkan import VulkanGpu
from flint.studio.gizmo import project_world_to_viewport
from flint.ui.draw_list import UI_FLAG_BORDER, UiDrawList
from flint.ui.flexbox_dock import RectF
from flint.ui.theme import StudioTheme, rgba8, rgba8_with_alpha

comptime BRUSH_MODE_FOLIAGE: Int = 0
comptime BRUSH_MODE_DECAL: Int = 1
comptime BRUSH_MODE_SDF: Int = 2
comptime BRUSH_MODE_AI_LASSO: Int = 3
comptime BRUSH_MODE_CSG: Int = 4
comptime BRUSH_MODE_COUNT: Int = 5


def brush_mode_name(mode: Int) -> String:
    if mode == BRUSH_MODE_DECAL:
        return "decal"
    if mode == BRUSH_MODE_SDF:
        return "sdf"
    if mode == BRUSH_MODE_AI_LASSO:
        return "ai_lasso"
    if mode == BRUSH_MODE_CSG:
        return "csg"
    return "foliage"


def brush_mode_label(mode: Int) -> String:
    if mode == BRUSH_MODE_DECAL:
        return "Decal"
    if mode == BRUSH_MODE_SDF:
        return "SDF"
    if mode == BRUSH_MODE_AI_LASSO:
        return "AI Lasso"
    if mode == BRUSH_MODE_CSG:
        return "CSG Brush"
    return "Foliage"


def brush_mode_from_name(name: String) -> Int:
    if name == "decal" or name == "decals":
        return BRUSH_MODE_DECAL
    if name == "sdf" or name == "sculpt" or name == "carve":
        return BRUSH_MODE_SDF
    if name == "ai_lasso" or name == "lasso" or name == "ai_region":
        return BRUSH_MODE_AI_LASSO
    if name == "csg" or name == "brush_level" or name == "whitebox":
        return BRUSH_MODE_CSG
    return BRUSH_MODE_FOLIAGE


def _brush_fmt_2dp(v: Float32) -> String:
    var neg = v < Float32(0.0)
    var av = -v if neg else v
    var scaled = Int(av * Float32(100.0) + Float32(0.5))
    var frac = scaled % 100
    var fs = ("0" + String(frac)) if frac < 10 else String(frac)
    return ("-" if neg else "") + String(scaled // 100) + "." + fs


def _brush_v3_json(v: Vec3) -> String:
    return "[" + _brush_fmt_2dp(v.x) + "," + _brush_fmt_2dp(v.y) + "," + _brush_fmt_2dp(v.z) + "]"


def _tangent_frame(normal: Vec3) -> Tuple[Vec3, Vec3]:
    """Builds an orthonormal tangent basis `(t, b)` perpendicular to `normal`."""
    var n = normal.normalized()
    var up = Vec3(0.0, 1.0, 0.0) if abs(n.y) < Float32(0.92) else Vec3(1.0, 0.0, 0.0)
    var t = up.cross(n).normalized()
    var b = n.cross(t).normalized()
    return (t, b)


def _splitmix64(mut state: UInt64) -> Float32:
    state += UInt64(0x9E3779B97F4A7C15)
    var z = state
    z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
    z = z ^ (z >> 31)
    return Float32(z & UInt64(0xFFFFFF)) / Float32(0x1000000)


struct BrushStamp(Copyable, Movable):
    """Single deterministic viewport brush stamp."""
    var mode: Int
    var pos: Vec3
    var normal: Vec3
    var radius: Float32
    var strength: Float32
    var rotation_deg: Float32
    var subtractive: Bool
    var smooth_k: Float32
    var seed: UInt64

    def __init__(
        out self,
        mode: Int = BRUSH_MODE_FOLIAGE,
        pos: Vec3 = Vec3(),
        normal: Vec3 = Vec3(0.0, 1.0, 0.0),
        radius: Float32 = 1.5,
        strength: Float32 = 0.7,
        rotation_deg: Float32 = 0.0,
        subtractive: Bool = False,
        smooth_k: Float32 = 0.25,
        seed: UInt64 = 1,
    ):
        self.mode = mode
        self.pos = pos
        self.normal = normal.normalized()
        self.radius = max(Float32(0.05), radius)
        self.strength = max(Float32(0.01), min(Float32(1.0), strength))
        self.rotation_deg = rotation_deg
        self.subtractive = subtractive
        self.smooth_k = max(Float32(0.01), smooth_k)
        self.seed = seed


struct AiLassoRegion(Copyable, Movable):
    """Painted 3D AI-region lasso polygon + target bounding volume for MCP agents."""
    var points: List[Vec3]
    var bounds_min: Vec3
    var bounds_max: Vec3
    var center: Vec3
    var area_m2: Float32
    var contained_editor_ids: List[UInt64]
    var prompt_hint: String
    var active: Bool

    def __init__(out self):
        self.points = List[Vec3]()
        self.bounds_min = Vec3()
        self.bounds_max = Vec3()
        self.center = Vec3()
        self.area_m2 = Float32(0.0)
        self.contained_editor_ids = List[UInt64]()
        self.prompt_hint = ""
        self.active = False

    def __init__(out self, *, copy: Self):
        self.points = copy.points.copy()
        self.bounds_min = copy.bounds_min
        self.bounds_max = copy.bounds_max
        self.center = copy.center
        self.area_m2 = copy.area_m2
        self.contained_editor_ids = copy.contained_editor_ids.copy()
        self.prompt_hint = copy.prompt_hint
        self.active = copy.active

    def recompute_bounds(mut self, pad_y: Float32 = Float32(2.0)):
        if len(self.points) == 0:
            self.active = False
            self.area_m2 = Float32(0.0)
            return
        var bmin = self.points[0]
        var bmax = self.points[0]
        for i in range(1, len(self.points)):
            var p = self.points[i]
            bmin = Vec3(min(bmin.x, p.x), min(bmin.y, p.y), min(bmin.z, p.z))
            bmax = Vec3(max(bmax.x, p.x), max(bmax.y, p.y), max(bmax.z, p.z))
        bmax = Vec3(bmax.x, bmax.y + max(Float32(0.5), pad_y), bmax.z)
        self.bounds_min = bmin
        self.bounds_max = bmax
        self.center = Vec3(
            (bmin.x + bmax.x) * Float32(0.5),
            (bmin.y + bmax.y) * Float32(0.5),
            (bmin.z + bmax.z) * Float32(0.5),
        )
        self.area_m2 = max(Float32(0.0), (bmax.x - bmin.x) * (bmax.z - bmin.z))
        self.active = True

    def collect_contained_entities(
        mut self,
        entity_positions: List[Vec3],
        entity_editor_ids: List[UInt64],
    ):
        self.contained_editor_ids.clear()
        if not self.active:
            return
        var n = min(len(entity_positions), len(entity_editor_ids))
        for i in range(n):
            var p = entity_positions[i]
            if (
                p.x >= self.bounds_min.x
                and p.x <= self.bounds_max.x
                and p.z >= self.bounds_min.z
                and p.z <= self.bounds_max.z
            ):
                self.contained_editor_ids.append(entity_editor_ids[i])

    def to_mcp_json(self) -> String:
        var pts = String("[")
        for i in range(len(self.points)):
            if i > 0:
                pts += ","
            pts += _brush_v3_json(self.points[i])
        pts += "]"

        var ids = String("[")
        for i in range(len(self.contained_editor_ids)):
            if i > 0:
                ids += ","
            ids += String(self.contained_editor_ids[i])
        ids += "]"

        return (
            '{"active":'
            + ("true" if self.active else "false")
            + ',"point_count":'
            + String(len(self.points))
            + ',"bounds_min":'
            + _brush_v3_json(self.bounds_min)
            + ',"bounds_max":'
            + _brush_v3_json(self.bounds_max)
            + ',"center":'
            + _brush_v3_json(self.center)
            + ',"area_m2":'
            + _brush_fmt_2dp(self.area_m2)
            + ',"contained_editor_ids":'
            + ids
            + ',"prompt_hint":'
            + json_quote(self.prompt_hint)
            + ',"polygon":'
            + pts
            + "}"
        )


struct BrushStrokeResult(Copyable, Movable):
    """Summary returned by a brush stamp / stroke application."""
    var stamps_applied: Int
    var foliage_added: Int
    var decals_placed: Int
    var sdf_ops_added: Int
    var lasso_points: Int
    var undo_label: String

    def __init__(out self):
        self.stamps_applied = 0
        self.foliage_added = 0
        self.decals_placed = 0
        self.sdf_ops_added = 0
        self.lasso_points = 0
        self.undo_label = ""


struct BrushToolState(Movable, Resource):
    """Live Viewport Brush state wired into `ViewportHud`, `studio_ui_panels`, and MCP v2.
    Persists `GpuSdfVolume` and zero-readback `SharedGpuBuffer`s (`verts`, `indices`, `indirect_cmd`,
    `chunk_indirect`) across strokes so GPU SDF sculpting never reallocates VRAM or drops to
    `bricks_per_axis=4` readback (#075)."""
    comptime RESOURCE_ID: UInt64 = UInt64(0x464C545F42525553)

    var active: Bool
    var mode: Int
    var radius_m: Float32
    var strength: Float32
    var density: Float32
    var decal_rot_deg: Float32
    var sdf_subtractive: Bool
    var sdf_smooth_k: Float32
    var hover_valid: Bool
    var hover_pos: Vec3
    var hover_normal: Vec3
    var stroking: Bool
    var stroke_seq: UInt64
    var foliage_instances: List[Vec3]
    var decal_stamps: List[BrushStamp]
    var sdf_ops: List[BrushStamp]
    var committed_foliage_count: Int
    var committed_decal_count: Int
    var committed_sdf_count: Int
    var sdf_target_entity_id: Int
    var sdf_graph: SdfGraph
    var gpu_sdf_volume: Optional[GpuSdfVolume]
    var gpu_sdf_verts: SharedGpuBuffer
    var gpu_sdf_indices: SharedGpuBuffer
    var gpu_sdf_indirect_cmd: SharedGpuBuffer
    var gpu_sdf_chunk_indirect: SharedGpuBuffer
    var gpu_sdf_chunk_count: SharedGpuBuffer
    var gpu_sdf_desc: SdfZeroReadbackDescriptor
    var ai_lasso: AiLassoRegion
    var csg_level: BrushLevel
    var csg_revision: UInt64
    var committed_csg_revision: UInt64
    var csg_entity_ids: List[Int]
    var csg_audit_overlay_enabled: Bool
    var last_csg_audit: BrushAuditOverlaySummary

    def __init__(out self):
        self.active = False
        self.mode = BRUSH_MODE_FOLIAGE
        self.radius_m = Float32(1.5)
        self.strength = Float32(0.75)
        self.density = Float32(6.0)
        self.decal_rot_deg = Float32(0.0)
        self.sdf_subtractive = False
        self.sdf_smooth_k = Float32(0.25)
        self.hover_valid = False
        self.hover_pos = Vec3()
        self.hover_normal = Vec3(0.0, 1.0, 0.0)
        self.stroking = False
        self.stroke_seq = UInt64(1)
        self.foliage_instances = List[Vec3]()
        self.decal_stamps = List[BrushStamp]()
        self.sdf_ops = List[BrushStamp]()
        self.committed_foliage_count = 0
        self.committed_decal_count = 0
        self.committed_sdf_count = 0
        self.sdf_target_entity_id = -1
        self.sdf_graph = SdfGraph()
        self.gpu_sdf_volume = None
        self.gpu_sdf_verts = SharedGpuBuffer()
        self.gpu_sdf_indices = SharedGpuBuffer()
        self.gpu_sdf_indirect_cmd = SharedGpuBuffer()
        self.gpu_sdf_chunk_indirect = SharedGpuBuffer()
        self.gpu_sdf_chunk_count = SharedGpuBuffer()
        self.gpu_sdf_desc = SdfZeroReadbackDescriptor()
        self.ai_lasso = AiLassoRegion()
        self.csg_level = BrushLevel("studio_whitebox")
        self.csg_revision = UInt64(0)
        self.committed_csg_revision = UInt64(0)
        self.csg_entity_ids = List[Int]()
        self.csg_audit_overlay_enabled = False
        self.last_csg_audit = BrushAuditOverlaySummary()

    def ensure_persistent_gpu_sdf(
        mut self,
        ctx: DeviceContext[],
        bmin: Vec3,
        bmax: Vec3,
        vk_opt: Optional[Pointer[VulkanGpu, MutAnyOrigin]] = None,
    ) raises -> Bool:
        """Lazily initializes persistent `GpuSdfVolume` and 5 `SharedGpuBuffer`s (`verts`, `indices`,
        `indirect_cmd`, `chunk_indirect`, `chunk_count`) for zero-readback `<=255`-tri chunked indirect rendering (#075)."""
        if not self.gpu_sdf_volume:
            if self.sdf_graph.root < 0:
                return False
            var span = max(
                max(bmax.x - bmin.x, bmax.y - bmin.y),
                max(bmax.z - bmin.z, Float32(0.5)),
            )
            var vox = max(Float32(0.05), span / Float32(24.0))
            var vol = GpuSdfVolume(ctx, self.sdf_graph, self.sdf_graph.root, bmin, bmax, vox)
            self.gpu_sdf_volume = vol^

        ref vol = self.gpu_sdf_volume.value()
        var need_vert_floats = max(SDF_BRICK_CELLS * SDF_GPU_VERT_FLOATS, vol.brick_capacity * SDF_BRICK_CELLS * SDF_GPU_VERT_FLOATS)
        var need_idx_words = max(SDF_BRICK_CELLS * 18, vol.brick_capacity * SDF_BRICK_CELLS * 18)
        var need_chunk_words = max(5, vol.max_indirect_chunks * 5)
        if vk_opt:
            ref vk = vk_opt.value()[unsafe_offset=0]
            if self.gpu_sdf_verts.num_floats < need_vert_floats:
                self.gpu_sdf_verts = SharedGpuBuffer.from_vulkan(
                    vk, need_vert_floats, try_zero_copy=True, try_max_gpu=True, shared_ctx=ctx
                )
            if self.gpu_sdf_indices.num_floats < need_idx_words:
                self.gpu_sdf_indices = SharedGpuBuffer.from_vulkan(
                    vk, need_idx_words, try_zero_copy=True, try_max_gpu=True, shared_ctx=ctx
                )
            if self.gpu_sdf_indirect_cmd.num_floats < 5:
                self.gpu_sdf_indirect_cmd = SharedGpuBuffer.from_vulkan(
                    vk, 5, try_zero_copy=True, try_max_gpu=True, shared_ctx=ctx
                )
            if self.gpu_sdf_chunk_indirect.num_floats < need_chunk_words:
                self.gpu_sdf_chunk_indirect = SharedGpuBuffer.from_vulkan(
                    vk, need_chunk_words, try_zero_copy=True, try_max_gpu=True, shared_ctx=ctx
                )
            if self.gpu_sdf_chunk_count.num_floats < 1:
                self.gpu_sdf_chunk_count = SharedGpuBuffer.from_vulkan(
                    vk, 1, try_zero_copy=True, try_max_gpu=True, shared_ctx=ctx
                )
        return True

    def apply_persistent_gpu_sdf_strokes(
        mut self,
        ctx: DeviceContext[],
        start_op_idx: Int,
        bmin: Vec3,
        bmax: Vec3,
        vk_opt: Optional[Pointer[VulkanGpu, MutAnyOrigin]] = None,
        shared_chunk_indirect_out: Int = 0,
        shared_chunk_count_out: Int = 0,
    ) raises -> SdfZeroReadbackDescriptor:
        """Applies new brush strokes `[start_op_idx .. len(sdf_ops))` onto persistent GPU VRAM
        and extracts compacted Dual-Contouring surface + `<=255`-tri chunked indirect commands
        + exact active `UInt32` chunk count directly into persistent `SharedGpuBuffer`s with zero CPU readback (#075)."""
        if not self.ensure_persistent_gpu_sdf(ctx, bmin, bmax, vk_opt):
            return SdfZeroReadbackDescriptor()
        ref vol = self.gpu_sdf_volume.value()
        var s0 = max(0, start_op_idx)
        for i in range(s0, len(self.sdf_ops)):
            ref op = self.sdf_ops[i]
            _ = vol.apply_brush_stroke(
                op.pos,
                op.radius,
                op.strength,
                SDF_BRUSH_SUBTRACT if op.subtractive else SDF_BRUSH_ADD,
            )
        # Grow Vulkan shared buffers if dynamic brick allocation expanded `vol.brick_capacity`
        if vk_opt:
            _ = self.ensure_persistent_gpu_sdf(ctx, bmin, bmax, vk_opt)
        var pv: Optional[Pointer[SharedGpuBuffer, MutAnyOrigin]] = None
        if self.gpu_sdf_verts.has_gpu_device_memory():
            pv = Pointer[SharedGpuBuffer, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=self.gpu_sdf_verts)))
        var pi: Optional[Pointer[SharedGpuBuffer, MutAnyOrigin]] = None
        if self.gpu_sdf_indices.has_gpu_device_memory():
            pi = Pointer[SharedGpuBuffer, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=self.gpu_sdf_indices)))
        var pind: Optional[Pointer[SharedGpuBuffer, MutAnyOrigin]] = None
        if self.gpu_sdf_indirect_cmd.has_gpu_device_memory():
            pind = Pointer[SharedGpuBuffer, MutAnyOrigin](
                unsafe_from_address=Int(Pointer(to=self.gpu_sdf_indirect_cmd))
            )
        var pchunk: Optional[Pointer[SharedGpuBuffer, MutAnyOrigin]] = None
        if self.gpu_sdf_chunk_indirect.has_gpu_device_memory():
            pchunk = Pointer[SharedGpuBuffer, MutAnyOrigin](
                unsafe_from_address=Int(Pointer(to=self.gpu_sdf_chunk_indirect))
            )
        var pchunk_cnt: Optional[Pointer[SharedGpuBuffer, MutAnyOrigin]] = None
        if self.gpu_sdf_chunk_count.has_gpu_device_memory():
            pchunk_cnt = Pointer[SharedGpuBuffer, MutAnyOrigin](
                unsafe_from_address=Int(Pointer(to=self.gpu_sdf_chunk_count))
            )
        var desc = self.gpu_sdf_volume.value().extract_surface_zero_readback(
            shared_verts_out=pv,
            shared_indices_out=pi,
            shared_indirect_out=pind,
            readback_triangle_count=False,
            shared_chunk_indirect_out=pchunk,
            shared_chunk_indirect_ptr=shared_chunk_indirect_out,
            shared_chunk_count_out=pchunk_cnt,
            shared_chunk_count_ptr=shared_chunk_count_out,
        )
        self.gpu_sdf_desc = desc
        return desc

    def pending_foliage_count(self) -> Int:
        return max(0, len(self.foliage_instances) - self.committed_foliage_count)

    def pending_decal_count(self) -> Int:
        return max(0, len(self.decal_stamps) - self.committed_decal_count)

    def pending_sdf_count(self) -> Int:
        return max(0, len(self.sdf_ops) - self.committed_sdf_count)

    def pending_csg_dirty(self) -> Bool:
        return self.csg_revision != self.committed_csg_revision

    def has_pending_commits(self) -> Bool:
        return (
            self.pending_foliage_count() > 0
            or self.pending_decal_count() > 0
            or self.pending_sdf_count() > 0
            or self.pending_csg_dirty()
        )

    def set_mode(mut self, mode: Int):
        if mode >= 0 and mode < BRUSH_MODE_COUNT:
            self.mode = mode

    def adjust_radius(mut self, delta: Float32):
        self.radius_m = max(Float32(0.15), min(Float32(25.0), self.radius_m + delta))

    def adjust_strength(mut self, delta: Float32):
        self.strength = max(Float32(0.05), min(Float32(1.0), self.strength + delta))

    def apply_stamp(mut self, hit_pos: Vec3, hit_normal: Vec3) -> BrushStrokeResult:
        """Applies one deterministic brush stamp at `(hit_pos, hit_normal)`."""
        var res = BrushStrokeResult()
        var n = hit_normal.normalized()
        self.hover_valid = True
        self.hover_pos = hit_pos
        self.hover_normal = n
        self.stroke_seq += 1

        var st = BrushStamp(
            self.mode,
            hit_pos,
            n,
            self.radius_m,
            self.strength,
            self.decal_rot_deg,
            self.sdf_subtractive,
            self.sdf_smooth_k,
            self.stroke_seq,
        )
        res.stamps_applied = 1

        if self.mode == BRUSH_MODE_FOLIAGE:
            var count = max(1, min(64, Int(self.density * self.strength + Float32(0.5))))
            var basis = _tangent_frame(n)
            var rng = self.stroke_seq * UInt64(0x9E3779B97F4A7C15)
            for _ in range(count):
                var u0 = _splitmix64(rng)
                var u1 = _splitmix64(rng)
                var ang = u0 * Float32(6.283185307)
                var rad = sqrt(u1) * self.radius_m
                var pt = hit_pos + basis[0] * (cos(ang) * rad) + basis[1] * (sin(ang) * rad)
                self.foliage_instances.append(pt)
            res.foliage_added = count
            res.undo_label = "Brush Foliage Scatter"
        elif self.mode == BRUSH_MODE_DECAL:
            self.decal_stamps.append(st^)
            res.decals_placed = 1
            res.undo_label = "Brush Decal Stamp"
        elif self.mode == BRUSH_MODE_SDF:
            self.sdf_ops.append(st^)
            res.sdf_ops_added = 1
            res.undo_label = "Brush SDF " + ("Carve" if self.sdf_subtractive else "Add")
        elif self.mode == BRUSH_MODE_CSG:
            var he = Vec3(self.radius_m, self.radius_m * Float32(0.8), self.radius_m)
            if self.sdf_subtractive:
                _ = self.csg_level.add_subtractive_box(hit_pos - he, hit_pos + he, "void")
                res.undo_label = "CSG Brush Carve"
            else:
                _ = self.csg_level.add_box(hit_pos - he, hit_pos + he, "stone")
                res.undo_label = "CSG Brush Add"
            self.csg_revision += 1
            res.sdf_ops_added = 1
        else:
            self.ai_lasso.points.append(hit_pos)
            self.ai_lasso.recompute_bounds(max(Float32(1.5), self.radius_m))
            res.lasso_points = len(self.ai_lasso.points)
            res.undo_label = "Brush AI Region Lasso"

        return res^

    def import_csg_map(mut self, map_text: String, name: String = "studio_imported") -> Int:
        """Imports Quake / TrenchBroom Valve 220 `.map` brushes directly into Studio's CSG whitebox."""
        self.csg_level = import_quake_map_brushes(map_text, name)
        self.csg_revision += 1
        return len(self.csg_level.brushes)

    def run_csg_sightline_clearance_audit(
        mut self,
        observer_pos: Vec3,
        target_pos: Vec3,
        capsule_radius: Float32 = Float32(0.4),
        capsule_height: Float32 = Float32(1.8),
    ) -> BrushAuditOverlaySummary:
        """Runs CSG sightline, hard-cover, and player-capsule clearance audit & enables overlay."""
        self.last_csg_audit = audit_brush_sightline_and_clearance(
            self.csg_level, observer_pos, target_pos, capsule_radius, capsule_height
        )
        self.csg_audit_overlay_enabled = True
        return self.last_csg_audit.copy()

    def begin_stroke(mut self, hit_pos: Vec3, hit_normal: Vec3) -> BrushStrokeResult:
        self.stroking = True
        if self.mode == BRUSH_MODE_AI_LASSO:
            self.ai_lasso.points.clear()
            self.ai_lasso.contained_editor_ids.clear()
        return self.apply_stamp(hit_pos, hit_normal)

    def end_stroke(
        mut self,
        entity_positions: List[Vec3],
        entity_editor_ids: List[UInt64],
    ):
        self.stroking = False
        if self.mode == BRUSH_MODE_AI_LASSO:
            self.ai_lasso.recompute_bounds(max(Float32(1.5), self.radius_m))
            self.ai_lasso.collect_contained_entities(entity_positions, entity_editor_ids)

    def apply_sdf_ops_to_graph(self, mut g: SdfGraph) -> Int:
        """Applies accumulated SDF carve/add brush ops onto `SdfGraph` using smooth CSG."""
        var applied = 0
        for i in range(len(self.sdf_ops)):
            ref op = self.sdf_ops[i]
            var prim = g.sphere(radius=op.radius * op.strength, center=op.pos)
            if g.root < 0:
                g.set_root(prim)
            elif op.subtractive:
                var next_root = g.smooth_subtract(g.root, prim, op.smooth_k)
                g.set_root(next_root)
            else:
                var next_root = g.smooth_union(g.root, prim, op.smooth_k)
                g.set_root(next_root)
            applied += 1
        return applied

    def to_json(self) -> String:
        return (
            '{"active":'
            + ("true" if self.active else "false")
            + ',"mode":'
            + json_quote(brush_mode_name(self.mode))
            + ',"radius_m":'
            + _brush_fmt_2dp(self.radius_m)
            + ',"strength":'
            + _brush_fmt_2dp(self.strength)
            + ',"density":'
            + _brush_fmt_2dp(self.density)
            + ',"sdf_subtractive":'
            + ("true" if self.sdf_subtractive else "false")
            + ',"foliage_count":'
            + String(len(self.foliage_instances))
            + ',"decal_count":'
            + String(len(self.decal_stamps))
            + ',"sdf_op_count":'
            + String(len(self.sdf_ops))
            + ',"csg_brush_count":'
            + String(len(self.csg_level.brushes))
            + ',"csg_revision":'
            + String(self.csg_revision)
            + ',"committed_csg_revision":'
            + String(self.committed_csg_revision)
            + ',"ai_lasso":'
            + self.ai_lasso.to_mcp_json()
            + "}"
        )


def _brush_ring_color(mode: Int) -> UInt32:
    if mode == BRUSH_MODE_DECAL:
        return rgba8(251, 191, 36, 235)
    if mode == BRUSH_MODE_SDF:
        return rgba8(244, 114, 182, 235)
    if mode == BRUSH_MODE_AI_LASSO:
        return rgba8(56, 189, 248, 240)
    if mode == BRUSH_MODE_CSG:
        return rgba8(249, 115, 22, 240)
    return rgba8(52, 211, 153, 235)


def draw_brush_viewport_overlay(
    mut dl: UiDrawList,
    font_slot: Int,
    font: SdfFont,
    theme: StudioTheme,
    vp: RectF,
    state: BrushToolState,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    cam_right: Vec3,
    cam_up: Vec3,
    fov_y_deg: Float32,
):
    """Projects the 3D surface-aligned brush ring & AI-region lasso polygon into `UiDrawList`."""
    if not state.active or vp.w < Float32(40.0) or vp.h < Float32(40.0):
        return

    dl.push_clip(Int(vp.x), Int(vp.y), Int(vp.right()), Int(vp.bottom()))
    var col = _brush_ring_color(state.mode)

    # 1. Surface-aligned 3D brush ring (24 segments)
    if state.hover_valid:
        var basis = _tangent_frame(state.hover_normal)
        var segs = 24
        var prev_ok = False
        var prev_x = Float32(0.0)
        var prev_y = Float32(0.0)
        for i in range(segs + 1):
            var ang = Float32(i) * (Float32(6.283185307) / Float32(segs))
            var pt = (
                state.hover_pos
                + basis[0] * (cos(ang) * state.radius_m)
                + basis[1] * (sin(ang) * state.radius_m)
            )
            var pr = project_world_to_viewport(
                pt, vp.x, vp.y, vp.w, vp.h, cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg
            )
            if pr[3]:
                if prev_ok:
                    dl.add_line(prev_x, prev_y, pr[0], pr[1], Float32(1.8), col)
                prev_x = pr[0]
                prev_y = pr[1]
                prev_ok = True
            else:
                prev_ok = False

    # 2. Active AI-Region Lasso 3D polygon & bounding badge
    if state.ai_lasso.active and len(state.ai_lasso.points) >= 2:
        var n_pts = len(state.ai_lasso.points)
        var lcol = rgba8(56, 189, 248, 240)
        for i in range(n_pts):
            var p0 = state.ai_lasso.points[i]
            var p1 = state.ai_lasso.points[(i + 1) % n_pts]
            var s0 = project_world_to_viewport(
                p0, vp.x, vp.y, vp.w, vp.h, cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg
            )
            var s1 = project_world_to_viewport(
                p1, vp.x, vp.y, vp.w, vp.h, cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg
            )
            if s0[3] and s1[3]:
                dl.add_line(s0[0], s0[1], s1[0], s1[1], Float32(2.0), lcol)
        var ctr = project_world_to_viewport(
            state.ai_lasso.center, vp.x, vp.y, vp.w, vp.h, cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg
        )
        if ctr[3]:
            var bw = Float32(126.0)
            var bh = Float32(20.0)
            dl.add_rect_styled(
                ctr[0] - bw * Float32(0.5),
                ctr[1] - bh * Float32(0.5),
                bw,
                bh,
                rgba8_with_alpha(theme.l1_shell, 225),
                lcol,
                Float32(5.0),
                Float32(1.0),
                Float32(1.0),
                UI_FLAG_BORDER,
            )
            var lbl = "AI Region (" + String(len(state.ai_lasso.contained_editor_ids)) + " ents)"
            if font.valid:
                dl.add_text(font_slot, font, lbl, ctr[0] - bw * Float32(0.5) + Float32(7.0), ctr[1] + Float32(4.0), Float32(10.0), theme.text_primary)

    # 3. CSG Sightline & Clearance Audit Overlay Hook
    if state.csg_audit_overlay_enabled:
        var eye_a = state.last_csg_audit.observer_pos + Vec3(0.0, Float32(1.55), 0.0)
        var eye_b = state.last_csg_audit.target_pos + Vec3(0.0, Float32(1.55), 0.0)
        var p0 = project_world_to_viewport(eye_a, vp.x, vp.y, vp.w, vp.h, cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg)
        var p1 = project_world_to_viewport(eye_b, vp.x, vp.y, vp.w, vp.h, cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg)
        var los_col = rgba8(52, 211, 153, 240) if state.last_csg_audit.direct_los else rgba8(248, 113, 113, 240)
        if p0[3] and p1[3]:
            dl.add_line(p0[0], p0[1], p1[0], p1[1], Float32(2.2), los_col)
            var mx = (p0[0] + p1[0]) * Float32(0.5)
            var my = (p0[1] + p1[1]) * Float32(0.5)
            var status = (
                "LOS:CLEAR" if state.last_csg_audit.direct_los else "LOS:BLOCKED"
            ) + (" | CLR:OK" if state.last_csg_audit.clearance_ok else " | CLR:FAIL")
            if font.valid:
                dl.add_text(font_slot, font, status, mx - Float32(48.0), my - Float32(6.0), Float32(10.0), los_col)

    dl.pop_clip()
