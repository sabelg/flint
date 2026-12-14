"""Flint v5 Unified Render World, RH `-Z` / Reverse-Z Projection, GPU 3D DebugLineBatch & 3-Tier `ScalableRenderer` (`render_world.mojo`).

Architecture:
  1. Unified Right-Handed (`-Z` forward, `+X` right, `+Y` up) view & Vulkan Reverse-Z (`near -> 1.0`, `far/inf -> 0.0`)
     projection helpers (`make_rh_look_at`, `make_rh_reverse_z_infinite_perspective`, `make_rh_reverse_z_perspective`,
     `project_rh_world_to_screen`).
  2. `GpuDebugVertex` & `DebugLineBatch`: GPU-compatible 3D debug lines, AABBs, OBBs, spheres, capsules, 3-axis gizmos,
     and `DebugDraw` ingestion that analytically clips 3D segments against the camera near plane (`z_cam <= -near_z`),
     applies depth-cued / X-ray styling (`0xAARRGGBB`), and emits antialiased GPU SDF `PRIM_LINE` capsules into
     `UiDrawList` so 3D debug overlays render at 0 CPU framebuffer cost on zero-copy Wayland/X11/KMS swapchains!
  3. Double-buffered `RenderWorld` (`DoubleBufferedRenderWorld` / `RenderWorld[2]`) & `RenderExtractor`:
     decouples ECS gameplay simulation from GPU command recording, keying previous world transforms by `UInt64`
     entity ID (`Dict[UInt64, Int]`) so newly spawned entities never streak and despawned entities are pruned cleanly.
  4. 3-Tier `ScalableRenderer`:
     - `RENDER_TIER_0_HEADLESS_SIMD` (`0`): Pure-CPU 8-wide SIMD depth-buffered `SimdCanvas` (`<4 MiB`, zero GPU required).
     - `RENDER_TIER_1_VISBUFFER_VSM_RASTER` (`1`, alias `RENDER_TIER_1_FORWARD_CLUSTERED`): Fast VisBuffer + Clustered Lights + VSM Raster Vulkan profile (zero RT/SVGF/DoF cost).
     - `RENDER_TIER_2_AAA_VISBUFFER_RT` (`2`): Flagship Meshlet VisBuffer + Hardware `SPV_KHR_ray_query` RT + SVGF +
       4-Cascade Toroidal VSM + FlintTSR + GPU SDF `UiSdfOverlayPass`.
"""
from std.collections import Dict, List
from std.ffi import external_call
from std.math import abs, cos, exp, isfinite, isnan, max, min, pi, sin, sqrt, tan
from std.memory import bitcast
from flint.assets.bc_compress import downsample_argb_2x
from flint.assets.hdr_image import HdrImage
from flint.assets.meshlet import AAA_VERTEX_WORDS, AaaGeometryPool, CookedMeshEntry, GeomMeshSpan
from flint.assets.model import NativeMesh, NativeModel, NativeTexture
from flint.render.texture_bake import TextureBake
from flint.core.detsort import stable_order
from flint.core.math import Mat4, Vec3
from flint.core.transform import Quat
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    Resource,
    Resources,
    STAGE_POST_UPDATE,
)
from flint.audio.server import AudioReactiveTelemetry
from flint.core.jobs import JobPool
from flint.ecs.world import Entity, ParallelCommands, World, comp_hash64
from flint.physics.plugin import (
    ClothMeshComponent,
    PhysicsRenderSyncHookResource,
    RopeChainComponent,
    TearableClothComponent,
    TearableRopeComponent,
    TetSoftBodyComponent,
)
from flint.physics.water import ShallowWaterGrid
from flint.physics.wind_mirror import WIND_MIRROR_BYTES, WindMirrorBuffer
from flint.physics.world import PhysicsWorld
from flint.physics.xpbd import ParticleChain, ParticleMesh
from flint.platform.os import close_fd, env_flag, open_path_fd
from flint.platform.vulkan import VulkanAccelStruct
from flint.platform.wayland import WaylandWindow
from flint.render.aaa_bsdf import AAA_MAT_MAX_TEX_ID
from flint.render.aaa_clustered_lights import AAA_LIGHT_POINT, AAA_LIGHT_SPOT, AaaClusterLight
from flint.render.aaa_foliage_field import (
    DecalNormalBlendDesc,
    FoliageFieldDispatch,
    FoliageFieldSystem,
)
from flint.render.aaa_glass import AaaGlassParams
from flint.render.aaa_3dgs import (
    GS3D_GPU_WORDS,
    GaussianSplat3D,
    compute_3dgs_bounds,
)
from flint.render.aaa_gpu_particles import (
    AaaParticleEmitter,
    GpuMeshParticleInstance,
    GpuRibbonStripDesc,
    GpuSubEmitterRing,
)
from flint.render.aaa_npr_cel import AAA_CEL_NO_OUTLINE_MAT, AaaCelParams
from flint.render.aaa_sky_atmosphere import BrunetonAtmosphereParams
from flint.render.sota_atmo_core import RGB, SotaAtmoParams, optical_depth, ray_top_dist, rgb, rgb_exp
from flint.render.aaa_visbuffer import AAA_MAX_BINDLESS
from flint.render.cpu_particles import CpuParticles
from flint.render.aaa_post_tsr import CubeLut3D
from flint.render.shader_dsl import ShaderParamBlock
from flint.render.sketch_effects import StylizedLookdevConfig
from flint.render.aaa_renderer import (
    AAA_DISPLAY_AGX_REC709,
    AaaDrawInstance,
    AaaSkinnedMeshEntry,
    AaaSurfaceShaderEntry,
    AaaUploadedModel,
    FlintAaaVulkanRenderer,
    aaa_camera_basis,
    srgb_u8_to_linear,
)
from flint.render.aaa_skinning_rt import DualQuat
from flint.render.debug_draw import (
    DebugDraw,
    SHAPE_BOX,
    SHAPE_CAPSULE,
    SHAPE_LINE,
    SHAPE_SPHERE,
    perpendicular,
    side_of,
)
from flint.camera.physical import CameraOpticsPacket
from flint.render.material_graph import (
    BINDLESS_SLOT_NONE,
    BakedVatCrowdClip,
    GpuDecalVolume,
    MAT_DOMAIN_CLEARCOAT,
    MAT_FLAG_ALPHA_BLEND,
    MAT_FLAG_ALPHA_MASKED,
    MAT_UV1_SHIFT,
    MAT_FLAG_CLEARCOAT,
    MAT_FLAG_DOUBLE_SIDED,
    MAT_FLAG_EMISSIVE_BLOOM,
    MAT_FLAG_IRIDESCENCE,
    MAT_FLAG_SHEEN,
    MaterialAsset,
    SurfaceMaterialNode,
    TerrainClipmapDesc,
    sample_vat_vertex_cpu,
)
from flint.render.stage_material import TextureUploadTarget
from flint.render.spirv_validate import validate_spirv_module
from flint.render.surface_shader import SurfaceShader
from flint.render.font import SdfFont
from flint.render.simd_canvas import Camera3D, SimdCanvas, pack_argb
from flint.render.swapchain_surface import (
    DISPLAY_SDR_SRGB,
    PRESENT_MAILBOX,
    SwapchainSurface,
)
from flint.render.ui_cpu_raster import _blend_pixel, rasterize_ui_draw_list_cpu
from flint.render.ui_overlay import make_ui_line_prim
from flint.ui.draw_list import UiDrawList

# ============================================================================
# 1. Unified Right-Handed `-Z` Forward View & Reverse-Z Projection Math
# ============================================================================

comptime DEG_TO_RAD_F32: Float32 = 0.017453292519943295


def make_rh_look_at(
    eye: Vec3,
    target: Vec3,
    up_hint: Vec3 = Vec3(0.0, 1.0, 0.0),
) -> Mat4:
    """Builds a Right-Handed view matrix where camera forward is `-Z`, right is `+X`, and up is `+Y`.
    Any world point `P` in front of `eye` along `(target - eye)` transforms to `z_view = -depth < 0`."""
    var raw_fwd = target - eye
    var fwd = raw_fwd.normalized() if raw_fwd.length_squared() > Float32(1e-10) else Vec3(0.0, 0.0, -1.0)
    var up_n = up_hint.normalized() if up_hint.length_squared() > Float32(1e-10) else Vec3(0.0, 1.0, 0.0)
    if abs(fwd.dot(up_n)) > Float32(0.985):
        up_n = Vec3(0.0, 0.0, -1.0) if abs(fwd.z) < Float32(0.9) else Vec3(1.0, 0.0, 0.0)
    var right = fwd.cross(up_n).normalized()
    var up = right.cross(fwd).normalized()
    var back = -fwd  # +Z camera axis points opposite forward (`det([right, up, back]) == +1`)

    var m = Mat4()
    m.set(0, 0, right.x)
    m.set(0, 1, right.y)
    m.set(0, 2, right.z)
    m.set(0, 3, -right.dot(eye))

    m.set(1, 0, up.x)
    m.set(1, 1, up.y)
    m.set(1, 2, up.z)
    m.set(1, 3, -up.dot(eye))

    m.set(2, 0, back.x)
    m.set(2, 1, back.y)
    m.set(2, 2, back.z)
    m.set(2, 3, -back.dot(eye))

    m.set(3, 0, Float32(0.0))
    m.set(3, 1, Float32(0.0))
    m.set(3, 2, Float32(0.0))
    m.set(3, 3, Float32(1.0))
    return m^


def _renderer_basis_view(eye: Vec3, fwd: Vec3, right: Vec3, up: Vec3) -> Mat4:
    """`-Z`-forward view matrix whose `+X` / `+Y` are the renderer's `right` / `up` (rows: right, up, -fwd)."""
    var back = -fwd
    var m = Mat4()
    m.set(0, 0, right.x); m.set(0, 1, right.y); m.set(0, 2, right.z); m.set(0, 3, -right.dot(eye))
    m.set(1, 0, up.x); m.set(1, 1, up.y); m.set(1, 2, up.z); m.set(1, 3, -up.dot(eye))
    m.set(2, 0, back.x); m.set(2, 1, back.y); m.set(2, 2, back.z); m.set(2, 3, -back.dot(eye))
    m.set(3, 0, Float32(0.0)); m.set(3, 1, Float32(0.0)); m.set(3, 2, Float32(0.0)); m.set(3, 3, Float32(1.0))
    return m^


def make_rh_reverse_z_infinite_perspective(
    fov_y_rad: Float32,
    aspect: Float32,
    near_z: Float32,
    flip_y: Bool = False,
) -> Mat4:
    """Right-Handed `-Z` forward Infinite Reverse-Z perspective matrix:
    - `z_view = -near_z` -> `z_ndc = 1.0`
    - `z_view -> -infinity` -> `z_ndc = 0.0`
    - `w_clip = -z_view > 0`."""
    var half_tan = max(Float32(1e-4), tan(fov_y_rad * Float32(0.5)))
    var f = Float32(1.0) / half_tan
    var safe_aspect = max(Float32(1e-4), aspect)
    var nz = max(Float32(1e-4), near_z)

    var m = Mat4()
    for i in range(16):
        m.values[i] = Float32(0.0)
    m.set(0, 0, f / safe_aspect)
    m.set(1, 1, -f if flip_y else f)
    m.set(2, 2, Float32(0.0))
    m.set(2, 3, nz)
    m.set(3, 2, Float32(-1.0))
    return m^


def make_rh_reverse_z_perspective(
    fov_y_rad: Float32,
    aspect: Float32,
    near_z: Float32,
    far_z: Float32,
    flip_y: Bool = False,
) -> Mat4:
    """Right-Handed `-Z` forward Finite Reverse-Z perspective matrix:
    - `z_view = -near_z` -> `z_ndc = 1.0`
    - `z_view = -far_z`  -> `z_ndc = 0.0`."""
    var half_tan = max(Float32(1e-4), tan(fov_y_rad * Float32(0.5)))
    var f = Float32(1.0) / half_tan
    var safe_aspect = max(Float32(1e-4), aspect)
    var nz = max(Float32(1e-4), near_z)
    var fz = max(nz + Float32(1e-2), far_z)
    var denom = fz - nz

    var m = Mat4()
    for i in range(16):
        m.values[i] = Float32(0.0)
    m.set(0, 0, f / safe_aspect)
    m.set(1, 1, -f if flip_y else f)
    m.set(2, 2, nz / denom)
    m.set(2, 3, (fz * nz) / denom)
    m.set(3, 2, Float32(-1.0))
    return m^


def project_rh_world_to_screen(
    vp: Mat4,
    world_pt: Vec3,
    screen_w: Int,
    screen_h: Int,
    y_flipped_in_proj: Bool = False,
) -> Tuple[Float32, Float32, Float32, Bool]:
    """Projects `world_pt` via `vp` (`proj * view`) to pixel `(sx, sy, z_ndc, in_front)`.
    Rejects points behind the near plane (`w_clip <= 0` or `z_ndc > 1.0`)."""
    var cx = vp.at(0, 0) * world_pt.x + vp.at(0, 1) * world_pt.y + vp.at(0, 2) * world_pt.z + vp.at(0, 3)
    var cy = vp.at(1, 0) * world_pt.x + vp.at(1, 1) * world_pt.y + vp.at(1, 2) * world_pt.z + vp.at(1, 3)
    var cz = vp.at(2, 0) * world_pt.x + vp.at(2, 1) * world_pt.y + vp.at(2, 2) * world_pt.z + vp.at(2, 3)
    var cw = vp.at(3, 0) * world_pt.x + vp.at(3, 1) * world_pt.y + vp.at(3, 2) * world_pt.z + vp.at(3, 3)
    if cw <= Float32(1e-5):
        return (Float32(0.0), Float32(0.0), Float32(0.0), False)
    var inv_w = Float32(1.0) / cw
    var ndc_x = cx * inv_w
    var ndc_y = cy * inv_w
    var ndc_z = cz * inv_w
    if ndc_z < Float32(-1e-4) or ndc_z > Float32(1.0001):
        return (Float32(0.0), Float32(0.0), ndc_z, False)
    var sx = (ndc_x * Float32(0.5) + Float32(0.5)) * Float32(screen_w)
    var sy = (
        (ndc_y * Float32(0.5) + Float32(0.5)) * Float32(screen_h)
        if y_flipped_in_proj
        else (Float32(0.5) - ndc_y * Float32(0.5)) * Float32(screen_h)
    )
    return (sx, sy, ndc_z, True)


# ============================================================================
# 2. `GpuDebugVertex` & GPU 3D `DebugLineBatch` -> `UiDrawList` (`PRIM_LINE`)
# ============================================================================

@always_inline
def _normalize_flint_rgba8(col: UInt32) -> UInt32:
    """Normalizes `0xRRGGBB` debug constants (alpha == 0) to opaque `0xFFRRGGBB` while preserving explicit alpha."""
    if (col & UInt32(0xFF000000)) == 0 and col != 0:
        return col | UInt32(0xFF000000)
    return col


@always_inline
def _scale_rgba8_alpha(col: UInt32, alpha_mul: Float32) -> UInt32:
    var base_a = Float32((col >> 24) & UInt32(0xFF))
    var safe_mul = Float32(0.0) if isnan(alpha_mul) else max(Float32(0.0), min(Float32(1.0), alpha_mul))
    var new_a = UInt32(Int(max(Float32(0.0), min(Float32(255.0), base_a * safe_mul + Float32(0.5)))))
    return (col & UInt32(0x00FFFFFF)) | (new_a << 24)


struct GpuDebugVertex(Copyable, ImplicitlyCopyable, Movable):
    """GPU-ready 3D debug vertex carrying world position, Flint `0xAARRGGBB` color, stroke width, and X-ray flag."""
    var pos: Vec3
    var rgba8: UInt32
    var thickness_px: Float32
    var xray: Bool

    def __init__(
        out self,
        pos: Vec3 = Vec3(),
        rgba8: UInt32 = 0xFFFFFFFF,
        thickness_px: Float32 = 1.75,
        xray: Bool = False,
    ):
        self.pos = pos
        self.rgba8 = _normalize_flint_rgba8(rgba8)
        self.thickness_px = max(Float32(0.75), thickness_px)
        self.xray = xray


struct DebugLineBatch(Copyable, Movable):
    """3D debug geometry batch projecting world-space lines, AABBs, OBBs, spheres, capsules, and gizmos
    into camera-near-clipped antialiased GPU SDF `PRIM_LINE` capsules on `UiDrawList`."""
    var vertices: List[GpuDebugVertex]
    var depth_fade_far_m: Float32
    var xray_alpha_scale: Float32

    def __init__(out self):
        self.vertices = List[GpuDebugVertex]()
        self.depth_fade_far_m = Float32(90.0)
        self.xray_alpha_scale = Float32(0.45)

    def clear(mut self):
        self.vertices.clear()

    @always_inline
    def segment_count(self) -> Int:
        return len(self.vertices) // 2

    def add_line(
        mut self,
        a: Vec3,
        b: Vec3,
        rgba8: UInt32 = 0xFFFFFFFF,
        thickness_px: Float32 = 1.75,
        xray: Bool = False,
    ):
        var col = _normalize_flint_rgba8(rgba8)
        var th = max(Float32(0.75), thickness_px)
        self.vertices.append(GpuDebugVertex(a, col, th, xray))
        self.vertices.append(GpuDebugVertex(b, col, th, xray))

    def add_aabb(
        mut self,
        bmin: Vec3,
        bmax: Vec3,
        rgba8: UInt32 = 0xFF40FF70,
        thickness_px: Float32 = 1.5,
        xray: Bool = False,
    ):
        var c000 = Vec3(bmin.x, bmin.y, bmin.z)
        var c100 = Vec3(bmax.x, bmin.y, bmin.z)
        var c010 = Vec3(bmin.x, bmax.y, bmin.z)
        var c110 = Vec3(bmax.x, bmax.y, bmin.z)
        var c001 = Vec3(bmin.x, bmin.y, bmax.z)
        var c101 = Vec3(bmax.x, bmin.y, bmax.z)
        var c011 = Vec3(bmin.x, bmax.y, bmax.z)
        var c111 = Vec3(bmax.x, bmax.y, bmax.z)
        # Bottom face
        self.add_line(c000, c100, rgba8, thickness_px, xray)
        self.add_line(c100, c101, rgba8, thickness_px, xray)
        self.add_line(c101, c001, rgba8, thickness_px, xray)
        self.add_line(c001, c000, rgba8, thickness_px, xray)
        # Top face
        self.add_line(c010, c110, rgba8, thickness_px, xray)
        self.add_line(c110, c111, rgba8, thickness_px, xray)
        self.add_line(c111, c011, rgba8, thickness_px, xray)
        self.add_line(c011, c010, rgba8, thickness_px, xray)
        # Vertical pillars
        self.add_line(c000, c010, rgba8, thickness_px, xray)
        self.add_line(c100, c110, rgba8, thickness_px, xray)
        self.add_line(c101, c111, rgba8, thickness_px, xray)
        self.add_line(c001, c011, rgba8, thickness_px, xray)

    def add_obb(
        mut self,
        center: Vec3,
        half_extents: Vec3,
        rotation: Quat = Quat(),
        rgba8: UInt32 = 0xFFFFE040,
        thickness_px: Float32 = 1.5,
        xray: Bool = False,
    ):
        var ax = rotation.rotate(Vec3(half_extents.x, 0.0, 0.0))
        var ay = rotation.rotate(Vec3(0.0, half_extents.y, 0.0))
        var az = rotation.rotate(Vec3(0.0, 0.0, half_extents.z))
        var c000 = center - ax - ay - az
        var c100 = center + ax - ay - az
        var c010 = center - ax + ay - az
        var c110 = center + ax + ay - az
        var c001 = center - ax - ay + az
        var c101 = center + ax - ay + az
        var c011 = center - ax + ay + az
        var c111 = center + ax + ay + az
        self.add_line(c000, c100, rgba8, thickness_px, xray)
        self.add_line(c100, c101, rgba8, thickness_px, xray)
        self.add_line(c101, c001, rgba8, thickness_px, xray)
        self.add_line(c001, c000, rgba8, thickness_px, xray)
        self.add_line(c010, c110, rgba8, thickness_px, xray)
        self.add_line(c110, c111, rgba8, thickness_px, xray)
        self.add_line(c111, c011, rgba8, thickness_px, xray)
        self.add_line(c011, c010, rgba8, thickness_px, xray)
        self.add_line(c000, c010, rgba8, thickness_px, xray)
        self.add_line(c100, c110, rgba8, thickness_px, xray)
        self.add_line(c101, c111, rgba8, thickness_px, xray)
        self.add_line(c001, c011, rgba8, thickness_px, xray)

    def add_sphere(
        mut self,
        center: Vec3,
        radius: Float32,
        rgba8: UInt32 = 0xFF50A0FF,
        segments: Int = 16,
        thickness_px: Float32 = 1.5,
        xray: Bool = False,
    ):
        var segs = max(6, segments)
        var r = max(Float32(0.001), radius)
        var step = Float32(2.0) * Float32(pi) / Float32(segs)
        for i in range(segs):
            var a0 = Float32(i) * step
            var a1 = Float32(i + 1) * step
            var c0 = cos(a0) * r
            var s0 = sin(a0) * r
            var c1 = cos(a1) * r
            var s1 = sin(a1) * r
            # XY, XZ, YZ rings
            self.add_line(center + Vec3(c0, s0, 0.0), center + Vec3(c1, s1, 0.0), rgba8, thickness_px, xray)
            self.add_line(center + Vec3(c0, 0.0, s0), center + Vec3(c1, 0.0, s1), rgba8, thickness_px, xray)
            self.add_line(center + Vec3(0.0, c0, s0), center + Vec3(0.0, c1, s1), rgba8, thickness_px, xray)

    def add_capsule(
        mut self,
        a: Vec3,
        b: Vec3,
        radius: Float32,
        rgba8: UInt32 = 0xFF40F0F0,
        segments: Int = 12,
        thickness_px: Float32 = 1.5,
        xray: Bool = False,
    ):
        var axis_raw = b - a
        var axis_len = axis_raw.length()
        var up_ax = axis_raw * (Float32(1.0) / axis_len) if axis_len > Float32(1e-5) else Vec3(0.0, 1.0, 0.0)
        var r_ax = perpendicular(up_ax)
        var f_ax = side_of(up_ax, r_ax).normalized()
        var r = max(Float32(0.001), radius)
        var segs = max(6, segments)
        var step = Float32(2.0) * Float32(pi) / Float32(segs)
        # 4 longitudinal rails
        self.add_line(a + r_ax * r, b + r_ax * r, rgba8, thickness_px, xray)
        self.add_line(a - r_ax * r, b - r_ax * r, rgba8, thickness_px, xray)
        self.add_line(a + f_ax * r, b + f_ax * r, rgba8, thickness_px, xray)
        self.add_line(a - f_ax * r, b - f_ax * r, rgba8, thickness_px, xray)
        # End-cap rings
        for i in range(segs):
            var a0 = Float32(i) * step
            var a1 = Float32(i + 1) * step
            var p0 = r_ax * (cos(a0) * r) + f_ax * (sin(a0) * r)
            var p1 = r_ax * (cos(a1) * r) + f_ax * (sin(a1) * r)
            self.add_line(a + p0, a + p1, rgba8, thickness_px, xray)
            self.add_line(b + p0, b + p1, rgba8, thickness_px, xray)

    def add_gizmo(
        mut self,
        origin: Vec3,
        rotation: Quat = Quat(),
        scale: Float32 = 1.0,
        thickness_px: Float32 = 2.5,
        xray: Bool = True,
    ):
        """Adds an RGB 3-axis transform gizmo (`+X` red, `+Y` green, `+Z` blue) with arrowheads."""
        var s = max(Float32(0.05), scale)
        var tip_len = s * Float32(0.18)
        var tip_rad = s * Float32(0.07)

        var x_dir = rotation.rotate(Vec3(1.0, 0.0, 0.0))
        var y_dir = rotation.rotate(Vec3(0.0, 1.0, 0.0))
        var z_dir = rotation.rotate(Vec3(0.0, 0.0, 1.0))

        var x_end = origin + x_dir * s
        var y_end = origin + y_dir * s
        var z_end = origin + z_dir * s

        var col_x: UInt32 = 0xFFFF3838
        var col_y: UInt32 = 0xFF38FF58
        var col_z: UInt32 = 0xFF4090FF

        self.add_line(origin, x_end, col_x, thickness_px, xray)
        self.add_line(x_end, x_end - x_dir * tip_len + y_dir * tip_rad, col_x, thickness_px, xray)
        self.add_line(x_end, x_end - x_dir * tip_len - y_dir * tip_rad, col_x, thickness_px, xray)

        self.add_line(origin, y_end, col_y, thickness_px, xray)
        self.add_line(y_end, y_end - y_dir * tip_len + x_dir * tip_rad, col_y, thickness_px, xray)
        self.add_line(y_end, y_end - y_dir * tip_len - x_dir * tip_rad, col_y, thickness_px, xray)

        self.add_line(origin, z_end, col_z, thickness_px, xray)
        self.add_line(z_end, z_end - z_dir * tip_len + y_dir * tip_rad, col_z, thickness_px, xray)
        self.add_line(z_end, z_end - z_dir * tip_len - y_dir * tip_rad, col_z, thickness_px, xray)

    def ingest_debug_draw(mut self, dd: DebugDraw, xray: Bool = False):
        """Translates CPU `DebugDraw` world-space shapes into GPU `DebugLineBatch` segments so existing
        gameplay `debug.line` / `debug.box` / `debug.sphere` / `debug.capsule` calls render on zero-copy swapchains."""
        if not dd.enabled or len(dd.shapes) == 0:
            return
        var th = max(Float32(1.25), Float32(dd.thickness))
        for i in range(len(dd.shapes)):
            ref sh = dd.shapes[i]
            var col = _normalize_flint_rgba8(sh.color)
            if sh.kind == SHAPE_LINE:
                self.add_line(sh.a, sh.b, col, th, xray)
            elif sh.kind == SHAPE_BOX:
                self.add_obb(sh.a, sh.b, sh.rotation, col, th, xray)
            elif sh.kind == SHAPE_SPHERE:
                self.add_sphere(sh.a, sh.radius, col, 16, th, xray)
            elif sh.kind == SHAPE_CAPSULE:
                self.add_capsule(sh.a, sh.b, sh.radius, col, 12, th, xray)

    def emit_to_ui_draw_list(
        self,
        mut ui: UiDrawList,
        eye: Vec3,
        target: Vec3,
        fov_y_deg: Float32,
        near_z: Float32,
        screen_w: Int,
        screen_h: Int,
        up_hint: Vec3 = Vec3(0.0, 1.0, 0.0),
        depth_cue: Bool = True,
        ortho_height: Float32 = 0.0,
    ) -> Int:
        """Transforms 3D segments into `-Z`-forward camera space, analytically clips segments straddling
        `z_cam > -near_z` so lines extending behind the camera never invert or explode, applies depth/X-ray
        styling, and appends antialiased GPU SDF `PRIM_LINE` capsules to `ui`.

        The camera basis is the AAA renderer's own (`aaa_camera_basis`: `right = Y x fwd`, as in
        `FlintAaaVulkanRenderer.begin_frame` and `CameraRig`), so lines land on the rendered pixels.
        `make_rh_look_at` (`right = fwd x up`) would mirror them horizontally. `begin_frame` applies no
        roll, so `up_hint` is accepted for API compatibility but does not roll the basis either."""
        var n_segs = self.segment_count()
        if n_segs <= 0 or screen_w <= 0 or screen_h <= 0:
            return 0
        if not (
            isfinite(eye.x) and isfinite(eye.y) and isfinite(eye.z)
            and isfinite(target.x) and isfinite(target.y) and isfinite(target.z)
            and isfinite(up_hint.x) and isfinite(up_hint.y) and isfinite(up_hint.z)
            and isfinite(fov_y_deg) and isfinite(near_z)
        ):
            return 0

        _ = up_hint
        var raw_fwd = target - eye
        var fwd = raw_fwd.normalized() if raw_fwd.length_squared() > Float32(1e-10) else Vec3(0.0, 0.0, -1.0)
        var basis = aaa_camera_basis(fwd)
        var view = _renderer_basis_view(eye, fwd, basis[0], basis[1])
        for m_i in range(16):
            if not isfinite(view.values[m_i]):
                return 0
        var clip_near = max(Float32(0.02), near_z)
        var safe_fov = max(Float32(1.0), min(Float32(179.0), fov_y_deg))
        var half_tan = max(Float32(1e-4), tan(safe_fov * DEG_TO_RAD_F32 * Float32(0.5)))
        var focal_px = (Float32(screen_h) * Float32(0.5)) / half_tan
        var cx_px = Float32(screen_w) * Float32(0.5)
        var cy_px = Float32(screen_h) * Float32(0.5)
        var sw_f = Float32(screen_w)
        var sh_f = Float32(screen_h)
        var cur_clip = ui.current_clip()
        var emitted = 0

        for i in range(n_segs):
            var v0 = self.vertices[i * 2]
            var v1 = self.vertices[i * 2 + 1]
            if not (
                isfinite(v0.pos.x) and isfinite(v0.pos.y) and isfinite(v0.pos.z)
                and isfinite(v1.pos.x) and isfinite(v1.pos.y) and isfinite(v1.pos.z)
                and isfinite(v0.thickness_px) and isfinite(v1.thickness_px)
            ):
                continue

            # Transform endpoints to `-Z`-forward camera space (`depth = -z_cam > 0` in front of eye)
            var ax = view.at(0, 0) * v0.pos.x + view.at(0, 1) * v0.pos.y + view.at(0, 2) * v0.pos.z + view.at(0, 3)
            var ay = view.at(1, 0) * v0.pos.x + view.at(1, 1) * v0.pos.y + view.at(1, 2) * v0.pos.z + view.at(1, 3)
            var az = view.at(2, 0) * v0.pos.x + view.at(2, 1) * v0.pos.y + view.at(2, 2) * v0.pos.z + view.at(2, 3)

            var bx = view.at(0, 0) * v1.pos.x + view.at(0, 1) * v1.pos.y + view.at(0, 2) * v1.pos.z + view.at(0, 3)
            var by = view.at(1, 0) * v1.pos.x + view.at(1, 1) * v1.pos.y + view.at(1, 2) * v1.pos.z + view.at(1, 3)
            var bz = view.at(2, 0) * v1.pos.x + view.at(2, 1) * v1.pos.y + view.at(2, 2) * v1.pos.z + view.at(2, 3)

            var da = -az
            var db = -bz
            if da < clip_near and db < clip_near:
                continue

            # Analytical camera near-plane clipping (`da >= clip_near` and `db >= clip_near`)
            if da < clip_near:
                var t = (clip_near - da) / max(Float32(1e-6), db - da)
                ax = ax + (bx - ax) * t
                ay = ay + (by - ay) * t
                da = clip_near
            elif db < clip_near:
                var t = (clip_near - db) / max(Float32(1e-6), da - db)
                bx = bx + (ax - bx) * t
                by = by + (ay - by) * t
                db = clip_near

            var inv_da = Float32(1.0) / da
            var inv_db = Float32(1.0) / db
            if ortho_height > 0:
                focal_px = sh_f / ortho_height
                inv_da = 1.0
                inv_db = 1.0
            var sx0 = cx_px + ax * inv_da * focal_px
            var sy0 = cy_px - ay * inv_da * focal_px
            var sx1 = cx_px + bx * inv_db * focal_px
            var sy1 = cy_px - by * inv_db * focal_px

            var avg_d = Float32(0.5) * (da + db)
            var base_th = Float32(0.5) * (v0.thickness_px + v1.thickness_px)
            var is_xray = v0.xray or v1.xray

            var eff_alpha = Float32(1.0)
            var eff_th = base_th
            if is_xray:
                eff_alpha = self.xray_alpha_scale
                eff_th = max(Float32(1.25), base_th * Float32(0.9))
            elif depth_cue:
                var fade = Float32(1.0) / (Float32(1.0) + avg_d / max(Float32(5.0), self.depth_fade_far_m))
                eff_alpha = max(Float32(0.28), fade)
                eff_th = max(Float32(1.0), base_th * max(Float32(0.55), fade))

            var pad = eff_th + Float32(3.0)
            if not (
                isfinite(sx0) and isfinite(sy0) and isfinite(sx1) and isfinite(sy1)
                and isfinite(eff_th) and isfinite(eff_alpha)
            ):
                continue
            if (
                max(sx0, sx1) < -pad
                or min(sx0, sx1) > sw_f + pad
                or max(sy0, sy1) < -pad
                or min(sy0, sy1) > sh_f + pad
            ):
                continue

            var styled_col = _scale_rgba8_alpha(v0.rgba8, eff_alpha)
            ui.prims.append(
                make_ui_line_prim(
                    sx0,
                    sy0,
                    sx1,
                    sy1,
                    eff_th,
                    styled_col,
                    Float32(1.0),
                    cur_clip[0],
                    cur_clip[1],
                    cur_clip[2],
                    cur_clip[3],
                )
            )
            emitted += 1

        return emitted


# ============================================================================
# 3. Double-Buffered `RenderWorld` (`RenderWorld[2]`) & `RenderExtractor`
# ============================================================================

struct RenderCameraPacket(Copyable, ImplicitlyCopyable, Movable):
    """Extracted immutable camera state + physical-camera optical parameters for a single render frame."""
    var eye: Vec3
    var target: Vec3
    var up: Vec3
    var fov_y_deg: Float32
    var near_z: Float32
    var far_z: Float32
    var exposure: Float32
    var ortho_height: Float32
    var optics: CameraOpticsPacket

    def __init__(
        out self,
        eye: Vec3 = Vec3(0.0, 2.0, 6.0),
        target: Vec3 = Vec3(0.0, 0.5, 0.0),
        up: Vec3 = Vec3(0.0, 1.0, 0.0),
        fov_y_deg: Float32 = 55.0,
        near_z: Float32 = 0.10,
        far_z: Float32 = 1000.0,
        exposure: Float32 = 1.0,
        ortho_height: Float32 = 0.0,
        optics: CameraOpticsPacket = CameraOpticsPacket(),
    ):
        self.ortho_height = ortho_height
        self.eye = eye
        self.target = target
        self.up = up
        self.fov_y_deg = fov_y_deg
        self.near_z = near_z
        self.far_z = far_z
        self.exposure = exposure
        self.optics = optics

    def view_matrix(self) -> Mat4:
        return make_rh_look_at(self.eye, self.target, self.up)

    def projection_matrix(self, aspect: Float32, infinite_far: Bool = True, flip_y: Bool = False) -> Mat4:
        if self.ortho_height > 0:
            var scale = Float32(2.0) / self.ortho_height
            var span = max(Float32(1e-3), self.far_z - self.near_z)
            var m = Mat4()
            m.set(0, 0, scale / max(Float32(1e-4), aspect))
            m.set(1, 1, -scale if flip_y else scale)
            m.set(2, 2, Float32(1.0) / span)
            m.set(2, 3, self.far_z / span)
            return m^
        var fov_rad = self.fov_y_deg * DEG_TO_RAD_F32
        if infinite_far:
            return make_rh_reverse_z_infinite_perspective(fov_rad, aspect, self.near_z, flip_y)
        return make_rh_reverse_z_perspective(fov_rad, aspect, self.near_z, self.far_z, flip_y)


struct RenderInstancePacket(Copyable, Movable):
    """An extracted mesh with a persistent ECS owner. A nonempty batch range
    selects the member transforms and materials in `RenderWorld.batch_members`.
    """
    var entity_id: UInt64
    var mesh_id: Int
    var material_id: Int
    var world_mat: Mat4
    var prev_world_mat: Mat4
    var uniform_scale: Float32
    var has_prev: Bool
    var cast_shadows: Bool
    var batch_start: Int
    var batch_count: Int
    var instance_param: Float32

    def __init__(
        out self,
        entity_id: UInt64,
        mesh_id: Int,
        world_mat: Mat4,
        prev_world_mat: Mat4,
        material_id: Int = -1,
        uniform_scale: Float32 = 1.0,
        has_prev: Bool = False,
        cast_shadows: Bool = True,
        batch_start: Int = 0,
        batch_count: Int = 0,
        instance_param: Float32 = Float32(0.0),
    ):
        self.batch_start = batch_start
        self.batch_count = batch_count
        self.entity_id = entity_id
        self.mesh_id = mesh_id
        self.material_id = material_id
        self.world_mat = world_mat.copy()
        self.prev_world_mat = prev_world_mat.copy()
        self.uniform_scale = uniform_scale
        self.has_prev = has_prev
        self.cast_shadows = cast_shadows
        self.instance_param = instance_param


@fieldwise_init
struct VatCrowdInstancePacket(Copyable, Movable):
    """Per-instance VAT crowd packet stored on `RenderWorld` (pure `Copyable, Movable`)."""
    var entity_id: UInt64
    var clip_id: Int
    var phase_sec: Float32
    var prev_phase_sec: Float32
    var world_mat: Mat4
    var prev_world_mat: Mat4
    var material_id: Int
    var uniform_scale: Float32
    var has_prev: Bool


@fieldwise_init
struct TerrainClipmapPacket(Copyable, Movable):
    """Terrain clipmap descriptor packet stored on `RenderWorld` (`Copyable, Movable`)."""
    var active: Bool
    var desc: TerrainClipmapDesc
    var material_id: Int

    def __init__(out self):
        self.active = False
        self.desc = TerrainClipmapDesc()
        self.material_id = -1


struct GaussianSplatPacket(Copyable, Movable):
    """Per-frame extracted 3DGS cloud instance packet on `RenderWorld`."""
    var entity_id: UInt64
    var cloud_id: Int
    var world_mat: Mat4
    var max_sh_degree: Int

    def __init__(
        out self,
        entity_id: UInt64 = 0,
        cloud_id: Int = -1,
        world_mat: Mat4 = Mat4(),
        max_sh_degree: Int = 3,
    ):
        self.entity_id = entity_id
        self.cloud_id = cloud_id
        self.world_mat = world_mat.copy()
        self.max_sh_degree = max(0, min(3, max_sh_degree))


struct CpuGaussianSplatCloud(Copyable, Movable):
    """Persistent CPU mirror of a registered 3DGS splat cloud (for Tier-0, Web export & Vulkan replay)."""
    var splats: List[GaussianSplat3D]
    var bounds_min: Vec3
    var bounds_max: Vec3
    var max_sh_degree: Int
    var live: Bool
    var name: String

    def __init__(out self):
        self.splats = List[GaussianSplat3D]()
        self.bounds_min = Vec3(-0.5, -0.5, -0.5)
        self.bounds_max = Vec3(0.5, 0.5, 0.5)
        self.max_sh_degree = 3
        self.live = False
        self.name = "gaussian_splats"


struct ShallowWaterGpuPacket(Copyable, Movable):
    """GPU-ready snapshot of `ShallowWaterGrid` surface height deltas and horizontal velocities."""
    var nx: Int
    var nz: Int
    var cell_size: Float32
    var origin_x: Float32
    var origin_z: Float32
    var base_level_y: Float32
    var surface_deltas: List[Float32]
    var vel_x: List[Float32]
    var vel_z: List[Float32]
    var sync_count: Int

    def __init__(out self):
        self.nx = 0
        self.nz = 0
        self.cell_size = Float32(1.0)
        self.origin_x = Float32(0.0)
        self.origin_z = Float32(0.0)
        self.base_level_y = Float32(0.0)
        self.surface_deltas = List[Float32]()
        self.vel_x = List[Float32]()
        self.vel_z = List[Float32]()
        self.sync_count = 0


struct WindMirrorGpuPacket(Copyable, Movable):
    """GPU-ready 16x8x16 Q8.8 (`16384 B`) staging mirror of `PhysicsWorld.wind_mirror`."""
    var origin: Vec3
    var cell_size: Float32
    var tick: Int
    var max_speed_mps: Float32
    var staging_bytes: List[UInt8]
    var sync_count: Int

    def __init__(out self):
        self.origin = Vec3()
        self.cell_size = Float32(4.0)
        self.tick = 0
        self.max_speed_mps = Float32(0.0)
        self.staging_bytes = List[UInt8]()
        self.sync_count = 0


struct RenderWorld(Resource, Copyable, Movable):
    """Self-contained extracted snapshot of one simulation frame ready for GPU/SIMD submission."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.render.RenderWorld")
    var frame_number: UInt64
    var delta_time: Float32
    var scene_time_sec: Float32
    var camera: RenderCameraPacket
    var sun_dir: Vec3
    var sun_radiance: Vec3
    var ibl_intensity: Float32
    var instances: List[RenderInstancePacket]
    var batch_members: List[AaaDrawInstance]
    var vat_instances: List[VatCrowdInstancePacket]
    var splat_clouds_3d: List[GaussianSplatPacket]
    var terrain_clipmap: TerrainClipmapPacket
    var cluster_lights: List[AaaClusterLight]
    var particle_emitters: List[AaaParticleEmitter]
    var decals: List[GpuDecalVolume]
    var ribbon_strips: List[GpuRibbonStripDesc]
    var mesh_particles: List[GpuMeshParticleInstance]
    var sub_emitter_ring: GpuSubEmitterRing
    var debug_lines: DebugLineBatch
    var overlay_lines: DebugLineBatch
    # User-facing next-gen GPU pass toggles (Neural NRC, ReSTIR GI, FFT Ocean, Surface Displacement)
    var enable_neural_nrc: Bool
    var enable_restir_gi: Bool
    var enable_fft_ocean: Bool
    var enable_vertex_displacement: Bool
    # Live physics-to-GPU shallow-water & 16x8x16 Q8.8 wind mirror buffers
    var shallow_water_gpu: ShallowWaterGpuPacket
    var wind_mirror_gpu: WindMirrorGpuPacket

    def __init__(out self):
        self.frame_number = 0
        self.delta_time = Float32(1.0 / 60.0)
        self.scene_time_sec = Float32(-1.0)
        self.camera = RenderCameraPacket()
        self.sun_dir = Vec3(0.38, 0.80, -0.46).normalized()
        self.sun_radiance = Vec3(3.2, 3.0, 2.75)
        self.ibl_intensity = Float32(1.0)
        self.instances = List[RenderInstancePacket]()
        self.batch_members = List[AaaDrawInstance]()
        self.vat_instances = List[VatCrowdInstancePacket]()
        self.splat_clouds_3d = List[GaussianSplatPacket]()
        self.terrain_clipmap = TerrainClipmapPacket()
        self.cluster_lights = List[AaaClusterLight]()
        self.particle_emitters = List[AaaParticleEmitter]()
        self.decals = List[GpuDecalVolume]()
        self.ribbon_strips = List[GpuRibbonStripDesc]()
        self.mesh_particles = List[GpuMeshParticleInstance]()
        self.sub_emitter_ring = GpuSubEmitterRing()
        self.debug_lines = DebugLineBatch()
        self.overlay_lines = DebugLineBatch()
        self.enable_neural_nrc = False
        self.enable_restir_gi = False
        self.enable_fft_ocean = False
        self.enable_vertex_displacement = False
        self.shallow_water_gpu = ShallowWaterGpuPacket()
        self.wind_mirror_gpu = WindMirrorGpuPacket()

    def sync_shallow_water(mut self, mut grid: ShallowWaterGrid) -> Bool:
        """Flushes `ShallowWaterGrid` surface height deltas and horizontal velocities into
        `RenderWorld.shallow_water_gpu` and clears `grid.gpu_dirty = False`."""
        var total = grid.nx * grid.nz
        if total <= 0 or len(grid.depth) < total or len(grid.bed) < total:
            return False
        if not grid.gpu_dirty and self.shallow_water_gpu.sync_count > 0:
            return False
        self.shallow_water_gpu.nx = grid.nx
        self.shallow_water_gpu.nz = grid.nz
        self.shallow_water_gpu.cell_size = grid.cell_size
        self.shallow_water_gpu.origin_x = grid.origin_x
        self.shallow_water_gpu.origin_z = grid.origin_z
        var base_y = grid.base_level
        self.shallow_water_gpu.base_level_y = base_y
        if len(self.shallow_water_gpu.surface_deltas) != total:
            self.shallow_water_gpu.surface_deltas = List[Float32](length=total, fill=Float32(0.0))
            self.shallow_water_gpu.vel_x = List[Float32](length=total, fill=Float32(0.0))
            self.shallow_water_gpu.vel_z = List[Float32](length=total, fill=Float32(0.0))
        for k in range(total):
            self.shallow_water_gpu.surface_deltas[k] = (grid.bed[k] + grid.depth[k]) - base_y
            self.shallow_water_gpu.vel_x[k] = grid.vel_x[k] if k < len(grid.vel_x) else Float32(0.0)
            self.shallow_water_gpu.vel_z[k] = grid.vel_z[k] if k < len(grid.vel_z) else Float32(0.0)
        grid.gpu_dirty = False
        self.shallow_water_gpu.sync_count += 1
        return True

    def sync_wind_mirror(mut self, mirror: WindMirrorBuffer) -> Bool:
        """Flushes `WindMirrorBuffer.staging_bytes` (exact `16384 B` 16x8x16 Q8.8) into
        `RenderWorld.wind_mirror_gpu`."""
        if len(mirror.staging_bytes) != WIND_MIRROR_BYTES:
            return False
        self.wind_mirror_gpu.origin = mirror.origin
        self.wind_mirror_gpu.cell_size = mirror.cell_size
        self.wind_mirror_gpu.tick = mirror.tick
        self.wind_mirror_gpu.max_speed_mps = mirror.max_speed_mps
        if len(self.wind_mirror_gpu.staging_bytes) != WIND_MIRROR_BYTES:
            self.wind_mirror_gpu.staging_bytes = mirror.staging_bytes.copy()
        else:
            for i in range(WIND_MIRROR_BYTES):
                self.wind_mirror_gpu.staging_bytes[i] = mirror.staging_bytes[i]
        self.wind_mirror_gpu.sync_count += 1
        return True

    def sync_physics_water_wind(mut self, mut physics: PhysicsWorld) -> Bool:
        """Flushes both `ShallowWaterGrid` (clearing `gpu_dirty`) and `WindMirrorBuffer` from `PhysicsWorld`."""
        var any_synced = False
        if physics.shallow_water_enabled and physics.shallow_water.gpu_dirty:
            if self.sync_shallow_water(physics.shallow_water):
                any_synced = True
        if len(physics.wind_mirror.staging_bytes) == WIND_MIRROR_BYTES:
            if self.sync_wind_mirror(physics.wind_mirror):
                any_synced = True
        return any_synced

    def clear_frame(
        mut self,
        frame_number: UInt64 = 0,
        delta_time: Float32 = 1.0 / 60.0,
        clear_overlay: Bool = False,
    ):
        self.frame_number = frame_number
        self.delta_time = delta_time
        self.instances.clear()
        self.batch_members.clear()
        self.vat_instances.clear()
        self.splat_clouds_3d.clear()
        self.cluster_lights.clear()
        self.particle_emitters.clear()
        self.decals.clear()
        self.ribbon_strips.clear()
        self.mesh_particles.clear()
        self.sub_emitter_ring = GpuSubEmitterRing()
        self.debug_lines.clear()
        if clear_overlay:
            self.overlay_lines.clear()

    @always_inline
    def instance_count(self) -> Int:
        var count = 0
        for packet in self.instances:
            count += max(1, packet.batch_count)
        return count


struct DoubleBufferedRenderWorld(Copyable, Movable):
    """Ping-pong `RenderWorld[2]` ring decoupling ECS extraction (`write_world`) from rendering (`read_world`)."""
    var slots: List[RenderWorld]
    var write_index: Int
    var read_index: Int

    def __init__(out self):
        self.slots = List[RenderWorld](capacity=2)
        self.slots.append(RenderWorld())
        self.slots.append(RenderWorld())
        self.write_index = 0
        self.read_index = 1

    @always_inline
    def __getitem__(ref self, idx: Int) -> ref [self] RenderWorld:
        return Pointer[RenderWorld, origin_of(self)](unsafe_from_address=Int(Pointer(to=self.slots[idx & 1])))[]

    @always_inline
    def write_world(mut self) -> ref [self] RenderWorld:
        return Pointer[RenderWorld, origin_of(self)](unsafe_from_address=Int(Pointer(to=self.slots[self.write_index])))[]

    @always_inline
    def read_world(self) -> ref [self] RenderWorld:
        return Pointer[RenderWorld, origin_of(self)](unsafe_from_address=Int(Pointer(to=self.slots[self.read_index])))[]

    def swap_buffers(mut self):
        var tmp = self.write_index
        self.write_index = self.read_index
        self.read_index = tmp


@always_inline
def _extract_max_scale(m: Mat4) -> Float32:
    var s0 = m.values[0] * m.values[0] + m.values[1] * m.values[1] + m.values[2] * m.values[2]
    var s1 = m.values[4] * m.values[4] + m.values[5] * m.values[5] + m.values[6] * m.values[6]
    var s2 = m.values[8] * m.values[8] + m.values[9] * m.values[9] + m.values[10] * m.values[10]
    return sqrt(max(Float32(1e-8), max(s0, max(s1, s2))))


struct RenderExtractor(Copyable, Movable):
    """Stateful frame-to-frame ECS -> `RenderWorld` extractor keying `prev_world_mat` by `UInt64` entity ID."""
    var id_to_slot: Dict[UInt64, Int]
    var slot_ids: List[UInt64]
    var slot_mats: List[Mat4]
    var slot_last_frame: List[UInt64]
    var active_frame: UInt64

    def __init__(out self):
        self.id_to_slot = Dict[UInt64, Int]()
        self.slot_ids = List[UInt64]()
        self.slot_mats = List[Mat4]()
        self.slot_last_frame = List[UInt64]()
        self.active_frame = 1

    @always_inline
    def tracked_entity_count(self) -> Int:
        return len(self.slot_ids)

    def begin_extraction(mut self, mut dst: RenderWorld, frame_number: UInt64, delta_time: Float32 = 1.0 / 60.0):
        self.active_frame = frame_number + 1
        dst.clear_frame(frame_number, delta_time)

    def extract_entity(
        mut self,
        mut dst: RenderWorld,
        entity_id: UInt64,
        mesh_id: Int,
        world_mat: Mat4,
        material_id: Int = -1,
        cast_shadows: Bool = True,
        instance_param: Float32 = Float32(0.0),
    ):
        """Extracts `entity_id` with exact `prev_world_mat` lookup:
        - Existing entity: `prev_world_mat` is last frame's `world_mat`, `has_prev = True`.
        - Newly spawned entity: `prev_world_mat = world_mat`, `has_prev = False` (zero TSR/motion-blur streaking!)."""
        var u_scale = _extract_max_scale(world_mat)
        var found = self.id_to_slot.get(entity_id)
        if found:
            var slot = found.value()
            var prev_m = self.slot_mats[slot].copy()
            self.slot_mats[slot] = world_mat.copy()
            self.slot_last_frame[slot] = self.active_frame
            dst.instances.append(
                RenderInstancePacket(
                    entity_id,
                    mesh_id,
                    world_mat,
                    prev_m,
                    material_id,
                    u_scale,
                    True,
                    cast_shadows,
                    instance_param=instance_param,
                )
            )
        else:
            var new_slot = len(self.slot_ids)
            self.id_to_slot[entity_id] = new_slot
            self.slot_ids.append(entity_id)
            self.slot_mats.append(world_mat.copy())
            self.slot_last_frame.append(self.active_frame)
            dst.instances.append(
                RenderInstancePacket(
                    entity_id,
                    mesh_id,
                    world_mat,
                    world_mat,
                    material_id,
                    u_scale,
                    False,
                    cast_shadows,
                    instance_param=instance_param,
                )
            )

    def extract_vat_crowd_entity(
        mut self,
        mut world: RenderWorld,
        entity_id: UInt64,
        clip_id: Int,
        phase_sec: Float32,
        prev_phase_sec: Float32,
        world_mat: Mat4,
        material_id: Int = -1,
    ):
        """Extracts a VAT crowd instance into `world.vat_instances`, resolving `prev_world_mat` by `entity_id`."""
        var u_scale = _extract_max_scale(world_mat)
        var found = self.id_to_slot.get(entity_id)
        if found:
            var slot = found.value()
            var prev_m = self.slot_mats[slot].copy()
            self.slot_mats[slot] = world_mat.copy()
            self.slot_last_frame[slot] = self.active_frame
            world.vat_instances.append(
                VatCrowdInstancePacket(
                    entity_id,
                    clip_id,
                    phase_sec,
                    prev_phase_sec,
                    world_mat.copy(),
                    prev_m^,
                    material_id,
                    u_scale,
                    True,
                )
            )
        else:
            var new_slot = len(self.slot_ids)
            self.id_to_slot[entity_id] = new_slot
            self.slot_ids.append(entity_id)
            self.slot_mats.append(world_mat.copy())
            self.slot_last_frame.append(self.active_frame)
            world.vat_instances.append(
                VatCrowdInstancePacket(
                    entity_id,
                    clip_id,
                    phase_sec,
                    prev_phase_sec,
                    world_mat.copy(),
                    world_mat.copy(),
                    material_id,
                    u_scale,
                    False,
                )
            )

    def end_extraction(mut self):
        """Prunes despawned entity IDs that were not extracted in `active_frame`."""
        var stale = 0
        for i in range(len(self.slot_last_frame)):
            if self.slot_last_frame[i] != self.active_frame:
                stale += 1
        if stale == 0:
            return

        var next_map = Dict[UInt64, Int]()
        var next_ids = List[UInt64](capacity=len(self.slot_ids) - stale)
        var next_mats = List[Mat4](capacity=len(self.slot_ids) - stale)
        var next_frames = List[UInt64](capacity=len(self.slot_ids) - stale)
        for i in range(len(self.slot_ids)):
            if self.slot_last_frame[i] == self.active_frame:
                var new_idx = len(next_ids)
                var eid = self.slot_ids[i]
                next_map[eid] = new_idx
                next_ids.append(eid)
                next_mats.append(self.slot_mats[i].copy())
                next_frames.append(self.slot_last_frame[i])
        self.id_to_slot = next_map^
        self.slot_ids = next_ids^
        self.slot_mats = next_mats^
        self.slot_last_frame = next_frames^


# ============================================================================
# 4. 3-Tier `ScalableRenderer` (`TIER_0_HEADLESS_SIMD`, `TIER_1`, `TIER_2`)
# ============================================================================

comptime RENDER_TIER_0_HEADLESS_SIMD: UInt32 = 0
comptime RENDER_TIER_1_VISBUFFER_VSM_RASTER: UInt32 = 1
comptime RENDER_TIER_1_FORWARD_CLUSTERED: UInt32 = RENDER_TIER_1_VISBUFFER_VSM_RASTER
comptime RENDER_TIER_2_AAA_VISBUFFER_RT: UInt32 = 2


def material_asset_from_native_mesh(m: NativeMesh) -> MaterialAsset:
    """Constructs a `MaterialAsset` matching `NativeMesh` GLB PBR/emissive/clearcoat/sheen properties."""
    var bc = m.base_color
    var lin_bc = Vec3(
        srgb_u8_to_linear(Int((bc >> 16) & 0xFF)),
        srgb_u8_to_linear(Int((bc >> 8) & 0xFF)),
        srgb_u8_to_linear(Int(bc & 0xFF)),
    )
    var ma = MaterialAsset(base_color=lin_bc, roughness=m.roughness, metallic=m.metallic)
    var uv1 = (UInt32(m.base_texcoord == 1) | UInt32(m.normal_texcoord == 1) << 1
               | UInt32(m.metal_rough_texcoord == 1) << 2 | UInt32(m.emissive_texcoord == 1) << 3
               | UInt32(m.occlusion_texcoord == 1) << 4)
    ma.flags |= uv1 << MAT_UV1_SHIFT
    if m.emissive_strength > Float32(1e-4):
        ma.emissive = m.emissive_color * m.emissive_strength
        ma.flags |= MAT_FLAG_EMISSIVE_BLOOM
    ma.clearcoat = m.clearcoat
    ma.clearcoat_roughness = m.clearcoat_roughness
    if m.clearcoat > Float32(0.001):
        ma.flags |= MAT_FLAG_CLEARCOAT
        ma.domain = MAT_DOMAIN_CLEARCOAT
    ma.specular_factor = m.specular_factor
    ma.iridescence = m.iridescence
    ma.iridescence_thickness_nm = m.iridescence_thickness_nm
    ma.iridescence_ior = m.iridescence_ior
    if m.iridescence > Float32(0.001):
        ma.flags |= MAT_FLAG_IRIDESCENCE
    ma.sheen_color = m.sheen_color
    ma.sheen_roughness = m.sheen_roughness
    if m.sheen_color.x + m.sheen_color.y + m.sheen_color.z > Float32(0.001):
        ma.flags |= MAT_FLAG_SHEEN
    if m.alpha_mode == 1:
        ma.opacity = Float32((bc >> 24) & 255) / 255
        ma.alpha_cutoff = m.alpha_cutoff
        ma.flags |= MAT_FLAG_ALPHA_MASKED
    if m.double_sided:
        ma.flags |= MAT_FLAG_DOUBLE_SIDED
    return ma^


@fieldwise_init
struct RegisteredImageEffect(Copyable, Movable):
    """CPU/Web-preserved `ImageEffectFn` entry (`SPIR-V` for Vulkan + `WGSL`/`GLSL ES 3.00` for `--web-hosted`)."""
    var name: String
    var spv: List[UInt32]
    var wgsl: String
    var glsl_es300: String
    var enabled: Bool
    var params: ShaderParamBlock


struct ScalableRenderer(Resource, Movable, TextureUploadTarget):
    """Unified 3-Tier Flint v5 Renderer scaling seamlessly from `<4 MiB` CPU SIMD CI (`Tier 0`)
    to Clustered Forward/VisBuffer+VSM (`Tier 1`) to Flagship Hardware RT+SVGF+TSR (`Tier 2`)."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.render.ScalableRenderer")
    var tier: UInt32
    var requested_tier: UInt32
    var width: Int
    var height: Int
    var surface: SwapchainSurface
    var cpu_canvas: SimdCanvas
    var cpu_particles: CpuParticles
    var authored_model_parts: Dict[UInt64, Tuple[Int, Int]]
    var cpu_meshes: List[NativeMesh]
    var cpu_mesh_materials: List[Int]
    var cpu_mesh_live: List[Bool]
    var free_cpu_skin_mesh_ids: List[Int]
    var cpu_skin_bind_positions: Dict[Int, List[Float32]]
    var cpu_vat_clips: List[BakedVatCrowdClip]
    var cpu_vat_meshes: List[NativeMesh]
    var cpu_vat_materials: List[Int]
    var cpu_3dgs_clouds: List[CpuGaussianSplatCloud]
    var gpu_terrain_synced: Bool
    var gpu_terrain_desc: TerrainClipmapDesc
    var gpu_terrain_mat_id: Int
    var gpu_shallow_water_sync_count: Int
    var gpu_wind_mirror_sync_count: Int
    var cpu_terrain_heights: List[Float32]
    var cpu_terrain_hm_w: Int
    var cpu_terrain_hm_h: Int
    var cpu_ui_fonts: List[SdfFont]
    var ui_time_sec: Float32
    var ui_dpi_scale: Float32
    var ui_global_flags: UInt32
    var materials: List[MaterialAsset]
    var cpu_material_live: List[Bool]
    var free_material_ids: List[Int]
    var cpu_material_glass: Dict[Int, AaaGlassParams]
    var cpu_material_cel: Dict[Int, AaaCelParams]
    var cpu_surface_shaders: List[Tuple[String, Int]]
    var cpu_surface_shader_spv: List[List[UInt32]]
    var cpu_surface_shader_wpo_spv: List[List[UInt32]]
    var cpu_surface_shader_alpha_spv: List[List[UInt32]]
    var cpu_surface_shader_params: List[ShaderParamBlock]
    var cpu_surface_shader_glsl: List[String]
    var cpu_surface_shader_wgsl: List[String]
    var cpu_image_effects: List[RegisteredImageEffect]
    var bloom_intensity: Float32
    var bloom_threshold: Float32
    var bloom_explicitly_set: Bool
    var xpbd_cloth_mesh_ids: Dict[UInt64, Int]
    var xpbd_rope_mesh_ids: Dict[UInt64, Int]
    var xpbd_tear_cloth_mesh_ids: Dict[UInt64, Int]
    var xpbd_tear_rope_mesh_ids: Dict[UInt64, Int]
    var xpbd_tet_mesh_ids: Dict[UInt64, Int]
    var texture_bake: TextureBake
    var proc_tex_cache: Dict[UInt64, Tuple[Int, UInt64]]
    var solid_background: Vec3
    var sky_top_rgb: UInt32
    var sky_bottom_rgb: UInt32
    var hdri_active: Bool
    var hdri_rotation_deg: Float32
    var hdri_intensity: Float32
    var hdri_show_background: Bool
    var hdri_sky_top_rgb: UInt32
    var hdri_sky_bottom_rgb: UInt32
    var cpu_hdri_image: HdrImage
    var _preserving_hdri_in_mood: Bool
    var cloud_coverage: Float32
    var cloud_wind_velocity: Vec3
    var cloud_wind_offset: Vec3
    var cloud_altitude_km: Float32
    var clouds_explicitly_set: Bool
    var water_enabled: Bool
    var water_level_y: Float32
    var water_absorption_rgb: Vec3
    var water_bounds_min_xz: Tuple[Float32, Float32]
    var water_bounds_max_xz: Tuple[Float32, Float32]
    var water_wave_scale: Float32
    var water_foam: Float32
    var pt_enabled: Bool
    var pt_samples_per_pixel: Int
    var pt_max_bounces: Int
    var pt_aperture_fstop: Float32
    var pt_focus_distance_m: Float32
    var pt_shutter_seconds: Float32
    var vulkan_probe_attempted: Bool
    var gpu_slot: List[FlintAaaVulkanRenderer]

    def __init__(
        out self,
        tier: UInt32 = RENDER_TIER_2_AAA_VISBUFFER_RT,
        width: Int = 640,
        height: Int = 360,
        tsr_scale: Float32 = 1.0,
    ):
        self.requested_tier = tier
        self.tier = tier
        self.width = max(64, width)
        self.height = max(64, height)
        self.surface = SwapchainSurface()
        _ = self.surface.initialize_headless(self.width, self.height)
        self.cpu_canvas = SimdCanvas(self.width, self.height)
        self.cpu_particles = CpuParticles()
        self.authored_model_parts = Dict[UInt64, Tuple[Int, Int]]()
        self.cpu_meshes = List[NativeMesh]()
        self.cpu_mesh_materials = List[Int]()
        self.cpu_mesh_live = List[Bool]()
        self.free_cpu_skin_mesh_ids = List[Int]()
        self.cpu_skin_bind_positions = Dict[Int, List[Float32]]()
        self.cpu_vat_clips = List[BakedVatCrowdClip]()
        self.cpu_vat_meshes = List[NativeMesh]()
        self.cpu_vat_materials = List[Int]()
        self.cpu_3dgs_clouds = List[CpuGaussianSplatCloud]()
        self.gpu_terrain_synced = False
        self.gpu_terrain_desc = TerrainClipmapDesc()
        self.gpu_terrain_mat_id = -1
        self.gpu_shallow_water_sync_count = 0
        self.gpu_wind_mirror_sync_count = 0
        self.cpu_terrain_heights = List[Float32]()
        self.cpu_terrain_hm_w = 0
        self.cpu_terrain_hm_h = 0
        self.cpu_ui_fonts = List[SdfFont]()
        self.ui_time_sec = 0.0
        self.ui_dpi_scale = 1.0
        self.ui_global_flags = 0
        self.materials = List[MaterialAsset]()
        self.cpu_material_live = List[Bool]()
        self.free_material_ids = List[Int]()
        self.cpu_material_glass = Dict[Int, AaaGlassParams]()
        self.cpu_material_cel = Dict[Int, AaaCelParams]()
        self.cpu_surface_shaders = List[Tuple[String, Int]]()
        self.cpu_surface_shader_spv = List[List[UInt32]]()
        self.cpu_surface_shader_wpo_spv = List[List[UInt32]]()
        self.cpu_surface_shader_alpha_spv = List[List[UInt32]]()
        self.cpu_surface_shader_params = List[ShaderParamBlock]()
        self.cpu_surface_shader_glsl = List[String]()
        self.cpu_surface_shader_wgsl = List[String]()
        self.cpu_image_effects = List[RegisteredImageEffect]()
        self.bloom_intensity = Float32(0.0)
        self.bloom_threshold = Float32(1.0)
        self.bloom_explicitly_set = False
        self.xpbd_cloth_mesh_ids = Dict[UInt64, Int]()
        self.xpbd_rope_mesh_ids = Dict[UInt64, Int]()
        self.xpbd_tear_cloth_mesh_ids = Dict[UInt64, Int]()
        self.xpbd_tear_rope_mesh_ids = Dict[UInt64, Int]()
        self.xpbd_tet_mesh_ids = Dict[UInt64, Int]()
        self.texture_bake = TextureBake()
        self.proc_tex_cache = Dict[UInt64, Tuple[Int, UInt64]]()
        self.solid_background = Vec3(-1, -1, -1)
        self.sky_top_rgb = 0x101828
        self.sky_bottom_rgb = 0x1E2D46
        self.hdri_active = False
        self.hdri_rotation_deg = Float32(0.0)
        self.hdri_intensity = Float32(1.0)
        self.hdri_show_background = True
        self.hdri_sky_top_rgb = 0x101828
        self.hdri_sky_bottom_rgb = 0x1E2D46
        self.cpu_hdri_image = HdrImage()
        self._preserving_hdri_in_mood = False
        self.cloud_coverage = Float32(0.0)
        self.cloud_wind_velocity = Vec3(0.0, 0.0, 0.0)
        self.cloud_wind_offset = Vec3(0.0, 0.0, 0.0)
        self.cloud_altitude_km = Float32(1.8)
        self.clouds_explicitly_set = False
        self.water_enabled = False
        self.water_level_y = Float32(0.0)
        self.water_absorption_rgb = Vec3(0.32, 0.075, 0.035)
        self.water_bounds_min_xz = (Float32(-200.0), Float32(-200.0))
        self.water_bounds_max_xz = (Float32(200.0), Float32(200.0))
        self.water_wave_scale = Float32(1.0)
        self.water_foam = Float32(1.0)
        self.pt_enabled = False
        self.pt_samples_per_pixel = 16
        self.pt_max_bounces = 4
        self.pt_aperture_fstop = Float32(2.8)
        self.pt_focus_distance_m = Float32(10.0)
        self.pt_shutter_seconds = Float32(0.02)
        self.vulkan_probe_attempted = tier != RENDER_TIER_0_HEADLESS_SIMD
        self.gpu_slot = List[FlintAaaVulkanRenderer]()

        if tier != RENDER_TIER_0_HEADLESS_SIMD:
            var gpu = FlintAaaVulkanRenderer(
                width=self.width,
                height=self.height,
                tsr_scale=(Float32(1.0) if tier == RENDER_TIER_1_VISBUFFER_VSM_RASTER else tsr_scale),
                max_draws=(16384 if tier == RENDER_TIER_1_VISBUFFER_VSM_RASTER else 65536),
                max_instances=(4096 if tier == RENDER_TIER_1_VISBUFFER_VSM_RASTER else 16384),
                env_cube_dim=32,
            )
            if gpu.active:
                if tier == RENDER_TIER_1_VISBUFFER_VSM_RASTER:
                    gpu.enable_rt_shadows = False
                    gpu.enable_rt_reflections = False
                    gpu.enable_rt_gi = False
                    gpu.svgf_passes = 0
                    gpu.enable_spec_reblur = False
                    gpu.enable_froxel_fog = False
                    gpu.enable_bokeh_dof = False
                    gpu.enable_motion_blur = False
                    gpu.enable_vsm = True
                    gpu.tsr_history_weight = Float32(0.0)
                else:
                    gpu.enable_vsm = True
                    gpu.enable_vsm_clipmap_cascades = True
                    gpu.enable_rt_shadows = gpu.vk.has_ray_query
                    gpu.enable_rt_reflections = gpu.vk.has_ray_query
                    gpu.enable_rt_gi = gpu.vk.has_ray_query
                self.gpu_slot.append(gpu^)
            else:
                gpu.shutdown()
                self.tier = RENDER_TIER_0_HEADLESS_SIMD

    def tier_name(self) -> String:
        if self.tier == RENDER_TIER_2_AAA_VISBUFFER_RT:
            return "Tier2-AAA-VisBuffer-RT"
        if self.tier == RENDER_TIER_1_VISBUFFER_VSM_RASTER:
            return "Tier1-VisBuffer-VSM-Raster"
        return "Tier0-Headless-SIMD"

    @always_inline
    def uses_vulkan(self) -> Bool:
        return self.tier != RENDER_TIER_0_HEADLESS_SIMD and len(self.gpu_slot) > 0 and self.gpu_slot[0].active

    def register_ui_font(mut self, font: SdfFont) -> Int:
        """Registers an `SdfFont` atlas on both Vulkan bindless storage and Tier-0 CPU parity slots."""
        if self.uses_vulkan():
            var slot = self.gpu_slot[0].upload_ui_font_atlas(font)
            if slot >= 0:
                while len(self.cpu_ui_fonts) <= slot:
                    self.cpu_ui_fonts.append(SdfFont())
                self.cpu_ui_fonts[slot] = font.copy()
            return slot
        var slot = len(self.cpu_ui_fonts)
        self.cpu_ui_fonts.append(font.copy())
        return slot

    def attach_window_surface(
        mut self,
        mut window: WaylandWindow,
        present_mode: UInt32 = PRESENT_MAILBOX,
        display_mode: UInt32 = DISPLAY_SDR_SRGB,
    ) -> Bool:
        if not self.uses_vulkan():
            return self.surface.initialize_headless(self.width, self.height, display_mode, present_mode)
        var ok = self.surface.initialize(window, self.gpu_slot[0].vk, self.width, self.height, present_mode, display_mode)
        self.gpu_slot[0].display_mode = self.surface.display_mode
        self.gpu_slot[0].sync_hdr_calibration(self.surface)
        return ok

    def _alloc_cpu_material_slot(mut self, var mat: MaterialAsset) -> Int:
        while len(self.free_material_ids) > 0:
            var cand = self.free_material_ids.pop()
            if cand < 0 or cand >= len(self.materials):
                continue
            if cand < len(self.cpu_material_live) and self.cpu_material_live[cand]:
                continue
            while len(self.cpu_material_live) <= cand:
                self.cpu_material_live.append(False)
            self.materials[cand] = mat^
            self.cpu_material_live[cand] = True
            return cand
        var id = len(self.materials)
        self.materials.append(mat^)
        while len(self.cpu_material_live) < id:
            self.cpu_material_live.append(True)
        self.cpu_material_live.append(True)
        return id

    def register_material(mut self, mat: MaterialAsset) -> Int:
        if self.uses_vulkan():
            var gpu_id = self.gpu_slot[0].add_material_asset(mat)
            if gpu_id < 0:
                return -1
            while len(self.materials) <= gpu_id:
                self.materials.append(MaterialAsset())
                self.cpu_material_live.append(False)
            self.materials[gpu_id] = mat.copy()
            self.cpu_material_live[gpu_id] = True
            return gpu_id
        return self._alloc_cpu_material_slot(mat.copy())

    def remove_material(mut self, mat_id: Int) -> Bool:
        """Unloads `mat_id` on Tier 0 and Tier 1/2 and returns its slot to the free list for reuse."""
        if mat_id < 0 or mat_id >= len(self.materials):
            return False
        while len(self.cpu_material_live) <= mat_id:
            self.cpu_material_live.append(True)
        if not self.cpu_material_live[mat_id]:
            return False
        if self.uses_vulkan():
            if not self.gpu_slot[0].remove_material(mat_id):
                return False
        else:
            self.free_material_ids.append(mat_id)
        self.cpu_material_live[mat_id] = False
        self.materials[mat_id] = MaterialAsset()
        _ = self.cpu_material_glass.pop(mat_id, AaaGlassParams(0))
        _ = self.cpu_material_cel.pop(mat_id, AaaCelParams())
        return True

    def upload_bc7_texture(
        mut self,
        pixels_argb: List[UInt32],
        w: Int,
        h: Int,
        srgb: Bool = True,
        generate_mips: Bool = True,
    ) -> Int:
        """Tier-safe bindless BC7 texture uploader. Returns `-1` on Tier 0, invalid dimensions/lengths,
        or if the 16-bit bindless slot budget (`0..AAA_MAX_BINDLESS-1`) is exhausted."""
        if w <= 0 or h <= 0 or len(pixels_argb) < w * h:
            return -1
        if self.texture_bake.enabled:
            return self.texture_bake.add(pixels_argb, w, h)
        if not self.uses_vulkan():
            return -1
        if not self.gpu_slot[0]._has_bindless_capacity(1, AAA_MAX_BINDLESS):
            return -1
        return self.gpu_slot[0].upload_bc7_texture(
            pixels_argb, w, h, srgb=srgb, generate_mips=generate_mips, max_slot=AAA_MAX_BINDLESS
        )

    def upload_gpu_mip_chain(mut self, tex: NativeTexture, srgb: Bool = True) -> Int:
        """Uploads a pre-compressed KTX2/BCn GPU mip chain (`NativeTexture.has_gpu_mips()`) directly to Vulkan."""
        if not tex.has_gpu_mips() or not self.uses_vulkan():
            return -1
        if not self.gpu_slot[0]._has_bindless_capacity(1, AAA_MAX_BINDLESS):
            return -1
        return self.gpu_slot[0].upload_gpu_mip_chain(tex, srgb=srgb, max_slot=AAA_MAX_BINDLESS)

    def upload_bc5_normal_texture(
        mut self,
        normals: List[Vec3],
        w: Int,
        h: Int,
        generate_mips: Bool = True,
    ) -> Int:
        """Tier-safe bindless BC5 tangent-normal texture uploader. Returns `-1` on Tier 0, invalid
        dimensions/lengths, or if the 16-bit bindless slot budget (`0..AAA_MAX_BINDLESS-1`) is exhausted."""
        if w <= 0 or h <= 0 or len(normals) < w * h:
            return -1
        if not self.uses_vulkan():
            return -1
        if not self.gpu_slot[0]._has_bindless_capacity(1, AAA_MAX_BINDLESS):
            return -1
        return self.gpu_slot[0].upload_bc5_normal_texture(
            normals, w, h, generate_mips=generate_mips, max_slot=AAA_MAX_BINDLESS
        )

    def upload_rgba8_texture(mut self, rgba8: List[UInt8], w: Int, h: Int) -> Int:
        """Tier-safe raw `RGBA8_UNORM` bindless texture uploader. Returns `-1` on Tier 0, invalid
        dimensions/lengths, or if the 16-bit bindless slot budget (`0..AAA_MAX_BINDLESS-1`) is exhausted."""
        if w <= 0 or h <= 0 or w > 16384 or h > 16384 or w > 40_000_000 // h or len(rgba8) < w * h * 4:
            return -1
        if not self.uses_vulkan():
            return -1
        if not self.gpu_slot[0]._has_bindless_capacity(1, AAA_MAX_BINDLESS):
            return -1
        return self.gpu_slot[0].upload_rgba8_texture(rgba8, w, h, max_slot=AAA_MAX_BINDLESS)

    def upload_bc6h_texture(mut self, hdr_pixels: List[Vec3], width: Int, height: Int) -> Int:
        """Tier-safe bindless BC6H HDR texture uploader. Returns `-1` on Tier 0, invalid dimensions/lengths,
        or if the 16-bit bindless slot budget (`0..AAA_MAX_BINDLESS-1`) is exhausted."""
        if (
            width <= 0
            or height <= 0
            or width > 16384
            or height > 16384
            or width > 40_000_000 // height
            or len(hdr_pixels) < width * height
        ):
            return -1
        if not self.uses_vulkan():
            return -1
        if not self.gpu_slot[0]._has_bindless_capacity(1, AAA_MAX_BINDLESS):
            return -1
        return self.gpu_slot[0].upload_bc6h_texture(hdr_pixels, width, height, max_slot=AAA_MAX_BINDLESS)

    def upload_toksvig_normal_orm(
        mut self,
        normals: List[Vec3],
        orm_argb: List[UInt32],
        w: Int,
        h: Int,
        toksvig_scale: Float32 = 1.0,
    ) -> Tuple[Int, Int]:
        """Tier-safe coupled BC5 normal + Toksvig-filtered BC7 ORM uploader. Returns `(-1, -1)` on
        Tier 0, invalid dimensions/lengths, or if fewer than 2 slots remain in the 16-bit bindless budget."""
        if w <= 0 or h <= 0 or len(normals) < w * h or len(orm_argb) < w * h:
            return (-1, -1)
        if not self.uses_vulkan():
            return (-1, -1)
        if not self.gpu_slot[0]._has_bindless_capacity(2, AAA_MAX_BINDLESS):
            return (-1, -1)
        return self.gpu_slot[0].upload_toksvig_normal_orm(
            normals, orm_argb, w, h, toksvig_scale=toksvig_scale, max_slot=AAA_MAX_BINDLESS
        )

    def upload_procedural_texture(
        mut self,
        pixels_argb: List[UInt32],
        w: Int,
        h: Int,
        kind: Int,
        srgb: Bool = True,
        generate_mips: Bool = True,
    ) -> Int:
        """Uploads a procedural `0xAARRGGBB` texture with per-renderer content/kind/sRGB caching (`0..4095`).
        Never caches `-1` and verifies live monotonic bindless slot generation on cache hits."""
        if w <= 0 or h <= 0 or w > 16384 or h > 16384 or w > 40_000_000 // h or len(pixels_argb) < w * h:
            return -1
        if self.texture_bake.enabled:
            return self.texture_bake.add(pixels_argb, w, h)
        if not self.uses_vulkan():
            return -1
        var eff_srgb = srgb and (kind == 0)
        var sig: UInt64 = UInt64(14695981039346656037)
        comptime FNV_PRIME: UInt64 = UInt64(1099511628211)
        sig = (sig ^ UInt64(w)) * FNV_PRIME
        sig = (sig ^ UInt64(h)) * FNV_PRIME
        sig = (sig ^ UInt64(kind)) * FNV_PRIME
        sig = (sig ^ UInt64(1 if eff_srgb else 0)) * FNV_PRIME
        sig = (sig ^ UInt64(1 if generate_mips else 0)) * FNV_PRIME
        var n = w * h
        for i in range(n):
            sig = (sig ^ UInt64(pixels_argb[i])) * FNV_PRIME
        if sig == 0:
            sig = UInt64(1)

        var cached = self.proc_tex_cache.get(sig)
        if cached:
            var c_slot = cached.value()[0]
            var c_gen = cached.value()[1]
            if (
                c_slot >= 0
                and c_slot < AAA_MAT_MAX_TEX_ID
                and c_slot < len(self.gpu_slot[0].bindless_images)
                and c_slot < len(self.gpu_slot[0].bindless_slot_generations)
                and c_gen != 0
                and self.gpu_slot[0].bindless_slot_generations[c_slot] == c_gen
            ):
                return c_slot

        var slot: Int
        if kind == 1:
            var n_vecs = List[Vec3](capacity=n)
            for i in range(n):
                var p = pixels_argb[i]
                var nx = (Float32((p >> 16) & 0xFF) / Float32(255.0)) * Float32(2.0) - Float32(1.0)
                var ny = (Float32((p >> 8) & 0xFF) / Float32(255.0)) * Float32(2.0) - Float32(1.0)
                var nz = (Float32(p & 0xFF) / Float32(255.0)) * Float32(2.0) - Float32(1.0)
                n_vecs.append(Vec3(nx, ny, max(Float32(0.05), nz)).normalized())
            slot = self.upload_bc5_normal_texture(n_vecs, w, h, generate_mips=generate_mips)
        elif kind == 2:
            slot = self.upload_bc7_texture(pixels_argb, w, h, srgb=False, generate_mips=generate_mips)
        else:
            slot = self.upload_bc7_texture(pixels_argb, w, h, srgb=eff_srgb, generate_mips=generate_mips)

        if (
            slot >= 0
            and slot < AAA_MAT_MAX_TEX_ID
            and slot < len(self.gpu_slot[0].bindless_images)
            and slot < len(self.gpu_slot[0].bindless_slot_generations)
        ):
            var slot_gen = self.gpu_slot[0].bindless_slot_generations[slot]
            if slot_gen != 0:
                self.proc_tex_cache[sig] = (slot, slot_gen)
            return slot
        return -1

    def register_glass_material(mut self, mat: MaterialAsset, glass: AaaGlassParams) -> Int:
        """Tier-safe refractive glass material registration. Preserves `mat` PBR fields and
        bounded bindless slots while keeping glass surface overrides (`base_color`, `roughness`, `metallic`)."""
        if self.uses_vulkan():
            var gpu_id = self.gpu_slot[0].add_glass_material(glass, mat.to_aaa_material())
            if gpu_id < 0:
                return -1
            while len(self.materials) <= gpu_id:
                self.materials.append(MaterialAsset())
                self.cpu_material_live.append(False)
            self.materials[gpu_id] = mat.copy()
            self.cpu_material_live[gpu_id] = True
            return gpu_id
        var id = self._alloc_cpu_material_slot(mat.copy())
        self.cpu_material_glass[id] = glass.copy()
        return id

    def update_glass_material_asset_deferred(mut self, id: Int, mat: MaterialAsset, glass: AaaGlassParams) -> Bool:
        """Updates a registered glass interface and its optics together for the next frame."""
        if id < 0 or id >= len(self.materials):
            return False
        var g = glass.copy()
        g.material_id = id
        if self.uses_vulkan():
            ref gpu = self.gpu_slot[0]
            for i in range(len(gpu.glass_materials)):
                if gpu.glass_materials[i].material_id == id:
                    gpu.queue_material_update(id, g.surface_material(mat.to_aaa_material()))
                    gpu.glass_materials[i] = g^
                    self.materials[id] = mat.copy()
                    return True
            return False
        if id not in self.cpu_material_glass:
            return False
        self.cpu_material_glass[id] = g^
        self.materials[id] = mat.copy()
        return True

    def register_cel_material(mut self, mat: MaterialAsset, cel: AaaCelParams) -> Int:
        """Tier-safe NPR/cel material registration, keeping `self.materials` 1:1 aligned with
        `gpu_slot[0].materials` even when `add_cel_material` allocates an extra outline slot."""
        if self.uses_vulkan():
            var aaa = mat.to_aaa_material()
            var gpu_id = self.gpu_slot[0].add_cel_material(aaa, cel)
            if gpu_id < 0:
                return -1
            while len(self.materials) <= gpu_id:
                self.materials.append(MaterialAsset())
                self.cpu_material_live.append(False)
            self.materials[gpu_id] = mat.copy()
            self.cpu_material_live[gpu_id] = True
            while len(self.materials) < len(self.gpu_slot[0].materials):
                var idx = len(self.materials)
                self.materials.append(MaterialAsset())
                var is_live = idx < len(self.gpu_slot[0].material_live) and self.gpu_slot[0].material_live[idx]
                self.cpu_material_live.append(is_live)
            return gpu_id
        var id = self._alloc_cpu_material_slot(mat.copy())
        self.cpu_material_cel[id] = cel.copy()
        return id

    def register_surface_shader_material_spirv(
        mut self,
        name: String,
        spv: List[UInt32],
        spv_rt: List[UInt32] = List[UInt32](),
        asset: MaterialAsset = MaterialAsset(),
        params: ShaderParamBlock = ShaderParamBlock(),
        glsl_es300: String = String(),
        wgsl: String = String(),
    ) -> Tuple[Int, Int]:
        """Registers a custom `SurfaceShader` SPIR-V pipeline and creates a material bound to it.
        Returns `(mat_id, shader_id)` on both Vulkan and Tier-0 SIMD fallback."""
        var use_rt = self.uses_vulkan() and self.gpu_slot[0].vk.has_ray_query and len(spv_rt) > 0
        ref eff_spv = spv_rt if use_rt else spv
        for i in range(len(self.cpu_surface_shaders)):
            if self.cpu_surface_shaders[i][0] == name and self.cpu_surface_shader_spv[i] == eff_spv:
                var next_mat = asset.copy()
                next_mat.custom_shader_id = i
                if params.used_floats > 0:
                    _ = self.set_surface_shader_params(i, params)
                if glsl_es300.byte_length() > 0 or wgsl.byte_length() > 0:
                    _ = self.set_surface_shader_web_sources(i, glsl_es300, wgsl)
                return (self.register_material(next_mat), i)
        if self.uses_vulkan():
            if not validate_spirv_module(eff_spv).valid:
                return (-1, -1)
            var reg = self.gpu_slot[0].register_surface_shader_spirv(name, eff_spv, asset.to_aaa_material(), params)
            var mat_id = reg[0]
            var sh_id = reg[1]
            if mat_id < 0 or sh_id < 0:
                return (-1, -1)
            while len(self.materials) <= mat_id:
                self.materials.append(MaterialAsset())
                self.cpu_material_live.append(False)
            var a_copy = asset.copy()
            a_copy.custom_shader_id = sh_id
            self.materials[mat_id] = a_copy^
            self.cpu_material_live[mat_id] = True
            while len(self.cpu_surface_shaders) <= sh_id:
                self.cpu_surface_shaders.append((String(), -1))
            while len(self.cpu_surface_shader_spv) <= sh_id:
                self.cpu_surface_shader_spv.append(List[UInt32]())
            while len(self.cpu_surface_shader_params) <= sh_id:
                self.cpu_surface_shader_params.append(ShaderParamBlock())
            while len(self.cpu_surface_shader_glsl) <= sh_id:
                self.cpu_surface_shader_glsl.append(String())
            while len(self.cpu_surface_shader_wgsl) <= sh_id:
                self.cpu_surface_shader_wgsl.append(String())
            self.cpu_surface_shaders[sh_id] = (name, mat_id)
            self.cpu_surface_shader_spv[sh_id] = eff_spv.copy()
            self.cpu_surface_shader_params[sh_id] = params.copy()
            self.cpu_surface_shader_glsl[sh_id] = glsl_es300
            self.cpu_surface_shader_wgsl[sh_id] = wgsl
            return (mat_id, sh_id)

        if not validate_spirv_module(spv).valid:
            return (-1, -1)
        var sh_id = len(self.cpu_surface_shaders)
        var a_copy = asset.copy()
        a_copy.custom_shader_id = sh_id
        var mat_id = self._alloc_cpu_material_slot(a_copy^)
        self.cpu_surface_shaders.append((name, mat_id))
        self.cpu_surface_shader_spv.append(spv.copy())
        self.cpu_surface_shader_params.append(params.copy())
        self.cpu_surface_shader_glsl.append(glsl_es300)
        self.cpu_surface_shader_wgsl.append(wgsl)
        return (mat_id, sh_id)

    def register_surface_shader(mut self, shader: SurfaceShader) -> Int:
        return self.register_surface_shader_material(shader, MaterialAsset())[1]

    def _set_surface_shader_aux_spirv(
        mut self, shader_id: Int, wpo_spv: List[UInt32], alpha_spv: List[UInt32]
    ):
        if shader_id < 0:
            return
        while len(self.cpu_surface_shader_wpo_spv) <= shader_id:
            self.cpu_surface_shader_wpo_spv.append(List[UInt32]())
        while len(self.cpu_surface_shader_alpha_spv) <= shader_id:
            self.cpu_surface_shader_alpha_spv.append(List[UInt32]())
        if len(wpo_spv) > 0:
            self.cpu_surface_shader_wpo_spv[shader_id] = wpo_spv.copy()
        if len(alpha_spv) > 0:
            self.cpu_surface_shader_alpha_spv[shader_id] = alpha_spv.copy()
        if self.uses_vulkan() and (len(wpo_spv) > 0 or len(alpha_spv) > 0):
            _ = self.gpu_slot[0].register_surface_shader_aux_spirv(shader_id, wpo_spv, alpha_spv)

    def get_surface_shader_wpo_spirv(self, shader_id: Int) -> List[UInt32]:
        """Returns cached `MODEL_VERTEX` WPO displacement SPIR-V words for `shader_id` (empty if no WPO)."""
        if shader_id < 0 or shader_id >= len(self.cpu_surface_shader_wpo_spv):
            return List[UInt32]()
        return self.cpu_surface_shader_wpo_spv[shader_id].copy()

    def get_surface_shader_alpha_spirv(self, shader_id: Int) -> List[UInt32]:
        """Returns cached `MODEL_FRAGMENT` forward-alpha SPIR-V words for `shader_id` (empty if opaque)."""
        if shader_id < 0 or shader_id >= len(self.cpu_surface_shader_alpha_spv):
            return List[UInt32]()
        return self.cpu_surface_shader_alpha_spv[shader_id].copy()

    def has_surface_shader_wpo(self, shader_id: Int) -> Bool:
        return shader_id >= 0 and shader_id < len(self.cpu_surface_shader_wpo_spv) and len(self.cpu_surface_shader_wpo_spv[shader_id]) > 0

    def has_surface_shader_forward_alpha(self, shader_id: Int) -> Bool:
        return shader_id >= 0 and shader_id < len(self.cpu_surface_shader_alpha_spv) and len(self.cpu_surface_shader_alpha_spv[shader_id]) > 0

    def register_surface_shader_material(
        mut self, shader: SurfaceShader, asset: MaterialAsset = MaterialAsset()
    ) -> Tuple[Int, Int]:
        """Compiles `shader` to SPIR-V (opaque + WPO vertex + forward-alpha when active),
        GLSL ES 3.00, and WGSL (`emit_wgsl()`), caching all validated stages alongside Vulkan."""
        var ir = shader.compile_ir(optimize=True)
        var spv = shader.compile_spirv(enable_ray_query=False, use_tile_list=True)
        var spv_rt = shader.compile_spirv(enable_ray_query=True, use_tile_list=True)
        var glsl = shader.compile_glsl_es300(include_version_header=False)
        var wgsl = shader.compile_wgsl()

        var wpo_spv = List[UInt32]()
        if ir.uses_wpo:
            var cand_wpo = shader.compile_spirv_wpo_vertex()
            if len(cand_wpo) > 0 and validate_spirv_module(cand_wpo).valid:
                wpo_spv = cand_wpo^

        var wants_alpha = (
            ((asset.flags & (MAT_FLAG_ALPHA_BLEND | MAT_FLAG_ALPHA_MASKED)) != 0)
            or (asset.opacity < Float32(0.999))
        )
        var alpha_spv = List[UInt32]()
        if wants_alpha:
            var cand_alpha = shader.compile_spirv_forward_alpha()
            if len(cand_alpha) > 0 and validate_spirv_module(cand_alpha).valid:
                alpha_spv = cand_alpha^

        var reg = self.register_surface_shader_material_spirv(
            shader.name, spv, spv_rt, asset, shader.extract_params(), glsl, wgsl
        )
        if reg[1] >= 0:
            self._set_surface_shader_aux_spirv(reg[1], wpo_spv, alpha_spv)
        return reg

    def set_surface_shader_web_sources(
        mut self, shader_id: Int, glsl_es300: String, wgsl: String
    ) -> Bool:
        """Caches authentic transpiled GLSL ES 3.00 and WGSL sources for `shader_id`."""
        if shader_id < 0:
            return False
        while len(self.cpu_surface_shader_glsl) <= shader_id:
            self.cpu_surface_shader_glsl.append(String())
        while len(self.cpu_surface_shader_wgsl) <= shader_id:
            self.cpu_surface_shader_wgsl.append(String())
        if glsl_es300.byte_length() > 0:
            self.cpu_surface_shader_glsl[shader_id] = glsl_es300
        if wgsl.byte_length() > 0:
            self.cpu_surface_shader_wgsl[shader_id] = wgsl
        return shader_id < len(self.cpu_surface_shaders)

    def get_surface_shader_web_sources(self, shader_id: Int) -> Tuple[String, String]:
        """Returns cached `(glsl_es300, wgsl)` web shader sources for `shader_id`."""
        if shader_id < 0:
            return (String(), String())
        var glsl = self.cpu_surface_shader_glsl[shader_id] if shader_id < len(self.cpu_surface_shader_glsl) else String()
        var wgsl = self.cpu_surface_shader_wgsl[shader_id] if shader_id < len(self.cpu_surface_shader_wgsl) else String()
        return (glsl^, wgsl^)

    def set_surface_shader_params(mut self, shader_id: Int, params: ShaderParamBlock) -> Bool:
        """Streams updated typed 16-float `ShaderParamBlock` UBO values into `ring_globals[3839..4095]`."""
        if shader_id < 0:
            return False
        while len(self.cpu_surface_shader_params) <= shader_id:
            self.cpu_surface_shader_params.append(ShaderParamBlock())
        self.cpu_surface_shader_params[shader_id] = params.copy()
        if self.uses_vulkan():
            return self.gpu_slot[0].set_surface_shader_params(shader_id, params)
        return shader_id < len(self.cpu_surface_shaders)

    def set_bloom(mut self, intensity: Float32, threshold: Float32 = 1.0) -> Bool:
        """Sets HDR bloom intensity & threshold on both Vulkan and Tier-0 / `--web-scene` CPU state."""
        if not isfinite(intensity) or not isfinite(threshold):
            return False
        self.bloom_intensity = max(Float32(0.0), intensity)
        self.bloom_threshold = max(Float32(0.0), threshold)
        self.bloom_explicitly_set = True
        if self.uses_vulkan():
            self.gpu_slot[0].bloom_intensity = self.bloom_intensity
            self.gpu_slot[0].bloom_threshold = self.bloom_threshold
        return True

    def add_image_effect_entry(
        mut self,
        name: String,
        spv: List[UInt32],
        wgsl: String = String(),
        glsl_es300: String = String(),
        params: ShaderParamBlock = ShaderParamBlock(),
    ) -> Bool:
        """Records an `ImageEffectFn` pass for both Vulkan (`SPIR-V`) and `--web-hosted` (`WGSL` + `GLSL ES 3.00`)."""
        if len(spv) == 0 or not validate_spirv_module(spv).valid:
            return False
        if self.uses_vulkan():
            if not self.gpu_slot[0].add_image_effect(spv):
                return False
        var eff_name = name if name.byte_length() > 0 else ("effect_" + String(len(self.cpu_image_effects)))
        self.cpu_image_effects.append(RegisteredImageEffect(eff_name^, spv.copy(), wgsl, glsl_es300, True, params.copy()))
        return True

    def clear_image_effects(mut self):
        """Clears all registered `ImageEffectFn` passes on both CPU/web and Vulkan."""
        self.cpu_image_effects.clear()
        if self.uses_vulkan():
            self.gpu_slot[0].clear_image_effects()

    def set_audio_telemetry(mut self, telem: AudioReactiveTelemetry):
        """Forwards live `AudioReactiveTelemetry` into `BIND_AAA_GLOBALS[3816..3831]` (`u_audio[4]`)."""
        if self.uses_vulkan():
            self.gpu_slot[0].set_audio_telemetry(telem)

    def set_audio_telemetry_raw(mut self, words: List[Float32]):
        """Forwards raw 16-float audio telemetry into `BIND_AAA_GLOBALS[3816..3831]` (`u_audio[4]`)."""
        if self.uses_vulkan():
            self.gpu_slot[0].set_audio_telemetry_raw(words)

    def set_lut3d(mut self, lut: CubeLut3D, intensity: Float32 = 1.0) -> Int:
        """Uploads a `32^3` `.cube` 3D LUT and enables opt-in post-OETF display grading."""
        if not self.uses_vulkan():
            return -1
        return self.gpu_slot[0].set_lut3d(lut, intensity)

    def clear_lut3d(mut self):
        """Disables post-OETF `.cube` 3D LUT grading (restoring bit-exact default display output)."""
        if self.uses_vulkan():
            self.gpu_slot[0].clear_lut3d()

    def set_cdl_grade(
        mut self,
        slope: Vec3 = Vec3(1.0, 1.0, 1.0),
        offset: Vec3 = Vec3(0.0, 0.0, 0.0),
        power: Vec3 = Vec3(1.0, 1.0, 1.0),
        enabled: Bool = True,
    ):
        """Configures opt-in pre-tonemap ASC-CDL primary grading."""
        if self.uses_vulkan():
            self.gpu_slot[0].set_cdl_grade(slope, offset, power, enabled)

    def set_stylized_lookdev(mut self, cfg: StylizedLookdevConfig):
        """Configures opt-in stylized lookdev passes (`flags=0` keeps golden renders bit-exact)."""
        if self.uses_vulkan():
            self.gpu_slot[0].set_stylized_lookdev(cfg)

    def upload_foliage_dispatch(mut self, disp: FoliageFieldDispatch, sys: FoliageFieldSystem) -> Int:
        """Uploads GPU-driven indirect foliage blades & trample stamps for live rendering."""
        if not self.uses_vulkan():
            return 0
        return self.gpu_slot[0].upload_foliage_dispatch(disp, sys)

    def update_foliage_tramples(mut self, sys: FoliageFieldSystem):
        """Updates dynamic `TrampleStamp` world positions on the live foliage GPU buffer."""
        if self.uses_vulkan():
            self.gpu_slot[0].update_foliage_tramples(sys)

    def clear_foliage_field(mut self):
        """Disables the live GPU foliage field pass."""
        if self.uses_vulkan():
            self.gpu_slot[0].clear_foliage_field()

    def add_normal_decal(mut self, desc: DecalNormalBlendDesc):
        """Queues a normal-blended (RNM) and/or emissive OBB decal for the current frame."""
        if self.uses_vulkan():
            self.gpu_slot[0].add_normal_decal(desc)

    def rebuild_decal_clusters(
        mut self,
        decals: List[DecalNormalBlendDesc],
        world_min: Vec3 = Vec3(-64.0, -16.0, -64.0),
        world_max: Vec3 = Vec3(64.0, 48.0, 64.0),
    ):
        """Rebuilds the 3D `DecalClusterTable` and queues normal/emissive decals."""
        if self.uses_vulkan():
            self.gpu_slot[0].rebuild_decal_clusters(decals, world_min, world_max)

    def add_splat_mesh(
        mut self,
        mesh: NativeMesh,
        mat_id: Int,
        splat_weights_u24: List[UInt32] = List[UInt32](),
        build_lods: Bool = False,
    ) -> Int:
        """Registers a 4-layer splat-weighted mesh (e.g. `WeatheringAnalysis.to_splat_weights_u24()`)."""
        if self.uses_vulkan():
            var entry = self.gpu_slot[0].add_splat_mesh(mesh, mat_id, splat_weights_u24, build_lods=build_lods)
            if entry.vertex_count <= 0:
                return -1
            while len(self.cpu_meshes) <= entry.mesh_id:
                self.cpu_meshes.append(NativeMesh())
                self.cpu_mesh_materials.append(-1)
                self.cpu_mesh_live.append(False)
            self.cpu_meshes[entry.mesh_id] = mesh.copy()
            self.cpu_mesh_materials[entry.mesh_id] = mat_id
            self.cpu_mesh_live[entry.mesh_id] = entry.lod_count > 0
            return entry.mesh_id
        return self.register_mesh(mesh, mat_id, build_lods=build_lods)

    def _sync_3dgs_clouds_to_vulkan(mut self):
        if not self.uses_vulkan():
            return
        var total = 0
        for ci in range(len(self.cpu_3dgs_clouds)):
            if self.cpu_3dgs_clouds[ci].live:
                total += len(self.cpu_3dgs_clouds[ci].splats)
        if total <= 0:
            self.gpu_slot[0].clear_3dgs_splats()
            return
        var flat = List[Float32](capacity=total * GS3D_GPU_WORDS)
        for ci in range(len(self.cpu_3dgs_clouds)):
            if not self.cpu_3dgs_clouds[ci].live:
                continue
            ref sp_list = self.cpu_3dgs_clouds[ci].splats
            for si in range(len(sp_list)):
                sp_list[si].pack_into(flat, cloud_id=ci)
        self.gpu_slot[0].set_3dgs_clouds_flat(flat, total, len(self.cpu_3dgs_clouds))

    def register_3dgs_cloud(
        mut self,
        splats: List[GaussianSplat3D],
        max_sh_degree: Int = 3,
        name: String = "gaussian_splats",
    ) -> Int:
        """Register a CPU/GPU 3D Gaussian Splat cloud and return its `cloud_id` (>= 0), or -1 if empty."""
        if len(splats) == 0:
            return -1
        var cloud = CpuGaussianSplatCloud()
        cloud.splats = splats.copy()
        var bnds = compute_3dgs_bounds(cloud.splats)
        cloud.bounds_min = bnds[0]
        cloud.bounds_max = bnds[1]
        cloud.max_sh_degree = max(0, min(3, max_sh_degree))
        cloud.live = True
        cloud.name = name
        var cid = len(self.cpu_3dgs_clouds)
        self.cpu_3dgs_clouds.append(cloud^)
        self._sync_3dgs_clouds_to_vulkan()
        return cid

    def remove_3dgs_cloud(mut self, cloud_id: Int) -> Bool:
        """Release a registered 3DGS cloud by `cloud_id`."""
        if cloud_id < 0 or cloud_id >= len(self.cpu_3dgs_clouds):
            return False
        if not self.cpu_3dgs_clouds[cloud_id].live:
            return False
        self.cpu_3dgs_clouds[cloud_id].live = False
        self.cpu_3dgs_clouds[cloud_id].splats.clear()
        self._sync_3dgs_clouds_to_vulkan()
        return True

    def clear_gaussian_splats(mut self):
        self.cpu_3dgs_clouds.clear()
        if self.uses_vulkan():
            self.gpu_slot[0].clear_3dgs_splats()

    def hotswap_surface_shader_spirv(
        mut self,
        shader_id: Int,
        spv: List[UInt32],
        spv_rt: List[UInt32] = List[UInt32](),
    ) -> Bool:
        if shader_id < 0:
            return False
        if self.uses_vulkan():
            var eff_spv = spv_rt.copy() if (self.gpu_slot[0].vk.has_ray_query and len(spv_rt) > 0) else spv.copy()
            if not self.gpu_slot[0].hotswap_surface_shader_spirv(shader_id, eff_spv):
                return False
            while len(self.cpu_surface_shader_spv) <= shader_id:
                self.cpu_surface_shader_spv.append(List[UInt32]())
            self.cpu_surface_shader_spv[shader_id] = eff_spv^
            return True
        if shader_id >= len(self.cpu_surface_shaders):
            return False
        if not validate_spirv_module(spv).valid:
            return False
        self.cpu_surface_shader_spv[shader_id] = spv.copy()
        return True

    def hotswap_surface_shader_spirv(
        mut self,
        name: String,
        spv: List[UInt32],
        spv_rt: List[UInt32] = List[UInt32](),
    ) -> Bool:
        if name.byte_length() == 0:
            return False
        var any_ok = False
        for i in range(len(self.cpu_surface_shaders)):
            if self.cpu_surface_shaders[i][0] == name:
                if self.hotswap_surface_shader_spirv(i, spv, spv_rt):
                    any_ok = True
        if not any_ok and self.uses_vulkan():
            var found_id = self.gpu_slot[0].surface_shader_name_to_id.get(name)
            if found_id:
                return self.hotswap_surface_shader_spirv(found_id.value(), spv, spv_rt)
        return any_ok

    def hotswap_surface_shader(mut self, shader_id: Int, shader: SurfaceShader) -> Bool:
        if shader_id < 0:
            return False
        var spv = shader.compile_spirv(enable_ray_query=False, use_tile_list=True)
        var spv_rt = shader.compile_spirv(enable_ray_query=True, use_tile_list=True)
        return self.hotswap_surface_shader_spirv(shader_id, spv, spv_rt)

    def hotswap_surface_shader(mut self, name: String, shader: SurfaceShader) -> Bool:
        if name.byte_length() == 0:
            return False
        var spv = shader.compile_spirv(enable_ray_query=False, use_tile_list=True)
        var spv_rt = shader.compile_spirv(enable_ray_query=True, use_tile_list=True)
        return self.hotswap_surface_shader_spirv(name, spv, spv_rt)

    def surface_shader_id_for_material(self, mat_id: Int) -> Int:
        if mat_id < 0 or mat_id >= len(self.materials):
            return -1
        return self.materials[mat_id].custom_shader_id

    def try_enable_headless_vulkan(
        mut self, width: Int, height: Int, suppress_stdio: Bool = True
    ) -> Bool:
        """Lazily upgrades a Tier-0 `ScalableRenderer` (e.g. `--mcp-stdio`) to headless Tier-2 Vulkan
        when a GPU driver is available, replaying queued materials/meshes/fonts while silencing fd 1/2
        around Vulkan driver initialization."""
        if self.uses_vulkan():
            return True
        if self.vulkan_probe_attempted:
            return False
        self.vulkan_probe_attempted = True
        if env_flag("FLINT_FORCE_TIER0"):
            return False

        var target_w = max(64, min(2048, width))
        var target_h = max(64, min(2048, height))

        var saved_out: Int32 = -1
        var saved_err: Int32 = -1
        var devnull_fd: Int32 = -1
        if suppress_stdio:
            devnull_fd = Int32(open_path_fd("/dev/null", Int32(1)))
            if devnull_fd >= 0:
                saved_out = external_call["dup", Int32](Int32(1))
                saved_err = external_call["dup", Int32](Int32(2))
                if saved_out >= 0:
                    _ = external_call["dup2", Int32](devnull_fd, Int32(1))
                if saved_err >= 0:
                    _ = external_call["dup2", Int32](devnull_fd, Int32(2))

        var gpu = FlintAaaVulkanRenderer(
            width=target_w,
            height=target_h,
            tsr_scale=Float32(1.0),
            max_draws=65536,
            max_instances=16384,
            env_cube_dim=32,
        )
        var ok = gpu.active
        if ok:
            gpu.enable_vsm = True
            gpu.enable_vsm_clipmap_cascades = True
            gpu.vsm_scene_center = Vec3(0.0, 1.5, 2.0)
            gpu.vsm_ortho_half_extent = Float32(24.0)
            gpu.enable_rt_shadows = gpu.vk.has_ray_query
            gpu.enable_rt_reflections = gpu.vk.has_ray_query
            gpu.enable_rt_gi = gpu.vk.has_ray_query
            gpu.gi_rays_per_pixel = 6
            gpu.svgf_passes = 1
            gpu.display_mode = AAA_DISPLAY_AGX_REC709
            gpu.tsr_history_weight = Float32(0.0)

            for mi in range(len(self.materials)):
                _ = gpu.add_material_asset(self.materials[mi])
            gpu.free_material_ids = self.free_material_ids.copy()
            for mi in range(len(gpu.materials)):
                var is_live = mi >= len(self.cpu_material_live) or self.cpu_material_live[mi]
                if mi < len(gpu.material_live):
                    gpu.material_live[mi] = is_live
                else:
                    gpu.material_live.append(is_live)
            for g_item in self.cpu_material_glass.items():
                var mid = g_item.key
                if mid >= 0 and mid < len(gpu.materials):
                    var g = g_item.value.copy()
                    g.material_id = mid
                    gpu.queue_material_update(mid, g.surface_material(self.materials[mid].to_aaa_material()))
                    gpu.glass_materials.append(g^)
            for c_item in self.cpu_material_cel.items():
                var mid = c_item.key
                if mid >= 0 and mid < len(gpu.materials):
                    var c = c_item.value.copy()
                    c.material_id = mid
                    if c.outline_width_px > Float32(0.001):
                        var out_id = gpu._alloc_or_reuse_outline_mat(c.outline_color)
                        c.outline_material_id = (
                            out_id if (out_id >= 0 and out_id < AAA_CEL_NO_OUTLINE_MAT) else AAA_CEL_NO_OUTLINE_MAT
                        )
                    else:
                        c.outline_material_id = AAA_CEL_NO_OUTLINE_MAT
                    gpu.cel_materials.append(c^)
            while len(self.materials) < len(gpu.materials):
                self.materials.append(MaterialAsset())
            for sh_i in range(len(self.cpu_surface_shaders)):
                var sh_name = self.cpu_surface_shaders[sh_i][0]
                var sh_spv = self.cpu_surface_shader_spv[sh_i].copy()
                var sh_pipe = gpu.vk.create_aaa_compute_pipeline(gpu.pipe_layout, sh_spv)
                gpu.surface_shaders.append(AaaSurfaceShaderEntry(sh_name, sh_pipe, sh_spv^))
                var sh_params = self.cpu_surface_shader_params[sh_i].copy() if sh_i < len(self.cpu_surface_shader_params) else ShaderParamBlock()
                gpu.surface_shader_params.append(sh_params.copy())
                gpu.surface_shader_params_live.append(sh_params.used_floats > 0)
                gpu.surface_shader_wpo_pipes.append(0)
                gpu.surface_shader_alpha_pipes.append(0)
                gpu.surface_shader_wpo_shadow_pipes.append(0)
                if sh_name.byte_length() > 0:
                    gpu.surface_shader_name_to_id[sh_name] = sh_i
                var wpo_spv = self.cpu_surface_shader_wpo_spv[sh_i].copy() if sh_i < len(self.cpu_surface_shader_wpo_spv) else List[UInt32]()
                var alpha_spv = self.cpu_surface_shader_alpha_spv[sh_i].copy() if sh_i < len(self.cpu_surface_shader_alpha_spv) else List[UInt32]()
                if len(wpo_spv) > 0 or len(alpha_spv) > 0:
                    _ = gpu.register_surface_shader_aux_spirv(sh_i, wpo_spv, alpha_spv)

            for ki in range(len(self.cpu_meshes)):
                var mat_k = self.cpu_mesh_materials[ki] if ki < len(self.cpu_mesh_materials) else -1
                var is_live = (ki >= len(self.cpu_mesh_live) or self.cpu_mesh_live[ki]) and (
                    len(self.cpu_meshes[ki].positions) > 0 and len(self.cpu_meshes[ki].indices) > 0
                )
                if is_live:
                    _ = gpu.add_mesh(self.cpu_meshes[ki], mat_k, build_lods=False)
                else:
                    var dead = CookedMeshEntry()
                    dead.mesh_id = len(gpu.geom.meshes)
                    dead.material_id = mat_k
                    dead.lod_count = 0
                    gpu.geom.meshes.append(dead^)
                    gpu.geom.mesh_spans.append(GeomMeshSpan())
                    gpu.mesh_blas.append(VulkanAccelStruct())
                    gpu.skinned_mesh_flags.append(False)
                    gpu.skinned_mesh_bind_slots.append(0)
                    gpu.mesh_double_sided_flags.append(False)
                    gpu.mesh_alpha_masked_flags.append(False)
            for vi in range(len(self.cpu_vat_clips)):
                var vmat = self.cpu_vat_materials[vi] if vi < len(self.cpu_vat_materials) else 0
                _ = gpu.register_vat_crowd_clip(self.cpu_vat_clips[vi], self.cpu_vat_meshes[vi], vmat)
            for fi in range(len(self.cpu_ui_fonts)):
                if self.cpu_ui_fonts[fi].valid:
                    _ = gpu.upload_ui_font_atlas(self.cpu_ui_fonts[fi])

            if self.water_enabled:
                gpu.enable_water_plane = True
                gpu.water_level_y = self.water_level_y
                gpu.water_absorption_rgb = self.water_absorption_rgb
                gpu.water_bounds_min_xz = self.water_bounds_min_xz
                gpu.water_bounds_max_xz = self.water_bounds_max_xz
                gpu.water_wave_scale = self.water_wave_scale
                gpu.water_foam = self.water_foam
                gpu.water_foam_band = Float32(0.48)
                gpu.water_elliptical = False

            if self.hdri_active and self.cpu_hdri_image.valid:
                _ = gpu.set_hdri_environment(
                    self.cpu_hdri_image,
                    rotation_deg=self.hdri_rotation_deg,
                    intensity=self.hdri_intensity,
                    show_background=self.hdri_show_background,
                )

            if self.clouds_explicitly_set or self.cloud_coverage > Float32(0.0):
                _ = gpu.set_clouds(
                    self.cloud_coverage,
                    self.cloud_wind_velocity,
                    self.cloud_altitude_km,
                )
                gpu.cloud_wind_offset = self.cloud_wind_offset
            if self.pt_enabled:
                _ = gpu.set_path_tracer(
                    True,
                    self.pt_samples_per_pixel,
                    self.pt_max_bounces,
                    self.pt_aperture_fstop,
                    self.pt_focus_distance_m,
                    self.pt_shutter_seconds,
                )
            for fx_i in range(len(self.cpu_image_effects)):
                if self.cpu_image_effects[fx_i].enabled and len(self.cpu_image_effects[fx_i].spv) > 0:
                    _ = gpu.add_image_effect(self.cpu_image_effects[fx_i].spv)
            if self.bloom_explicitly_set:
                gpu.bloom_intensity = self.bloom_intensity
                gpu.bloom_threshold = self.bloom_threshold
            var total_3dgs = 0
            for ci in range(len(self.cpu_3dgs_clouds)):
                if self.cpu_3dgs_clouds[ci].live:
                    total_3dgs += len(self.cpu_3dgs_clouds[ci].splats)
            if total_3dgs > 0:
                var flat_3dgs = List[Float32](capacity=total_3dgs * GS3D_GPU_WORDS)
                for ci in range(len(self.cpu_3dgs_clouds)):
                    if not self.cpu_3dgs_clouds[ci].live:
                        continue
                    ref sp_list = self.cpu_3dgs_clouds[ci].splats
                    for si in range(len(sp_list)):
                        sp_list[si].pack_into(flat_3dgs, cloud_id=ci)
                gpu.set_3dgs_clouds_flat(flat_3dgs, total_3dgs, len(self.cpu_3dgs_clouds))

            self.tier = RENDER_TIER_2_AAA_VISBUFFER_RT
            self.width = gpu.output_w
            self.height = gpu.output_h
            _ = self.surface.initialize_headless(self.width, self.height)
            self.gpu_slot.append(gpu^)
        else:
            gpu.shutdown()

        if suppress_stdio:
            if saved_out >= 0:
                _ = external_call["dup2", Int32](saved_out, Int32(1))
                close_fd(Int(saved_out))
            if saved_err >= 0:
                _ = external_call["dup2", Int32](saved_err, Int32(2))
                close_fd(Int(saved_err))
            if devnull_fd >= 0:
                close_fd(Int(devnull_fd))
        return ok

    def set_water_plane(
        mut self,
        enabled: Bool,
        level_y: Float32,
        absorption_rgb: Vec3,
        min_xz: Tuple[Float32, Float32],
        max_xz: Tuple[Float32, Float32],
        wave_scale: Float32,
        foam: Float32,
    ):
        """Configures the Tier-2 refractive water pass and Tier-0 SIMD fallback water plane."""
        self.water_enabled = enabled
        self.water_level_y = level_y
        self.water_absorption_rgb = absorption_rgb
        self.water_bounds_min_xz = min_xz
        self.water_bounds_max_xz = max_xz
        self.water_wave_scale = wave_scale
        self.water_foam = foam
        if self.uses_vulkan():
            ref gpu = self.gpu_slot[0]
            gpu.enable_water_plane = enabled
            gpu.water_level_y = level_y
            gpu.water_absorption_rgb = absorption_rgb
            gpu.water_bounds_min_xz = min_xz
            gpu.water_bounds_max_xz = max_xz
            gpu.water_wave_scale = wave_scale
            gpu.water_foam = foam
            gpu.water_foam_band = Float32(0.48)
            gpu.water_elliptical = False

    def reset_sketch_resources(
        mut self,
        base_mesh_count: Int = 0,
        base_material_count: Int = 0,
        base_glass_count: Int = 0,
        base_cel_count: Int = 0,
        base_vfx_count: Int = 0,
        base_bindless_min: Int = 1,
    ):
        """Resets sketch-owned CPU & GPU meshes, materials, bindless `< 255` textures, water, and particles."""
        var m_cap = max(0, base_mesh_count)
        # Deleted sketch-owned skin slots cannot be reused after trimming the mesh table.
        for i in range(len(self.free_cpu_skin_mesh_ids) - 1, -1, -1):
            if self.free_cpu_skin_mesh_ids[i] >= m_cap:
                _ = self.free_cpu_skin_mesh_ids.pop(i)
        while len(self.cpu_meshes) > m_cap:
            _ = self.cpu_meshes.pop()
        while len(self.cpu_mesh_materials) > m_cap:
            _ = self.cpu_mesh_materials.pop()
        while len(self.cpu_mesh_live) > m_cap:
            _ = self.cpu_mesh_live.pop()
        var mat_cap = max(0, base_material_count)
        while len(self.materials) > mat_cap:
            _ = self.materials.pop()
        while len(self.cpu_material_live) > mat_cap:
            _ = self.cpu_material_live.pop()
        for i in range(len(self.free_material_ids) - 1, -1, -1):
            if self.free_material_ids[i] >= mat_cap:
                _ = self.free_material_ids.pop(i)
        if mat_cap == 0:
            self.cpu_material_glass.clear()
            self.cpu_material_cel.clear()
            self.cpu_surface_shaders.clear()
            self.cpu_surface_shader_spv.clear()
            self.cpu_surface_shader_wpo_spv.clear()
            self.cpu_surface_shader_alpha_spv.clear()
            self.cpu_surface_shader_params.clear()
            self.cpu_surface_shader_glsl.clear()
            self.cpu_surface_shader_wgsl.clear()
        else:
            var drop_g = List[Int]()
            for g_it in self.cpu_material_glass.items():
                if g_it.key >= mat_cap:
                    drop_g.append(g_it.key)
            for k in drop_g:
                _ = self.cpu_material_glass.pop(k, AaaGlassParams(0))
            var drop_c = List[Int]()
            for c_it in self.cpu_material_cel.items():
                if c_it.key >= mat_cap:
                    drop_c.append(c_it.key)
            for k in drop_c:
                _ = self.cpu_material_cel.pop(k, AaaCelParams())
            while len(self.cpu_surface_shaders) > 0:
                var last_idx = len(self.cpu_surface_shaders) - 1
                if self.cpu_surface_shaders[last_idx][1] >= mat_cap:
                    _ = self.cpu_surface_shaders.pop()
                    if last_idx < len(self.cpu_surface_shader_spv):
                        _ = self.cpu_surface_shader_spv.pop()
                    if last_idx < len(self.cpu_surface_shader_wpo_spv):
                        _ = self.cpu_surface_shader_wpo_spv.pop()
                    if last_idx < len(self.cpu_surface_shader_alpha_spv):
                        _ = self.cpu_surface_shader_alpha_spv.pop()
                    if last_idx < len(self.cpu_surface_shader_params):
                        _ = self.cpu_surface_shader_params.pop()
                    if last_idx < len(self.cpu_surface_shader_glsl):
                        _ = self.cpu_surface_shader_glsl.pop()
                    if last_idx < len(self.cpu_surface_shader_wgsl):
                        _ = self.cpu_surface_shader_wgsl.pop()
                else:
                    break
        self.xpbd_cloth_mesh_ids.clear()
        self.xpbd_rope_mesh_ids.clear()
        self.xpbd_tear_cloth_mesh_ids.clear()
        self.xpbd_tear_rope_mesh_ids.clear()
        self.xpbd_tet_mesh_ids.clear()
        self.proc_tex_cache.clear()
        self.texture_bake.clear()
        self.cpu_particles.particles.clear()
        self.cpu_3dgs_clouds.clear()
        self.gpu_terrain_synced = False
        self.hdri_active = False
        self.hdri_rotation_deg = Float32(0.0)
        self.hdri_intensity = Float32(1.0)
        self.hdri_show_background = True
        self.cpu_hdri_image = HdrImage()
        self._preserving_hdri_in_mood = False
        self.cloud_coverage = Float32(0.0)
        self.cloud_wind_velocity = Vec3(0.0, 0.0, 0.0)
        self.cloud_wind_offset = Vec3(0.0, 0.0, 0.0)
        self.cloud_altitude_km = Float32(1.8)
        self.clouds_explicitly_set = False
        self.pt_enabled = False
        self.pt_samples_per_pixel = 16
        self.pt_max_bounces = 4
        self.pt_aperture_fstop = Float32(2.8)
        self.pt_focus_distance_m = Float32(10.0)
        self.pt_shutter_seconds = Float32(0.02)
        self.cpu_image_effects.clear()
        self.bloom_intensity = Float32(0.0)
        self.bloom_threshold = Float32(1.0)
        self.bloom_explicitly_set = False
        if self.uses_vulkan():
            self.gpu_slot[0].clear_image_effects()
            self.gpu_slot[0].bloom_intensity = Float32(0.0)
            self.gpu_slot[0].bloom_threshold = Float32(1.0)
        self.set_water_plane(
            False,
            Float32(0.0),
            Vec3(0.35, 0.08, 0.04),
            (Float32(-200.0), Float32(-200.0)),
            (Float32(200.0), Float32(200.0)),
            Float32(1.0),
            Float32(0.25),
        )
        if self.uses_vulkan():
            self.gpu_slot[0].reset_for_sketch_reload(
                base_mesh_count=base_mesh_count,
                base_material_count=base_material_count,
                base_glass_count=base_glass_count,
                base_cel_count=base_cel_count,
                base_vfx_count=base_vfx_count,
                base_bindless_min=base_bindless_min,
            )

    @staticmethod
    @always_inline
    def _linear_to_argb_sky(c: Vec3) -> UInt32:
        var rx = max(Float32(0.0), c.x) if isfinite(c.x) else Float32(0.0)
        var ry = max(Float32(0.0), c.y) if isfinite(c.y) else Float32(0.0)
        var rz = max(Float32(0.0), c.z) if isfinite(c.z) else Float32(0.0)
        var tx = sqrt(rx / (Float32(1.0) + rx))
        var ty = sqrt(ry / (Float32(1.0) + ry))
        var tz = sqrt(rz / (Float32(1.0) + rz))
        var r = min(255, max(0, Int(tx * Float32(255.0) + Float32(0.5))))
        var g = min(255, max(0, Int(ty * Float32(255.0) + Float32(0.5))))
        var b = min(255, max(0, Int(tz * Float32(255.0) + Float32(0.5))))
        return pack_argb(r, g, b, 255)

    def set_hdri_environment(
        mut self,
        image: HdrImage,
        rotation_deg: Float32 = 0.0,
        intensity: Float32 = 1.0,
        show_background: Bool = True,
    ) -> Bool:
        """Configures HDRI skydome + rotated GGX IBL across Vulkan Tier 1/2 and Tier 0 SIMD."""
        if (
            not image.valid
            or image.width <= 0
            or image.height <= 0
            or len(image.pixels) < image.width * image.height
        ):
            return False
        var safe_rot = rotation_deg if isfinite(rotation_deg) else Float32(0.0)
        var safe_int = max(Float32(0.0), intensity) if isfinite(intensity) else Float32(1.0)

        var top_acc = Vec3(0.0, 0.0, 0.0)
        var bot_acc = Vec3(0.0, 0.0, 0.0)
        var dirs_xz = [Vec3(1.0, 0.0, 0.0), Vec3(-1.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0), Vec3(0.0, 0.0, -1.0)]
        for i in range(4):
            var d_top = Vec3(dirs_xz[i].x * Float32(0.5), Float32(0.866), dirs_xz[i].z * Float32(0.5)).normalized()
            var d_bot = Vec3(dirs_xz[i].x, Float32(0.08), dirs_xz[i].z).normalized()
            var ct = image.sample_equirect(d_top)
            var cb = image.sample_equirect(d_bot)
            top_acc = top_acc + Vec3(
                max(Float32(0.0), min(Float32(65504.0), ct.x)) if isfinite(ct.x) else Float32(0.0),
                max(Float32(0.0), min(Float32(65504.0), ct.y)) if isfinite(ct.y) else Float32(0.0),
                max(Float32(0.0), min(Float32(65504.0), ct.z)) if isfinite(ct.z) else Float32(0.0),
            )
            bot_acc = bot_acc + Vec3(
                max(Float32(0.0), min(Float32(65504.0), cb.x)) if isfinite(cb.x) else Float32(0.0),
                max(Float32(0.0), min(Float32(65504.0), cb.y)) if isfinite(cb.y) else Float32(0.0),
                max(Float32(0.0), min(Float32(65504.0), cb.z)) if isfinite(cb.z) else Float32(0.0),
            )
        self.hdri_sky_top_rgb = Self._linear_to_argb_sky(top_acc * (Float32(0.25) * safe_int))
        self.hdri_sky_bottom_rgb = Self._linear_to_argb_sky(bot_acc * (Float32(0.25) * safe_int))

        if self.uses_vulkan():
            if not self.gpu_slot[0].set_hdri_environment(
                image, rotation_deg=safe_rot, intensity=safe_int, show_background=show_background
            ):
                return False

        self.hdri_active = True
        self.hdri_rotation_deg = safe_rot
        self.hdri_intensity = safe_int
        self.hdri_show_background = show_background
        self.cpu_hdri_image = image.copy()
        if show_background:
            self.sky_top_rgb = self.hdri_sky_top_rgb
            self.sky_bottom_rgb = self.hdri_sky_bottom_rgb
        return True

    def clear_hdri_environment(mut self):
        """Disables HDRI skydome state and frees GPU equirectangular skydome texture."""
        self.hdri_active = False
        self.hdri_rotation_deg = Float32(0.0)
        self.hdri_intensity = Float32(1.0)
        self.hdri_show_background = True
        self.cpu_hdri_image = HdrImage()
        if self.uses_vulkan():
            self.gpu_slot[0].clear_hdri_environment()

    def set_clouds(
        mut self,
        coverage: Float32,
        wind_velocity: Vec3 = Vec3(12.0, 0.0, 4.0),
        altitude_km: Float32 = 1.8,
    ) -> Bool:
        """Configures 3D Nubis volumetric clouds across Vulkan Tier 1/2 and Tier 0 SIMD."""
        if (
            not isfinite(coverage)
            or not isfinite(altitude_km)
            or not isfinite(wind_velocity.x)
            or not isfinite(wind_velocity.y)
            or not isfinite(wind_velocity.z)
        ):
            return False
        var safe_cov = max(Float32(0.0), min(Float32(1.0), coverage))
        var safe_alt = max(Float32(0.3), min(Float32(12.0), altitude_km))
        self.clouds_explicitly_set = True
        self.cloud_coverage = safe_cov
        self.cloud_wind_velocity = wind_velocity
        self.cloud_altitude_km = safe_alt
        if self.uses_vulkan():
            _ = self.gpu_slot[0].set_clouds(safe_cov, wind_velocity, safe_alt)
            self.gpu_slot[0].cloud_wind_offset = self.cloud_wind_offset
        return True

    def set_path_tracer(
        mut self,
        enabled: Bool,
        samples_per_pixel: Int = 16,
        max_bounces: Int = 4,
        aperture_fstop: Float32 = 2.8,
        focus_distance_m: Float32 = 10.0,
        shutter_seconds: Float32 = 0.02,
    ) -> Bool:
        """Configures the offline multi-bounce Monte Carlo path tracer with thin-lens DOF & shutter."""
        if (
            samples_per_pixel <= 0
            or max_bounces <= 0
            or not isfinite(aperture_fstop)
            or aperture_fstop < Float32(0.0)
            or not isfinite(focus_distance_m)
            or focus_distance_m <= Float32(0.0)
            or not isfinite(shutter_seconds)
            or shutter_seconds < Float32(0.0)
        ):
            return False
        var safe_spp = max(1, min(4096, samples_per_pixel))
        var safe_bounces = max(1, min(16, max_bounces))
        var safe_fstop = (
            Float32(64.0)
            if aperture_fstop == Float32(0.0)
            else max(Float32(0.7), min(Float32(64.0), aperture_fstop))
        )
        var safe_focus = max(Float32(0.1), min(Float32(10000.0), focus_distance_m))
        var safe_shutter = max(Float32(0.0), min(Float32(10.0), shutter_seconds))
        self.pt_enabled = enabled
        self.pt_samples_per_pixel = safe_spp
        self.pt_max_bounces = safe_bounces
        self.pt_aperture_fstop = safe_fstop
        self.pt_focus_distance_m = safe_focus
        self.pt_shutter_seconds = safe_shutter
        if self.uses_vulkan():
            return self.gpu_slot[0].set_path_tracer(
                enabled,
                safe_spp,
                safe_bounces,
                safe_fstop,
                safe_focus,
                safe_shutter,
            )
        return True

    def set_bruneton_atmosphere(
        mut self,
        params: BrunetonAtmosphereParams,
        enable_aerial: Bool = True,
    ):
        """Updates Bruneton sky/IBL on Vulkan and computes matching Tier-0 sky gradient colors."""
        if self.uses_vulkan():
            _ = self.gpu_slot[0].set_bruneton_atmosphere(
                params, enable_aerial=enable_aerial, preserve_hdri=self._preserving_hdri_in_mood
            )
            if not (self._preserving_hdri_in_mood and self.hdri_active and self.hdri_show_background):
                self.sky_top_rgb = Self._linear_to_argb_sky(self.gpu_slot[0].sky_zenith_clear)
                self.sky_bottom_rgb = Self._linear_to_argb_sky(self.gpu_slot[0].sky_horizon_clear)
        else:
            if not (self._preserving_hdri_in_mood and self.hdri_active and self.hdri_show_background):
                var turb = max(Float32(0.2), params.turbidity)
                var sp = SotaAtmoParams(turbidity=turb)
                sp.r_bottom_km = params.r_bottom_km
                sp.r_top_km = params.r_top_km
                sp.solar_irradiance = rgb(params.solar_irradiance.x, params.solar_irradiance.y, params.solar_irradiance.z)
                var sd = params.sun_dir.normalized()
                var r_obs = sp.r_bottom_km + max(Float32(0.01), params.observer_alt_km)
                var mu_s = max(Float32(-0.999), min(Float32(0.999), sd.y))
                var t_sun = rgb_exp(optical_depth(r_obs, mu_s, ray_top_dist(r_obs, mu_s, sp.r_top_km), 8, sp) * Float32(-1.0))
                var day_f = max(Float32(0.0), min(Float32(1.0), sd.y * Float32(3.0) + Float32(0.15)))
                var z_att = RGB(Float32(1.0)) - rgb_exp(optical_depth(r_obs, Float32(1.0), ray_top_dist(r_obs, Float32(1.0), sp.r_top_km), 6, sp) * Float32(-1.0))
                var h_att = RGB(Float32(1.0)) - rgb_exp(optical_depth(r_obs, Float32(0.06), ray_top_dist(r_obs, Float32(0.06), sp.r_top_km), 6, sp) * Float32(-1.0))
                var zc = sp.solar_irradiance * t_sun * z_att * (Float32(0.35) * day_f + Float32(0.008))
                var hc = sp.solar_irradiance * t_sun * h_att * (Float32(0.55) * day_f + Float32(0.015))
                self.sky_top_rgb = Self._linear_to_argb_sky(Vec3(max(Float32(0.0), zc[0]), max(Float32(0.0), zc[1]), max(Float32(0.0), zc[2])))
                self.sky_bottom_rgb = Self._linear_to_argb_sky(Vec3(max(Float32(0.0), hc[0]), max(Float32(0.0), hc[1]), max(Float32(0.0), hc[2])))
        self.cloud_coverage = max(Float32(0.0), min(Float32(1.0), params.cloud_coverage))
        self.cloud_wind_offset = params.cloud_wind_offset
        self.cloud_wind_velocity = Vec3(0.0, 0.0, 0.0)
        self.cloud_altitude_km = Float32(1.65)
        if not self._preserving_hdri_in_mood:
            self.hdri_active = False
            self.cpu_hdri_image = HdrImage()

    def update_material_asset_deferred(mut self, mat_id: Int, mat: MaterialAsset):
        """Updates CPU `materials[mat_id]` immediately and queues a non-stalling GPU SSBO upload."""
        if mat_id < 0 or mat_id >= len(self.materials):
            return
        self.materials[mat_id] = mat.copy()
        if self.uses_vulkan():
            self.gpu_slot[0].queue_material_asset_update(mat_id, mat)

    def evaluate_material_graph[
        NodeT: SurfaceMaterialNode
    ](
        mut self,
        node: NodeT,
        mat_id: Int,
        dim: Int = 32,
        time_sec: Float32 = 0.0,
        world_y_scale: Float32 = 24.0,
    ) -> Tuple[Int, Int]:
        """Dispatches `node` (`SurfaceMaterialNode`) on `FlintAaaVulkanRenderer` against unified `24`-word `buf_materials`
        and binds the GPU-evaluated surface textures onto `mat_id`."""
        if not self.uses_vulkan() or mat_id < 0 or mat_id >= len(self.materials):
            return (-1, -1)
        var slots = self.gpu_slot[0].evaluate_material_graph_to_bindless(
            node, mat_id, dim=dim, time_sec=time_sec, world_y_scale=world_y_scale
        )
        if slots[0] >= 0 and slots[1] >= 0:
            self.materials[mat_id].set_albedo_slot(slots[0])
            self.materials[mat_id].set_orm_slot(slots[1])
        return slots

    def register_mesh(mut self, mesh: NativeMesh, mat_id: Int, build_lods: Bool = False) -> Int:
        if self.uses_vulkan():
            var entry = self.gpu_slot[0].add_mesh(mesh, mat_id, build_lods=build_lods)
            if entry.vertex_count <= 0:
                return -1
            while len(self.cpu_meshes) <= entry.mesh_id:
                self.cpu_meshes.append(NativeMesh())
                self.cpu_mesh_materials.append(-1)
                self.cpu_mesh_live.append(False)
            self.cpu_meshes[entry.mesh_id] = mesh.copy()
            self.cpu_mesh_materials[entry.mesh_id] = mat_id
            self.cpu_mesh_live[entry.mesh_id] = entry.lod_count > 0
            return entry.mesh_id
        if mesh.vertex_count() <= 0 or mesh.triangle_count() <= 0:
            return -1
        var id = len(self.cpu_meshes)
        self.cpu_meshes.append(mesh.copy())
        self.cpu_mesh_materials.append(mat_id)
        while len(self.cpu_mesh_live) < id:
            self.cpu_mesh_live.append(False)
        self.cpu_mesh_live.append(True)
        return id

    def remove_mesh(mut self, mesh_id: Int) -> Bool:
        """Unloads `mesh_id` on Tier 0 and Tier 1/2 (deferred GPU range/BLAS retirement via `AaaDeferredMeshRemovals`).
        Preserves all R2/R4 state and monotonic mesh IDs. Returns False if unknown, already removed, or skinned."""
        if mesh_id < 0 or mesh_id >= len(self.cpu_meshes):
            return False
        if mesh_id < len(self.cpu_mesh_live) and not self.cpu_mesh_live[mesh_id]:
            return False
        if mesh_id in self.cpu_skin_bind_positions:
            return False
        if self.uses_vulkan():
            if not self.gpu_slot[0].remove_mesh(mesh_id):
                return False
        while len(self.cpu_mesh_live) <= mesh_id:
            self.cpu_mesh_live.append(False)
        self.cpu_mesh_live[mesh_id] = False
        self.cpu_meshes[mesh_id] = NativeMesh()
        if mesh_id < len(self.cpu_mesh_materials):
            self.cpu_mesh_materials[mesh_id] = -1
        return True

    def evict_bindless_texture_slot(mut self, slot: Int) -> Bool:
        """Tier-safe bindless texture eviction: rebinds to fallback white, defers VkImage destroy across
        in-flight frames, zeroes `bindless_slot_generations[slot]` (invalidating `proc_tex_cache`), and returns slot to free list."""
        if not self.uses_vulkan():
            return False
        ref gpu = self.gpu_slot[0]
        if (
            slot < 0
            or slot >= len(gpu.bindless_images)
            or slot == gpu.fallback_white_slot
            or slot == gpu.ui_font_atlas_slot
            or gpu.bindless_images[slot].image == 0
        ):
            return False
        gpu.evict_bindless_texture_slot(slot)
        return True

    def register_cooked_mesh_asset(mut self, geom: AaaGeometryPool, mat_id: Int = -1) -> Int:
        """Uploads a cooked `AaaGeometryPool` (reconstructed `NativeMesh`) into Tier 0/1/2."""
        if len(geom.meshes) == 0:
            return -1
        ref gm = geom.meshes[0]
        var vc = gm.vertex_count
        if vc <= 0 or (gm.first_vertex + vc) * AAA_VERTEX_WORDS > len(geom.vertex_words):
            return -1
        var nm = NativeMesh()
        nm.positions.reserve(vc * 3)
        nm.normals.reserve(vc * 3)
        nm.texcoords.reserve(vc * 2)
        for vi in range(vc):
            var base_w = (gm.first_vertex + vi) * AAA_VERTEX_WORDS
            nm.positions.append(bitcast[DType.float32](geom.vertex_words[base_w + 0]))
            nm.positions.append(bitcast[DType.float32](geom.vertex_words[base_w + 1]))
            nm.positions.append(bitcast[DType.float32](geom.vertex_words[base_w + 2]))
            nm.normals.append(bitcast[DType.float32](geom.vertex_words[base_w + 3]))
            nm.normals.append(bitcast[DType.float32](geom.vertex_words[base_w + 4]))
            nm.normals.append(bitcast[DType.float32](geom.vertex_words[base_w + 5]))
            nm.texcoords.append(bitcast[DType.float32](geom.vertex_words[base_w + 9]))
            nm.texcoords.append(bitcast[DType.float32](geom.vertex_words[base_w + 10]))
        var n_idx = gm.triangle_count * 3
        if gm.first_index + n_idx <= len(geom.index_words):
            nm.indices.reserve(n_idx)
            for ii in range(n_idx):
                var g_v = Int(geom.index_words[gm.first_index + ii]) - gm.first_vertex
                if g_v >= 0 and g_v < vc:
                    nm.indices.append(g_v)
        var eff_mat = mat_id
        if eff_mat < 0:
            eff_mat = self.register_material(material_asset_from_native_mesh(NativeMesh()))
        return self.register_mesh(nm, eff_mat, build_lods=False)

    def build_native_mesh_material(
        mut self,
        m: NativeMesh,
        model: NativeModel = NativeModel(),
        max_tex_dim: Int = 2048,
    ) -> MaterialAsset:
        """Builds a `MaterialAsset` from `NativeMesh`, uploading embedded GLB textures on Vulkan tiers."""
        var ma = material_asset_from_native_mesh(m)
        if not self.uses_vulkan() and not self.texture_bake.enabled:
            return ma^
        var n_tex = len(model.textures)
        if n_tex <= 0:
            return ma^
        var cap_dim = max(16, max_tex_dim)
        if m.texture >= 0 and m.texture < n_tex:
            ref tx = model.textures[m.texture]
            if tx.has_gpu_mips() and not self.texture_bake.enabled:
                var alb_slot = self.upload_gpu_mip_chain(tx, srgb=True)
                if alb_slot >= 0:
                    ma.set_albedo_slot(alb_slot)
            elif tx.width > 0 and tx.height > 0 and len(tx.pixels) >= tx.width * tx.height:
                var cur_px = tx.pixels.copy()
                var cw = tx.width
                var ch = tx.height
                while (cw > cap_dim or ch > cap_dim) and cw >= 8 and ch >= 8:
                    var ds = downsample_argb_2x(cur_px, cw, ch)
                    cur_px = ds[0].copy()
                    cw = ds[1]
                    ch = ds[2]
                var alb_slot = self.upload_bc7_texture(cur_px, cw, ch, srgb=True, generate_mips=True)
                if alb_slot >= 0:
                    ma.set_albedo_slot(alb_slot)
        if m.normal_orm_texture >= 0 and m.normal_orm_texture < n_tex:
            ref ntx = model.textures[m.normal_orm_texture]
            if ntx.has_gpu_mips() and not self.texture_bake.enabled:
                var nrm_slot = self.upload_gpu_mip_chain(ntx, srgb=False)
                if nrm_slot >= 0:
                    ma.set_normal_slot(nrm_slot)
            elif ntx.width > 0 and ntx.height > 0 and len(ntx.pixels) >= ntx.width * ntx.height:
                var cur_np = ntx.pixels.copy()
                var nw = ntx.width
                var nh = ntx.height
                while (nw > cap_dim or nh > cap_dim) and nw >= 8 and nh >= 8:
                    var ds = downsample_argb_2x(cur_np, nw, nh)
                    cur_np = ds[0].copy()
                    nw = ds[1]
                    nh = ds[2]
                var nrm_slot: Int
                if self.texture_bake.enabled:
                    nrm_slot = self.texture_bake.add(cur_np, nw, nh)
                else:
                    var n_vecs = List[Vec3](capacity=nw * nh)
                    for p in cur_np:
                        var nx = (Float32((p >> 16) & 0xFF) / Float32(255.0)) * Float32(2.0) - Float32(1.0)
                        var ny = (Float32((p >> 8) & 0xFF) / Float32(255.0)) * Float32(2.0) - Float32(1.0)
                        var nz = (Float32(p & 0xFF) / Float32(255.0)) * Float32(2.0) - Float32(1.0)
                        n_vecs.append(Vec3(nx, ny, max(Float32(0.05), nz)).normalized())
                    nrm_slot = self.upload_bc5_normal_texture(n_vecs, nw, nh, generate_mips=True)
                if nrm_slot >= 0:
                    ma.set_normal_slot(nrm_slot)
        if m.orm_texture >= 0 and m.orm_texture < n_tex:
            ref otx = model.textures[m.orm_texture]
            if otx.has_gpu_mips() and not self.texture_bake.enabled:
                var orm_slot = self.upload_gpu_mip_chain(otx, srgb=False)
                if orm_slot >= 0:
                    ma.set_orm_slot(orm_slot)
            elif otx.width > 0 and otx.height > 0 and len(otx.pixels) >= otx.width * otx.height:
                var cur_op = otx.pixels.copy()
                var ow = otx.width
                var oh = otx.height
                while (ow > cap_dim or oh > cap_dim) and ow >= 8 and oh >= 8:
                    var ds = downsample_argb_2x(cur_op, ow, oh)
                    cur_op = ds[0].copy()
                    ow = ds[1]
                    oh = ds[2]
                var has_sep_occ = (
                    m.occlusion_texture >= 0
                    and m.occlusion_texture < n_tex
                    and m.occlusion_texture != m.orm_texture
                    and model.textures[m.occlusion_texture].width > 0
                    and model.textures[m.occlusion_texture].height > 0
                    and len(model.textures[m.occlusion_texture].pixels)
                    >= model.textures[m.occlusion_texture].width * model.textures[m.occlusion_texture].height
                )
                var orm_px = List[UInt32](capacity=ow * oh)
                if has_sep_occ:
                    ref octx = model.textures[m.occlusion_texture]
                    for py in range(oh):
                        var sy = min(octx.height - 1, (py * octx.height) // oh)
                        for px in range(ow):
                            var p = cur_op[py * ow + px]
                            var sx = min(octx.width - 1, (px * octx.width) // ow)
                            var r_ao = Float32((octx.pixels[sy * octx.width + sx] >> 16) & 0xFF)
                            var scaled_ao = UInt32(
                                max(
                                    0,
                                    min(
                                        255,
                                        Int(
                                            Float32(255.0) * (Float32(1.0) - m.occlusion_strength)
                                            + r_ao * m.occlusion_strength
                                            + Float32(0.5)
                                        ),
                                    ),
                                )
                            )
                            orm_px.append(UInt32(0xFF000000) | (scaled_ao << 16) | (p & 0x0000FFFF))
                else:
                    for p in cur_op:
                        var r_ao = (p >> 16) & 0xFF
                        var use_ao: UInt32
                        if m.occlusion_texture == m.orm_texture:
                            use_ao = UInt32(
                                max(
                                    0,
                                    min(
                                        255,
                                        Int(
                                            Float32(255.0) * (Float32(1.0) - m.occlusion_strength)
                                            + Float32(r_ao) * m.occlusion_strength
                                            + Float32(0.5)
                                        ),
                                    ),
                                )
                            )
                        else:
                            use_ao = UInt32(255) if r_ao == 0 else r_ao
                        orm_px.append(UInt32(0xFF000000) | (use_ao << 16) | (p & 0x0000FFFF))
                var orm_slot = self.upload_bc7_texture(orm_px, ow, oh, srgb=False, generate_mips=True)
                if orm_slot >= 0:
                    ma.set_orm_slot(orm_slot)
        elif m.occlusion_texture >= 0 and m.occlusion_texture < n_tex:
            ref octx = model.textures[m.occlusion_texture]
            if octx.width > 0 and octx.height > 0 and len(octx.pixels) >= octx.width * octx.height:
                var cur_op = octx.pixels.copy()
                var ow = octx.width
                var oh = octx.height
                while (ow > cap_dim or oh > cap_dim) and ow >= 8 and oh >= 8:
                    var ds = downsample_argb_2x(cur_op, ow, oh)
                    cur_op = ds[0].copy()
                    ow = ds[1]
                    oh = ds[2]
                var rough_u8 = UInt32(max(12, min(255, Int(m.roughness * Float32(255.0) + Float32(0.5)))))
                var metal_u8 = UInt32(max(0, min(255, Int(m.metallic * Float32(255.0) + Float32(0.5)))))
                var orm_px = List[UInt32](capacity=ow * oh)
                for p in cur_op:
                    var r_ao = Float32((p >> 16) & 0xFF)
                    var scaled_ao = UInt32(
                        max(
                            0,
                            min(
                                255,
                                Int(
                                    Float32(255.0) * (Float32(1.0) - m.occlusion_strength)
                                    + r_ao * m.occlusion_strength
                                    + Float32(0.5)
                                ),
                            ),
                        )
                    )
                    orm_px.append(UInt32(0xFF000000) | (scaled_ao << 16) | (rough_u8 << 8) | metal_u8)
                var orm_slot = self.upload_bc7_texture(orm_px, ow, oh, srgb=False, generate_mips=True)
                if orm_slot >= 0:
                    ma.set_orm_slot(orm_slot)
        if m.emissive_texture >= 0 and m.emissive_texture < n_tex:
            ref etx = model.textures[m.emissive_texture]
            if etx.has_gpu_mips() and not self.texture_bake.enabled:
                var emi_slot = self.upload_gpu_mip_chain(etx, srgb=True)
                if emi_slot >= 0:
                    ma.set_emissive_slot(emi_slot)
            elif etx.width > 0 and etx.height > 0 and len(etx.pixels) >= etx.width * etx.height:
                var cur_ep = etx.pixels.copy()
                var ew = etx.width
                var eh = etx.height
                while (ew > cap_dim or eh > cap_dim) and ew >= 8 and eh >= 8:
                    var ds = downsample_argb_2x(cur_ep, ew, eh)
                    cur_ep = ds[0].copy()
                    ew = ds[1]
                    eh = ds[2]
                var emi_slot = self.upload_bc7_texture(cur_ep, ew, eh, srgb=True, generate_mips=True)
                if emi_slot >= 0:
                    ma.set_emissive_slot(emi_slot)
        return ma^

    def upload_native_model(
        mut self,
        model: NativeModel,
        build_lods: Bool = True,
        max_tex_dim: Int = 2048,
        upload_skinned: Bool = False,
    ) -> AaaUploadedModel:
        """Uploads a `NativeModel` across Tier 0 CPU and Tier 1/2 Vulkan, keeping `materials` & `cpu_meshes` aligned."""
        if len(model.meshes) == 0:
            return AaaUploadedModel()
        if self.uses_vulkan():
            var out = self.gpu_slot[0].upload_native_model(
                model, build_lods=build_lods, max_tex_dim=max_tex_dim, upload_skinned=upload_skinned
            )
            for mi in range(len(out.material_ids)):
                var mat_id = out.material_ids[mi]
                if mat_id >= 0:
                    while len(self.materials) <= mat_id:
                        self.materials.append(MaterialAsset())
                        self.cpu_material_live.append(False)
                    if mi < len(model.meshes):
                        var ma = material_asset_from_native_mesh(model.meshes[mi])
                        if mat_id < len(self.gpu_slot[0].materials):
                            ref gm = self.gpu_slot[0].materials[mat_id]
                            ma.set_albedo_slot(gm.albedo_tex)
                            ma.set_normal_slot(gm.normal_tex)
                            ma.set_orm_slot(gm.orm_tex)
                            ma.set_detail_normal_slot(gm.detail_normal_tex)
                        if (
                            model.meshes[mi].emissive_texture >= 0
                            and model.meshes[mi].emissive_texture < len(out.emissive_bindless_slots)
                        ):
                            ma.set_emissive_slot(out.emissive_bindless_slots[model.meshes[mi].emissive_texture])
                        self.materials[mat_id] = ma^
                    self.cpu_material_live[mat_id] = True
            for mi in range(len(out.mesh_entries)):
                var mesh_id = out.mesh_entries[mi].mesh_id
                var mat_id = out.material_ids[mi] if mi < len(out.material_ids) else -1
                if mesh_id >= 0:
                    while len(self.cpu_meshes) <= mesh_id:
                        self.cpu_meshes.append(NativeMesh())
                        self.cpu_mesh_materials.append(-1)
                        self.cpu_mesh_live.append(False)
                    if mi < len(model.meshes):
                        self.cpu_meshes[mesh_id] = model.meshes[mi].copy()
                        self.cpu_mesh_materials[mesh_id] = mat_id
                        self.cpu_mesh_live[mesh_id] = out.mesh_entries[mi].lod_count > 0
            for si in range(len(out.skinned_entries)):
                var sm_id = out.skinned_entries[si].mesh_entry.mesh_id
                if sm_id >= 0 and sm_id < len(self.cpu_meshes):
                    self.cpu_skin_bind_positions[sm_id] = self.cpu_meshes[sm_id].positions.copy()
            return out^

        var out = AaaUploadedModel()
        for mi in range(len(model.meshes)):
            ref m = model.meshes[mi]
            var ma = self.build_native_mesh_material(m, model, max_tex_dim)
            var mat_id = self.register_material(ma)
            out.material_ids.append(mat_id)

            var mesh_id = self.register_mesh(m, mat_id, build_lods=build_lods)
            var entry = CookedMeshEntry()
            entry.mesh_id = mesh_id
            entry.material_id = mat_id
            entry.vertex_count = m.vertex_count()
            entry.triangle_count = m.triangle_count()
            entry.bounds_center = m.bounds_center
            entry.bounds_radius = m.bounds_radius
            out.mesh_entries.append(entry.copy())

            var mv_cnt = m.vertex_count()
            if upload_skinned and mv_cnt > 0 and len(m.joints) >= mv_cnt * 4 and len(m.weights) >= mv_cnt * 4:
                var b_cnt = 64
                if m.skin >= 0 and m.skin < len(model.skins) and len(model.skins[m.skin].joints) > 0:
                    b_cnt = len(model.skins[m.skin].joints)
                self.cpu_skin_bind_positions[mesh_id] = m.positions.copy()
                var sk_entry = AaaSkinnedMeshEntry()
                sk_entry.mesh_entry = entry^
                sk_entry.vertex_count = mv_cnt
                sk_entry.bone_count = b_cnt
                out.skinned_entries.append(sk_entry^)
        return out^

    def add_morph_mesh(mut self, mesh: NativeMesh, mat_id: Int) -> AaaSkinnedMeshEntry:
        """A node without a skin uses an identity palette, even when another node rigs this mesh."""
        if len(mesh.joints) == 0 and len(mesh.weights) == 0:
            return self.add_skinned_mesh(mesh, mat_id, 1)
        var plain = mesh.copy()
        plain.joints.clear()
        plain.weights.clear()
        return self.add_skinned_mesh(plain, mat_id, 1)

    def add_skinned_mesh(
        mut self, mesh: NativeMesh, mat_id: Int, bone_count: Int = 64
    ) -> AaaSkinnedMeshEntry:
        """Allocates an independent skinned mesh entry (and bone palette) across Tier 0/1/2."""
        if self.uses_vulkan():
            var empty_jp = List[UInt32]()
            var empty_jw = List[Vec3]()
            var sk = self.gpu_slot[0].add_skinned_mesh(mesh, empty_jp, empty_jw, mat_id, bone_count=bone_count)
            var mid = sk.mesh_entry.mesh_id
            if mid >= 0:
                while len(self.cpu_meshes) <= mid:
                    self.cpu_meshes.append(NativeMesh())
                    self.cpu_mesh_materials.append(-1)
                    self.cpu_mesh_live.append(False)
                self.cpu_meshes[mid] = mesh.copy()
                self.cpu_mesh_materials[mid] = mat_id
                self.cpu_mesh_live[mid] = sk.mesh_entry.lod_count > 0
                self.cpu_skin_bind_positions[mid] = mesh.positions.copy()
            return sk^

        var mid: Int
        if len(self.free_cpu_skin_mesh_ids) > 0:
            mid = self.free_cpu_skin_mesh_ids.pop()
            self.cpu_meshes[mid] = mesh.copy()
            self.cpu_mesh_materials[mid] = mat_id
            while len(self.cpu_mesh_live) <= mid:
                self.cpu_mesh_live.append(False)
            self.cpu_mesh_live[mid] = True
        else:
            mid = self.register_mesh(mesh, mat_id, build_lods=False)
        self.cpu_skin_bind_positions[mid] = mesh.positions.copy()
        var entry = CookedMeshEntry()
        entry.mesh_id = mid
        entry.material_id = mat_id
        entry.vertex_count = mesh.vertex_count()
        entry.triangle_count = mesh.triangle_count()
        entry.bounds_center = mesh.bounds_center
        entry.bounds_radius = mesh.bounds_radius
        var sk_entry = AaaSkinnedMeshEntry()
        sk_entry.mesh_entry = entry^
        sk_entry.vertex_count = mesh.vertex_count()
        sk_entry.bone_count = bone_count
        return sk_entry^

    def remove_skinned_mesh(mut self, entry: AaaSkinnedMeshEntry):
        var mid = entry.mesh_entry.mesh_id
        if mid < 0 or mid not in self.cpu_skin_bind_positions:
            return
        if self.uses_vulkan():
            _ = self.gpu_slot[0].remove_skinned_mesh(entry)
        else:
            self.free_cpu_skin_mesh_ids.append(mid)
        _ = self.cpu_skin_bind_positions.pop(mid, List[Float32]())
        if mid < len(self.cpu_mesh_live):
            self.cpu_mesh_live[mid] = False
        self.cpu_meshes[mid] = NativeMesh()
        self.cpu_mesh_materials[mid] = -1

    def update_skinned_mesh_bones(
        mut self,
        skin_entry: AaaSkinnedMeshEntry,
        cur_bones: List[DualQuat],
        prev_bones: List[DualQuat],
        defer_to_frame: Bool = True,
        morph_weights: List[Float32] = List[Float32](),
        prev_morph_weights: List[Float32] = List[Float32](),
    ):
        """Updates DualQuat bone palettes on GPU (Tier 1/2) and CPU (Tier 0)."""
        if self.uses_vulkan():
            if len(morph_weights) > 0:
                self.gpu_slot[0].update_skinned_mesh_morphs(skin_entry, morph_weights, prev_morph_weights)
            _ = self.gpu_slot[0].update_skinned_mesh_bones(
                skin_entry, cur_bones, prev_bones, invalidate_vsm=False, defer_to_frame=defer_to_frame
            )
            return
        var mid = skin_entry.mesh_entry.mesh_id
        if mid < 0 or mid >= len(self.cpu_meshes) or len(cur_bones) == 0:
            return
        var bind_opt = self.cpu_skin_bind_positions.get(mid)
        if not bind_opt:
            return
        ref bind_pos = bind_opt.value()
        ref m = self.cpu_meshes[mid]
        var vc = len(bind_pos) // 3
        if len(m.positions) < vc * 3:
            return
        var rigged = len(m.joints) >= vc * 4 and len(m.weights) >= vc * 4
        var nb = len(cur_bones)
        for vi in range(vc):
            var p = Vec3(bind_pos[vi * 3], bind_pos[vi * 3 + 1], bind_pos[vi * 3 + 2])
            var targets = min(len(morph_weights), min(m.morph_count, len(m.morph_positions) // (vc * 3)))
            for j in range(targets):
                var offset = (j * vc + vi) * 3
                p = p + Vec3(m.morph_positions[offset], m.morph_positions[offset+1], m.morph_positions[offset+2]) * morph_weights[j]
            if not rigged:
                m.positions[vi * 3] = p.x
                m.positions[vi * 3 + 1] = p.y
                m.positions[vi * 3 + 2] = p.z
                continue
            var out_p = Vec3()
            var w_sum = Float32(0.0)
            for k in range(4):
                var w = m.weights[vi * 4 + k]
                var ji = Int(m.joints[vi * 4 + k])
                if w > Float32(0.0) and ji >= 0 and ji < nb:
                    out_p = out_p + cur_bones[ji].transform_point(p) * w
                    w_sum += w
            if w_sum > Float32(1.0e-5):
                var inv_w = Float32(1.0) / w_sum
                m.positions[vi * 3 + 0] = out_p.x * inv_w
                m.positions[vi * 3 + 1] = out_p.y * inv_w
                m.positions[vi * 3 + 2] = out_p.z * inv_w

    def register_vat_crowd_clip(
        mut self,
        clip: BakedVatCrowdClip,
        template_mesh: NativeMesh,
        mat_id: Int = 0,
        max_phase_slots: Int = 8,
    ) -> Int:
        var id = len(self.cpu_vat_clips)
        if self.uses_vulkan():
            var gpu_id = self.gpu_slot[0].register_vat_crowd_clip(clip, template_mesh, mat_id, max_phase_slots=max_phase_slots)
            if gpu_id < 0:
                return -1
            while len(self.cpu_vat_clips) < gpu_id:
                self.cpu_vat_clips.append(BakedVatCrowdClip(clip.desc))
                self.cpu_vat_meshes.append(NativeMesh())
                self.cpu_vat_materials.append(0)
            id = gpu_id
        self.cpu_vat_clips.append(clip.copy())
        self.cpu_vat_meshes.append(template_mesh.copy())
        self.cpu_vat_materials.append(mat_id)
        return id

    def set_terrain_clipmap(
        mut self,
        desc: TerrainClipmapDesc,
        material_id: Int = -1,
        heights: List[Float32] = List[Float32](),
        height_w: Int = 0,
        height_h: Int = 0,
    ) -> TerrainClipmapDesc:
        """Uploads optional `heights` heightmap (`RGBA16F`) and activates `TerrainClipmapDesc` on GPU/Tier-0."""
        var final_desc = desc.copy()
        if len(heights) > 0 and height_w > 0 and height_h > 0:
            self.cpu_terrain_heights = heights.copy()
            self.cpu_terrain_hm_w = height_w
            self.cpu_terrain_hm_h = height_h
            if self.uses_vulkan():
                var slot = self.gpu_slot[0].upload_terrain_heightmap_rgba16f(heights, height_w, height_h)
                if slot >= 0:
                    final_desc.heightmap_slot = UInt16(slot)
        self.gpu_terrain_desc = final_desc.copy()
        self.gpu_terrain_mat_id = material_id
        if self.uses_vulkan():
            self.gpu_slot[0].set_terrain_clipmap(final_desc, material_id)
            self.gpu_terrain_synced = True
        return final_desc.copy()

    def clear_terrain_clipmap(mut self):
        self.gpu_terrain_synced = False
        if self.uses_vulkan():
            self.gpu_slot[0].clear_terrain_clipmap()

    def _material_color_argb(self, mat_id: Int) -> UInt32:
        if mat_id >= 0 and mat_id < len(self.materials):
            ref m = self.materials[mat_id]
            var ex = Float32(0.0) if isnan(m.emissive.x) else max(Float32(0.0), m.emissive.x)
            var ey = Float32(0.0) if isnan(m.emissive.y) else max(Float32(0.0), m.emissive.y)
            var ez = Float32(0.0) if isnan(m.emissive.z) else max(Float32(0.0), m.emissive.z)
            var cx = Float32(0.0) if isnan(m.base_color.x) else max(Float32(0.0), min(Float32(1.0), m.base_color.x + ex))
            var cy = Float32(0.0) if isnan(m.base_color.y) else max(Float32(0.0), min(Float32(1.0), m.base_color.y + ey))
            var cz = Float32(0.0) if isnan(m.base_color.z) else max(Float32(0.0), min(Float32(1.0), m.base_color.z + ez))
            var r = Int(sqrt(cx) * Float32(255.0) + Float32(0.5))
            var g = Int(sqrt(cy) * Float32(255.0) + Float32(0.5))
            var b = Int(sqrt(cz) * Float32(255.0) + Float32(0.5))
            return pack_argb(r, g, b, 255)
        return 0xFFCCCCCC

    @staticmethod
    @always_inline
    def _modulate_env_argb(col: UInt32, sun_radiance: Vec3, exposure: Float32) -> UInt32:
        var exp_s = max(Float32(0.02), min(Float32(4.0), exposure)) if isfinite(exposure) else Float32(1.0)
        var rx = max(Float32(0.02), min(Float32(4.0), sun_radiance.x * Float32(1.0 / 3.2) * exp_s)) if isfinite(sun_radiance.x) else exp_s
        var ry = max(Float32(0.02), min(Float32(4.0), sun_radiance.y * Float32(1.0 / 3.0) * exp_s)) if isfinite(sun_radiance.y) else exp_s
        var rz = max(Float32(0.02), min(Float32(4.0), sun_radiance.z * Float32(1.0 / 2.75) * exp_s)) if isfinite(sun_radiance.z) else exp_s
        if rx == Float32(1.0) and ry == Float32(1.0) and rz == Float32(1.0):
            return col
        var r = min(255, max(0, Int(Float32((col >> 16) & 0xFF) * rx)))
        var g = min(255, max(0, Int(Float32((col >> 8) & 0xFF) * ry)))
        var b = min(255, max(0, Int(Float32(col & 0xFF) * rz)))
        return pack_argb(r, g, b, Int((col >> 24) & 0xFF))

    @staticmethod
    @always_inline
    def _apply_cluster_lights_tier0(
        base_argb: UInt32,
        centroid: Vec3,
        normal: Vec3,
        lights: List[AaaClusterLight],
        exposure: Float32,
    ) -> UInt32:
        if len(lights) == 0:
            return base_argb
        if not (isfinite(centroid.x) and isfinite(centroid.y) and isfinite(centroid.z)):
            return base_argb
        var lr = Float32(1.0)
        var lg = Float32(1.0)
        var lb = Float32(1.0)
        var exp_s = max(Float32(0.05), min(Float32(4.0), exposure)) if isfinite(exposure) else Float32(1.0)
        var inv_pi = Float32(1.0 / 3.14159265)
        var n = Vec3(0.0, 1.0, 0.0)
        if isfinite(normal.x) and isfinite(normal.y) and isfinite(normal.z):
            var max_n = max(abs(normal.x), max(abs(normal.y), abs(normal.z)))
            if max_n > Float32(1e-20):
                var n_scaled = normal * (Float32(1.0) / max_n)
                var n_l2 = n_scaled.length_squared()
                if isfinite(n_l2) and n_l2 > Float32(1e-12):
                    var n_norm = n_scaled * (Float32(1.0) / sqrt(n_l2))
                    if isfinite(n_norm.x) and isfinite(n_norm.y) and isfinite(n_norm.z):
                        n = n_norm
        var any_contrib = False
        var applied = 0
        for li in range(len(lights)):
            ref l = lights[li]
            if not (isfinite(l.position.x) and isfinite(l.position.y) and isfinite(l.position.z)):
                continue
            if not isfinite(l.radius) or l.radius <= Float32(0.0):
                continue
            var delta = l.position - centroid
            if not (isfinite(delta.x) and isfinite(delta.y) and isfinite(delta.z)):
                continue
            var d2 = delta.length_squared()
            var r2 = l.radius * l.radius
            if not isfinite(d2) or d2 >= r2:
                continue
            var dist = sqrt(max(Float32(1e-4), d2))
            var dir = delta * (Float32(1.0) / dist)
            var ndotl = abs(n.dot(dir))
            if not isfinite(ndotl) or ndotl <= Float32(0.0):
                continue
            var q = (d2 / r2) if isfinite(r2) else Float32(0.0)
            var q2 = max(Float32(0.0), Float32(1.0) - q * q)
            var atten = (q2 * q2) / (d2 + Float32(0.25))
            if not isfinite(atten) or atten <= Float32(0.0):
                continue
            if l.kind == AAA_LIGHT_SPOT:
                if (
                    not isfinite(l.axis_u.x)
                    or not isfinite(l.axis_u.y)
                    or not isfinite(l.axis_u.z)
                    or not isfinite(l.param0)
                    or not isfinite(l.param1)
                ):
                    continue
                var max_a = max(abs(l.axis_u.x), max(abs(l.axis_u.y), abs(l.axis_u.z)))
                if max_a <= Float32(1e-20):
                    continue
                var ax_scaled = l.axis_u * (Float32(1.0) / max_a)
                var ax_l2 = ax_scaled.length_squared()
                if not isfinite(ax_l2) or ax_l2 <= Float32(1e-12):
                    continue
                var ax = ax_scaled * (Float32(1.0) / sqrt(ax_l2))
                if not (isfinite(ax.x) and isfinite(ax.y) and isfinite(ax.z)):
                    continue
                var cos_a = (-dir).dot(ax)
                var spot_w = max(Float32(0.0), min(Float32(1.0), (cos_a - l.param0) * max(Float32(0.01), l.param1)))
                if not isfinite(spot_w) or spot_w <= Float32(0.0):
                    continue
                atten *= spot_w * spot_w
            var rx_add = max(Float32(0.0), l.radiance.x) if isfinite(l.radiance.x) else Float32(0.0)
            var ry_add = max(Float32(0.0), l.radiance.y) if isfinite(l.radiance.y) else Float32(0.0)
            var rz_add = max(Float32(0.0), l.radiance.z) if isfinite(l.radiance.z) else Float32(0.0)
            var gain = ndotl * atten * exp_s * inv_pi
            if not isfinite(gain) or gain <= Float32(0.0):
                continue
            var dr = rx_add * gain
            var dg = ry_add * gain
            var db = rz_add * gain
            var has_r = isfinite(dr) and dr > Float32(0.0)
            var has_g = isfinite(dg) and dg > Float32(0.0)
            var has_b = isfinite(db) and db > Float32(0.0)
            if not (has_r or has_g or has_b):
                continue
            if has_r:
                var nr = lr + dr
                lr = nr if isfinite(nr) else Float32(3.4e38)
            if has_g:
                var ng = lg + dg
                lg = ng if isfinite(ng) else Float32(3.4e38)
            if has_b:
                var nb = lb + db
                lb = nb if isfinite(nb) else Float32(3.4e38)
            any_contrib = True
            applied += 1
            if applied >= 16:
                break
        if not any_contrib:
            return base_argb
        var sr = Float32((base_argb >> 16) & 0xFF) * Float32(1.0 / 255.0)
        var sg = Float32((base_argb >> 8) & 0xFF) * Float32(1.0 / 255.0)
        var sb = Float32(base_argb & 0xFF) * Float32(1.0 / 255.0)
        var vr = (sr * sr) * lr
        var vg = (sg * sg) * lg
        var vb = (sb * sb) * lb
        if not isfinite(vr):
            vr = Float32(3.4e38)
        if not isfinite(vg):
            vg = Float32(3.4e38)
        if not isfinite(vb):
            vb = Float32(3.4e38)
        var max_v = max(vr, max(vg, vb))
        if max_v > Float32(1.0):
            var s = Float32(1.0) / max_v
            vr *= s
            vg *= s
            vb *= s
        var cr = min(255, max(0, Int(sqrt(max(Float32(0.0), vr)) * Float32(255.0) + Float32(0.5))))
        var cg = min(255, max(0, Int(sqrt(max(Float32(0.0), vg)) * Float32(255.0) + Float32(0.5))))
        var cb = min(255, max(0, Int(sqrt(max(Float32(0.0), vb)) * Float32(255.0) + Float32(0.5))))
        return pack_argb(cr, cg, cb, Int((base_argb >> 24) & 0xFF))

    def _draw_tier0_mesh(mut self, world: RenderWorld, cam: Camera3D, mesh_id: Int, matrix: Mat4, material_id: Int):
        if mesh_id < 0 or mesh_id >= len(self.cpu_meshes):
            return
        ref m = self.cpu_meshes[mesh_id]
        var mat_idx = material_id if material_id >= 0 else self.cpu_mesh_materials[mesh_id]
        var col = Self._modulate_env_argb(self._material_color_argb(mat_idx), world.sun_radiance, world.camera.exposure)
        var n_tris = len(m.indices) // 3
        var n_verts = len(m.positions) // 3
        for t in range(n_tris):
            var i0 = m.indices[t * 3 + 0]
            var i1 = m.indices[t * 3 + 1]
            var i2 = m.indices[t * 3 + 2]
            if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= n_verts or i1 >= n_verts or i2 >= n_verts:
                continue
            var p0 = matrix.transform_point(
                Vec3(m.positions[i0 * 3 + 0], m.positions[i0 * 3 + 1], m.positions[i0 * 3 + 2])
            )
            var p1 = matrix.transform_point(
                Vec3(m.positions[i1 * 3 + 0], m.positions[i1 * 3 + 1], m.positions[i1 * 3 + 2])
            )
            var p2 = matrix.transform_point(
                Vec3(m.positions[i2 * 3 + 0], m.positions[i2 * 3 + 1], m.positions[i2 * 3 + 2])
            )
            var tri_col = col
            if world.cluster_lights:
                var cen = (p0 + p1 + p2) * Float32(1.0 / 3.0)
                var fnrm = (p1 - p0).cross(p2 - p0)
                tri_col = Self._apply_cluster_lights_tier0(
                    col, cen, fnrm, world.cluster_lights, world.camera.exposure
                )
            self.cpu_canvas.draw_tri_3d_lit(cam, p0, p1, p2, tri_col, world.sun_dir)

    def _render_tier0_3dgs(mut self, world: RenderWorld, cam: Camera3D):
        """Software Tier-0 3DGS renderer: back-to-front depth sort, EWA 2D covariance & `SimdCanvas.depth` occlusion."""
        var w = self.cpu_canvas.width
        var h = self.cpu_canvas.height
        if w <= 0 or h <= 0 or len(world.splat_clouds_3d) == 0:
            return
        var is_ortho = cam.ortho_height > Float32(0.0)
        var fx = (Float32(h) / cam.ortho_height) if is_ortho else cam.focal_px
        var fy = fx
        var tan_hy = (Float32(h) * Float32(0.5)) / max(Float32(1.0), cam.focal_px)
        var tan_hx = tan_hy * (Float32(w) / max(Float32(1.0), Float32(h)))
        var lim_x = Float32(1.3) * tan_hx
        var lim_y = Float32(1.3) * tan_hy

        var sort_keys = List[Int]()
        var rec_pkt = List[Int]()
        var rec_splat = List[Int]()
        var rec_sx = List[Float32]()
        var rec_sy = List[Float32]()
        var rec_depth = List[Float32]()
        var rec_cz = List[Float32]()
        var rec_cx = List[Float32]()
        var rec_cy = List[Float32]()
        var rec_wp = List[Vec3]()

        for pi in range(len(world.splat_clouds_3d)):
            ref pkt = world.splat_clouds_3d[pi]
            if pkt.cloud_id < 0 or pkt.cloud_id >= len(self.cpu_3dgs_clouds):
                continue
            ref cloud = self.cpu_3dgs_clouds[pkt.cloud_id]
            if not cloud.live or len(cloud.splats) == 0:
                continue
            for si in range(len(cloud.splats)):
                ref sp = cloud.splats[si]
                if sp.opacity <= Float32(0.004):
                    continue
                var wp = pkt.world_mat.transform_point(sp.pos)
                var proj = cam.project(wp)
                if not proj[3]:
                    continue
                var rel = wp - cam.eye
                var cz = rel.dot(cam.basis_f)
                if cz < max(Float32(0.05), cam.near_z):
                    continue
                var key_u = bitcast[DType.uint32](cz) ^ UInt32(0xFFFFFFFF)
                sort_keys.append(Int(key_u))
                rec_pkt.append(pi)
                rec_splat.append(si)
                rec_sx.append(proj[0])
                rec_sy.append(proj[1])
                rec_depth.append(proj[2])
                rec_cz.append(cz)
                rec_cx.append(rel.dot(cam.basis_r))
                rec_cy.append(rel.dot(cam.basis_u))
                rec_wp.append(wp)

        if len(sort_keys) == 0:
            return
        var order = stable_order(sort_keys)
        for oi in range(len(order)):
            var idx_r = order[oi]
            ref pkt = world.splat_clouds_3d[rec_pkt[idx_r]]
            ref cloud = self.cpu_3dgs_clouds[pkt.cloud_id]
            ref sp = cloud.splats[rec_splat[idx_r]]
            var sx_px = rec_sx[idx_r]
            var sy_px = rec_sy[idx_r]
            var pdepth = rec_depth[idx_r]
            var cz = rec_cz[idx_r]
            var cx = rec_cx[idx_r]
            var cy = rec_cy[idx_r]
            var wp = rec_wp[idx_r]

            var m0 = Vec3(pkt.world_mat.at(0, 0), pkt.world_mat.at(1, 0), pkt.world_mat.at(2, 0))
            var m1 = Vec3(pkt.world_mat.at(0, 1), pkt.world_mat.at(1, 1), pkt.world_mat.at(2, 1))
            var m2 = Vec3(pkt.world_mat.at(0, 2), pkt.world_mat.at(1, 2), pkt.world_mat.at(2, 2))
            var q = sp.rot.normalized()
            var qxx = q.x * q.x
            var qyy = q.y * q.y
            var qzz = q.z * q.z
            var qxy = q.x * q.y
            var qxz = q.x * q.z
            var qyz = q.y * q.z
            var qwx = q.w * q.x
            var qwy = q.w * q.y
            var qwz = q.w * q.z
            var b0 = Vec3(Float32(1.0) - Float32(2.0) * (qyy + qzz), Float32(2.0) * (qxy + qwz), Float32(2.0) * (qxz - qwy)) * sp.scale.x
            var b1 = Vec3(Float32(2.0) * (qxy - qwz), Float32(1.0) - Float32(2.0) * (qxx + qzz), Float32(2.0) * (qyz + qwx)) * sp.scale.y
            var b2 = Vec3(Float32(2.0) * (qxz + qwy), Float32(2.0) * (qyz - qwx), Float32(1.0) - Float32(2.0) * (qxx + qyy)) * sp.scale.z

            var w0 = m0 * b0.x + m1 * b0.y + m2 * b0.z
            var w1 = m0 * b1.x + m1 * b1.y + m2 * b1.z
            var w2 = m0 * b2.x + m1 * b2.y + m2 * b2.z

            var c0x = w0.dot(cam.basis_r)
            var c0y = w0.dot(cam.basis_u)
            var c0z = w0.dot(cam.basis_f)
            var c1x = w1.dot(cam.basis_r)
            var c1y = w1.dot(cam.basis_u)
            var c1z = w1.dot(cam.basis_f)
            var c2x = w2.dot(cam.basis_r)
            var c2y = w2.dot(cam.basis_u)
            var c2z = w2.dot(cam.basis_f)

            var jx0 = fx
            var jx2 = Float32(0.0)
            var jy1 = -fy
            var jy2 = Float32(0.0)
            if not is_ortho:
                var inv_cz = Float32(1.0) / cz
                var uc = max(-lim_x, min(lim_x, cx * inv_cz))
                var vc = max(-lim_y, min(lim_y, cy * inv_cz))
                jx0 = fx * inv_cz
                jx2 = -fx * uc * inv_cz
                jy1 = -fy * inv_cz
                jy2 = fy * vc * inv_cz

            var jc0x = jx0 * c0x + jx2 * c0z
            var jc0y = jy1 * c0y + jy2 * c0z
            var jc1x = jx0 * c1x + jx2 * c1z
            var jc1y = jy1 * c1y + jy2 * c1z
            var jc2x = jx0 * c2x + jx2 * c2z
            var jc2y = jy1 * c2y + jy2 * c2z

            var cov_xx = jc0x * jc0x + jc1x * jc1x + jc2x * jc2x + Float32(0.3)
            var cov_xy = jc0x * jc0y + jc1x * jc1y + jc2x * jc2y
            var cov_yy = jc0y * jc0y + jc1y * jc1y + jc2y * jc2y + Float32(0.3)
            var det = cov_xx * cov_yy - cov_xy * cov_xy
            if det <= Float32(1.0e-6):
                continue
            var inv_det = Float32(1.0) / det
            var cxx = cov_yy * inv_det
            var cxy = -cov_xy * inv_det
            var cyy = cov_xx * inv_det

            var ext_x = min(Float32(128.0), Float32(3.0) * sqrt(max(Float32(0.0), cov_xx)))
            var ext_y = min(Float32(128.0), Float32(3.0) * sqrt(max(Float32(0.0), cov_yy)))
            if sx_px + ext_x < Float32(0.0) or sx_px - ext_x >= Float32(w) or sy_px + ext_y < Float32(0.0) or sy_px - ext_y >= Float32(h):
                continue

            var px0 = max(0, Int(sx_px - ext_x))
            var px1 = min(w - 1, Int(sx_px + ext_x))
            var py0 = max(0, Int(sy_px - ext_y))
            var py1 = min(h - 1, Int(sy_px + ext_y))
            if px1 < px0 or py1 < py0:
                continue

            var dir_w = (wp - cam.eye).normalized()
            var dir_loc = Vec3(m0.dot(dir_w), m1.dot(dir_w), m2.dot(dir_w)).normalized()
            var rgb = sp.eval_sh_color(dir_loc, min(pkt.max_sh_degree, cloud.max_sh_degree))
            var sr = max(Float32(0.0), min(Float32(1.0), rgb.x))
            var sg = max(Float32(0.0), min(Float32(1.0), rgb.y))
            var sb = max(Float32(0.0), min(Float32(1.0), rgb.z))

            for py in range(py0, py1 + 1):
                var dy = Float32(py) + Float32(0.5) - sy_px
                var row_off = py * w
                for px in range(px0, px1 + 1):
                    var idx = row_off + px
                    if pdepth < self.cpu_canvas.depth[idx]:
                        continue
                    var dx = Float32(px) + Float32(0.5) - sx_px
                    var power = Float32(-0.5) * (cxx * dx * dx + Float32(2.0) * cxy * dx * dy + cyy * dy * dy)
                    if power > Float32(0.0) or power < Float32(-4.5):
                        continue
                    var alpha = min(Float32(0.99), sp.opacity * exp(power))
                    if alpha > Float32(0.0039):
                        _blend_pixel(self.cpu_canvas.pixels, idx, sr, sg, sb, alpha)

    def _render_tier0_simd(mut self, world: RenderWorld, ui: UiDrawList) -> Bool:
        if self.solid_background.x >= 0:
            var rgb = Self._linear_to_argb_sky(self.solid_background)
            self.cpu_canvas.clear(rgb, rgb)
        else:
            self.cpu_canvas.clear(self.sky_top_rgb, self.sky_bottom_rgb)
        var cam = Camera3D(
            screen_w=self.width,
            screen_h=self.height,
            eye=world.camera.eye,
            target=world.camera.target,
            fov_deg=world.camera.fov_y_deg,
        )
        cam.near_z = max(Float32(0.05), world.camera.near_z)
        cam.ortho_height = world.camera.ortho_height
        cam.far_z = world.camera.far_z
        cam.up = world.camera.up
        cam.update_basis()

        for packet in world.instances:
            if packet.batch_count:
                for member_index in range(packet.batch_start, packet.batch_start + packet.batch_count):
                    ref member = world.batch_members[member_index]
                    self._draw_tier0_mesh(world, cam, packet.mesh_id, member.world_mat, member.material_override)
            else:
                self._draw_tier0_mesh(world, cam, packet.mesh_id, packet.world_mat, packet.material_id)

        for v_i in range(len(world.vat_instances)):
            ref vi = world.vat_instances[v_i]
            if vi.clip_id < 0 or vi.clip_id >= len(self.cpu_vat_clips):
                continue
            ref clip = self.cpu_vat_clips[vi.clip_id]
            ref vm = self.cpu_vat_meshes[vi.clip_id]
            var mat_idx = vi.material_id if vi.material_id >= 0 else self.cpu_vat_materials[vi.clip_id]
            var col = Self._modulate_env_argb(self._material_color_argb(mat_idx), world.sun_radiance, world.camera.exposure)
            var n_tris = len(vm.indices) // 3
            var n_verts = vm.vertex_count()
            for t in range(n_tris):
                var i0 = vm.indices[t * 3 + 0]
                var i1 = vm.indices[t * 3 + 1]
                var i2 = vm.indices[t * 3 + 2]
                if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= n_verts or i1 >= n_verts or i2 >= n_verts:
                    continue
                var lp0 = sample_vat_vertex_cpu(clip, i0, vi.phase_sec, vi.prev_phase_sec)[0]
                var lp1 = sample_vat_vertex_cpu(clip, i1, vi.phase_sec, vi.prev_phase_sec)[0]
                var lp2 = sample_vat_vertex_cpu(clip, i2, vi.phase_sec, vi.prev_phase_sec)[0]
                var p0 = vi.world_mat.transform_point(lp0)
                var p1 = vi.world_mat.transform_point(lp1)
                var p2 = vi.world_mat.transform_point(lp2)
                self.cpu_canvas.draw_tri_3d_lit(cam, p0, p1, p2, col, world.sun_dir)

        if world.terrain_clipmap.active:
            var td = world.terrain_clipmap.desc.copy()
            var col = Self._modulate_env_argb(
                self._material_color_argb(world.terrain_clipmap.material_id),
                world.sun_radiance,
                world.camera.exposure,
            )
            var ox = td.snapped_ring_origin_xz(world.camera.eye, 0)[0]
            var oz = td.snapped_ring_origin_xz(world.camera.eye, 0)[1]
            var step = td.ring_cell_size(0) * Float32(4.0)
            var hm_w = self.cpu_terrain_hm_w
            var hm_h = self.cpu_terrain_hm_h
            for gz in range(-4, 4):
                for gx in range(-4, 4):
                    var x0 = ox + Float32(gx) * step
                    var x1 = x0 + step
                    var z0 = oz + Float32(gz) * step
                    var z1 = z0 + step
                    var y00 = td.height_offset_m + Float32(0.5) * td.height_scale_m
                    if hm_w > 0 and hm_h > 0 and len(self.cpu_terrain_heights) >= hm_w * hm_h and isfinite(x0) and isfinite(z0):
                        var u0 = max(Float32(0.0), min(Float32(1.0), (x0 + Float32(32.0)) / Float32(64.0)))
                        var v0 = max(Float32(0.0), min(Float32(1.0), (z0 + Float32(32.0)) / Float32(64.0)))
                        if isfinite(u0) and isfinite(v0):
                            var hi = min(hm_h - 1, Int(v0 * Float32(hm_h - 1))) * hm_w + min(hm_w - 1, Int(u0 * Float32(hm_w - 1)))
                            y00 = td.height_offset_m + self.cpu_terrain_heights[hi] * td.height_scale_m
                    var p00 = Vec3(x0, y00, z0)
                    var p10 = Vec3(x1, y00, z0)
                    var p01 = Vec3(x0, y00, z1)
                    var p11 = Vec3(x1, y00, z1)
                    self.cpu_canvas.draw_tri_3d_lit(cam, p00, p01, p11, col, world.sun_dir)
                    self.cpu_canvas.draw_tri_3d_lit(cam, p00, p11, p10, col, world.sun_dir)

        if self.water_enabled:
            var min_x = max(
                min(self.water_bounds_min_xz[0], self.water_bounds_max_xz[0]),
                world.camera.eye.x - Float32(80.0),
            )
            var max_x = min(
                max(self.water_bounds_min_xz[0], self.water_bounds_max_xz[0]),
                world.camera.eye.x + Float32(80.0),
            )
            var min_z = max(
                min(self.water_bounds_min_xz[1], self.water_bounds_max_xz[1]),
                world.camera.eye.z - Float32(80.0),
            )
            var max_z = min(
                max(self.water_bounds_min_xz[1], self.water_bounds_max_xz[1]),
                world.camera.eye.z + Float32(80.0),
            )
            if max_x > min_x and max_z > min_z:
                var ar = max(Float32(0.0), self.water_absorption_rgb.x) if isfinite(self.water_absorption_rgb.x) else Float32(0.32)
                var ag = max(Float32(0.0), self.water_absorption_rgb.y) if isfinite(self.water_absorption_rgb.y) else Float32(0.075)
                var ab = max(Float32(0.0), self.water_absorption_rgb.z) if isfinite(self.water_absorption_rgb.z) else Float32(0.035)
                var tr = exp(-ar * Float32(2.5))
                var tg = exp(-ag * Float32(2.5))
                var tb = exp(-ab * Float32(2.5))

                var top_r = Float32((self.sky_top_rgb >> 16) & 0xFF) * Float32(1.0 / 255.0)
                var top_g = Float32((self.sky_top_rgb >> 8) & 0xFF) * Float32(1.0 / 255.0)
                var top_b = Float32(self.sky_top_rgb & 0xFF) * Float32(1.0 / 255.0)
                var bot_r = Float32((self.sky_bottom_rgb >> 16) & 0xFF) * Float32(1.0 / 255.0)
                var bot_g = Float32((self.sky_bottom_rgb >> 8) & 0xFF) * Float32(1.0 / 255.0)
                var bot_b = Float32(self.sky_bottom_rgb & 0xFF) * Float32(1.0 / 255.0)
                var sky_r = top_r * top_r * Float32(0.35) + bot_r * bot_r * Float32(0.65)
                var sky_g = top_g * top_g * Float32(0.35) + bot_g * bot_g * Float32(0.65)
                var sky_b = top_b * top_b * Float32(0.35) + bot_b * bot_b * Float32(0.65)
                var sky_lum = sky_r * Float32(0.2126) + sky_g * Float32(0.7152) + sky_b * Float32(0.0722)

                var ibl = max(Float32(0.05), min(Float32(2.5), world.ibl_intensity)) if isfinite(world.ibl_intensity) else Float32(1.0)
                var exp_s = max(Float32(0.05), min(Float32(3.0), world.camera.exposure)) if isfinite(world.camera.exposure) else Float32(1.0)
                var sun_rx = max(Float32(0.02), min(Float32(4.0), world.sun_radiance.x * Float32(1.0 / 3.2))) if isfinite(world.sun_radiance.x) else Float32(1.0)
                var sun_ry = max(Float32(0.02), min(Float32(4.0), world.sun_radiance.y * Float32(1.0 / 3.0))) if isfinite(world.sun_radiance.y) else Float32(1.0)
                var sun_rz = max(Float32(0.02), min(Float32(4.0), world.sun_radiance.z * Float32(1.0 / 2.75))) if isfinite(world.sun_radiance.z) else Float32(1.0)

                var sun_gate = Float32(0.06) + Float32(0.55) * min(Float32(1.0), sky_lum * Float32(3.0))
                var sky_amb = sky_lum * ibl
                var wr = (sky_r * ibl * Float32(0.52) + tr * (sky_amb + sun_rx * sun_gate) * Float32(0.28)) * exp_s
                var wg = (sky_g * ibl * Float32(0.52) + tg * (sky_amb + sun_ry * sun_gate) * Float32(0.28)) * exp_s
                var wb = (sky_b * ibl * Float32(0.52) + tb * (sky_amb + sun_rz * sun_gate) * Float32(0.28)) * exp_s
                wr = min(Float32(0.95), max(Float32(0.008), wr / (Float32(1.0) + Float32(0.25) * wr)))
                wg = min(Float32(0.95), max(Float32(0.008), wg / (Float32(1.0) + Float32(0.25) * wg)))
                wb = min(Float32(0.95), max(Float32(0.008), wb / (Float32(1.0) + Float32(0.25) * wb)))
                var water_col = pack_argb(
                    Int(sqrt(wr) * Float32(255.0) + Float32(0.5)),
                    Int(sqrt(wg) * Float32(255.0) + Float32(0.5)),
                    Int(sqrt(wb) * Float32(255.0) + Float32(0.5)),
                    255,
                )

                comptime WATER_SUBDIV: Int = 16
                var dx = (max_x - min_x) / Float32(WATER_SUBDIV)
                var dz = (max_z - min_z) / Float32(WATER_SUBDIV)
                var wy = self.water_level_y
                var clip_z = cam.near_z + Float32(0.02)
                for gz in range(WATER_SUBDIV):
                    var z0 = min_z + Float32(gz) * dz
                    var z1 = z0 + dz
                    for gx in range(WATER_SUBDIV):
                        var x0 = min_x + Float32(gx) * dx
                        var x1 = x0 + dx
                        var quad = [
                            Vec3(x0, wy, z0),
                            Vec3(x0, wy, z1),
                            Vec3(x1, wy, z1),
                            Vec3(x1, wy, z0),
                        ]
                        var dists = [
                            (quad[0] - cam.eye).dot(cam.basis_f) - clip_z,
                            (quad[1] - cam.eye).dot(cam.basis_f) - clip_z,
                            (quad[2] - cam.eye).dot(cam.basis_f) - clip_z,
                            (quad[3] - cam.eye).dot(cam.basis_f) - clip_z,
                        ]
                        if dists[0] >= Float32(0.0) and dists[1] >= Float32(0.0) and dists[2] >= Float32(0.0) and dists[3] >= Float32(0.0):
                            self.cpu_canvas.draw_tri_3d_lit(cam, quad[0], quad[1], quad[2], water_col, world.sun_dir)
                            self.cpu_canvas.draw_tri_3d_lit(cam, quad[0], quad[2], quad[3], water_col, world.sun_dir)
                            continue
                        if dists[0] < Float32(0.0) and dists[1] < Float32(0.0) and dists[2] < Float32(0.0) and dists[3] < Float32(0.0):
                            continue
                        var clipped = List[Vec3]()
                        for qi in range(4):
                            var qj = (qi + 1) & 3
                            var dp = dists[qi]
                            var dc = dists[qj]
                            var vp = quad[qi]
                            var vc = quad[qj]
                            var denom = dp - dc
                            if dc >= Float32(0.0):
                                if dp < Float32(0.0) and abs(denom) > Float32(1e-8):
                                    var t = max(Float32(0.0), min(Float32(1.0), dp / denom))
                                    clipped.append(vp + (vc - vp) * t)
                                clipped.append(vc)
                            elif dp >= Float32(0.0) and abs(denom) > Float32(1e-8):
                                var t = max(Float32(0.0), min(Float32(1.0), dp / denom))
                                clipped.append(vp + (vc - vp) * t)
                        var n_clip = len(clipped)
                        if n_clip >= 3:
                            for ti in range(1, n_clip - 1):
                                self.cpu_canvas.draw_tri_3d_lit(
                                    cam, clipped[0], clipped[ti], clipped[ti + 1], water_col, world.sun_dir
                                )

        var particle_light = max(Float32(0.1), world.ibl_intensity*0.4 + max(Float32(0), world.sun_dir.y)*0.6)
        self.cpu_particles.render(self.cpu_canvas, cam, world.particle_emitters, world.delta_time, particle_light)

        if len(world.splat_clouds_3d) > 0:
            self._render_tier0_3dgs(world, cam)

        var n_dbg = world.debug_lines.segment_count()
        for s_i in range(n_dbg):
            var v0 = world.debug_lines.vertices[s_i * 2]
            var v1 = world.debug_lines.vertices[s_i * 2 + 1]
            var thick = Int(min(Float32(64.0), max(Float32(1.0), v0.thickness_px + Float32(0.5)))) if isfinite(v0.thickness_px) else 1
            self.cpu_canvas.draw_line_3d(cam, v0.pos, v1.pos, v0.rgba8, thick)

        var n_ov = world.overlay_lines.segment_count()
        for s_i in range(n_ov):
            var v0 = world.overlay_lines.vertices[s_i * 2]
            var v1 = world.overlay_lines.vertices[s_i * 2 + 1]
            var thick = Int(min(Float32(64.0), max(Float32(1.0), v0.thickness_px + Float32(0.5)))) if isfinite(v0.thickness_px) else 1
            self.cpu_canvas.draw_line_3d(cam, v0.pos, v1.pos, v0.rgba8, thick)

        rasterize_ui_draw_list_cpu(
            self.cpu_canvas,
            ui,
            self.cpu_ui_fonts,
            self.ui_time_sec,
            self.ui_global_flags,
        )

        return True

    def resize(mut self, width: Int, height: Int) -> Bool:
        """Resizes the active tier (`Tier 0` CPU canvas or `Tier 1/2` Vulkan `SwapchainSurface` + render targets)."""
        var nw = max(16, width)
        var nh = max(16, height)
        if not self.uses_vulkan():
            self.width = nw
            self.height = nh
            self.cpu_canvas = SimdCanvas(nw, nh)
            _ = self.surface.initialize_headless(nw, nh, self.surface.display_mode, self.surface.present_mode)
            self.surface.resize_generations += 1
            return True

        var ok_sc = self.surface.recreate(self.gpu_slot[0].vk, nw, nh)
        var target_w = self.surface.width if self.surface.width > 0 else nw
        var target_h = self.surface.height if self.surface.height > 0 else nh
        var ok_ren = self.gpu_slot[0].resize(target_w, target_h)
        self.width = self.gpu_slot[0].output_w
        self.height = self.gpu_slot[0].output_h
        self.gpu_slot[0].display_mode = self.surface.display_mode
        self.gpu_slot[0].sync_hdr_calibration(self.surface)
        self.gpu_slot[0].swapchain_out_of_date = False
        return ok_sc and ok_ren

    def render_world(
        mut self,
        world: RenderWorld,
        mut ui: UiDrawList,
        capture_readback: Bool = False,
        force_readback: Bool = False,
    ) -> Bool:
        """Renders `world` + 3D `DebugLineBatch` + `ui` through the active tier (`Tier 0`, `Tier 1`, or `Tier 2`)."""
        if not self.uses_vulkan():
            return self._render_tier0_simd(world, ui)

        if (
            self.gpu_slot[0].swapchain_out_of_date
            or (
                self.surface.is_zero_copy_gpu()
                and (self.gpu_slot[0].output_w != self.width or self.gpu_slot[0].output_h != self.height)
            )
        ):
            _ = self.resize(self.width, self.height)

        self.gpu_slot[0].sync_hdr_calibration(self.surface)
        ref gpu = self.gpu_slot[0]
        if world.terrain_clipmap.active:
            var td = world.terrain_clipmap.desc.copy()
            var needs_geom_sync = (
                not self.gpu_terrain_synced
                or td.ring_count != self.gpu_terrain_desc.ring_count
                or td.grid_dim_per_ring != self.gpu_terrain_desc.grid_dim_per_ring
                or abs(td.base_cell_size_m - self.gpu_terrain_desc.base_cell_size_m) > Float32(1e-5)
                or abs(td.height_scale_m - self.gpu_terrain_desc.height_scale_m) > Float32(1e-5)
                or abs(td.height_offset_m - self.gpu_terrain_desc.height_offset_m) > Float32(1e-5)
                or world.terrain_clipmap.material_id != self.gpu_terrain_mat_id
            )
            var needs_slot_sync = (
                abs(td.morph_start_ratio - self.gpu_terrain_desc.morph_start_ratio) > Float32(1e-5)
                or td.heightmap_slot != self.gpu_terrain_desc.heightmap_slot
                or td.normalmap_slot != self.gpu_terrain_desc.normalmap_slot
                or td.splat_control_slot != self.gpu_terrain_desc.splat_control_slot
            )
            if not needs_slot_sync:
                if len(td.layer_albedo_slots) != len(self.gpu_terrain_desc.layer_albedo_slots):
                    needs_slot_sync = True
                else:
                    for k_s in range(len(td.layer_albedo_slots)):
                        if td.layer_albedo_slots[k_s] != self.gpu_terrain_desc.layer_albedo_slots[k_s]:
                            needs_slot_sync = True
                            break
                if not needs_slot_sync:
                    if len(td.layer_normal_slots) != len(self.gpu_terrain_desc.layer_normal_slots):
                        needs_slot_sync = True
                    else:
                        for k_s in range(len(td.layer_normal_slots)):
                            if td.layer_normal_slots[k_s] != self.gpu_terrain_desc.layer_normal_slots[k_s]:
                                needs_slot_sync = True
                                break
            if needs_geom_sync:
                gpu.set_terrain_clipmap(td, world.terrain_clipmap.material_id)
                self.gpu_terrain_desc = td.copy()
                self.gpu_terrain_mat_id = world.terrain_clipmap.material_id
                self.gpu_terrain_synced = True
            elif needs_slot_sync:
                gpu.terrain_clipmap_desc = td.copy()
                gpu.terrain_clipmap_dirty = True
                self.gpu_terrain_desc = td.copy()
        elif self.gpu_terrain_synced:
            gpu.clear_terrain_clipmap()
            self.gpu_terrain_synced = False

        # v12 (#044): Gate-checked live physics-to-GPU shallow-water (rectangular nx x nz) & wind-mirror bridge.
        if (
            world.shallow_water_gpu.sync_count > 0
            and world.shallow_water_gpu.sync_count != self.gpu_shallow_water_sync_count
            and world.shallow_water_gpu.nx >= 2
            and world.shallow_water_gpu.nz >= 2
        ):
            var sw_extent_x = Float32(world.shallow_water_gpu.nx) * world.shallow_water_gpu.cell_size
            var sw_extent_z = Float32(world.shallow_water_gpu.nz) * world.shallow_water_gpu.cell_size
            if gpu.upload_shallow_water_grid(
                world.shallow_water_gpu.surface_deltas,
                world.shallow_water_gpu.vel_x,
                world.shallow_water_gpu.vel_z,
                world.shallow_water_gpu.nx,
                world.shallow_water_gpu.origin_x,
                world.shallow_water_gpu.origin_z,
                sw_extent_x,
                dim_z=world.shallow_water_gpu.nz,
                extent_z=sw_extent_z,
            ):
                self.gpu_shallow_water_sync_count = world.shallow_water_gpu.sync_count
        if (
            world.wind_mirror_gpu.sync_count > 0
            and world.wind_mirror_gpu.sync_count != self.gpu_wind_mirror_sync_count
            and len(world.wind_mirror_gpu.staging_bytes) >= WIND_MIRROR_BYTES
        ):
            if gpu.upload_wind_mirror_q88(
                world.wind_mirror_gpu.staging_bytes,
                world.wind_mirror_gpu.origin,
                world.wind_mirror_gpu.cell_size,
            ):
                self.gpu_wind_mirror_sync_count = world.wind_mirror_gpu.sync_count

        gpu.sun_dir = world.sun_dir.normalized()
        gpu.sun_radiance = world.sun_radiance
        gpu.ibl_intensity = world.ibl_intensity
        gpu.exposure = world.camera.exposure
        ref opt = world.camera.optics
        if opt.use_physical_lens:
            gpu.camera_lens.focal_length_mm = max(Float32(8.0), opt.focal_length_mm)
            gpu.camera_lens.aperture_fstop = max(Float32(0.7), opt.aperture_fstop)
            gpu.camera_lens.focus_distance_m = max(Float32(0.1), opt.focus_distance_m)
            gpu.camera_lens.shutter_seconds = max(Float32(1.0e-5), opt.shutter_speed_s)
            gpu.camera_lens.iso = max(Float32(10.0), opt.iso)
            gpu.camera_lens.sensor_height_mm = max(Float32(1.0), opt.sensor_height_mm)
            gpu.camera_lens.vignette_strength = max(Float32(0.0), min(Float32(2.0), opt.vignette_intensity))
            gpu.enable_bokeh_dof = opt.coc_scale_mm > Float32(0.0) and opt.aperture_fstop < Float32(16.0)
            gpu.motion_blur_shutter = max(Float32(0.0), min(Float32(1.0), opt.shutter_angle_deg / Float32(360.0)))
            if isfinite(opt.exposure_scale) and opt.exposure_scale > Float32(1.0e-4):
                gpu.exposure = opt.exposure_scale
        gpu.solid_background = self.solid_background
        if self.hdri_active:
            gpu.hdri_active = True
            gpu.hdri_show_background = self.hdri_show_background
            gpu.hdri_rotation_deg = self.hdri_rotation_deg
        gpu.ui_time_sec = self.ui_time_sec
        gpu.ui_dpi_scale = self.ui_dpi_scale
        gpu.ui_global_flags = self.ui_global_flags
        if world.scene_time_sec >= Float32(0.0):
            gpu.external_scene_time_sec = world.scene_time_sec
            gpu.scene_time_sec = world.scene_time_sec
        else:
            gpu.external_scene_time_sec = Float32(-1.0)

        gpu.begin_frame(
            cam_pos=world.camera.eye,
            cam_target=world.camera.target,
            fov_y_deg=world.camera.fov_y_deg,
            near_z=world.camera.near_z,
            far_z=world.camera.far_z,
            ortho_height=world.camera.ortho_height,
        )
        for i in range(len(world.instances)):
            ref inst = world.instances[i]
            if inst.batch_count:
                gpu.draw_batch(world.batch_members, inst.batch_start, inst.batch_count)
                continue
            gpu.draw_instance(
                inst.mesh_id,
                inst.world_mat,
                inst.prev_world_mat,
                inst.material_id,
                inst.uniform_scale,
                inst.has_prev,
                instance_param=inst.instance_param,
            )
        for v_i in range(len(world.vat_instances)):
            ref vi = world.vat_instances[v_i]
            gpu.draw_vat_crowd_instance(
                vi.clip_id,
                vi.phase_sec,
                vi.prev_phase_sec,
                vi.world_mat,
                vi.prev_world_mat,
                vi.material_id,
                vi.uniform_scale,
                vi.has_prev,
            )
        gpu.particle_dt_sec = world.delta_time
        for emitter in world.particle_emitters:
            gpu.submit_particle_emitter(emitter)
        for ri in range(len(world.ribbon_strips)):
            gpu.add_vfx_ribbon_strip(world.ribbon_strips[ri])
        for mi in range(len(world.mesh_particles)):
            gpu.add_vfx_mesh_particle(world.mesh_particles[mi])
        for si in range(len(world.sub_emitter_ring.items)):
            gpu.add_vfx_sub_emitter_trigger(world.sub_emitter_ring.items[si])
        for l_i in range(len(world.cluster_lights)):
            gpu.add_cluster_light(world.cluster_lights[l_i])
        for d_i in range(len(world.decals)):
            gpu.add_decal(world.decals[d_i])
        for gs_i in range(len(world.splat_clouds_3d)):
            ref pkt = world.splat_clouds_3d[gs_i]
            if pkt.cloud_id >= 0 and pkt.cloud_id < len(self.cpu_3dgs_clouds) and self.cpu_3dgs_clouds[pkt.cloud_id].live:
                gpu.draw_3dgs_cloud(pkt.cloud_id, pkt.world_mat, pkt.max_sh_degree)

        # Copy caller UI primitives + project 3D DebugLineBatch into GPU SDF `PRIM_LINE` segments
        for p_i in range(ui.count()):
            gpu.ui_draw_list.prims.append(ui.prims[p_i])
        _ = world.debug_lines.emit_to_ui_draw_list(
            gpu.ui_draw_list,
            world.camera.eye,
            world.camera.target,
            world.camera.fov_y_deg,
            world.camera.near_z,
            self.width,
            self.height,
            world.camera.up,
            ortho_height=world.camera.ortho_height,
        )
        _ = world.overlay_lines.emit_to_ui_draw_list(
            gpu.ui_draw_list,
            world.camera.eye,
            world.camera.target,
            world.camera.fov_y_deg,
            world.camera.near_z,
            self.width,
            self.height,
            world.camera.up,
            ortho_height=world.camera.ortho_height,
        )
        var ok = gpu.render_frame(capture_readback=capture_readback, force_readback=force_readback)
        if self.gpu_slot[0].swapchain_out_of_date:
            var rw = self.gpu_slot[0].vk.swapchain_width if self.gpu_slot[0].vk.swapchain_width > 0 else self.width
            var rh = self.gpu_slot[0].vk.swapchain_height if self.gpu_slot[0].vk.swapchain_height > 0 else self.height
            _ = self.resize(rw, rh)
        return ok

    def sync_xpbd_cloth_and_ropes(
        mut self,
        world: World,
        mut rw: RenderWorld,
        default_cloth_mat_id: Int = 0,
        default_rope_mat_id: Int = 0,
        default_tet_mat_id: Int = 0,
    ) -> Int:
        """Meshes all live XPBD `ClothMeshComponent`, `RopeChainComponent`, `TearableClothComponent`,
        `TearableRopeComponent`, and `TetSoftBodyComponent` entities in `world`, updates their
        GPU/CPU vertices in-place (automatically reallocating buffers when vertex/index counts grow
        on cloth/rope/tet tears), prunes despawned slots, and submits `RenderInstancePacket`s into `rw`."""
        var seen_cloth = Dict[UInt64, Bool]()
        var seen_rope = Dict[UInt64, Bool]()
        var seen_tcloth = Dict[UInt64, Bool]()
        var seen_trope = Dict[UInt64, Bool]()
        var seen_tet = Dict[UInt64, Bool]()
        var synced = 0
        var ident = Mat4()

        for idx in range(len(world.entities)):
            if not world.entities[idx].alive:
                continue
            var ent = Entity(UInt32(idx), world.entities[idx].generation)
            var ebits = ent.to_bits()

            var cloth_opt = world.get_ptr[ClothMeshComponent](ent)
            if cloth_opt:
                ref cloth = cloth_opt.value()[unsafe_offset=0]
                if cloth.mesh.count() >= 3:
                    var nm = build_cloth_native_mesh(cloth.mesh, cloth.grid_cols, cloth.grid_rows)
                    if nm.vertex_count() >= 3 and nm.triangle_count() >= 1:
                        var mat_id = max(0, default_cloth_mat_id)
                        var mid = self._upsert_dynamic_xpbd_mesh(0, ebits, nm, mat_id)
                        if mid >= 0:
                            seen_cloth[ebits] = True
                            rw.instances.append(
                                RenderInstancePacket(
                                    ebits ^ UInt64(0xC107000000000001),
                                    mid,
                                    ident,
                                    ident,
                                    mat_id,
                                    Float32(1.0),
                                    False,
                                    True,
                                )
                            )
                            synced += 1

            var rope_opt = world.get_ptr[RopeChainComponent](ent)
            if rope_opt:
                ref rope = rope_opt.value()[unsafe_offset=0]
                if rope.chain.count() >= 2:
                    var nm = build_rope_native_mesh(rope.chain, rope.visual_radius, 6)
                    if nm.vertex_count() >= 3 and nm.triangle_count() >= 1:
                        var mat_id = max(0, default_rope_mat_id)
                        var mid = self._upsert_dynamic_xpbd_mesh(1, ebits, nm, mat_id)
                        if mid >= 0:
                            seen_rope[ebits] = True
                            rw.instances.append(
                                RenderInstancePacket(
                                    ebits ^ UInt64(0xB0BE000000000001),
                                    mid,
                                    ident,
                                    ident,
                                    mat_id,
                                    Float32(1.0),
                                    False,
                                    True,
                                )
                            )
                            synced += 1

            var tcloth_opt = world.get_ptr[TearableClothComponent](ent)
            if tcloth_opt:
                ref tc = tcloth_opt.value()[unsafe_offset=0]
                if len(tc.cloth.position) >= 3 and len(tc.cloth.triangles) >= 1:
                    var nm = tc.cloth.to_native_mesh()
                    if nm.vertex_count() >= 3 and nm.triangle_count() >= 1:
                        var mat_id = max(0, default_cloth_mat_id)
                        var mid = self._upsert_dynamic_xpbd_mesh(2, ebits, nm, mat_id)
                        if mid >= 0:
                            seen_tcloth[ebits] = True
                            rw.instances.append(
                                RenderInstancePacket(
                                    ebits ^ UInt64(0x7EA8C10700000001),
                                    mid,
                                    ident,
                                    ident,
                                    mat_id,
                                    Float32(1.0),
                                    False,
                                    True,
                                )
                            )
                            synced += 1

            var trope_opt = world.get_ptr[TearableRopeComponent](ent)
            if trope_opt:
                ref tr = trope_opt.value()[unsafe_offset=0]
                if len(tr.rope.position) >= 2 and len(tr.rope.edges) >= 1:
                    var nm = tr.rope.to_native_mesh(6)
                    if nm.vertex_count() >= 3 and nm.triangle_count() >= 1:
                        var mat_id = max(0, default_rope_mat_id)
                        var mid = self._upsert_dynamic_xpbd_mesh(3, ebits, nm, mat_id)
                        if mid >= 0:
                            seen_trope[ebits] = True
                            rw.instances.append(
                                RenderInstancePacket(
                                    ebits ^ UInt64(0x7EA8B0BE00000001),
                                    mid,
                                    ident,
                                    ident,
                                    mat_id,
                                    Float32(1.0),
                                    False,
                                    True,
                                )
                            )
                            synced += 1

            var tet_opt = world.get_ptr[TetSoftBodyComponent](ent)
            if tet_opt:
                ref tt = tet_opt.value()[unsafe_offset=0]
                if len(tt.tet_mesh.position) >= 4 and len(tt.tet_mesh.tets) >= 1:
                    var nm = tt.tet_mesh.to_native_mesh()
                    if nm.vertex_count() >= 3 and nm.triangle_count() >= 1:
                        var mat_id = max(0, default_tet_mat_id)
                        var mid = self._upsert_dynamic_xpbd_mesh(4, ebits, nm, mat_id)
                        if mid >= 0:
                            seen_tet[ebits] = True
                            rw.instances.append(
                                RenderInstancePacket(
                                    ebits ^ UInt64(0x7E750F7B00000001),
                                    mid,
                                    ident,
                                    ident,
                                    mat_id,
                                    Float32(1.0),
                                    False,
                                    True,
                                )
                            )
                            synced += 1

        # Prune despawned cloth/rope/tearable/tet dynamic mesh entries
        var dead_cloth = List[UInt64]()
        for kv in self.xpbd_cloth_mesh_ids.items():
            if kv.key not in seen_cloth:
                dead_cloth.append(kv.key)
        for k in dead_cloth:
            var mid = self.xpbd_cloth_mesh_ids.pop(k, -1)
            if mid >= 0:
                _ = self.remove_mesh(mid)

        var dead_rope = List[UInt64]()
        for kv in self.xpbd_rope_mesh_ids.items():
            if kv.key not in seen_rope:
                dead_rope.append(kv.key)
        for k in dead_rope:
            var mid = self.xpbd_rope_mesh_ids.pop(k, -1)
            if mid >= 0:
                _ = self.remove_mesh(mid)

        var dead_tcloth = List[UInt64]()
        for kv in self.xpbd_tear_cloth_mesh_ids.items():
            if kv.key not in seen_tcloth:
                dead_tcloth.append(kv.key)
        for k in dead_tcloth:
            var mid = self.xpbd_tear_cloth_mesh_ids.pop(k, -1)
            if mid >= 0:
                _ = self.remove_mesh(mid)

        var dead_trope = List[UInt64]()
        for kv in self.xpbd_tear_rope_mesh_ids.items():
            if kv.key not in seen_trope:
                dead_trope.append(kv.key)
        for k in dead_trope:
            var mid = self.xpbd_tear_rope_mesh_ids.pop(k, -1)
            if mid >= 0:
                _ = self.remove_mesh(mid)

        var dead_tet = List[UInt64]()
        for kv in self.xpbd_tet_mesh_ids.items():
            if kv.key not in seen_tet:
                dead_tet.append(kv.key)
        for k in dead_tet:
            var mid = self.xpbd_tet_mesh_ids.pop(k, -1)
            if mid >= 0:
                _ = self.remove_mesh(mid)

        return synced

    def _upsert_dynamic_xpbd_mesh(
        mut self,
        kind: Int,
        entity_bits: UInt64,
        mesh: NativeMesh,
        mat_id: Int,
    ) -> Int:
        """Updates existing dynamic XPBD GPU/CPU mesh in-place when topology is unchanged, or
        dynamically reallocates mesh buffers whenever vertex/index counts grow or change on tears."""
        var existing: Optional[Int] = None
        if kind == 0:
            existing = self.xpbd_cloth_mesh_ids.get(entity_bits)
        elif kind == 1:
            existing = self.xpbd_rope_mesh_ids.get(entity_bits)
        elif kind == 2:
            existing = self.xpbd_tear_cloth_mesh_ids.get(entity_bits)
        elif kind == 3:
            existing = self.xpbd_tear_rope_mesh_ids.get(entity_bits)
        else:
            existing = self.xpbd_tet_mesh_ids.get(entity_bits)
        if existing:
            var mid = existing.value()
            if mid >= 0 and mid < len(self.cpu_meshes):
                ref old = self.cpu_meshes[mid]
                var same_topology = (
                    len(old.positions) == len(mesh.positions)
                    and len(old.indices) == len(mesh.indices)
                )
                if same_topology:
                    # Also verify index topology did not rewire across split vertices on a tear
                    for ii in range(len(old.indices)):
                        if old.indices[ii] != mesh.indices[ii]:
                            same_topology = False
                            break
                if same_topology:
                    if self.uses_vulkan():
                        var ok = self.gpu_slot[0].update_sketch_vertices(
                            mid, mesh, mesh.bounds_center, max(Float32(0.05), mesh.bounds_radius)
                        )
                        if ok:
                            self.cpu_meshes[mid] = mesh.copy()
                            return mid
                    else:
                        self.cpu_meshes[mid] = mesh.copy()
                        return mid
            # Vertex/index counts grew or topology changed on tear -> reallocate GPU/CPU mesh buffers!
            if mid >= 0:
                _ = self.remove_mesh(mid)
        var new_mid = self.register_mesh(mesh, mat_id, build_lods=False)
        if new_mid >= 0:
            if kind == 0:
                self.xpbd_cloth_mesh_ids[entity_bits] = new_mid
            elif kind == 1:
                self.xpbd_rope_mesh_ids[entity_bits] = new_mid
            elif kind == 2:
                self.xpbd_tear_cloth_mesh_ids[entity_bits] = new_mid
            elif kind == 3:
                self.xpbd_tear_rope_mesh_ids[entity_bits] = new_mid
            else:
                self.xpbd_tet_mesh_ids[entity_bits] = new_mid
        return new_mid

    def readback_pixels(self) -> List[UInt32]:
        if self.uses_vulkan():
            return self.gpu_slot[0].readback_pixels()
        return self.cpu_canvas.pixels.copy()

    def shutdown(mut self):
        if len(self.gpu_slot) > 0:
            self.surface.shutdown_vk(self.gpu_slot[0].vk)
            self.gpu_slot[0].shutdown()
            self.gpu_slot.clear()

    def __deinit__(deinit self):
        self.shutdown()


# ============================================================================
# 5. XPBD Cloth & Rope Dynamic Mesh Builders (W8 Live Soft-Body Rendering)
# ============================================================================

def _finalize_dynamic_mesh_bounds(mut nm: NativeMesh):
    var vc = len(nm.positions) // 3
    if vc <= 0:
        nm.bounds_center = Vec3()
        nm.bounds_radius = Float32(0.01)
        nm.bounds_verts = 0
        return
    var bmin = Vec3(nm.positions[0], nm.positions[1], nm.positions[2])
    var bmax = bmin
    for i in range(1, vc):
        var px = nm.positions[i * 3 + 0]
        var py = nm.positions[i * 3 + 1]
        var pz = nm.positions[i * 3 + 2]
        bmin = Vec3(min(bmin.x, px), min(bmin.y, py), min(bmin.z, pz))
        bmax = Vec3(max(bmax.x, px), max(bmax.y, py), max(bmax.z, pz))
    var cen = (bmin + bmax) * Float32(0.5)
    var rad = max(Float32(0.05), (bmax - cen).length() + Float32(0.02))
    nm.bounds_center = cen
    nm.bounds_radius = rad
    nm.bounds_verts = vc


def build_cloth_native_mesh(
    mesh: ParticleMesh,
    cols: Int = 0,
    rows: Int = 0,
) -> NativeMesh:
    """Triangulates a live XPBD `ParticleMesh` into a double-sided smooth-normal `NativeMesh`.
    If `cols`/`rows` are zero, infers a square grid when `count()` is a perfect square, otherwise
    synthesizes ribbon quads along XPBD links."""
    var nm = NativeMesh()
    nm.double_sided = True
    var n = mesh.count()
    if n < 3:
        return nm^

    var nc = cols
    var nr = rows
    if nc < 2 or nr < 2 or nc * nr > n:
        var s = Int(sqrt(Float32(n)) + Float32(0.5))
        if s >= 2 and s * s == n:
            nc = s
            nr = s

    if nc >= 2 and nr >= 2 and nc * nr <= n:
        var grid_n = nc * nr
        # Compute smooth averaged vertex normals for the front side
        var nrm_acc = List[Vec3](length=grid_n, fill=Vec3())
        for r in range(nr - 1):
            for c in range(nc - 1):
                var i00 = r * nc + c
                var i10 = i00 + 1
                var i01 = i00 + nc
                var i11 = i01 + 1
                var p00 = mesh.position[i00]
                var p10 = mesh.position[i10]
                var p01 = mesh.position[i01]
                var p11 = mesh.position[i11]
                var fn0 = (p01 - p00).cross(p10 - p00)
                var fn1 = (p11 - p10).cross(p01 - p10)
                nrm_acc[i00] = nrm_acc[i00] + fn0
                nrm_acc[i01] = nrm_acc[i01] + fn0 + fn1
                nrm_acc[i10] = nrm_acc[i10] + fn0 + fn1
                nrm_acc[i11] = nrm_acc[i11] + fn1

        # Emit front vertices [0..grid_n-1] and back vertices [grid_n..2*grid_n-1]
        nm.positions.reserve(grid_n * 6)
        nm.normals.reserve(grid_n * 6)
        nm.texcoords.reserve(grid_n * 4)
        var inv_c = Float32(1.0) / Float32(nc - 1)
        var inv_r = Float32(1.0) / Float32(nr - 1)
        for side in range(2):
            var sgn = Float32(1.0) if side == 0 else Float32(-1.0)
            for r in range(nr):
                for c in range(nc):
                    var idx = r * nc + c
                    var p = mesh.position[idx]
                    var nv = nrm_acc[idx]
                    var nl2 = nv.length_squared()
                    var nrm = (nv * (Float32(1.0) / sqrt(nl2))) if nl2 > Float32(1e-10) else Vec3(0.0, 0.0, 1.0)
                    nrm = nrm * sgn
                    nm.positions.append(p.x)
                    nm.positions.append(p.y)
                    nm.positions.append(p.z)
                    nm.normals.append(nrm.x)
                    nm.normals.append(nrm.y)
                    nm.normals.append(nrm.z)
                    nm.texcoords.append(Float32(c) * inv_c)
                    nm.texcoords.append(Float32(r) * inv_r)

        var quad_cnt = (nc - 1) * (nr - 1)
        nm.indices.reserve(quad_cnt * 12)
        for r in range(nr - 1):
            for c in range(nc - 1):
                var i00 = r * nc + c
                var i10 = i00 + 1
                var i01 = i00 + nc
                var i11 = i01 + 1
                # Front face
                nm.indices.append(i00); nm.indices.append(i01); nm.indices.append(i10)
                nm.indices.append(i10); nm.indices.append(i01); nm.indices.append(i11)
                # Back face (reversed winding, flipped normals)
                var b00 = grid_n + i00
                var b10 = grid_n + i10
                var b01 = grid_n + i01
                var b11 = grid_n + i11
                nm.indices.append(b00); nm.indices.append(b10); nm.indices.append(b01)
                nm.indices.append(b10); nm.indices.append(b11); nm.indices.append(b01)
        _finalize_dynamic_mesh_bounds(nm)
        return nm^

    # Fallback: emit narrow ribbon quads along every XPBD link for non-grid topologies
    var n_links = mesh.links()
    for k in range(n_links):
        var a = mesh.link_a[k]
        var b = mesh.link_b[k]
        if a < 0 or b < 0 or a >= n or b >= n:
            continue
        var pa = mesh.position[a]
        var pb = mesh.position[b]
        var d = pb - pa
        if d.length_squared() < Float32(1e-8):
            continue
        var dir = d.normalized()
        var side_v = perpendicular(dir) * Float32(0.025)
        var nrm = dir.cross(side_v).normalized()
        var v0 = len(nm.positions) // 3
        var pts = [pa - side_v, pa + side_v, pb + side_v, pb - side_v]
        for pi in range(4):
            nm.positions.append(pts[pi].x)
            nm.positions.append(pts[pi].y)
            nm.positions.append(pts[pi].z)
            nm.normals.append(nrm.x)
            nm.normals.append(nrm.y)
            nm.normals.append(nrm.z)
            nm.texcoords.append(Float32(pi & 1))
            nm.texcoords.append(Float32(pi >> 1))
        nm.indices.append(v0); nm.indices.append(v0 + 1); nm.indices.append(v0 + 2)
        nm.indices.append(v0); nm.indices.append(v0 + 2); nm.indices.append(v0 + 3)
    _finalize_dynamic_mesh_bounds(nm)
    return nm^


def build_rope_native_mesh(
    chain: ParticleChain,
    radius: Float32 = 0.04,
    sides: Int = 6,
) -> NativeMesh:
    """Sweeps a parallel-transport closed tube along a live XPBD `ParticleChain`."""
    var nm = NativeMesh()
    var n = chain.count()
    if n < 2:
        return nm^
    var segs = max(4, min(16, sides))
    var r = max(Float32(0.004), radius)

    # Compute smooth tangents and parallel-transport normal/binormal frames
    var tangents = List[Vec3](capacity=n)
    for i in range(n):
        var t: Vec3
        if i == 0:
            t = chain.position[1] - chain.position[0]
        elif i == n - 1:
            t = chain.position[n - 1] - chain.position[n - 2]
        else:
            t = chain.position[i + 1] - chain.position[i - 1]
        var tl2 = t.length_squared()
        tangents.append((t * (Float32(1.0) / sqrt(tl2))) if tl2 > Float32(1e-10) else Vec3(0.0, -1.0, 0.0))

    var cur_n = perpendicular(tangents[0])
    var step_ang = Float32(2.0) * Float32(pi) / Float32(segs)
    var inv_n = Float32(1.0) / Float32(n - 1)
    var inv_s = Float32(1.0) / Float32(segs)

    nm.positions.reserve((n * segs + 2) * 3)
    nm.normals.reserve((n * segs + 2) * 3)
    nm.texcoords.reserve((n * segs + 2) * 2)

    for i in range(n):
        var ti = tangents[i]
        if i > 0:
            # Parallel-transport previous normal onto plane perpendicular to ti
            var proj = cur_n - ti * cur_n.dot(ti)
            var pl2 = proj.length_squared()
            cur_n = (proj * (Float32(1.0) / sqrt(pl2))) if pl2 > Float32(1e-8) else perpendicular(ti)
        var cur_b = ti.cross(cur_n).normalized()
        var p = chain.position[i]
        var v_coord = Float32(i) * inv_n
        for s in range(segs):
            var a = Float32(s) * step_ang
            var rad_n = (cur_n * cos(a) + cur_b * sin(a)).normalized()
            var vp = p + rad_n * r
            nm.positions.append(vp.x)
            nm.positions.append(vp.y)
            nm.positions.append(vp.z)
            nm.normals.append(rad_n.x)
            nm.normals.append(rad_n.y)
            nm.normals.append(rad_n.z)
            nm.texcoords.append(Float32(s) * inv_s)
            nm.texcoords.append(v_coord)

    # Tube wall quads
    nm.indices.reserve(((n - 1) * segs * 2 + segs * 2) * 3)
    for i in range(n - 1):
        var row0 = i * segs
        var row1 = (i + 1) * segs
        for s in range(segs):
            var sn = (s + 1) % segs
            nm.indices.append(row0 + s); nm.indices.append(row1 + s); nm.indices.append(row1 + sn)
            nm.indices.append(row0 + s); nm.indices.append(row1 + sn); nm.indices.append(row0 + sn)

    # End caps
    var c0_idx = n * segs
    var p0 = chain.position[0]
    var n0 = -tangents[0]
    nm.positions.append(p0.x); nm.positions.append(p0.y); nm.positions.append(p0.z)
    nm.normals.append(n0.x); nm.normals.append(n0.y); nm.normals.append(n0.z)
    nm.texcoords.append(Float32(0.5)); nm.texcoords.append(Float32(0.0))

    var c1_idx = c0_idx + 1
    var p1 = chain.position[n - 1]
    var n1 = tangents[n - 1]
    nm.positions.append(p1.x); nm.positions.append(p1.y); nm.positions.append(p1.z)
    nm.normals.append(n1.x); nm.normals.append(n1.y); nm.normals.append(n1.z)
    nm.texcoords.append(Float32(0.5)); nm.texcoords.append(Float32(1.0))

    var last_row = (n - 1) * segs
    for s in range(segs):
        var sn = (s + 1) % segs
        nm.indices.append(c0_idx); nm.indices.append(sn); nm.indices.append(s)
        nm.indices.append(c1_idx); nm.indices.append(last_row + s); nm.indices.append(last_row + sn)

    _finalize_dynamic_mesh_bounds(nm)
    return nm^


def _sys_render_sync_physics_water_wind(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """ECS post-step render-sync system flushing `ShallowWaterGrid` surface deltas/velocities
    (`gpu_dirty = False`) and `WindMirrorBuffer.staging_bytes` (16x8x16 Q8.8) into `RenderWorld`."""
    ref resources = res_ptr[unsafe_offset=0]
    var phys_opt = resources.get_ptr_mut[PhysicsWorld]()
    var rw_opt = resources.get_ptr_mut[RenderWorld]()
    if phys_opt and rw_opt:
        _ = rw_opt.value()[unsafe_offset=0].sync_physics_water_wind(phys_opt.value()[unsafe_offset=0])


struct RenderPhysicsSyncPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Binds `_sys_render_sync_physics_water_wind` onto `PhysicsRenderSyncHookResource` (and
    schedules `flint.render.physics_water_wind_sync` in `STAGE_POST_UPDATE` when `PhysicsPlugin`
    was not registered first) so `ShallowWaterGrid` & `WindMirrorBuffer` stay live in `RenderWorld`."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        if not app.resources.has[RenderWorld]():
            app.insert_resource[RenderWorld](RenderWorld())
        if not app.resources.has[PhysicsRenderSyncHookResource]():
            app.insert_resource[PhysicsRenderSyncHookResource](PhysicsRenderSyncHookResource())
        var hook_opt = app.resources.get_ptr_mut[PhysicsRenderSyncHookResource]()
        if hook_opt:
            hook_opt.value()[unsafe_offset=0].bind(_sys_render_sync_physics_water_wind)
        # If `flint.physics.render_sync` is not already scheduled, add a dedicated POST_UPDATE system
        ref post_sys = app.schedule.stages[STAGE_POST_UPDATE].systems
        var has_sync = False
        for i in range(len(post_sys)):
            if post_sys[i].name == "flint.physics.render_sync" or post_sys[i].name == "flint.render.physics_water_wind_sync":
                has_sync = True
                break
        if not has_sync:
            _ = app.add_system(
                STAGE_POST_UPDATE,
                "flint.render.physics_water_wind_sync",
                _sys_render_sync_physics_water_wind,
                exclusive=True,
            )
