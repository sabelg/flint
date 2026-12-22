"""Flint Engine v3: `64K` GPU Compute Particle & Ribbon Pipeline (`aaa_gpu_particles.mojo`).

Implements a zero-CPU-readback, two-pass `16 x 16` tile-binned GPU particle system stored in
`BIND_AAA_OIT_NODES` (preserving the unified 23-binding AAA descriptor layout):
  1. `gpu_particle_clear_tiles_shader`: Clears `16 x 16` screen-tile bin counts.
  2. `gpu_particle_sim_and_bin_shader` (`65,536` persistent particles):
     - Deterministic ring-buffer spawning from up to `64` `AaaParticleEmitter`s per frame
     - Drag + gravity + 3D curl-noise turbulence + ground/screen-depth restitution bounce
     - Frustum culling & atomic binning into `16 x 16` screen tiles
  3. `gpu_particle_tile_composite_shader` (`group = 16 x 16` with LDS shared-memory preload):
     - `PARTICLE_SPARK_STREAK (0)`: Velocity-stretched blackbody capsule SDF + firework glitter flicker
     - `PARTICLE_WATER_SPRAY (1)`: FBM-eroded wet-tire rooster-tail mist lit live from the `160x90x64` Froxel Prefix-LUT
     - `PARTICLE_DRIFT_SMOKE (2)`: Billowing FBM tire/coaster smoke with soft depth & SH9/sun lighting
     - `PARTICLE_EXHAUST_PLASMA (3)`: Supersonic Mach shock-diamond exhaust plasma cones
     - `PARTICLE_GENERIC (4)`: Soft round (or velocity-stretched) sprite whose color, size and alpha
       blend from start to end over its life; additive or alpha blended, optionally sky/sun lit
     - Writes disocclusion-reactive weights to `b_oit` so `FlintTSR v3` never ghosts moving particles!
"""
from std.math import max, min
from std.memory import bitcast
from flint.core.math import Vec3
from flint.render.spirv import (
    AaaSpirvModule,
    MODEL_FRAGMENT,
    MODEL_GL_COMPUTE,
    MODEL_VERTEX,
    OP_LOAD,
    OP_STORE,
    STORAGE_INPUT,
    STORAGE_OUTPUT,
    emit,
)
from flint.render.aaa_visbuffer import (
    emit_mat4_mul_point,
    emit_projection_scale,
    AAA_MAX_BINDLESS,
    AAA_PUSH_WORDS,
    BIND_AAA_BINDLESS_TEX,
    BIND_AAA_GLOBALS,
    BIND_AAA_HDR_OUT,
    BIND_AAA_HISTORY,
    BIND_AAA_OIT_NODES,
    BIND_AAA_POST_SCRATCH,
    emit_vec3_dot,
)
from flint.render.aaa_ibl import emit_eval_sh9_irradiance
from flint.render.aaa_oit_volumetrics import AAA_OIT_REACTIVE_BASE_WORDS
from flint.render.aaa_froxel_volumetrics import emit_sample_froxel_prefix_lut_spv
from flint.render.aaa_sky_atmosphere import emit_oct_decode_normal_spv
from flint.render.gpu_tile_sort import (
    TILE_SORT_BUCKETS,
    TILE_SORT_EARLY_OUT_T,
    pack_tile_depth_key,
    quantize_depth_u16,
    tile_binned_radix_sort_cpu,
)

comptime AAA_MAX_PARTICLES: Int = 65536
comptime MAX_PARTICLES: Int = 65536
comptime AAA_PARTICLE_WORDS: Int = 16
comptime AAA_MAX_PARTICLE_EMITTERS: Int = 64
comptime AAA_EMITTER_WORDS: Int = 24
comptime AAA_MAX_PARTICLES_PER_TILE: Int = 48

# Particle visual & physical archetypes (exported under both `PARTICLE_*` and `ARCHETYPE_*` names)
comptime PARTICLE_SPARK_STREAK: UInt32 = 0
comptime PARTICLE_WATER_SPRAY: UInt32 = 1
comptime PARTICLE_DRIFT_SMOKE: UInt32 = 2
comptime PARTICLE_EXHAUST_PLASMA: UInt32 = 3
comptime PARTICLE_GENERIC: UInt32 = 4

comptime ARCHETYPE_SPARK: UInt32 = 0
comptime ARCHETYPE_WATER_SPRAY: UInt32 = 1
comptime ARCHETYPE_DRIFT_SMOKE: UInt32 = 2
comptime ARCHETYPE_EXHAUST_PLASMA: UInt32 = 3
comptime ARCHETYPE_GENERIC: UInt32 = 4

# `PARTICLE_GENERIC` flags (`AaaParticleEmitter.flags`)
comptime PARTICLE_FLAG_ADDITIVE: UInt32 = 1  # add light (sparks, glows); otherwise alpha blend over the scene
comptime PARTICLE_FLAG_LIT: UInt32 = 2  # alpha-blended particles take sky + sun light (dust, smoke); otherwise emissive
comptime PARTICLE_FLAG_STRETCH: UInt32 = 4  # stretch along the velocity (streaks)
comptime PARTICLE_FLAG_FLIPBOOK: UInt32 = 8  # sample bindless flipbook/sub-UV sprite sheet
comptime PARTICLE_FLAG_DEPTH_SORTED: UInt32 = 16  # tile-binned 16-bit depth-sorted compositing
comptime PARTICLE_FLAG_SUB_EMITTER: UInt32 = 32  # triggers GPU sub-emitter ring on birth/death/bounce

# Multi-carrier GPU VFX carrier IDs (Flint v6)
comptime VFX_GPU_CARRIER_SPRITE: UInt32 = 0
comptime VFX_GPU_CARRIER_STRIP: UInt32 = 1
comptime VFX_GPU_CARRIER_MESH: UInt32 = 2
comptime VFX_SUB_EMITTER_RING_CAP: Int = 256
comptime VFX_FLIPBOOK_SLOT_NONE: UInt32 = 0xFFFF
# Low mantissa bits of the bounce height that carry the archetype (word 14 of an emitter, 11 of a particle)
comptime _ARCH_MASK: UInt32 = 7
comptime _BOUNCE_MASK: UInt32 = 0xFFFFFFF8


@always_inline
def pack_vfx_emitter_v6_word(
    carrier_kind: UInt32,
    spawn_topology: UInt32,
    flipbook_cols: UInt32,
    flipbook_rows: UInt32,
    flipbook_tex_slot: UInt32,
    mesh_asset_id: Int,
    sub_emitter_target: Int,
) -> UInt32:
    """Packs v6 multi-carrier, spawn-topology, flipbook grid/slot, mesh & sub-emitter metadata into word 23."""
    var ck = carrier_kind & UInt32(0x3)
    var st = spawn_topology & UInt32(0xF)
    var fc = UInt32(max(1, min(16, Int(flipbook_cols))) - 1) & UInt32(0xF)
    var fr = UInt32(max(1, min(16, Int(flipbook_rows))) - 1) & UInt32(0xF)
    var slot = flipbook_tex_slot & UInt32(0xFFFF)
    var has_sub = UInt32(1) if sub_emitter_target >= 0 else UInt32(0)
    var has_mesh = UInt32(1) if mesh_asset_id >= 0 else UInt32(0)
    return (
        ck
        | (st << UInt32(2))
        | (fc << UInt32(6))
        | (fr << UInt32(10))
        | ((slot & UInt32(0x3FFF)) << UInt32(14))
        | (has_sub << UInt32(30))
        | (has_mesh << UInt32(31))
    )


@always_inline
def unpack_vfx_emitter_v6_word(word: UInt32) -> Tuple[UInt32, UInt32, UInt32, UInt32, UInt32, Bool, Bool]:
    """Unpacks `(carrier_kind, spawn_topology, flipbook_cols, flipbook_rows, flipbook_tex_slot, has_sub, has_mesh)`."""
    var ck = word & UInt32(0x3)
    var st = (word >> UInt32(2)) & UInt32(0xF)
    var fc = ((word >> UInt32(6)) & UInt32(0xF)) + UInt32(1)
    var fr = ((word >> UInt32(10)) & UInt32(0xF)) + UInt32(1)
    var raw_slot = (word >> UInt32(14)) & UInt32(0x3FFF)
    var slot = VFX_FLIPBOOK_SLOT_NONE if raw_slot == UInt32(0x3FFF) else raw_slot
    var has_sub = ((word >> UInt32(30)) & UInt32(1)) != UInt32(0)
    var has_mesh = ((word >> UInt32(31)) & UInt32(1)) != UInt32(0)
    return (ck, st, fc, fr, slot, has_sub, has_mesh)


@always_inline
def gpu_particles_base_word_offset(max_pix: Int) -> Int:
    """Base word offset in `BIND_AAA_OIT_NODES` after OIT plumes (`3072`) and reactive mask (`max_pix`)."""
    return 4096 + max_pix


@always_inline
def gpu_particles_emitters_word_offset(max_pix: Int) -> Int:
    return gpu_particles_base_word_offset(max_pix) + 16


@always_inline
def gpu_particles_pool_word_offset(max_pix: Int) -> Int:
    return gpu_particles_emitters_word_offset(max_pix) + AAA_MAX_PARTICLE_EMITTERS * AAA_EMITTER_WORDS


@always_inline
def gpu_particles_tile_counts_word_offset(max_pix: Int) -> Int:
    return gpu_particles_pool_word_offset(max_pix) + AAA_MAX_PARTICLES * AAA_PARTICLE_WORDS


@always_inline
def gpu_particles_tile_count(width: Int, height: Int) -> Int:
    return ((width + 15) // 16) * ((height + 15) // 16)


@always_inline
def gpu_particles_tile_bins_word_offset(max_pix: Int, num_tiles: Int) -> Int:
    return gpu_particles_tile_counts_word_offset(max_pix) + num_tiles


comptime AAA_MAX_RIBBON_CTRL_PTS: Int = 2048
comptime AAA_MAX_MESH_PARTICLES: Int = 256
comptime AAA_MESH_PARTICLE_WORDS: Int = 16
comptime AAA_VFX_RIBBON_IND_WORD: Int = 128
comptime AAA_VFX_MESH_IND_WORD: Int = 136
comptime AAA_VFX_SUB_RING_WORD: Int = 144
comptime AAA_VFX_RIBBON_VERTS_WORDS: Int = AAA_MAX_RIBBON_CTRL_PTS * 16


@always_inline
def gpu_particles_ribbon_pts_word_offset(max_pix: Int, num_tiles: Int) -> Int:
    """Dedicated 8-word/point ribbon control-point slice in `BIND_AAA_OIT_NODES`."""
    return gpu_particles_tile_bins_word_offset(max_pix, num_tiles) + num_tiles * AAA_MAX_PARTICLES_PER_TILE


@always_inline
def gpu_particles_mesh_insts_word_offset(max_pix: Int, num_tiles: Int) -> Int:
    """Dedicated 16-word/instance mesh particle slice in `BIND_AAA_OIT_NODES`."""
    return gpu_particles_ribbon_pts_word_offset(max_pix, num_tiles) + AAA_MAX_RIBBON_CTRL_PTS * 8


@always_inline
def gpu_particles_total_oit_words(max_pix: Int, num_tiles: Int) -> Int:
    return gpu_particles_mesh_insts_word_offset(max_pix, num_tiles) + AAA_MAX_MESH_PARTICLES * AAA_MESH_PARTICLE_WORDS


def reflect_particle_velocity_cpu(vel: Vec3, normal: Vec3, restitution: Float32 = Float32(0.62)) -> Vec3:
    """Physical 3D reflection `reflect(v, n) * restitution` when approaching surface (`dot(v, n) < 0`)."""
    var n_len = normal.length()
    if n_len < Float32(1e-5):
        return vel
    var n = normal * (Float32(1.0) / n_len)
    var v_dot_n = vel.dot(n)
    if v_dot_n >= Float32(0.0):
        return vel
    var r = max(Float32(0.0), min(Float32(1.0), restitution))
    return (vel - n * (Float32(2.0) * v_dot_n)) * r


def mesh_asset_class_to_id(mesh_class: String) -> UInt32:
    """Maps a semantic `mesh_asset_class` string to a GPU procedural shape class ID (0..3)."""
    if mesh_class == "debris" or mesh_class == "cube" or mesh_class == "rock":
        return UInt32(1)
    if mesh_class == "ring" or mesh_class == "disc" or mesh_class == "shock_ring":
        return UInt32(2)
    if mesh_class == "spike" or mesh_class == "needle" or mesh_class == "icicle":
        return UInt32(3)
    return UInt32(0)


struct AaaParticleEmitter(Copyable, Movable):
    """CPU submission descriptor for a GPU compute particle burst or continuous stream."""
    var origin: Vec3
    var spawn_radius: Float32
    var velocity: Vec3
    var velocity_spread: Float32
    var color: Vec3
    var size: Float32
    var lifetime: Float32
    var gravity_scale: Float32
    var drag: Float32
    var bounce_ground_y: Float32
    var spawn_count: Int
    var archetype: UInt32
    # `PARTICLE_GENERIC` only: color, size and alpha blend from start to end over each particle's life
    var end_color: Vec3
    var end_size: Float32
    var alpha: Float32
    var end_alpha: Float32
    var flags: UInt32
    # Flint v6 multi-carrier, spawn-topology, flipbook/sub-UV & sub-emitter descriptors
    var carrier_kind: UInt32
    var spawn_topology: UInt32
    var flipbook_tex_slot: UInt32
    var flipbook_cols: UInt32
    var flipbook_rows: UInt32
    var mesh_asset_id: Int
    var strip_width: Float32
    var sub_emitter_target: Int

    def __init__(
        out self,
        origin: Vec3 = Vec3(0.0, 0.0, 0.0),
        velocity: Vec3 = Vec3(0.0, 2.0, 0.0),
        color: Vec3 = Vec3(1.0, 0.85, 0.55),
        size: Float32 = 0.08,
        lifetime: Float32 = 0.75,
        spawn_count: Int = 32,
        archetype: UInt32 = PARTICLE_SPARK_STREAK,
        spawn_radius: Float32 = 0.08,
        velocity_spread: Float32 = 2.5,
        gravity_scale: Float32 = 1.0,
        drag: Float32 = 1.2,
        bounce_ground_y: Float32 = -1e6,
        end_color: Vec3 = Vec3(-1.0, -1.0, -1.0),
        end_size: Float32 = -1.0,
        alpha: Float32 = 1.0,
        end_alpha: Float32 = 1.0,
        flags: UInt32 = 0,
        carrier_kind: UInt32 = VFX_GPU_CARRIER_SPRITE,
        spawn_topology: UInt32 = 1,
        flipbook_tex_slot: UInt32 = VFX_FLIPBOOK_SLOT_NONE,
        flipbook_cols: UInt32 = 1,
        flipbook_rows: UInt32 = 1,
        mesh_asset_id: Int = -1,
        strip_width: Float32 = 0.15,
        sub_emitter_target: Int = -1,
    ):
        """`end_color` / `end_size` below zero mean "same as the start"."""
        self.origin = origin
        self.spawn_radius = max(Float32(0.0), spawn_radius)
        self.velocity = velocity
        self.velocity_spread = max(Float32(0.0), velocity_spread)
        self.color = color
        self.size = max(Float32(0.008), size)
        self.lifetime = max(Float32(0.02), lifetime)
        self.gravity_scale = gravity_scale
        self.drag = max(Float32(0.0), drag)
        self.bounce_ground_y = bounce_ground_y
        self.spawn_count = max(0, min(8191, spawn_count))
        self.archetype = min(archetype, PARTICLE_GENERIC)
        self.end_color = color if end_color.x < 0 or end_color.y < 0 or end_color.z < 0 else end_color
        self.end_size = self.size if end_size < 0 else max(Float32(0.004), end_size)
        self.alpha = max(Float32(0.0), min(Float32(1.0), alpha))
        self.end_alpha = max(Float32(0.0), min(Float32(1.0), end_alpha))
        self.flags = flags & UInt32(63)
        self.carrier_kind = carrier_kind
        self.spawn_topology = spawn_topology
        self.flipbook_tex_slot = flipbook_tex_slot
        self.flipbook_cols = max(UInt32(1), flipbook_cols)
        self.flipbook_rows = max(UInt32(1), flipbook_rows)
        self.mesh_asset_id = mesh_asset_id
        self.strip_width = max(Float32(0.005), strip_width)
        self.sub_emitter_target = sub_emitter_target

    @staticmethod
    def generic(
        origin: Vec3,
        velocity: Vec3,
        spawn_count: Int,
        color: Vec3 = Vec3(1.0, 1.0, 1.0),
        end_color: Vec3 = Vec3(-1.0, -1.0, -1.0),
        size: Float32 = 0.05,
        end_size: Float32 = -1.0,
        alpha: Float32 = 1.0,
        end_alpha: Float32 = 0.0,
        lifetime: Float32 = 1.0,
        spawn_radius: Float32 = 0.0,
        velocity_spread: Float32 = 1.0,
        gravity_scale: Float32 = 1.0,
        drag: Float32 = 0.0,
        additive: Bool = True,
        lit: Bool = False,
        stretch: Bool = False,
        bounce_ground_y: Float32 = -1e6,
    ) -> AaaParticleEmitter:
        """A `PARTICLE_GENERIC` emitter: `spawn_count` particles this frame, each living about
        `lifetime` s (+-20%), starting at `velocity` plus a random spherical kick of up to
        `velocity_spread` m/s; `gravity_scale` 1 = Earth gravity, negative rises; `drag` 1/s."""
        var fl = UInt32(0)
        if additive:
            fl |= PARTICLE_FLAG_ADDITIVE
        if lit:
            fl |= PARTICLE_FLAG_LIT
        if stretch:
            fl |= PARTICLE_FLAG_STRETCH
        return AaaParticleEmitter(
            origin=origin,
            velocity=velocity,
            color=color,
            size=size,
            lifetime=lifetime,
            spawn_count=spawn_count,
            archetype=PARTICLE_GENERIC,
            spawn_radius=spawn_radius,
            velocity_spread=velocity_spread,
            gravity_scale=gravity_scale,
            drag=drag,
            bounce_ground_y=bounce_ground_y,
            end_color=end_color,
            end_size=end_size,
            alpha=alpha,
            end_alpha=end_alpha,
            flags=fl,
        )

    @staticmethod
    def spark_burst(
        origin: Vec3,
        velocity: Vec3,
        color: Vec3 = Vec3(8.5, 4.2, 1.1),
        spawn_count: Int = 48,
        spread: Float32 = 5.5,
        lifetime: Float32 = 0.85,
        ground_y: Float32 = 0.0,
    ) -> AaaParticleEmitter:
        return AaaParticleEmitter(
            origin=origin,
            velocity=velocity,
            color=color,
            size=Float32(0.045),
            lifetime=lifetime,
            spawn_count=spawn_count,
            archetype=PARTICLE_SPARK_STREAK,
            spawn_radius=Float32(0.06),
            velocity_spread=spread,
            gravity_scale=Float32(1.0),
            drag=Float32(0.85),
            bounce_ground_y=ground_y,
        )

    @staticmethod
    def sparks(
        origin: Vec3,
        velocity: Vec3,
        color: Vec3 = Vec3(8.5, 4.2, 1.1),
        spawn_count: Int = 48,
        spread: Float32 = 5.5,
        lifetime: Float32 = 0.85,
        ground_y: Float32 = 0.0,
    ) -> AaaParticleEmitter:
        return AaaParticleEmitter.spark_burst(origin, velocity, color, spawn_count, spread, lifetime, ground_y)

    @staticmethod
    def water_spray(
        origin: Vec3,
        velocity: Vec3,
        spawn_count: Int = 24,
        size: Float32 = 0.42,
        lifetime: Float32 = 0.55,
        tint: Vec3 = Vec3(0.78, 0.86, 0.95),
    ) -> AaaParticleEmitter:
        return AaaParticleEmitter(
            origin=origin,
            velocity=velocity,
            color=tint,
            size=size,
            lifetime=lifetime,
            spawn_count=spawn_count,
            archetype=PARTICLE_WATER_SPRAY,
            spawn_radius=Float32(0.16),
            velocity_spread=Float32(2.2),
            gravity_scale=Float32(0.45),
            drag=Float32(2.6),
            bounce_ground_y=Float32(-1e6),
        )

    @staticmethod
    def drift_smoke(
        origin: Vec3,
        velocity: Vec3,
        spawn_count: Int = 18,
        size: Float32 = 0.65,
        lifetime: Float32 = 0.95,
        tint: Vec3 = Vec3(0.72, 0.74, 0.78),
    ) -> AaaParticleEmitter:
        return AaaParticleEmitter(
            origin=origin,
            velocity=velocity,
            color=tint,
            size=size,
            lifetime=lifetime,
            spawn_count=spawn_count,
            archetype=PARTICLE_DRIFT_SMOKE,
            spawn_radius=Float32(0.20),
            velocity_spread=Float32(1.6),
            gravity_scale=Float32(-0.18),
            drag=Float32(2.2),
            bounce_ground_y=Float32(-1e6),
        )

    @staticmethod
    def exhaust_plasma(
        origin: Vec3,
        velocity: Vec3,
        color: Vec3 = Vec3(2.4, 4.8, 12.0),
        spawn_count: Int = 16,
        size: Float32 = 0.14,
        lifetime: Float32 = 0.14,
    ) -> AaaParticleEmitter:
        return AaaParticleEmitter(
            origin=origin,
            velocity=velocity,
            color=color,
            size=size,
            lifetime=lifetime,
            spawn_count=spawn_count,
            archetype=PARTICLE_EXHAUST_PLASMA,
            spawn_radius=Float32(0.03),
            velocity_spread=Float32(0.65),
            gravity_scale=Float32(0.0),
            drag=Float32(0.5),
            bounce_ground_y=Float32(-1e6),
        )

    def append_words(self, mut out: List[UInt32], ring_start: Int):
        out.append(bitcast[DType.uint32](self.origin.x))
        out.append(bitcast[DType.uint32](self.origin.y))
        out.append(bitcast[DType.uint32](self.origin.z))
        out.append(bitcast[DType.uint32](self.spawn_radius))
        out.append(bitcast[DType.uint32](self.velocity.x))
        out.append(bitcast[DType.uint32](self.velocity.y))
        out.append(bitcast[DType.uint32](self.velocity.z))
        out.append(bitcast[DType.uint32](self.velocity_spread))
        out.append(bitcast[DType.uint32](self.color.x))
        out.append(bitcast[DType.uint32](self.color.y))
        out.append(bitcast[DType.uint32](self.color.z))
        out.append(bitcast[DType.uint32](self.size))
        out.append(bitcast[DType.uint32](self.lifetime))
        out.append(bitcast[DType.uint32](self.gravity_scale))
        var clean_by = bitcast[DType.uint32](self.bounce_ground_y) & _BOUNCE_MASK
        out.append(clean_by | (self.archetype & _ARCH_MASK))
        var drag_cl = max(Float32(0.0), min(Float32(15.0), self.drag))
        var drag_u4 = UInt32(Int(drag_cl * Float32(16.0) + Float32(0.5))) & UInt32(0xFF)
        var cnt_u8 = UInt32(min(255, max(0, self.spawn_count)))
        # Word 14 holds bounce_y | archetype; Word 15 holds `(ring_start << 16) | (spawn_cnt_12 << 4) | drag_hi`
        var cnt_u12 = UInt32(min(4095, max(0, self.spawn_count)))
        var drag_nib = UInt32(min(15, Int(drag_cl * Float32(2.0) + Float32(0.5))))
        _ = drag_u4
        _ = cnt_u8
        var meta15 = ((UInt32(ring_start) & UInt32(0xFFFF)) << 16) | (cnt_u12 << 4) | drag_nib
        out.append(meta15)
        # Words 16..23: end color, end size, start / end alpha, full v6 flags, packed v6 carrier/topology/flipbook word
        out.append(bitcast[DType.uint32](self.end_color.x))
        out.append(bitcast[DType.uint32](self.end_color.y))
        out.append(bitcast[DType.uint32](self.end_color.z))
        out.append(bitcast[DType.uint32](self.end_size))
        out.append(bitcast[DType.uint32](self.alpha))
        out.append(bitcast[DType.uint32](self.end_alpha))
        out.append(self.flags)
        out.append(
            pack_vfx_emitter_v6_word(
                self.carrier_kind,
                self.spawn_topology,
                self.flipbook_cols,
                self.flipbook_rows,
                self.flipbook_tex_slot,
                self.mesh_asset_id,
                self.sub_emitter_target,
            )
        )


@always_inline
def _emit_pcg_f01(mut s: AaaSpirvModule, seed_in: UInt32) -> Tuple[UInt32, UInt32]:
    var st = s.iadd(s.imul(seed_in, s.uint(747796405)), s.uint(2891336453))
    var wd = s.imul(s.bit_xor(s.shr(st, s.iadd(s.shr(st, s.uint(28)), s.uint(4))), st), s.uint(277803737))
    var res = s.bit_xor(s.shr(wd, s.uint(22)), wd)
    var f01 = s.fmul(s.float_from_uint(s.bit_and(res, s.uint(0x00FFFFFF))), s.float(1.0 / 16777216.0))
    return (res, f01)


def gpu_particle_clear_tiles_shader() -> List[UInt32]:
    """Clears `16 x 16` screen-tile particle counters before simulation (`group = 64 x 1`).
    Push[0] = tile_counts_off, Push[1] = num_tiles.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=64, group_height=1, push_words=AAA_PUSH_WORDS)
    var b_oit = s.buffer(BIND_AAA_OIT_NODES)
    var tid = s.invocation_axis(0)
    var counts_off = s.push_word(0)
    var num_tiles = s.push_word(1)
    s.return_if(s.uge(tid, num_tiles))
    s.store_word(b_oit, s.iadd(counts_off, tid), s.uint(0))
    return s.finish()


def gpu_particle_sim_and_bin_shader() -> List[UInt32]:
    """Pass 1 (`65,536` threads, `group = 64 x 1`, `1024` workgroups):
    Spawns ring-buffered particles from up to `64` CPU emitters, consumes GPU sub-emitter ring
    triggers (`BIND_AAA_POST_SCRATCH[sub_ring_off..]`) & indirect ribbon/mesh draw args
    (`BIND_AAA_POST_SCRATCH[ind_args_off..]`), integrates drag + gravity + 3D curl turbulence +
    wet-road/depth restitution bounce, and bins into `16 x 16` screen tiles!
    Push[0]=render_w, Push[1]=render_h, Push[2]=dt_sec, Push[3]=emitter_count,
    Push[4]=emitters_off, Push[5]=pool_off, Push[6]=tile_counts_off, Push[7]=tile_bins_off,
    Push[8]=sub_ring_off (0=disabled, 80=live), Push[9]=ind_args_off (0=disabled, 64=live).
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=64, group_height=1, push_words=AAA_PUSH_WORDS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_oit = s.buffer(BIND_AAA_OIT_NODES)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)

    var pid = s.invocation_axis(0)
    s.return_if(s.uge(pid, s.uint(UInt32(AAA_MAX_PARTICLES))))

    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var dt = s.nclamp(s.push_float(2), s.float(0.0005), s.float(0.10))
    var em_cnt = s.umin(s.push_word(3), s.uint(UInt32(AAA_MAX_PARTICLE_EMITTERS)))
    var em_base_off = s.push_word(4)
    var pool_off = s.push_word(5)
    var counts_off = s.push_word(6)
    var bins_off = s.push_word(7)
    var sub_ring_off = s.push_word(8)

    var frame_idx = s.load_word(b_globals, s.uint(100))
    var p_off = s.iadd(pool_off, s.imul(pid, s.uint(UInt32(AAA_PARTICLE_WORDS))))

    # 1. Check if `pid` is newly spawned by any active emitter `[0 .. em_cnt - 1]` this frame
    var ei_v = s.uvar(s.uint(0))
    s.begin_loop()
    var ei = s.load_u(ei_v)
    s.break_if(s.uge(ei, em_cnt))
    var e_off = s.iadd(em_base_off, s.imul(ei, s.uint(UInt32(AAA_EMITTER_WORDS))))
    var meta15 = s.load_word(b_oit, s.iadd(e_off, s.uint(15)))
    var ring_st = s.shr(meta15, s.uint(16))
    var sp_cnt = s.bit_and(s.shr(meta15, s.uint(4)), s.uint(0xFFF))
    var rel_slot = s.bit_and(s.isub(pid, ring_st), s.uint(0xFFFF))

    s.begin_if(s.ult(rel_slot, sp_cnt))
    var seed0 = s.bit_xor(s.imul(pid, s.uint(747796405)), s.imul(s.iadd(frame_idx, s.uint(1)), s.uint(19349663)))
    var r0 = _emit_pcg_f01(s, seed0)
    var r1 = _emit_pcg_f01(s, r0[0])
    var r2 = _emit_pcg_f01(s, r1[0])
    var r3 = _emit_pcg_f01(s, r2[0])
    var r4 = _emit_pcg_f01(s, r3[0])
    var r5 = _emit_pcg_f01(s, r4[0])

    var ox = s.load_float(b_oit, e_off)
    var oy = s.load_float(b_oit, s.iadd(e_off, s.uint(1)))
    var oz = s.load_float(b_oit, s.iadd(e_off, s.uint(2)))
    var srad = s.load_float(b_oit, s.iadd(e_off, s.uint(3)))
    var vx0 = s.load_float(b_oit, s.iadd(e_off, s.uint(4)))
    var vy0 = s.load_float(b_oit, s.iadd(e_off, s.uint(5)))
    var vz0 = s.load_float(b_oit, s.iadd(e_off, s.uint(6)))
    var vsp = s.load_float(b_oit, s.iadd(e_off, s.uint(7)))
    var cr_e = s.load_float(b_oit, s.iadd(e_off, s.uint(8)))
    var cg_e = s.load_float(b_oit, s.iadd(e_off, s.uint(9)))
    var cb_e = s.load_float(b_oit, s.iadd(e_off, s.uint(10)))
    var sz_e = s.load_float(b_oit, s.iadd(e_off, s.uint(11)))
    var life_e = s.load_float(b_oit, s.iadd(e_off, s.uint(12)))
    var grav_e = s.load_float(b_oit, s.iadd(e_off, s.uint(13)))
    var w14_e = s.load_word(b_oit, s.iadd(e_off, s.uint(14)))
    var drag_e = s.fmul(s.float_from_uint(s.bit_and(meta15, s.uint(0xF))), s.float(0.5))

    # Uniform spherical jitter for natural non-boxy radial bursts!
    var z_sp = s.fma(r0[1], s.float(2.0), s.float(-1.0))
    var phi_sp = s.fmul(r1[1], s.float(6.2831853))
    var r_xy = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fmul(z_sp, z_sp))))
    var dx_s = s.fmul(r_xy, s.fcos(phi_sp))
    var dy_s = z_sp
    var dz_s = s.fmul(r_xy, s.fsin(phi_sp))
    var rad_j = s.fmul(srad, s.fsqrt(r2[1]))
    var spd_j = s.fmul(vsp, s.fma(r3[1], s.float(0.75), s.float(0.25)))

    var sp_px = s.fma(dx_s, rad_j, ox)
    var sp_py = s.fma(dy_s, rad_j, oy)
    var sp_pz = s.fma(dz_s, rad_j, oz)
    var sp_vx = s.fma(dx_s, spd_j, vx0)
    var sp_vy = s.fma(dy_s, spd_j, vy0)
    var sp_vz = s.fma(dz_s, spd_j, vz0)
    var life_j = s.fmul(life_e, s.fma(r4[1], s.float(0.40), s.float(0.80)))
    var sz_jit = s.fma(r5[1], s.float(0.36), s.float(0.82))
    var sz_j = s.fmul(sz_e, sz_jit)
    # Sub-frame staggered initial age `[0 .. 0.5*dt]` prevents discrete emission banding at high speed
    var init_age = s.fmul(r0[1], s.fmul(dt, s.float(0.5)))

    s.store_float(b_oit, p_off, sp_px)
    s.store_float(b_oit, s.iadd(p_off, s.uint(1)), sp_py)
    s.store_float(b_oit, s.iadd(p_off, s.uint(2)), sp_pz)
    s.store_float(b_oit, s.iadd(p_off, s.uint(3)), sp_vx)
    s.store_float(b_oit, s.iadd(p_off, s.uint(4)), sp_vy)
    s.store_float(b_oit, s.iadd(p_off, s.uint(5)), sp_vz)
    s.store_float(b_oit, s.iadd(p_off, s.uint(6)), init_age)
    s.store_float(b_oit, s.iadd(p_off, s.uint(7)), life_j)
    s.store_word(b_oit, s.iadd(p_off, s.uint(8)), s.pack_f16x2(cr_e, cg_e))
    s.store_word(b_oit, s.iadd(p_off, s.uint(9)), s.pack_f16x2(cb_e, sz_j))
    s.store_word(b_oit, s.iadd(p_off, s.uint(10)), s.pack_f16x2(grav_e, drag_e))
    s.store_word(b_oit, s.iadd(p_off, s.uint(11)), w14_e)
    # Generic over-life words: end color (12, 13), end size (13), start / end alpha (14), flags (15)
    var ecr = s.load_float(b_oit, s.iadd(e_off, s.uint(16)))
    var ecg = s.load_float(b_oit, s.iadd(e_off, s.uint(17)))
    var ecb = s.load_float(b_oit, s.iadd(e_off, s.uint(18)))
    var esz = s.fmul(s.load_float(b_oit, s.iadd(e_off, s.uint(19))), sz_jit)
    s.store_word(b_oit, s.iadd(p_off, s.uint(12)), s.pack_f16x2(ecr, ecg))
    s.store_word(b_oit, s.iadd(p_off, s.uint(13)), s.pack_f16x2(ecb, esz))
    s.store_word(b_oit, s.iadd(p_off, s.uint(14)), s.pack_f16x2(s.load_float(b_oit, s.iadd(e_off, s.uint(20))), s.load_float(b_oit, s.iadd(e_off, s.uint(21)))))
    # Pack particle word 15 keeping exact `pack_vfx_emitter_v6_word` bit offsets:
    #   bits 0..5   = particle flags (`fl_w22 & 0x3F`)
    #   bits 6..9   = `flipbook_cols - 1`
    #   bits 10..13 = `flipbook_rows - 1`
    #   bits 14..27 = `flipbook_tex_slot` (full 14 bits unmasked, `0x3FFF` = none)
    #   bits 28..31 = carrier / sub-emitter / mesh flags from `v6_w23`
    var fl_w22 = s.bit_and(s.load_word(b_oit, s.iadd(e_off, s.uint(22))), s.uint(0x3F))
    var v6_w23 = s.load_word(b_oit, s.iadd(e_off, s.uint(23)))
    var p_w15 = s.bit_or(fl_w22, s.bit_and(v6_w23, s.uint(0xFFFFFFC0)))
    s.store_word(b_oit, s.iadd(p_off, s.uint(15)), p_w15)
    s.end_if()

    s.store(ei_v, s.iadd(ei, s.uint(1)))
    s.end_loop()

    # 1b. Consume GPU Sub-Emitter Ring Triggers (`BIND_AAA_POST_SCRATCH[sub_ring_off..]`)
    # Top 512 ring slots (`pid in [65024..65535]`, 8 child particles per trigger * 64 triggers)
    s.begin_if(s.logical_and(s.ine(sub_ring_off, s.uint(0)), s.uge(pid, s.uint(65024))))
    var sub_cnt = s.umin(s.load_word(b_post, sub_ring_off), s.uint(64))
    var trig_i = s.shr(s.isub(pid, s.uint(65024)), s.uint(3))
    s.begin_if(s.ult(trig_i, sub_cnt))
    var rbase = s.iadd(sub_ring_off, s.iadd(s.uint(4), s.imul(trig_i, s.uint(4))))
    var sox = s.load_float(b_post, rbase)
    var soy = s.load_float(b_post, s.iadd(rbase, s.uint(1)))
    var soz = s.load_float(b_post, s.iadd(rbase, s.uint(2)))
    var sseed = s.bit_xor(s.imul(pid, s.uint(2654435761)), s.imul(s.iadd(frame_idx, s.uint(1)), s.uint(2246822519)))
    var sr0 = _emit_pcg_f01(s, sseed)
    var sr1 = _emit_pcg_f01(s, sr0[0])
    var sr2 = _emit_pcg_f01(s, sr1[0])
    var sz_s = s.fma(sr0[1], s.float(2.0), s.float(-1.0))
    var sphi = s.fmul(sr1[1], s.float(6.2831853))
    var srxy = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fmul(sz_s, sz_s))))
    var sspd = s.fma(sr2[1], s.float(2.4), s.float(0.9))
    s.store_float(b_oit, p_off, sox)
    s.store_float(b_oit, s.iadd(p_off, s.uint(1)), soy)
    s.store_float(b_oit, s.iadd(p_off, s.uint(2)), soz)
    s.store_float(b_oit, s.iadd(p_off, s.uint(3)), s.fmul(s.fmul(srxy, s.fcos(sphi)), sspd))
    s.store_float(b_oit, s.iadd(p_off, s.uint(4)), s.fma(sz_s, sspd, s.float(1.2)))
    s.store_float(b_oit, s.iadd(p_off, s.uint(5)), s.fmul(s.fmul(srxy, s.fsin(sphi)), sspd))
    s.store_float(b_oit, s.iadd(p_off, s.uint(6)), s.float(0.0))
    s.store_float(b_oit, s.iadd(p_off, s.uint(7)), s.fma(sr2[1], s.float(0.25), s.float(0.30)))
    s.store_word(b_oit, s.iadd(p_off, s.uint(8)), s.pack_f16x2(s.float(1.0), s.float(0.65)))
    s.store_word(b_oit, s.iadd(p_off, s.uint(9)), s.pack_f16x2(s.float(0.25), s.float(0.06)))
    s.store_word(b_oit, s.iadd(p_off, s.uint(10)), s.pack_f16x2(s.float(0.85), s.float(1.2)))
    s.store_word(b_oit, s.iadd(p_off, s.uint(11)), s.uint(PARTICLE_GENERIC))
    s.store_word(b_oit, s.iadd(p_off, s.uint(12)), s.pack_f16x2(s.float(1.0), s.float(0.25)))
    s.store_word(b_oit, s.iadd(p_off, s.uint(13)), s.pack_f16x2(s.float(0.05), s.float(0.015)))
    s.store_word(b_oit, s.iadd(p_off, s.uint(14)), s.pack_f16x2(s.float(0.95), s.float(0.0)))
    s.store_word(b_oit, s.iadd(p_off, s.uint(15)), s.uint(PARTICLE_FLAG_ADDITIVE | PARTICLE_FLAG_STRETCH))
    s.end_if()
    s.end_if()

    # 2. Simulate active particles (`lifetime > 0 && age < lifetime`)
    var life = s.load_float(b_oit, s.iadd(p_off, s.uint(7)))
    s.return_if(s.fle(life, s.float(1e-4)))
    var age = s.fadd(s.load_float(b_oit, s.iadd(p_off, s.uint(6))), dt)
    s.begin_if(s.fge(age, life))
    # Emit GPU sub-emitter death trigger when `PARTICLE_FLAG_SUB_EMITTER` is set
    var d_w15 = s.load_word(b_oit, s.iadd(p_off, s.uint(15)))
    s.begin_if(s.logical_and(s.ine(sub_ring_off, s.uint(0)), s.ine(s.bit_and(d_w15, s.uint(PARTICLE_FLAG_SUB_EMITTER)), s.uint(0))))
    var d_tkt = s.umod(s.atomic_add_word(b_post, sub_ring_off, s.uint(1)), s.uint(64))
    var d_rb = s.iadd(sub_ring_off, s.iadd(s.uint(4), s.imul(d_tkt, s.uint(4))))
    s.store_float(b_post, d_rb, s.load_float(b_oit, p_off))
    s.store_float(b_post, s.iadd(d_rb, s.uint(1)), s.load_float(b_oit, s.iadd(p_off, s.uint(1))))
    s.store_float(b_post, s.iadd(d_rb, s.uint(2)), s.load_float(b_oit, s.iadd(p_off, s.uint(2))))
    s.store_word(b_post, s.iadd(d_rb, s.uint(3)), pid)
    s.end_if()
    s.store_float(b_oit, s.iadd(p_off, s.uint(7)), s.float(0.0))
    s.end_if()
    s.return_if(s.fge(age, life))

    var px_w = s.fvar(s.load_float(b_oit, p_off))
    var py_w = s.fvar(s.load_float(b_oit, s.iadd(p_off, s.uint(1))))
    var pz_w = s.fvar(s.load_float(b_oit, s.iadd(p_off, s.uint(2))))
    var vx_w = s.fvar(s.load_float(b_oit, s.iadd(p_off, s.uint(3))))
    var vy_w = s.fvar(s.load_float(b_oit, s.iadd(p_off, s.uint(4))))
    var vz_w = s.fvar(s.load_float(b_oit, s.iadd(p_off, s.uint(5))))

    var p9 = s.unpack_f16x2(s.load_word(b_oit, s.iadd(p_off, s.uint(9))))
    var p10 = s.unpack_f16x2(s.load_word(b_oit, s.iadd(p_off, s.uint(10))))
    var w11 = s.load_word(b_oit, s.iadd(p_off, s.uint(11)))
    var p_size = p9[1]
    var grav_sc = p10[0]
    var drag_k = p10[1]
    var arch = s.bit_and(w11, s.uint(_ARCH_MASK))
    var bounce_y = s.bitcast_float(s.bit_and(w11, s.uint(_BOUNCE_MASK)))
    var is_gen = s.ieq(arch, s.uint(PARTICLE_GENERIC))
    var gen_flags = s.load_word(b_oit, s.iadd(p_off, s.uint(15)))

    var damp = s.exp2(s.fmul(s.fmul(drag_k, dt), s.float(-1.442695)))
    var nvx = s.fvar(s.fmul(s.load_f(vx_w), damp))
    var nvy = s.fvar(s.fma(s.float(-9.81), s.fmul(grav_sc, dt), s.fmul(s.load_f(vy_w), damp)))
    var nvz = s.fvar(s.fmul(s.load_f(vz_w), damp))

    # Ambient Wind Advection (`b_globals[128..130]`) + Divergence-Free 3D Curl Turbulence on spray/smoke/contrails
    var is_mist = s.logical_or(s.ieq(arch, s.uint(1)), s.ieq(arch, s.uint(2)))
    s.begin_if(is_mist)
    var wind_x = s.load_float(b_globals, s.uint(128))
    var wind_y = s.load_float(b_globals, s.uint(129))
    var wind_z = s.load_float(b_globals, s.uint(130))
    var wind_couple = s.fsub(s.float(1.0), damp)
    s.store(nvx, s.fma(wind_x, wind_couple, s.load_f(nvx)))
    s.store(nvy, s.fma(wind_y, wind_couple, s.load_f(nvy)))
    s.store(nvz, s.fma(wind_z, wind_couple, s.load_f(nvz)))

    var time_s = s.load_float(b_globals, s.uint(123))
    var wx_c = s.fsub(s.load_f(px_w), s.fmul(wind_x, s.fmul(time_s, s.float(0.25))))
    var wy_c = s.fsub(s.load_f(py_w), s.fmul(wind_y, s.fmul(time_s, s.float(0.25))))
    var wz_c = s.fsub(s.load_f(pz_w), s.fmul(wind_z, s.fmul(time_s, s.float(0.25))))
    var cx_t = s.fsin(s.fma(wy_c, s.float(1.7), s.fma(wz_c, s.float(1.3), s.fmul(time_s, s.float(2.4)))))
    var cy_t = s.fcos(s.fma(wx_c, s.float(1.5), s.fsub(s.fmul(wz_c, s.float(1.9)), s.fmul(time_s, s.float(2.1)))))
    var cz_t = s.fsin(s.fma(wx_c, s.float(1.8), s.fma(wy_c, s.float(-1.4), s.fmul(time_s, s.float(2.6)))))
    var turb_dt = s.fmul(dt, s.float(4.5))
    s.store(nvx, s.fma(cx_t, turb_dt, s.load_f(nvx)))
    s.store(nvy, s.fma(cy_t, s.fmul(turb_dt, s.float(0.65)), s.load_f(nvy)))
    s.store(nvz, s.fma(cz_t, turb_dt, s.load_f(nvz)))
    s.end_if()

    var npx = s.fvar(s.fma(s.load_f(nvx), dt, s.load_f(px_w)))
    var npy = s.fvar(s.fma(s.load_f(nvy), dt, s.load_f(py_w)))
    var npz = s.fvar(s.fma(s.load_f(nvz), dt, s.load_f(pz_w)))

    # Ground-plane restitution bounce for sparks and generic particles (`bounce_y > -1e5`)
    s.begin_if(s.logical_and(s.logical_or(s.ieq(arch, s.uint(0)), is_gen), s.fgt(bounce_y, s.float(-1e5))))
    var g_lim = s.fadd(bounce_y, s.float(0.02))
    s.begin_if(s.logical_and(s.flt(s.load_f(npy), g_lim), s.flt(s.load_f(nvy), s.float(0.0))))
    s.store(npy, g_lim)
    s.store(nvy, s.fmul(s.fneg(s.load_f(nvy)), s.float(0.58)))
    s.store(nvx, s.fmul(s.load_f(nvx), s.float(0.82)))
    s.store(nvz, s.fmul(s.load_f(nvz), s.float(0.82)))
    s.end_if()
    s.end_if()

    # Camera projection & screen-depth spark bounce + `16 x 16` tile binning
    var cam_x = s.load_float(b_globals, s.uint(32))
    var cam_y = s.load_float(b_globals, s.uint(33))
    var cam_z = s.load_float(b_globals, s.uint(34))
    var near_z = s.nmax(s.float(0.10), s.load_float(b_globals, s.uint(35)))
    var fwd_x = s.load_float(b_globals, s.uint(36))
    var fwd_y = s.load_float(b_globals, s.uint(37))
    var fwd_z = s.load_float(b_globals, s.uint(38))
    var tan_x = s.nmax(s.float(0.1), s.load_float(b_globals, s.uint(39)))
    var rgt_x = s.load_float(b_globals, s.uint(40))
    var rgt_y = s.load_float(b_globals, s.uint(41))
    var rgt_z = s.load_float(b_globals, s.uint(42))
    var tan_y = s.nmax(s.float(0.1), s.load_float(b_globals, s.uint(43)))
    var up_x = s.load_float(b_globals, s.uint(44))
    var up_y = s.load_float(b_globals, s.uint(45))
    var up_z = s.load_float(b_globals, s.uint(46))

    var rx_c = s.fsub(s.load_f(npx), cam_x)
    var ry_c = s.fsub(s.load_f(npy), cam_y)
    var rz_c = s.fsub(s.load_f(npz), cam_z)
    var vz_c = emit_vec3_dot(s, rx_c, ry_c, rz_c, fwd_x, fwd_y, fwd_z)

    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)

    s.begin_if(s.fgt(vz_c, near_z))
    var vx_c = emit_vec3_dot(s, rx_c, ry_c, rz_c, rgt_x, rgt_y, rgt_z)
    var vy_c = emit_vec3_dot(s, rx_c, ry_c, rz_c, up_x, up_y, up_z)
    var u_sc = s.fma(s.fdiv(vx_c, s.fmul(emit_projection_scale(s, b_globals, vz_c), tan_x)), s.float(0.5), s.float(0.5))
    var v_sc = s.fma(s.fneg(s.fdiv(vy_c, s.fmul(emit_projection_scale(s, b_globals, vz_c), tan_y))), s.float(0.5), s.float(0.5))

    # Screen-depth physical 3D restitution bounce for sparks, water spray, and colliding generic particles
    var in_scr = s.logical_and(
        s.logical_and(s.fgt(u_sc, s.float(0.01)), s.flt(u_sc, s.float(0.99))),
        s.logical_and(s.fgt(v_sc, s.float(0.01)), s.flt(v_sc, s.float(0.99))),
    )
    var can_depth_collide = s.logical_or(
        s.ieq(arch, s.uint(0)),
        s.logical_or(
            s.ieq(arch, s.uint(1)),
            s.logical_and(is_gen, s.fgt(bounce_y, s.float(-1e5))),
        ),
    )
    s.begin_if(s.logical_and(can_depth_collide, in_scr))
    var spx_u = s.umin(s.isub(w_u, s.uint(1)), s.saturate_uint(s.fmul(u_sc, fw)))
    var spy_u = s.umin(s.isub(h_u, s.uint(1)), s.saturate_uint(s.fmul(v_sc, fh)))
    var h_b = s.imul(s.iadd(s.imul(spy_u, w_u), spx_u), s.uint(8))
    var z_s = s.load_float(b_hdr, s.iadd(h_b, s.uint(3)))
    var hit_depth = s.logical_and(s.fgt(vz_c, z_s), s.flt(vz_c, s.fadd(z_s, s.float(0.55))))
    s.begin_if(hit_depth)
    # Reconstruct full 3D unit surface normal `(nx, ny, nz)` from octahedral `b_hdr[6..7]`
    var oct_nx = s.load_float(b_hdr, s.iadd(h_b, s.uint(6)))
    var oct_ny = s.load_float(b_hdr, s.iadd(h_b, s.uint(7)))
    var dec_n = emit_oct_decode_normal_spv(s, oct_nx, oct_ny)
    var snx = dec_n[0]
    var sny = dec_n[1]
    var snz = dec_n[2]
    var cvx = s.load_f(nvx)
    var cvy = s.load_f(nvy)
    var cvz = s.load_f(nvz)
    var v_dot_n = emit_vec3_dot(s, cvx, cvy, cvz, snx, sny, snz)
    s.begin_if(s.flt(v_dot_n, s.float(0.0)))
    # Physical 3D reflection: `v' = (v - 2 * dot(v, n) * n) * restitution`
    var rest = s.select_f(s.ieq(arch, s.uint(1)), s.float(0.38), s.float(0.62))
    var two_vn = s.fmul(s.float(2.0), v_dot_n)
    s.store(nvx, s.fmul(s.fsub(cvx, s.fmul(two_vn, snx)), rest))
    s.store(nvy, s.fmul(s.fsub(cvy, s.fmul(two_vn, sny)), rest))
    s.store(nvz, s.fmul(s.fsub(cvz, s.fmul(two_vn, snz)), rest))
    s.store(npx, s.fma(snx, s.float(0.025), s.load_f(npx)))
    s.store(npy, s.fma(sny, s.float(0.025), s.load_f(npy)))
    s.store(npz, s.fma(snz, s.float(0.025), s.load_f(npz)))
    s.end_if()
    s.end_if()
    s.end_if()

    # Persist updated state
    s.store_float(b_oit, p_off, s.load_f(npx))
    s.store_float(b_oit, s.iadd(p_off, s.uint(1)), s.load_f(npy))
    s.store_float(b_oit, s.iadd(p_off, s.uint(2)), s.load_f(npz))
    s.store_float(b_oit, s.iadd(p_off, s.uint(3)), s.load_f(nvx))
    s.store_float(b_oit, s.iadd(p_off, s.uint(4)), s.load_f(nvy))
    s.store_float(b_oit, s.iadd(p_off, s.uint(5)), s.load_f(nvz))
    s.store_float(b_oit, s.iadd(p_off, s.uint(6)), age)

    # Expand puff size slightly over lifetime for mist/smoke (`arch == 1 || arch == 2`)
    var life_t = s.nclamp(s.fdiv(age, s.nmax(s.float(1e-3), life)), s.float(0.0), s.float(1.0))
    var gen_rad = s.fma(s.fsub(s.unpack_f16x2(s.load_word(b_oit, s.iadd(p_off, s.uint(13))))[1], p_size), life_t, p_size)
    var eff_rad_m = s.select_f(is_gen, gen_rad, s.select_f(is_mist, s.fmul(p_size, s.fma(life_t, s.float(1.15), s.float(0.65))), p_size))
    var px_per_m = s.fdiv(fh, s.nmax(s.float(0.05), s.fmul(s.float(2.0), s.fmul(emit_projection_scale(s, b_globals, vz_c), tan_y))))
    var rad_px = s.nclamp(s.fmul(eff_rad_m, px_per_m), s.float(1.5), s.float(128.0))

    # Include velocity streak tail in screen-space bounding box for `SPARK_STREAK (0)` & `EXHAUST_PLASMA (3)`
    var cx_px = s.fmul(u_sc, fw)
    var cy_px = s.fmul(v_sc, fh)
    var tx_px = s.fvar(cx_px)
    var ty_px = s.fvar(cy_px)
    var gen_stretch = s.logical_and(is_gen, s.ine(s.bit_and(gen_flags, s.uint(PARTICLE_FLAG_STRETCH)), s.uint(0)))
    var is_streak = s.logical_or(s.logical_or(s.ieq(arch, s.uint(0)), s.ieq(arch, s.uint(3))), gen_stretch)
    s.begin_if(is_streak)
    var tail_dt = s.select_f(s.ieq(arch, s.uint(3)), s.float(0.024), s.float(0.036))
    var tpx_w = s.fsub(s.load_f(npx), s.fmul(s.load_f(nvx), tail_dt))
    var tpy_w = s.fsub(s.load_f(npy), s.fmul(s.load_f(nvy), tail_dt))
    var tpz_w = s.fsub(s.load_f(npz), s.fmul(s.load_f(nvz), tail_dt))
    var trx = s.fsub(tpx_w, cam_x); var try_v = s.fsub(tpy_w, cam_y); var trz = s.fsub(tpz_w, cam_z)
    var tvz = s.nmax(near_z, emit_vec3_dot(s, trx, try_v, trz, fwd_x, fwd_y, fwd_z))
    var tvx = emit_vec3_dot(s, trx, try_v, trz, rgt_x, rgt_y, rgt_z)
    var tvy = emit_vec3_dot(s, trx, try_v, trz, up_x, up_y, up_z)
    var tu_s = s.fma(s.fdiv(tvx, s.fmul(emit_projection_scale(s, b_globals, tvz), tan_x)), s.float(0.5), s.float(0.5))
    var tv_s = s.fma(s.fneg(s.fdiv(tvy, s.fmul(emit_projection_scale(s, b_globals, tvz), tan_y))), s.float(0.5), s.float(0.5))
    # Cap screen tail length to 42 px so tile span stays compact
    var dx_tl = s.nclamp(s.fsub( s.fmul(tu_s, fw), cx_px), s.float(-42.0), s.float(42.0))
    var dy_tl = s.nclamp(s.fsub( s.fmul(tv_s, fh), cy_px), s.float(-42.0), s.float(42.0))
    s.store(tx_px, s.fadd(cx_px, dx_tl))
    s.store(ty_px, s.fadd(cy_px, dy_tl))
    s.end_if()

    var min_x = s.fsub(s.nmin(cx_px, s.load_f(tx_px)), rad_px)
    var max_x = s.fadd(s.nmax(cx_px, s.load_f(tx_px)), rad_px)
    var min_y = s.fsub(s.nmin(cy_px, s.load_f(ty_px)), rad_px)
    var max_y = s.fadd(s.nmax(cy_px, s.load_f(ty_px)), rad_px)

    var vis_scr = s.logical_and(
        s.logical_and(s.flt(min_x, fw), s.fgt(max_x, s.float(0.0))),
        s.logical_and(s.flt(min_y, fh), s.fgt(max_y, s.float(0.0))),
    )
    s.begin_if(vis_scr)
    var tiles_x = s.udiv(s.iadd(w_u, s.uint(15)), s.uint(16))
    var tiles_y = s.udiv(s.iadd(h_u, s.uint(15)), s.uint(16))
    var tx0 = s.umin(s.isub(tiles_x, s.uint(1)), s.saturate_uint(s.fmul(s.nmax(s.float(0.0), min_x), s.float(1.0 / 16.0))))
    var ty0 = s.umin(s.isub(tiles_y, s.uint(1)), s.saturate_uint(s.fmul(s.nmax(s.float(0.0), min_y), s.float(1.0 / 16.0))))
    var tx1 = s.umin(s.isub(tiles_x, s.uint(1)), s.umin(s.iadd(tx0, s.uint(4)), s.saturate_uint(s.fmul(s.nmax(s.float(0.0), max_x), s.float(1.0 / 16.0)))))
    var ty1 = s.umin(s.isub(tiles_y, s.uint(1)), s.umin(s.iadd(ty0, s.uint(4)), s.saturate_uint(s.fmul(s.nmax(s.float(0.0), max_y), s.float(1.0 / 16.0)))))

    var ty_i = s.uvar(ty0)
    s.begin_loop()
    var b_ty = s.load_u(ty_i)
    s.break_if(s.uge(b_ty, s.iadd(ty1, s.uint(1))))
    var tx_i = s.uvar(tx0)
    s.begin_loop()
    var b_tx = s.load_u(tx_i)
    s.break_if(s.uge(b_tx, s.iadd(tx1, s.uint(1))))
    var tile_id = s.iadd(s.imul(b_ty, tiles_x), b_tx)
    var slot = s.atomic_add_word(b_oit, s.iadd(counts_off, tile_id), s.uint(1))
    s.begin_if(s.ult(slot, s.uint(UInt32(AAA_MAX_PARTICLES_PER_TILE))))
    var b_idx = s.iadd(bins_off, s.iadd(s.imul(tile_id, s.uint(UInt32(AAA_MAX_PARTICLES_PER_TILE))), slot))
    s.store_word(b_oit, b_idx, pid)
    s.end_if()
    s.store(tx_i, s.iadd(b_tx, s.uint(1)))
    s.end_loop()
    s.store(ty_i, s.iadd(b_ty, s.uint(1)))
    s.end_loop()
    s.end_if()
    s.begin_else()
    # Behind camera: still persist updated world state so particles behind camera continue living!
    s.store_float(b_oit, p_off, s.load_f(npx))
    s.store_float(b_oit, s.iadd(p_off, s.uint(1)), s.load_f(npy))
    s.store_float(b_oit, s.iadd(p_off, s.uint(2)), s.load_f(npz))
    s.store_float(b_oit, s.iadd(p_off, s.uint(3)), s.load_f(nvx))
    s.store_float(b_oit, s.iadd(p_off, s.uint(4)), s.load_f(nvy))
    s.store_float(b_oit, s.iadd(p_off, s.uint(5)), s.load_f(nvz))
    s.store_float(b_oit, s.iadd(p_off, s.uint(6)), age)
    s.end_if()

    return s.finish()


def gpu_particle_tile_composite_shader() -> List[UInt32]:
    """Pass 2 (`group = 16 x 16`, cooperative LDS preload):
    Composites `PARTICLE_SPARK_STREAK`, Froxel-lit `PARTICLE_WATER_SPRAY`, `PARTICLE_DRIFT_SMOKE`,
    and Mach shock-diamond `PARTICLE_EXHAUST_PLASMA` onto `b_hdr` + writes `FlintTSR v3` reactive mask!
    Push[0]=render_w, Push[1]=render_h, Push[2]=pool_off, Push[3]=tile_counts_off,
    Push[4]=tile_bins_off, Push[5]=froxel_prefix_off, Push[6]=has_froxel_u32.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=16, group_height=16, push_words=AAA_PUSH_WORDS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var b_oit = s.buffer(BIND_AAA_OIT_NODES)

    # Cooperative LDS cache: 48 particles * 10 floats (`cx, cy, tx, ty, vz, rad_px, r, g, b, life_t`) + 48 meta words
    # (`arch | flags<<3 | pid<<6`); a `PARTICLE_GENERIC` particle stores its over-life color and its alpha for `life_t`
    var lds_f = s.workgroup_array_f32(AAA_MAX_PARTICLES_PER_TILE * 10)
    var lds_u = s.workgroup_array_u32(AAA_MAX_PARTICLES_PER_TILE)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var lx = s.local_axis(0)
    var ly = s.local_axis(1)
    var local_tid = s.iadd(s.imul(ly, s.uint(16)), lx)
    var tx_wg = s.workgroup_axis(0)
    var ty_wg = s.workgroup_axis(1)

    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var pool_off = s.push_word(2)
    var counts_off = s.push_word(3)
    var bins_off = s.push_word(4)
    var frox_prefix_off = s.push_word(5)
    var has_froxel = s.ine(s.push_word(6), s.uint(0))

    var tiles_x = s.udiv(s.iadd(w_u, s.uint(15)), s.uint(16))
    var tile_id = s.iadd(s.imul(ty_wg, tiles_x), tx_wg)
    var raw_cnt = s.load_word(b_oit, s.iadd(counts_off, tile_id))
    var tile_cnt = s.umin(raw_cnt, s.uint(UInt32(AAA_MAX_PARTICLES_PER_TILE)))
    # Uniform workgroup early-out when tile has 0 particles!
    s.return_if(s.ieq(tile_cnt, s.uint(0)))

    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)
    var cam_x = s.load_float(b_globals, s.uint(32))
    var cam_y = s.load_float(b_globals, s.uint(33))
    var cam_z = s.load_float(b_globals, s.uint(34))
    var near_z = s.nmax(s.float(0.10), s.load_float(b_globals, s.uint(35)))
    var fwd_x = s.load_float(b_globals, s.uint(36))
    var fwd_y = s.load_float(b_globals, s.uint(37))
    var fwd_z = s.load_float(b_globals, s.uint(38))
    var tan_x = s.nmax(s.float(0.1), s.load_float(b_globals, s.uint(39)))
    var rgt_x = s.load_float(b_globals, s.uint(40))
    var rgt_y = s.load_float(b_globals, s.uint(41))
    var rgt_z = s.load_float(b_globals, s.uint(42))
    var tan_y = s.nmax(s.float(0.1), s.load_float(b_globals, s.uint(43)))
    var up_x = s.load_float(b_globals, s.uint(44))
    var up_y = s.load_float(b_globals, s.uint(45))
    var up_z = s.load_float(b_globals, s.uint(46))

    # Cooperative preload: threads `0 .. tile_cnt - 1` project particle once into LDS!
    s.begin_if(s.ult(local_tid, tile_cnt))
    var b_idx = s.iadd(bins_off, s.iadd(s.imul(tile_id, s.uint(UInt32(AAA_MAX_PARTICLES_PER_TILE))), local_tid))
    var pid = s.load_word(b_oit, b_idx)
    var p_off = s.iadd(pool_off, s.imul(pid, s.uint(UInt32(AAA_PARTICLE_WORDS))))

    var pwx = s.load_float(b_oit, p_off)
    var pwy = s.load_float(b_oit, s.iadd(p_off, s.uint(1)))
    var pwz = s.load_float(b_oit, s.iadd(p_off, s.uint(2)))
    var pvx = s.load_float(b_oit, s.iadd(p_off, s.uint(3)))
    var pvy = s.load_float(b_oit, s.iadd(p_off, s.uint(4)))
    var pvz = s.load_float(b_oit, s.iadd(p_off, s.uint(5)))
    var age = s.load_float(b_oit, s.iadd(p_off, s.uint(6)))
    var life = s.nmax(s.float(1e-3), s.load_float(b_oit, s.iadd(p_off, s.uint(7))))
    var c0 = s.unpack_f16x2(s.load_word(b_oit, s.iadd(p_off, s.uint(8))))
    var c1 = s.unpack_f16x2(s.load_word(b_oit, s.iadd(p_off, s.uint(9))))
    var arch = s.bit_and(s.load_word(b_oit, s.iadd(p_off, s.uint(11))), s.uint(_ARCH_MASK))
    var is_gen = s.ieq(arch, s.uint(PARTICLE_GENERIC))
    var gen_flags = s.bit_and(s.load_word(b_oit, s.iadd(p_off, s.uint(15))), s.uint(0x3F))

    var life_t = s.nclamp(s.fdiv(age, life), s.float(0.0), s.float(1.0))
    var is_mist = s.logical_or(s.ieq(arch, s.uint(1)), s.ieq(arch, s.uint(2)))
    # Generic: color, size and alpha from start to end over the particle's life
    var e0 = s.unpack_f16x2(s.load_word(b_oit, s.iadd(p_off, s.uint(12))))
    var e1 = s.unpack_f16x2(s.load_word(b_oit, s.iadd(p_off, s.uint(13))))
    var al = s.unpack_f16x2(s.load_word(b_oit, s.iadd(p_off, s.uint(14))))
    var gen_r = s.fma(s.fsub(e0[0], c0[0]), life_t, c0[0])
    var gen_g = s.fma(s.fsub(e0[1], c0[1]), life_t, c0[1])
    var gen_b = s.fma(s.fsub(e1[0], c1[0]), life_t, c1[0])
    var gen_rad = s.fma(s.fsub(e1[1], c1[1]), life_t, c1[1])
    var gen_a = s.fma(s.fsub(al[1], al[0]), life_t, al[0])
    var eff_rad_m = s.select_f(is_gen, gen_rad, s.select_f(is_mist, s.fmul(c1[1], s.fma(life_t, s.float(1.15), s.float(0.65))), c1[1]))

    var rx_p = s.fsub(pwx, cam_x); var ry_p = s.fsub(pwy, cam_y); var rz_p = s.fsub(pwz, cam_z)
    var vz_p = s.nmax(near_z, emit_vec3_dot(s, rx_p, ry_p, rz_p, fwd_x, fwd_y, fwd_z))
    var vx_p = emit_vec3_dot(s, rx_p, ry_p, rz_p, rgt_x, rgt_y, rgt_z)
    var vy_p = emit_vec3_dot(s, rx_p, ry_p, rz_p, up_x, up_y, up_z)
    var cx_s = s.fmul(s.fma(s.fdiv(vx_p, s.fmul(emit_projection_scale(s, b_globals, vz_p), tan_x)), s.float(0.5), s.float(0.5)), fw)
    var cy_s = s.fmul(s.fma(s.fneg(s.fdiv(vy_p, s.fmul(emit_projection_scale(s, b_globals, vz_p), tan_y))), s.float(0.5), s.float(0.5)), fh)

    var px_per_m = s.fdiv(fh, s.nmax(s.float(0.05), s.fmul(s.float(2.0), s.fmul(emit_projection_scale(s, b_globals, vz_p), tan_y))))
    var rad_px = s.nclamp(s.fmul(eff_rad_m, px_per_m), s.float(1.35), s.float(128.0))

    var tx_s = s.fvar(cx_s)
    var ty_s = s.fvar(cy_s)
    var gen_stretch = s.logical_and(is_gen, s.ine(s.bit_and(gen_flags, s.uint(PARTICLE_FLAG_STRETCH)), s.uint(0)))
    var is_streak = s.logical_or(s.logical_or(s.ieq(arch, s.uint(0)), s.ieq(arch, s.uint(3))), gen_stretch)
    s.begin_if(is_streak)
    var tail_dt = s.select_f(s.ieq(arch, s.uint(3)), s.float(0.024), s.float(0.036))
    var tpx = s.fsub(pwx, s.fmul(pvx, tail_dt))
    var tpy = s.fsub(pwy, s.fmul(pvy, tail_dt))
    var tpz = s.fsub(pwz, s.fmul(pvz, tail_dt))
    var trx = s.fsub(tpx, cam_x); var try_v = s.fsub(tpy, cam_y); var trz = s.fsub(tpz, cam_z)
    var tvz = s.nmax(near_z, emit_vec3_dot(s, trx, try_v, trz, fwd_x, fwd_y, fwd_z))
    var tvx = emit_vec3_dot(s, trx, try_v, trz, rgt_x, rgt_y, rgt_z)
    var tvy = emit_vec3_dot(s, trx, try_v, trz, up_x, up_y, up_z)
    var tu_p = s.fmul(s.fma(s.fdiv(tvx, s.fmul(emit_projection_scale(s, b_globals, tvz), tan_x)), s.float(0.5), s.float(0.5)), fw)
    var tv_p = s.fmul(s.fma(s.fneg(s.fdiv(tvy, s.fmul(emit_projection_scale(s, b_globals, tvz), tan_y))), s.float(0.5), s.float(0.5)), fh)
    var dx_tl = s.nclamp(s.fsub(tu_p, cx_s), s.float(-42.0), s.float(42.0))
    var dy_tl = s.nclamp(s.fsub(tv_p, cy_s), s.float(-42.0), s.float(42.0))
    s.store(tx_s, s.fadd(cx_s, dx_tl))
    s.store(ty_s, s.fadd(cy_s, dy_tl))
    s.end_if()

    var fb = s.imul(local_tid, s.uint(10))
    s.store_workgroup_f32(lds_f[0], lds_f[1], fb, cx_s)
    s.store_workgroup_f32(lds_f[0], lds_f[1], s.iadd(fb, s.uint(1)), cy_s)
    s.store_workgroup_f32(lds_f[0], lds_f[1], s.iadd(fb, s.uint(2)), s.load_f(tx_s))
    s.store_workgroup_f32(lds_f[0], lds_f[1], s.iadd(fb, s.uint(3)), s.load_f(ty_s))
    s.store_workgroup_f32(lds_f[0], lds_f[1], s.iadd(fb, s.uint(4)), vz_p)
    s.store_workgroup_f32(lds_f[0], lds_f[1], s.iadd(fb, s.uint(5)), rad_px)
    s.store_workgroup_f32(lds_f[0], lds_f[1], s.iadd(fb, s.uint(6)), s.select_f(is_gen, gen_r, c0[0]))
    s.store_workgroup_f32(lds_f[0], lds_f[1], s.iadd(fb, s.uint(7)), s.select_f(is_gen, gen_g, c0[1]))
    s.store_workgroup_f32(lds_f[0], lds_f[1], s.iadd(fb, s.uint(8)), s.select_f(is_gen, gen_b, c1[0]))
    s.store_workgroup_f32(lds_f[0], lds_f[1], s.iadd(fb, s.uint(9)), s.select_f(is_gen, gen_a, life_t))
    s.store_workgroup_u32(lds_u[0], lds_u[1], local_tid, s.bit_or(s.bit_or(arch, s.shl(gen_flags, s.uint(3))), s.shl(pid, s.uint(9))))
    s.end_if()
    s.workgroup_barrier()

    s.return_if(s.logical_or(s.uge(px, w_u), s.uge(py, h_u)))

    var pix_idx = s.iadd(s.imul(py, w_u), px)
    var h_base = s.imul(pix_idx, s.uint(8))
    var z_surf = s.load_float(b_hdr, s.iadd(h_base, s.uint(3)))
    var fpx = s.fadd(s.float_from_uint(px), s.float(0.5))
    var fpy = s.fadd(s.float_from_uint(py), s.float(0.5))

    var sun_y = s.load_float(b_globals, s.uint(49))
    var sun_r = s.load_float(b_globals, s.uint(52))
    var sun_g = s.load_float(b_globals, s.uint(53))
    var sun_b = s.load_float(b_globals, s.uint(54))
    var ibl_int = s.load_float(b_globals, s.uint(55))
    var time_s = s.load_float(b_globals, s.uint(123))
    var far_frox = s.nmax(s.fadd(near_z, s.float(5.0)), s.load_float(b_globals, s.uint(131)))
    var log_ratio = s.log2(s.fdiv(far_frox, near_z))

    var sh_up = emit_eval_sh9_irradiance(s, b_globals, 72, s.float(0.0), s.float(1.0), s.float(0.0))
    var sun_top = s.fmul(s.nmax(s.float(0.0), sun_y), s.float(0.28))
    var env_lit_r = s.fma(sh_up[0], s.fmul(ibl_int, s.float(0.55)), s.fma(sun_r, sun_top, s.float(0.04)))
    var env_lit_g = s.fma(sh_up[1], s.fmul(ibl_int, s.float(0.55)), s.fma(sun_g, sun_top, s.float(0.04)))
    var env_lit_b = s.fma(sh_up[2], s.fmul(ibl_int, s.float(0.55)), s.fma(sun_b, sun_top, s.float(0.05)))

    # Sample local Froxel Prefix-LUT illumination once at pixel `(u, v)` for `PARTICLE_WATER_SPRAY`!
    var frox_lr = s.fvar(s.float(0.0))
    var frox_lg = s.fvar(s.float(0.0))
    var frox_lb = s.fvar(s.float(0.0))
    s.begin_if(has_froxel)
    var fx_f = s.nclamp(s.fmul(s.fdiv(fpx, fw), s.float(160.0)), s.float(0.0), s.float(159.0))
    var fy_f = s.nclamp(s.fmul(s.fdiv(fpy, fh), s.float(90.0)), s.float(0.0), s.float(89.0))
    var z_probe = s.nmin(z_surf, s.float(28.0))
    var fpr = emit_sample_froxel_prefix_lut_spv(s, b_hist, frox_prefix_off, fx_f, fy_f, z_probe, near_z, log_ratio)
    var frox_gain = s.fdiv(s.float(1.0), s.nmax(s.float(0.08), s.fsub(s.float(1.0), fpr[3])))
    s.store(frox_lr, s.nmin(s.float(8.0), s.fmul(fpr[0], frox_gain)))
    s.store(frox_lg, s.nmin(s.float(8.0), s.fmul(fpr[1], frox_gain)))
    s.store(frox_lb, s.nmin(s.float(8.0), s.fmul(fpr[2], frox_gain)))
    s.end_if()

    # Front-to-back transmittance compositing aligned with ascending per-tile depth radix sort (`near -> far`):
    # `acc_rgb += src_rgb * alpha * trans; trans *= (1 - alpha); final = acc_rgb + bg_rgb * trans`!
    var bg_r = s.load_float(b_hdr, h_base)
    var bg_g = s.load_float(b_hdr, s.iadd(h_base, s.uint(1)))
    var bg_b = s.load_float(b_hdr, s.iadd(h_base, s.uint(2)))
    var acc_r = s.fvar(s.float(0.0))
    var acc_g = s.fvar(s.float(0.0))
    var acc_b = s.fvar(s.float(0.0))
    var trans = s.fvar(s.float(1.0))
    var react_acc = s.fvar(s.float(0.0))

    var ki_v = s.uvar(s.uint(0))
    s.begin_loop()
    var ki = s.load_u(ki_v)
    s.break_if(s.logical_or(s.uge(ki, tile_cnt), s.flt(s.load_f(trans), s.float(0.005))))
    var k_fb = s.imul(ki, s.uint(10))
    var k_cx = s.load_workgroup_f32(lds_f[0], lds_f[1], k_fb)
    var k_cy = s.load_workgroup_f32(lds_f[0], lds_f[1], s.iadd(k_fb, s.uint(1)))
    var k_tx = s.load_workgroup_f32(lds_f[0], lds_f[1], s.iadd(k_fb, s.uint(2)))
    var k_ty = s.load_workgroup_f32(lds_f[0], lds_f[1], s.iadd(k_fb, s.uint(3)))
    var k_vz = s.load_workgroup_f32(lds_f[0], lds_f[1], s.iadd(k_fb, s.uint(4)))
    var k_rad = s.load_workgroup_f32(lds_f[0], lds_f[1], s.iadd(k_fb, s.uint(5)))
    var cr_p = s.load_workgroup_f32(lds_f[0], lds_f[1], s.iadd(k_fb, s.uint(6)))
    var cg_p = s.load_workgroup_f32(lds_f[0], lds_f[1], s.iadd(k_fb, s.uint(7)))
    var cb_p = s.load_workgroup_f32(lds_f[0], lds_f[1], s.iadd(k_fb, s.uint(8)))
    var k_life_t = s.load_workgroup_f32(lds_f[0], lds_f[1], s.iadd(k_fb, s.uint(9)))
    var meta_u = s.load_workgroup_u32(lds_u[0], lds_u[1], ki)
    var k_arch = s.bit_and(meta_u, s.uint(_ARCH_MASK))
    var k_flags = s.bit_and(s.shr(meta_u, s.uint(3)), s.uint(0x3F))
    var pid_f = s.float_from_uint(s.bit_and(s.shr(meta_u, s.uint(9)), s.uint(1023)))
    var tr_cur = s.load_f(trans)

    s.begin_if(s.flt(k_vz, s.fadd(z_surf, s.float(0.20))))
    var soft_z = s.nclamp(s.fmul(s.fsub(s.fadd(z_surf, s.float(0.20)), k_vz), s.float(2.2)), s.float(0.0), s.float(1.0))
    var fade_age = s.fsub(s.float(1.0), s.fmul(k_life_t, k_life_t))

    # Archetype 4 (`GENERIC`): soft round sprite (a capsule when stretched along its velocity)
    s.begin_if(s.ieq(k_arch, s.uint(PARTICLE_GENERIC)))
    var g_sx = s.fsub(k_tx, k_cx)
    var g_sy = s.fsub(k_ty, k_cy)
    var g_l2 = s.fma(g_sx, g_sx, s.fmul(g_sy, g_sy))
    var g_qx = s.fsub(fpx, k_cx)
    var g_qy = s.fsub(fpy, k_cy)
    var g_h = s.select_f(
        s.fgt(g_l2, s.float(0.01)),
        s.nclamp(s.fdiv(s.fma(g_qx, g_sx, s.fmul(g_qy, g_sy)), g_l2), s.float(0.0), s.float(1.0)),
        s.float(0.0),
    )
    var g_dx = s.fsub(g_qx, s.fmul(g_sx, g_h))
    var g_dy = s.fsub(g_qy, s.fmul(g_sy, g_h))
    var g_d2 = s.fdiv(s.fma(g_dx, g_dx, s.fmul(g_dy, g_dy)), s.nmax(s.float(0.25), s.fmul(k_rad, k_rad)))
    s.begin_if(s.flt(g_d2, s.float(1.0)))
    var g_fall = s.fsub(s.float(1.0), g_d2)
    # `k_life_t` holds the particle's alpha; a stretched tail thins toward its end
    var g_w = s.fmul(s.fmul(g_fall, g_fall), s.fmul(k_life_t, s.fmul(soft_z, s.fsub(s.float(1.0), s.fmul(g_h, s.float(0.6))))))
    s.begin_if(s.ine(s.bit_and(k_flags, s.uint(PARTICLE_FLAG_ADDITIVE)), s.uint(0)))
    var g_wt = s.fmul(g_w, tr_cur)
    s.store(acc_r, s.fma(cr_p, g_wt, s.load_f(acc_r)))
    s.store(acc_g, s.fma(cg_p, g_wt, s.load_f(acc_g)))
    s.store(acc_b, s.fma(cb_p, g_wt, s.load_f(acc_b)))
    s.store(react_acc, s.nmax(s.load_f(react_acc), s.nmin(s.float(0.85), g_w)))
    s.begin_else()
    var g_a = s.nmin(s.float(1.0), g_w)
    var g_lit = s.ine(s.bit_and(k_flags, s.uint(PARTICLE_FLAG_LIT)), s.uint(0))
    var g_lr = s.select_f(g_lit, s.fmul(cr_p, s.fadd(env_lit_r, s.load_f(frox_lr))), cr_p)
    var g_lg = s.select_f(g_lit, s.fmul(cg_p, s.fadd(env_lit_g, s.load_f(frox_lg))), cg_p)
    var g_lb = s.select_f(g_lit, s.fmul(cb_p, s.fadd(env_lit_b, s.load_f(frox_lb))), cb_p)
    var g_at = s.fmul(g_a, tr_cur)
    s.store(acc_r, s.fma(g_lr, g_at, s.load_f(acc_r)))
    s.store(acc_g, s.fma(g_lg, g_at, s.load_f(acc_g)))
    s.store(acc_b, s.fma(g_lb, g_at, s.load_f(acc_b)))
    s.store(trans, s.fmul(tr_cur, s.fsub(s.float(1.0), g_a)))
    s.store(react_acc, s.nmax(s.load_f(react_acc), s.nmin(s.float(0.85), g_a)))
    s.end_if()
    s.end_if()
    s.begin_else()

    # Archetype 0 (`SPARK_STREAK`) & Archetype 3 (`EXHAUST_PLASMA`): 2D Velocity Capsule SDF
    var k_is_streak = s.logical_or(s.ieq(k_arch, s.uint(0)), s.ieq(k_arch, s.uint(3)))
    s.begin_if(k_is_streak)
    var seg_x = s.fsub(k_tx, k_cx)
    var seg_y = s.fsub(k_ty, k_cy)
    var seg_l2 = s.fma(seg_x, seg_x, s.fmul(seg_y, seg_y))
    var qx = s.fsub(fpx, k_cx)
    var qy = s.fsub(fpy, k_cy)
    var h_seg = s.select_f(
        s.fgt(seg_l2, s.float(0.01)),
        s.nclamp(s.fdiv(s.fma(qx, seg_x, s.fmul(qy, seg_y)), seg_l2), s.float(0.0), s.float(1.0)),
        s.float(0.0),
    )
    var dx_c = s.fsub(qx, s.fmul(seg_x, h_seg))
    var dy_c = s.fsub(qy, s.fmul(seg_y, h_seg))
    var d2_c = s.fma(dx_c, dx_c, s.fmul(dy_c, dy_c))
    var r2_c = s.fmul(k_rad, k_rad)

    s.begin_if(s.flt(d2_c, r2_c))
    var d_norm = s.fsqrt(s.fdiv(d2_c, s.nmax(s.float(0.25), r2_c)))
    var core = s.fpow(s.nmax(s.float(0.0), s.fsub(s.float(1.0), d_norm)), s.float(2.2))
    var tail_fade = s.fsub(s.float(1.0), s.fmul(h_seg, s.float(0.72)))

    s.begin_if(s.ieq(k_arch, s.uint(0)))
    # Blackbody spark + firework glitter flicker (`hot white center -> ember orange tail`)
    var glitter = s.fma(s.float(0.38), s.fsin(s.fma(time_s, s.float(54.0), pid_f)), s.float(0.72))
    var w_sp = s.fmul(core, s.fmul(tail_fade, s.fmul(fade_age, s.fmul(soft_z, glitter))))
    var w_sp_t = s.fmul(w_sp, tr_cur)
    var hot = s.fmul(core, core)
    s.store(acc_r, s.fma(s.fma(hot, s.float(3.0), cr_p), w_sp_t, s.load_f(acc_r)))
    s.store(acc_g, s.fma(s.fma(hot, s.float(2.6), cg_p), w_sp_t, s.load_f(acc_g)))
    s.store(acc_b, s.fma(s.fma(hot, s.float(2.0), cb_p), w_sp_t, s.load_f(acc_b)))
    s.store(react_acc, s.nmax(s.load_f(react_acc), s.nmin(s.float(0.85), w_sp)))
    s.begin_else()
    # Mach Shock-Diamond Exhaust Plasma (`periodic standing-wave nodes along h_seg`)
    var diamond = s.fma(s.float(0.65), s.fpow(s.fabs(s.fcos(s.fma(h_seg, s.float(12.566), s.fmul(time_s, s.float(-28.0))))), s.float(3.0)), s.float(0.45))
    var w_pl = s.fmul(core, s.fmul(diamond, s.fmul(fade_age, soft_z)))
    var w_pl_t = s.fmul(w_pl, tr_cur)
    s.store(acc_r, s.fma(cr_p, w_pl_t, s.load_f(acc_r)))
    s.store(acc_g, s.fma(cg_p, w_pl_t, s.load_f(acc_g)))
    s.store(acc_b, s.fma(cb_p, w_pl_t, s.load_f(acc_b)))
    s.store(react_acc, s.nmax(s.load_f(react_acc), s.nmin(s.float(0.80), w_pl)))
    s.end_if()
    s.end_if()

    s.begin_else()
    # Archetype 1 (`WATER_SPRAY`) & Archetype 2 (`DRIFT_SMOKE`): Billowing FBM Soft Volumetric Puff
    var dx_p = s.fsub(fpx, k_cx)
    var dy_p = s.fsub(fpy, k_cy)
    var d2_p = s.fma(dx_p, dx_p, s.fmul(dy_p, dy_p))
    var r2_p = s.fmul(k_rad, k_rad)
    s.begin_if(s.flt(d2_p, r2_p))
    var inv_rp = s.fdiv(s.float(1.0), s.nmax(s.float(1.0), k_rad))
    var ux_p = s.fmul(dx_p, inv_rp)
    var uy_p = s.fmul(dy_p, inv_rp)
    var rn = s.fsqrt(s.nclamp(s.fma(ux_p, ux_p, s.fmul(uy_p, uy_p)), s.float(0.0), s.float(1.0)))

    var fbm_p = s.fma(
        s.float(0.32),
        s.fsin(s.fma(ux_p, s.float(5.2), s.fma(uy_p, s.float(4.7), pid_f))),
        s.fma(s.float(0.18), s.fcos(s.fma(ux_p, s.float(11.3), s.fmul(uy_p, s.float(-9.7)))), s.float(0.50)),
    )
    var puff_sh = s.nclamp(s.fsub(s.fsub(s.float(1.0), rn), s.fmul(s.fsub(s.float(1.0), fbm_p), s.float(0.38))), s.float(0.0), s.float(1.0))
    var env_age = s.fmul(s.nclamp(s.fmul(k_life_t, s.float(5.0)), s.float(0.0), s.float(1.0)), fade_age)

    s.begin_if(s.ieq(k_arch, s.uint(1)))
    # Wet-tire rooster-tail water spray illuminated live by Froxel Prefix-LUT + Sky!
    var sp_a = s.nmin(s.float(0.52), s.fmul(puff_sh, s.fmul(env_age, s.fmul(soft_z, s.float(0.46)))))
    var lr_sp = s.fmul(cr_p, s.fadd(env_lit_r, s.load_f(frox_lr)))
    var lg_sp = s.fmul(cg_p, s.fadd(env_lit_g, s.load_f(frox_lg)))
    var lb_sp = s.fmul(cb_p, s.fadd(env_lit_b, s.load_f(frox_lb)))
    var sp_at = s.fmul(sp_a, tr_cur)
    s.store(acc_r, s.fma(lr_sp, sp_at, s.load_f(acc_r)))
    s.store(acc_g, s.fma(lg_sp, sp_at, s.load_f(acc_g)))
    s.store(acc_b, s.fma(lb_sp, sp_at, s.load_f(acc_b)))
    s.store(trans, s.fmul(tr_cur, s.fsub(s.float(1.0), sp_a)))
    s.store(react_acc, s.nmax(s.load_f(react_acc), sp_a))
    s.begin_else()
    # Billowing drift/coaster smoke with top-hemisphere self-shadowing (`0.55 - 0.35 * uy_p`)
    var sm_a = s.nmin(s.float(0.62), s.fmul(puff_sh, s.fmul(env_age, s.fmul(soft_z, s.float(0.54)))))
    var top_sh = s.fma(s.fneg(uy_p), s.float(0.28), s.float(0.76))
    var lr_sm = s.fmul(cr_p, s.fmul(s.fadd(env_lit_r, s.fmul(s.load_f(frox_lr), s.float(0.5))), top_sh))
    var lg_sm = s.fmul(cg_p, s.fmul(s.fadd(env_lit_g, s.fmul(s.load_f(frox_lg), s.float(0.5))), top_sh))
    var lb_sm = s.fmul(cb_p, s.fmul(s.fadd(env_lit_b, s.fmul(s.load_f(frox_lb), s.float(0.5))), top_sh))
    var sm_at = s.fmul(sm_a, tr_cur)
    s.store(acc_r, s.fma(lr_sm, sm_at, s.load_f(acc_r)))
    s.store(acc_g, s.fma(lg_sm, sm_at, s.load_f(acc_g)))
    s.store(acc_b, s.fma(lb_sm, sm_at, s.load_f(acc_b)))
    s.store(trans, s.fmul(tr_cur, s.fsub(s.float(1.0), sm_a)))
    s.store(react_acc, s.nmax(s.load_f(react_acc), sm_a))
    s.end_if()
    s.end_if()
    s.end_if()
    s.end_if()  # generic / built-in archetypes
    s.end_if()

    s.store(ki_v, s.iadd(ki, s.uint(1)))
    s.end_loop()

    var tr_fin = s.load_f(trans)
    s.store_float(b_hdr, h_base, s.fma(bg_r, tr_fin, s.load_f(acc_r)))
    s.store_float(b_hdr, s.iadd(h_base, s.uint(1)), s.fma(bg_g, tr_fin, s.load_f(acc_g)))
    s.store_float(b_hdr, s.iadd(h_base, s.uint(2)), s.fma(bg_b, tr_fin, s.load_f(acc_b)))

    s.begin_if(s.fgt(s.load_f(react_acc), s.float(0.01)))
    var r_slot = s.iadd(s.uint(UInt32(AAA_OIT_REACTIVE_BASE_WORDS)), pix_idx)
    var prev_r = s.load_float(b_oit, r_slot)
    s.store_float(b_oit, r_slot, s.nmax(prev_r, s.load_f(react_acc)))
    s.end_if()

    return s.finish()


# ============================================================================
# Flint v6: Multi-Carrier `.flvfx` GPU Backbone (Strips, Meshes, Flipbooks, Sub-Emitters)
# ============================================================================

@fieldwise_init
struct GpuRibbonStripDesc(Copyable, Movable):
    """Connected GPU ribbon strip carrier (`VFX_CARRIER_STRIP`) rendered as camera-facing quad strips."""
    var element_id: String
    var origin: Vec3
    var velocity: Vec3
    var width_start: Float32
    var width_end: Float32
    var segment_count: Int
    var color_start: Vec3
    var color_end: Vec3
    var alpha: Float32
    var flipbook_tex_slot: UInt32
    var flipbook_cols: UInt32
    var flipbook_rows: UInt32
    var additive: Bool

    def vertex_count(self) -> Int:
        return max(2, self.segment_count) * 2

    def index_count(self) -> Int:
        return max(1, self.segment_count - 1) * 6


@fieldwise_init
struct GpuMeshParticleInstance(Copyable, Movable):
    """Instanced GPU mesh particle carrier (`VFX_CARRIER_MESH`) for indirect-drawn debris/shards/rings."""
    var element_id: String
    var origin: Vec3
    var velocity: Vec3
    var scale_start: Float32
    var scale_end: Float32
    var instance_count: Int
    var mesh_asset_class: String
    var spawn_topology: UInt32
    var color: Vec3
    var emissive_boost: Float32
    var lifetime: Float32


@fieldwise_init
struct GpuSubEmitterTrigger(Copyable, Movable):
    """GPU sub-emitter ring entry generated for `VFX_REL_EMITS` / `VFX_REL_SPAWNS` relations."""
    var src_element_id: String
    var dst_element_id: String
    var relation_kind: Int  # 0=EMITS, 2=SPAWNS
    var spawn_origin: Vec3
    var spawn_velocity: Vec3
    var burst_count: Int
    var trigger_phase: Float32


struct GpuSubEmitterRing(Copyable, Movable):
    """Fixed-capacity ring buffer of GPU sub-emitter triggers (`VFX_SUB_EMITTER_RING_CAP`)."""
    var items: List[GpuSubEmitterTrigger]
    var head: Int
    var total_pushed: Int

    def __init__(out self):
        self.items = List[GpuSubEmitterTrigger]()
        self.head = 0
        self.total_pushed = 0

    def push(mut self, trig: GpuSubEmitterTrigger):
        if len(self.items) < VFX_SUB_EMITTER_RING_CAP:
            self.items.append(trig.copy())
        else:
            self.items[self.head] = trig.copy()
            self.head = (self.head + 1) % VFX_SUB_EMITTER_RING_CAP
        self.total_pushed += 1

    def count(self) -> Int:
        return len(self.items)


def eval_flipbook_sub_uv_cpu(
    age_norm: Float32, cols: UInt32, rows: UInt32, local_u: Float32, local_v: Float32
) -> Tuple[Float32, Float32, Int]:
    """Maps normalized particle age `[0..1]` and local sprite UV `(u, v)` to flipbook atlas UV + frame index."""
    var c = max(1, Int(cols))
    var r = max(1, Int(rows))
    var total = c * r
    var t = max(Float32(0.0), min(Float32(0.9999), age_norm))
    var frame = min(total - 1, Int(t * Float32(total)))
    var col = frame % c
    var row = frame // c
    var atlas_u = (Float32(col) + max(Float32(0.0), min(Float32(1.0), local_u))) / Float32(c)
    var atlas_v = (Float32(row) + max(Float32(0.0), min(Float32(1.0), local_v))) / Float32(r)
    return (atlas_u, atlas_v, frame)


def sort_tile_particles_depth16_cpu(
    tile_ids: List[UInt32], depths: List[Float32], num_tiles: Int, z_far: Float32 = 200.0
) -> Tuple[List[UInt32], List[UInt32], List[UInt32], List[UInt32]]:
    """Per-tile 16-bit front-to-back depth sort for GPU VFX particles via `gpu_tile_sort`."""
    var n = min(len(tile_ids), len(depths))
    var keys = List[UInt32](capacity=n)
    var vals = List[UInt32](capacity=n)
    for i in range(n):
        var d16 = quantize_depth_u16(depths[i], Float32(0.05), z_far, front_to_back=True)
        keys.append(pack_tile_depth_key(tile_ids[i], d16))
        vals.append(UInt32(i))
    return tile_binned_radix_sort_cpu(keys, vals, num_tiles)


def gpu_vfx_ribbon_strip_build_shader() -> List[UInt32]:
    """SPIR-V 1.5 compute shader on unified `BIND_AAA_*` / `AAA_PUSH_WORDS` layout: expands connected
    `VFX_CARRIER_STRIP` control points into camera-aligned triangle-strip vertex pairs (`pos.xyz, uv.xy, width`)
    + indirect draw count in `BIND_AAA_POST_SCRATCH`.
    Bindings: `BIND_AAA_OIT_NODES` (control points at `push[4]`), `BIND_AAA_POST_SCRATCH` (verts at `push[5]`, indirect at `push[6]`).
    Push[0]=point_count, Push[1..3]=cam_pos.xyz (f32 bits), Push[4]=pts_off, Push[5]=verts_off, Push[6]=ind_off.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=64, group_height=1, push_words=AAA_PUSH_WORDS)
    var b_pts = s.buffer(BIND_AAA_OIT_NODES)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)

    var gid = s.invocation_axis(0)
    var pt_cnt = s.push_word(0)
    var cam_x = s.push_float(1)
    var cam_y = s.push_float(2)
    var cam_z = s.push_float(3)
    var pts_off = s.push_word(4)
    var verts_off = s.push_word(5)
    var ind_off = s.push_word(6)
    s.return_if(s.uge(gid, pt_cnt))

    var pb = s.iadd(pts_off, s.imul(gid, s.uint(8)))
    var px = s.load_float(b_pts, pb)
    var py = s.load_float(b_pts, s.iadd(pb, s.uint(1)))
    var pz = s.load_float(b_pts, s.iadd(pb, s.uint(2)))
    var half_w = s.fmul(s.load_float(b_pts, s.iadd(pb, s.uint(3))), s.float(0.5))

    var next_i = s.umin(s.iadd(gid, s.uint(1)), s.isub(pt_cnt, s.uint(1)))
    var prev_i = s.select_u(s.ieq(gid, s.uint(0)), s.uint(0), s.isub(gid, s.uint(1)))
    var nb = s.iadd(pts_off, s.imul(next_i, s.uint(8)))
    var prb = s.iadd(pts_off, s.imul(prev_i, s.uint(8)))
    var tx = s.fsub(s.load_float(b_pts, nb), s.load_float(b_pts, prb))
    var ty = s.fsub(s.load_float(b_pts, s.iadd(nb, s.uint(1))), s.load_float(b_pts, s.iadd(prb, s.uint(1))))
    var tz = s.fsub(s.load_float(b_pts, s.iadd(nb, s.uint(2))), s.load_float(b_pts, s.iadd(prb, s.uint(2))))

    var vx = s.fsub(cam_x, px)
    var vy = s.fsub(cam_y, py)
    var vz = s.fsub(cam_z, pz)
    var sx = s.fsub(s.fmul(ty, vz), s.fmul(tz, vy))
    var sy = s.fsub(s.fmul(tz, vx), s.fmul(tx, vz))
    var sz = s.fsub(s.fmul(tx, vy), s.fmul(ty, vx))
    var inv_l = s.inverse_sqrt(s.nmax(s.float(1e-6), s.fma(sx, sx, s.fma(sy, sy, s.fmul(sz, sz)))))
    var ox = s.fmul(s.fmul(sx, inv_l), half_w)
    var oy = s.fmul(s.fmul(sy, inv_l), half_w)
    var oz = s.fmul(s.fmul(sz, inv_l), half_w)

    var u_coord = s.fdiv(s.float_from_uint(gid), s.nmax(s.float(1.0), s.fsub(s.float_from_uint(pt_cnt), s.float(1.0))))
    var col_r = s.load_float(b_pts, s.iadd(pb, s.uint(4)))
    var col_g = s.load_float(b_pts, s.iadd(pb, s.uint(5)))
    var col_b = s.load_float(b_pts, s.iadd(pb, s.uint(6)))
    var col_a = s.load_float(b_pts, s.iadd(pb, s.uint(7)))
    var rg_f16 = s.pack_f16x2(col_r, col_g)
    var ba_f16 = s.pack_f16x2(col_b, col_a)
    var is_break = s.logical_or(s.fle(col_a, s.float(1e-4)), s.uge(s.iadd(gid, s.uint(1)), pt_cnt))
    var break_w = s.select_u(is_break, s.uint(1), s.uint(0))

    var v0 = s.iadd(verts_off, s.imul(gid, s.uint(16)))
    s.store_float(b_post, v0, s.fsub(px, ox))
    s.store_float(b_post, s.iadd(v0, s.uint(1)), s.fsub(py, oy))
    s.store_float(b_post, s.iadd(v0, s.uint(2)), s.fsub(pz, oz))
    s.store_float(b_post, s.iadd(v0, s.uint(3)), u_coord)
    s.store_float(b_post, s.iadd(v0, s.uint(4)), s.float(0.0))
    s.store_word(b_post, s.iadd(v0, s.uint(5)), rg_f16)
    s.store_word(b_post, s.iadd(v0, s.uint(6)), ba_f16)
    s.store_word(b_post, s.iadd(v0, s.uint(7)), break_w)

    var v1 = s.iadd(v0, s.uint(8))
    s.store_float(b_post, v1, s.fadd(px, ox))
    s.store_float(b_post, s.iadd(v1, s.uint(1)), s.fadd(py, oy))
    s.store_float(b_post, s.iadd(v1, s.uint(2)), s.fadd(pz, oz))
    s.store_float(b_post, s.iadd(v1, s.uint(3)), u_coord)
    s.store_float(b_post, s.iadd(v1, s.uint(4)), s.float(1.0))
    s.store_word(b_post, s.iadd(v1, s.uint(5)), rg_f16)
    s.store_word(b_post, s.iadd(v1, s.uint(6)), ba_f16)
    s.store_word(b_post, s.iadd(v1, s.uint(7)), break_w)

    # Emit `VkDrawIndirectCommand` (`vertexCount = (pt_cnt - 1) * 6` for TRIANGLE_LIST quad expansion)
    var is_zero = s.ieq(gid, s.uint(0))
    s.begin_if(is_zero)
    var tri_verts = s.select_u(s.ult(s.uint(1), pt_cnt), s.imul(s.isub(pt_cnt, s.uint(1)), s.uint(6)), s.uint(0))
    s.store_word(b_post, ind_off, tri_verts)
    s.store_word(b_post, s.iadd(ind_off, s.uint(1)), s.uint(1))
    s.store_word(b_post, s.iadd(ind_off, s.uint(2)), s.uint(0))
    s.store_word(b_post, s.iadd(ind_off, s.uint(3)), s.uint(0))
    s.end_if()
    return s.finish()


def gpu_vfx_mesh_instance_sim_shader() -> List[UInt32]:
    """SPIR-V 1.5 compute shader on unified `BIND_AAA_*` / `AAA_PUSH_WORDS` layout: evaluates CPU-authoritative
    instanced `VFX_CARRIER_MESH` particle records (`age < life`) without double-integrating `pos`/`vel`/`age`,
    emits GPU indirect draw instance count, and queues sub-emitter ring triggers on the particle's death boundary.
    Bindings: `BIND_AAA_OIT_NODES` (read-only mesh_particles at `push[4]`), `BIND_AAA_POST_SCRATCH` (indirect at `push[5]`, sub_ring at `push[6]`).
    Push[0]=inst_count, Push[1]=dt_bits, Push[2]=gravity_bits, Push[3]=sub_ring_cap, Push[4]=inst_off, Push[5]=ind_off, Push[6]=ring_off, Push[7]=mesh_idx_cnt.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=64, group_height=1, push_words=AAA_PUSH_WORDS)
    var b_inst = s.buffer(BIND_AAA_OIT_NODES)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)

    var gid = s.invocation_axis(0)
    var cnt = s.push_word(0)
    var dt = s.push_float(1)
    _ = s.push_float(2)  # gravity integrated on CPU authoritative state (`stage_mesh_particle_instances_persistent`)
    var ring_cap = s.umax(s.uint(1), s.push_word(3))
    var inst_off = s.push_word(4)
    var ind_off = s.push_word(5)
    var ring_off = s.push_word(6)
    var mesh_idx_cnt_raw = s.push_word(7)
    var mesh_idx_cnt = s.select_u(s.ine(mesh_idx_cnt_raw, s.uint(0)), mesh_idx_cnt_raw, s.uint(24))
    s.return_if(s.uge(gid, cnt))

    # Populate `VkDrawIndexedIndirectCommand.indexCount` on lane 0 for `vk.draw_indexed_indirect`
    s.begin_if(s.ieq(gid, s.uint(0)))
    s.store_word(b_post, ind_off, mesh_idx_cnt)
    s.store_word(b_post, s.iadd(ind_off, s.uint(2)), s.uint(0))
    s.store_word(b_post, s.iadd(ind_off, s.uint(3)), s.uint(0))
    s.store_word(b_post, s.iadd(ind_off, s.uint(4)), s.uint(0))
    s.end_if()

    # CPU `stage_mesh_particle_instances_persistent` is authoritative for kinematics & age:
    # read `pos`, `age`, `life` directly without double-integrating or mutating `b_inst`!
    var base = s.iadd(inst_off, s.imul(gid, s.uint(UInt32(AAA_MESH_PARTICLE_WORDS))))
    var px = s.load_float(b_inst, base)
    var py = s.load_float(b_inst, s.iadd(base, s.uint(1)))
    var pz = s.load_float(b_inst, s.iadd(base, s.uint(2)))
    var age = s.load_float(b_inst, s.iadd(base, s.uint(3)))
    var life = s.nmax(s.float(0.01), s.load_float(b_inst, s.iadd(base, s.uint(7))))

    var alive = s.flt(age, life)
    s.begin_if(alive)
    _ = s.atomic_add_word(b_post, s.iadd(ind_off, s.uint(1)), s.uint(1))
    s.end_if()

    # Emit sub-emitter ring trigger on death boundary (final alive step `age < life <= age + dt` or expired record `age >= life`)
    var dying_boundary = s.logical_or(
        s.fge(age, life),
        s.logical_and(alive, s.fge(s.fadd(age, dt), life)),
    )
    s.begin_if(dying_boundary)
    var ticket = s.umod(s.atomic_add_word(b_post, ring_off, s.uint(1)), ring_cap)
    var rbase = s.iadd(ring_off, s.iadd(s.uint(4), s.imul(ticket, s.uint(4))))
    s.store_float(b_post, rbase, px)
    s.store_float(b_post, s.iadd(rbase, s.uint(1)), py)
    s.store_float(b_post, s.iadd(rbase, s.uint(2)), pz)
    s.store_word(b_post, s.iadd(rbase, s.uint(3)), gid)
    s.end_if()
    return s.finish()


def gpu_particle_tile_sorted_flipbook_shader() -> List[UInt32]:
    """SPIR-V 1.5 compute shader on unified `BIND_AAA_*` / `AAA_PUSH_WORDS` layout: per-tile depth-sorted
    particle compositor with exact `6/10/14` bit-offset bindless flipbook decoding, particle-space quad
    UVs, depth-testing against `b_hdr[+3]`, and front-to-back transmittance early-out.
    Bindings:
      `BIND_AAA_GLOBALS`      = camera basis (`[32..46]`)
      `BIND_AAA_OIT_NODES`    = particle pool (`push[3]`), tile counts (`push[4]`), tile bins (`push[5]`)
      `BIND_AAA_HDR_OUT`      = `8` f32 words/pixel
      `BIND_AAA_BINDLESS_TEX` = `sampler2D[AAA_MAX_BINDLESS]`
    Push[0]=width, Push[1]=height, Push[2]=tiles_x, Push[3]=pool_off, Push[4]=t_cnt_off, Push[5]=t_bin_off.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=16, group_height=16, push_words=AAA_PUSH_WORDS, enable_bindless=True)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_oit = s.buffer(BIND_AAA_OIT_NODES)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var w = s.push_word(0)
    var h = s.push_word(1)
    var tiles_x = s.push_word(2)
    var pool_off = s.push_word(3)
    var t_cnt_off = s.push_word(4)
    var t_bin_off = s.push_word(5)
    s.return_if(s.logical_or(s.uge(px, w), s.uge(py, h)))

    var tile_id = s.iadd(s.imul(s.shr(py, s.uint(4)), tiles_x), s.shr(px, s.uint(4)))
    var raw_cnt = s.load_word(b_oit, s.iadd(t_cnt_off, tile_id))
    var t_cnt = s.umin(raw_cnt, s.uint(UInt32(AAA_MAX_PARTICLES_PER_TILE)))
    s.return_if(s.ieq(t_cnt, s.uint(0)))

    var fw = s.float_from_uint(w)
    var fh = s.float_from_uint(h)
    var cam_x = s.load_float(b_globals, s.uint(32))
    var cam_y = s.load_float(b_globals, s.uint(33))
    var cam_z = s.load_float(b_globals, s.uint(34))
    var near_z = s.nmax(s.float(0.10), s.load_float(b_globals, s.uint(35)))
    var fwd_x = s.load_float(b_globals, s.uint(36))
    var fwd_y = s.load_float(b_globals, s.uint(37))
    var fwd_z = s.load_float(b_globals, s.uint(38))
    var tan_x = s.nmax(s.float(0.1), s.load_float(b_globals, s.uint(39)))
    var rgt_x = s.load_float(b_globals, s.uint(40))
    var rgt_y = s.load_float(b_globals, s.uint(41))
    var rgt_z = s.load_float(b_globals, s.uint(42))
    var tan_y = s.nmax(s.float(0.1), s.load_float(b_globals, s.uint(43)))
    var up_x = s.load_float(b_globals, s.uint(44))
    var up_y = s.load_float(b_globals, s.uint(45))
    var up_z = s.load_float(b_globals, s.uint(46))

    var bin_base = s.iadd(t_bin_off, s.imul(tile_id, s.uint(UInt32(AAA_MAX_PARTICLES_PER_TILE))))
    var fpx = s.fadd(s.float_from_uint(px), s.float(0.5))
    var fpy = s.fadd(s.float_from_uint(py), s.float(0.5))
    var pix = s.iadd(s.imul(py, w), px)
    var hb = s.imul(pix, s.uint(8))
    var z_surf = s.load_float(b_hdr, s.iadd(hb, s.uint(3)))
    var acc_r = s.fvar(s.float(0.0))
    var acc_g = s.fvar(s.float(0.0))
    var acc_b = s.fvar(s.float(0.0))
    var trans = s.fvar(s.float(1.0))

    var idx = s.uvar(s.uint(0))
    s.begin_loop()
    var cur = s.load_u(idx)
    s.break_if(s.uge(cur, t_cnt))
    var t_cur = s.load_f(trans)
    s.break_if(s.flt(t_cur, s.float(TILE_SORT_EARLY_OUT_T)))

    var p_idx = s.load_word(b_oit, s.iadd(bin_base, cur))
    var pb = s.iadd(pool_off, s.imul(p_idx, s.uint(UInt32(AAA_PARTICLE_WORDS))))
    var w15 = s.load_word(b_oit, s.iadd(pb, s.uint(15)))
    var has_fb = s.ine(s.bit_and(w15, s.uint(PARTICLE_FLAG_FLIPBOOK)), s.uint(0))
    s.begin_if(has_fb)
    # Exact bit offsets matching `pack_vfx_emitter_v6_word`: cols at 6, rows at 10, unmasked 14-bit slot at 14
    var fb_cols = s.iadd(s.bit_and(s.shr(w15, s.uint(6)), s.uint(0xF)), s.uint(1))
    var fb_rows = s.iadd(s.bit_and(s.shr(w15, s.uint(10)), s.uint(0xF)), s.uint(1))
    var fb_slot = s.bit_and(s.shr(w15, s.uint(14)), s.uint(0x3FFF))
    var valid_slot = s.logical_and(
        s.ine(fb_slot, s.uint(0x3FFF)),
        s.ult(fb_slot, s.uint(UInt32(AAA_MAX_BINDLESS))),
    )
    s.begin_if(valid_slot)
    var pwx = s.load_float(b_oit, pb)
    var pwy = s.load_float(b_oit, s.iadd(pb, s.uint(1)))
    var pwz = s.load_float(b_oit, s.iadd(pb, s.uint(2)))
    var age = s.load_float(b_oit, s.iadd(pb, s.uint(6)))
    var life = s.nmax(s.float(1e-4), s.load_float(b_oit, s.iadd(pb, s.uint(7))))
    var age_n = s.nclamp(s.fdiv(age, life), s.float(0.0), s.float(0.9999))
    var c0 = s.unpack_f16x2(s.load_word(b_oit, s.iadd(pb, s.uint(8))))
    var c1 = s.unpack_f16x2(s.load_word(b_oit, s.iadd(pb, s.uint(9))))
    var e1 = s.unpack_f16x2(s.load_word(b_oit, s.iadd(pb, s.uint(13))))
    var eff_rad_m = s.fma(s.fsub(e1[1], c1[1]), age_n, c1[1])

    # Project particle center & radius to screen space for true particle-space quad UVs
    var rx_p = s.fsub(pwx, cam_x)
    var ry_p = s.fsub(pwy, cam_y)
    var rz_p = s.fsub(pwz, cam_z)
    var vz_p = emit_vec3_dot(s, rx_p, ry_p, rz_p, fwd_x, fwd_y, fwd_z)
    var in_front = s.logical_and(s.fgt(vz_p, near_z), s.flt(vz_p, s.fadd(z_surf, s.float(0.20))))
    s.begin_if(in_front)
    var vx_p = emit_vec3_dot(s, rx_p, ry_p, rz_p, rgt_x, rgt_y, rgt_z)
    var vy_p = emit_vec3_dot(s, rx_p, ry_p, rz_p, up_x, up_y, up_z)
    var pscale = emit_projection_scale(s, b_globals, vz_p)
    var cx_s = s.fmul(s.fma(s.fdiv(vx_p, s.fmul(pscale, tan_x)), s.float(0.5), s.float(0.5)), fw)
    var cy_s = s.fmul(s.fma(s.fneg(s.fdiv(vy_p, s.fmul(pscale, tan_y))), s.float(0.5), s.float(0.5)), fh)
    var px_per_m = s.fdiv(fh, s.nmax(s.float(0.05), s.fmul(s.float(2.0), s.fmul(pscale, tan_y))))
    var rad_px = s.nclamp(s.fmul(eff_rad_m, px_per_m), s.float(1.5), s.float(128.0))
    var inv_diam = s.fdiv(s.float(0.5), rad_px)
    var lu = s.fma(s.fsub(fpx, cx_s), inv_diam, s.float(0.5))
    var lv = s.fma(s.fsub(fpy, cy_s), inv_diam, s.float(0.5))
    var inside_quad = s.logical_and(
        s.logical_and(s.fge(lu, s.float(0.0)), s.fle(lu, s.float(1.0))),
        s.logical_and(s.fge(lv, s.float(0.0)), s.fle(lv, s.float(1.0))),
    )
    s.begin_if(inside_quad)
    var fb_tot = s.imul(fb_cols, fb_rows)
    var frame_i = s.umin(s.isub(fb_tot, s.uint(1)), s.saturate_uint(s.fmul(age_n, s.float_from_uint(fb_tot))))
    var f_col = s.umod(frame_i, fb_cols)
    var f_row = s.udiv(frame_i, fb_cols)
    var au = s.fdiv(s.fadd(s.float_from_uint(f_col), lu), s.float_from_uint(fb_cols))
    var av = s.fdiv(s.fadd(s.float_from_uint(f_row), lv), s.float_from_uint(fb_rows))
    var tex_s = s.sample_bindless_lod(bindless_arr, fb_slot, s.vec2(au, av), s.float(0.0))
    var al_p = s.unpack_f16x2(s.load_word(b_oit, s.iadd(pb, s.uint(14))))
    var alpha_life = s.fma(s.fsub(al_p[1], al_p[0]), age_n, al_p[0])
    var pa = s.nclamp(s.fmul(s.extract_f(tex_s, 3), alpha_life), s.float(0.0), s.float(1.0))
    var wt = s.fmul(t_cur, pa)
    s.store(acc_r, s.fma(wt, s.fmul(s.extract_f(tex_s, 0), c0[0]), s.load_f(acc_r)))
    s.store(acc_g, s.fma(wt, s.fmul(s.extract_f(tex_s, 1), c0[1]), s.load_f(acc_g)))
    s.store(acc_b, s.fma(wt, s.fmul(s.extract_f(tex_s, 2), c1[0]), s.load_f(acc_b)))
    s.store(trans, s.fmul(t_cur, s.fsub(s.float(1.0), pa)))
    s.end_if()
    s.end_if()
    s.end_if()
    s.end_if()
    s.store(idx, s.iadd(cur, s.uint(1)))
    s.end_loop()

    var t_end = s.load_f(trans)
    s.begin_if(s.flt(t_end, s.float(0.9999)))
    s.store_float(b_hdr, hb, s.fma(t_end, s.load_float(b_hdr, hb), s.load_f(acc_r)))
    s.store_float(b_hdr, s.iadd(hb, s.uint(1)), s.fma(t_end, s.load_float(b_hdr, s.iadd(hb, s.uint(1))), s.load_f(acc_g)))
    s.store_float(b_hdr, s.iadd(hb, s.uint(2)), s.fma(t_end, s.load_float(b_hdr, s.iadd(hb, s.uint(2))), s.load_f(acc_b)))
    s.end_if()
    return s.finish()


def gpu_particle_tile_depth_radix_sort_shader() -> List[UInt32]:
    """Flint v10 GPU per-tile 16-bit depth 4-bit radix sort (`group = 64 x 1`, 1 workgroup per 16x16 tile).

    Dispatched right before `gpu_particle_tile_sorted_flipbook_shader`: loads up to
    `AAA_MAX_PARTICLES_PER_TILE` (48) binned particle IDs per tile, computes 16-bit quantized
    front-to-back camera depth keys matching `gpu_tile_sort.quantize_depth_u16`, runs 4 stable
    4-bit LDS radix passes (`shift = 0, 4, 8, 12`), and stores the depth-sorted particle IDs back
    into `BIND_AAA_OIT_NODES[t_bin_off + tile_id * 48..]`.

    Push[0]=num_tiles, Push[1]=pool_off, Push[2]=t_cnt_off, Push[3]=t_bin_off, Push[4]=z_far_bits.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=64, group_height=1, push_words=AAA_PUSH_WORDS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_oit = s.buffer(BIND_AAA_OIT_NODES)

    var lds_k0 = s.workgroup_array_u32(64)
    var lds_v0 = s.workgroup_array_u32(64)
    var lds_k1 = s.workgroup_array_u32(64)
    var lds_v1 = s.workgroup_array_u32(64)
    var lds_hist = s.workgroup_array_u32(TILE_SORT_BUCKETS)
    var lds_pref = s.workgroup_array_u32(TILE_SORT_BUCKETS)

    var lid = s.local_axis(0)
    var tile_id = s.workgroup_axis(0)
    var num_tiles = s.push_word(0)
    var pool_off = s.push_word(1)
    var t_cnt_off = s.push_word(2)
    var t_bin_off = s.push_word(3)
    var z_far = s.nmax(s.float(10.0), s.push_float(4))
    s.return_if(s.uge(tile_id, num_tiles))

    var raw_cnt = s.load_word(b_oit, s.iadd(t_cnt_off, tile_id))
    var t_cnt = s.umin(raw_cnt, s.uint(UInt32(AAA_MAX_PARTICLES_PER_TILE)))
    s.return_if(s.ult(t_cnt, s.uint(2)))

    var cam_x = s.load_float(b_globals, s.uint(32))
    var cam_y = s.load_float(b_globals, s.uint(33))
    var cam_z = s.load_float(b_globals, s.uint(34))
    var near_z = s.nmax(s.float(0.05), s.load_float(b_globals, s.uint(35)))
    var fwd_x = s.load_float(b_globals, s.uint(36))
    var fwd_y = s.load_float(b_globals, s.uint(37))
    var fwd_z = s.load_float(b_globals, s.uint(38))
    var inv_span = s.fdiv(s.float(65534.0), s.nmax(s.float(1.0), s.fsub(z_far, near_z)))

    var bin_base = s.iadd(t_bin_off, s.imul(tile_id, s.uint(UInt32(AAA_MAX_PARTICLES_PER_TILE))))
    var key_v = s.uvar(s.uint(0xFFFF))
    var val_v = s.uvar(s.uint(0))
    s.begin_if(s.ult(lid, t_cnt))
    var pid = s.load_word(b_oit, s.iadd(bin_base, lid))
    var pb = s.iadd(pool_off, s.imul(pid, s.uint(UInt32(AAA_PARTICLE_WORDS))))
    var pwx = s.load_float(b_oit, pb)
    var pwy = s.load_float(b_oit, s.iadd(pb, s.uint(1)))
    var pwz = s.load_float(b_oit, s.iadd(pb, s.uint(2)))
    var vz = emit_vec3_dot(s, s.fsub(pwx, cam_x), s.fsub(pwy, cam_y), s.fsub(pwz, cam_z), fwd_x, fwd_y, fwd_z)
    var q_f = s.nclamp(s.fmul(s.fsub(vz, near_z), inv_span), s.float(0.0), s.float(65534.0))
    s.store(key_v, s.uint_from_float(q_f))
    s.store(val_v, pid)
    s.end_if()
    s.store_workgroup_u32(lds_k0[0], lds_k0[1], lid, s.load_u(key_v))
    s.store_workgroup_u32(lds_v0[0], lds_v0[1], lid, s.load_u(val_v))
    s.workgroup_barrier()

    # 4 stable 4-bit radix passes (`shift = 0, 4, 8, 12`) over 16-bit depth keys
    for p_idx in range(4):
        var shift_u = s.uint(UInt32(p_idx * 4))
        var src_k = lds_k0 if (p_idx & 1) == 0 else lds_k1
        var src_v = lds_v0 if (p_idx & 1) == 0 else lds_v1
        var dst_k = lds_k1 if (p_idx & 1) == 0 else lds_k0
        var dst_v = lds_v1 if (p_idx & 1) == 0 else lds_v0

        var my_k = s.load_workgroup_u32(src_k[0], src_k[1], lid)
        var my_v = s.load_workgroup_u32(src_v[0], src_v[1], lid)
        var my_d = s.bit_and(s.shr(my_k, shift_u), s.uint(15))

        s.begin_if(s.ult(lid, s.uint(UInt32(TILE_SORT_BUCKETS))))
        s.store_workgroup_u32(lds_hist[0], lds_hist[1], lid, s.uint(0))
        s.end_if()
        s.workgroup_barrier()

        _ = s.atomic_add_workgroup_u32(lds_hist[0], lds_hist[1], my_d, s.uint(1))
        s.workgroup_barrier()

        # Exclusive prefix sum of 16 digit buckets on lane 0
        s.begin_if(s.ieq(lid, s.uint(0)))
        var run = s.uvar(s.uint(0))
        for b in range(TILE_SORT_BUCKETS):
            var r_cur = s.load_u(run)
            s.store_workgroup_u32(lds_pref[0], lds_pref[1], s.uint(UInt32(b)), r_cur)
            var bc = s.load_workgroup_u32(lds_hist[0], lds_hist[1], s.uint(UInt32(b)))
            s.store(run, s.iadd(r_cur, bc))
        s.end_if()
        s.workgroup_barrier()

        # Stable within-bucket rank across earlier lanes `[0 .. lid - 1]`
        var rank = s.uvar(s.uint(0))
        var j_v = s.uvar(s.uint(0))
        s.begin_loop()
        var j = s.load_u(j_v)
        s.break_if(s.uge(j, lid))
        var ok = s.load_workgroup_u32(src_k[0], src_k[1], j)
        var od = s.bit_and(s.shr(ok, shift_u), s.uint(15))
        s.begin_if(s.ieq(od, my_d))
        s.store(rank, s.iadd(s.load_u(rank), s.uint(1)))
        s.end_if()
        s.store(j_v, s.iadd(j, s.uint(1)))
        s.end_loop()

        var out_pos = s.iadd(s.load_workgroup_u32(lds_pref[0], lds_pref[1], my_d), s.load_u(rank))
        s.store_workgroup_u32(dst_k[0], dst_k[1], out_pos, my_k)
        s.store_workgroup_u32(dst_v[0], dst_v[1], out_pos, my_v)
        s.workgroup_barrier()

    # After 4 passes (`p_idx = 0,1,2,3`), final sorted particle IDs live in `lds_v0`
    s.begin_if(s.ult(lid, t_cnt))
    s.store_word(b_oit, s.iadd(bin_base, lid), s.load_workgroup_u32(lds_v0[0], lds_v0[1], lid))
    s.end_if()
    return s.finish()


def vfx_ribbon_indirect_vertex_shader() -> List[UInt32]:
    """Flint v10 indirect graphics vertex shader (`vk.draw_indirect`, `TRIANGLE_LIST`) for connected VFX ribbons.

    Reads expanded 8-word ribbon vertices from `BIND_AAA_POST_SCRATCH[push[0]..]` (written by
    `gpu_vfx_ribbon_strip_build_shader` into the reserved `vfx_ribbon_verts` layout region), collapses strip-break segments (`word 7 != 0`) to degenerate
    zero-area triangles, and projects each quad `(v0(seg), v1(seg), v1(seg+1), v0(seg), v1(seg+1), v0(seg+1))`
    via `BIND_AAA_GLOBALS` view-projection matrix.
    Push[0]=verts_word_off (`layout_vfx_ribbon_verts`), Push[1]=render_w, Push[2]=render_h.
    """
    var s = AaaSpirvModule(MODEL_VERTEX, push_words=AAA_PUSH_WORDS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)

    var out_uv = s.add_stage_io(STORAGE_OUTPUT, s.type_vec2, location=0, flat=False)
    var out_rgba = s.add_stage_io(STORAGE_OUTPUT, s.type_vec4, location=1, flat=False)

    var vid = s.vertex_index()
    var verts_off = s.push_word(0)
    var seg = s.udiv(vid, s.uint(6))
    var corner = s.umod(vid, s.uint(6))

    # Map corner `0..5` to `(seg + next_pt, right_side)`
    var is_next = s.logical_or(
        s.logical_or(s.ieq(corner, s.uint(2)), s.ieq(corner, s.uint(4))),
        s.ieq(corner, s.uint(5)),
    )
    var is_right = s.logical_or(
        s.logical_or(s.ieq(corner, s.uint(1)), s.ieq(corner, s.uint(2))),
        s.ieq(corner, s.uint(4)),
    )

    var seg_v0 = s.iadd(verts_off, s.imul(seg, s.uint(16)))
    var seg_break = s.load_word(b_post, s.iadd(seg_v0, s.uint(7)))
    var pt_idx = s.select_u(is_next, s.iadd(seg, s.uint(1)), seg)
    var side_off = s.select_u(is_right, s.uint(8), s.uint(0))
    var v_off = s.iadd(verts_off, s.iadd(s.imul(pt_idx, s.uint(16)), side_off))

    var px = s.load_float(b_post, v_off)
    var py = s.load_float(b_post, s.iadd(v_off, s.uint(1)))
    var pz = s.load_float(b_post, s.iadd(v_off, s.uint(2)))
    var u_c = s.load_float(b_post, s.iadd(v_off, s.uint(3)))
    var v_c = s.load_float(b_post, s.iadd(v_off, s.uint(4)))
    var rg = s.unpack_f16x2(s.load_word(b_post, s.iadd(v_off, s.uint(5))))
    var ba = s.unpack_f16x2(s.load_word(b_post, s.iadd(v_off, s.uint(6))))

    var clip = emit_mat4_mul_point(s, b_globals, s.uint(0), px, py, pz)
    var jit_x = s.load_float(b_globals, s.uint(101))
    var jit_y = s.load_float(b_globals, s.uint(102))
    var cx = s.fma(jit_x, clip[3], clip[0])
    var cy = s.fma(jit_y, clip[3], clip[1])
    var cz = clip[2]
    var cw = clip[3]

    # Collapse quad to degenerate off-screen point on strip break (`seg_break != 0`)
    var broken = s.ine(seg_break, s.uint(0))
    s.write_clip_position(
        s.select_f(broken, s.float(0.0), cx),
        s.select_f(broken, s.float(0.0), cy),
        s.select_f(broken, s.float(0.0), cz),
        s.select_f(broken, s.float(0.0), cw),
    )
    emit(s.code, OP_STORE, out_uv[1], s.vec2(u_c, v_c))
    emit(s.code, OP_STORE, out_rgba[1], s.vec4(rg[0], rg[1], ba[0], ba[1]))
    return s.finish()


def _emit_ssbo_atomic_fadd_cas(
    mut s: AaaSpirvModule,
    b_hdr: UInt32,
    word_idx: UInt32,
    delta_f: UInt32,
):
    """Lock-free IEEE-754 float atomic add into an SSBO `UInt32` slot via core Vulkan 1.3 SPIR-V
    `OpAtomicCompareExchange` CAS loop (zero `VK_EXT_shader_atomic_float` dependency, 64-iteration TDR guard)."""
    var v_expected = s.uvar(s.load_word(b_hdr, word_idx))
    var v_iters = s.uvar(s.uint(0))
    s.begin_loop()
    var exp_u = s.load_u(v_expected)
    var cur_f = s.bitcast_float(exp_u)
    var next_f = s.fadd(cur_f, delta_f)
    var next_u = s.bitcast_uint(next_f)
    var prev_u = s.atomic_compare_exchange_word(b_hdr, word_idx, next_u, exp_u)
    var done = s.ieq(prev_u, exp_u)
    s.store(v_expected, prev_u)
    var next_it = s.iadd(s.load_u(v_iters), s.uint(1))
    s.store(v_iters, next_it)
    s.break_if(s.logical_or(done, s.uge(next_it, s.uint(64))))
    s.end_loop()


def vfx_ribbon_indirect_fragment_shader() -> List[UInt32]:
    """Flint v10/v28 indirect ribbon fragment shader: hardware depth-tested against `depth_img`,
    atomically accumulates soft-edged HDR ribbon radiance into `BIND_AAA_HDR_OUT` via lock-free
    `OpAtomicCompareExchange` CAS float add (eliminating wavefront SSBO RMW data races).
    Push[0]=verts_word_off, Push[1]=render_w, Push[2]=render_h.
    """
    var s = AaaSpirvModule(MODEL_FRAGMENT, push_words=AAA_PUSH_WORDS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)

    var in_uv = s.add_stage_io(STORAGE_INPUT, s.type_vec2, location=0, flat=False)
    var in_rgba = s.add_stage_io(STORAGE_INPUT, s.type_vec4, location=1, flat=False)

    var uv_id = s.fresh()
    emit(s.code, OP_LOAD, s.type_vec2, uv_id, in_uv[1])
    var rgba_id = s.fresh()
    emit(s.code, OP_LOAD, s.type_vec4, rgba_id, in_rgba[1])

    var w_u = s.push_word(1)
    var h_u = s.push_word(2)
    var fc = s.frag_coord()
    var px = s.uint_from_float(s.nmax(s.float(0.0), s.extract_f(fc, 0)))
    var py = s.uint_from_float(s.nmax(s.float(0.0), s.extract_f(fc, 1)))
    s.return_if(s.logical_or(s.uge(px, w_u), s.uge(py, h_u)))

    var v_c = s.extract_f(uv_id, 1)
    var edge = s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fabs(s.fma(v_c, s.float(2.0), s.float(-1.0)))))
    var soft_a = s.nclamp(s.fmul(s.extract_f(rgba_id, 3), s.fmul(edge, edge)), s.float(0.0), s.float(1.0))
    s.return_if(s.fle(soft_a, s.float(1e-4)))

    var pix = s.iadd(s.imul(py, w_u), px)
    var hb = s.imul(pix, s.uint(8))
    var r = s.fmul(s.extract_f(rgba_id, 0), soft_a)
    var g = s.fmul(s.extract_f(rgba_id, 1), soft_a)
    var b = s.fmul(s.extract_f(rgba_id, 2), soft_a)
    _emit_ssbo_atomic_fadd_cas(s, b_hdr, hb, r)
    _emit_ssbo_atomic_fadd_cas(s, b_hdr, s.iadd(hb, s.uint(1)), g)
    _emit_ssbo_atomic_fadd_cas(s, b_hdr, s.iadd(hb, s.uint(2)), b)
    return s.finish()


def vfx_mesh_particle_indirect_vertex_shader() -> List[UInt32]:
    """Flint v10 indirect instanced mesh-particle vertex shader (`vk.draw_indexed_indirect`).

    Reads simulated 16-word mesh particle instances
    `[px, py, pz, age, vx, vy, vz, life, r, g, b, emissive_boost, scale_start, scale_end, mesh_class_id, flags]`
    from `BIND_AAA_OIT_NODES[push[0] + gl_InstanceIndex * 16..]` and generates class-shaped procedural
    6-vertex shards/debris/rings/spikes indexed via `gl_VertexIndex` (`24` indices = 8 faces).
    Push[0]=mesh_inst_off, Push[1]=render_w, Push[2]=render_h, Push[3]=scale_bits.
    """
    var s = AaaSpirvModule(MODEL_VERTEX, push_words=AAA_PUSH_WORDS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_inst = s.buffer(BIND_AAA_OIT_NODES)

    var out_nrm_life = s.add_stage_io(STORAGE_OUTPUT, s.type_vec4, location=0, flat=False)
    var out_tint_em = s.add_stage_io(STORAGE_OUTPUT, s.type_vec4, location=1, flat=False)

    var vid = s.umod(s.vertex_index(), s.uint(6))
    var iid = s.instance_index()
    var inst_off = s.push_word(0)
    var base_scale = s.nmax(s.float(0.02), s.push_float(3))

    var ib = s.iadd(inst_off, s.imul(iid, s.uint(UInt32(AAA_MESH_PARTICLE_WORDS))))
    var px = s.load_float(b_inst, ib)
    var py = s.load_float(b_inst, s.iadd(ib, s.uint(1)))
    var pz = s.load_float(b_inst, s.iadd(ib, s.uint(2)))
    var age = s.load_float(b_inst, s.iadd(ib, s.uint(3)))
    var life = s.nmax(s.float(0.01), s.load_float(b_inst, s.iadd(ib, s.uint(7))))
    var tint_r = s.load_float(b_inst, s.iadd(ib, s.uint(8)))
    var tint_g = s.load_float(b_inst, s.iadd(ib, s.uint(9)))
    var tint_b = s.load_float(b_inst, s.iadd(ib, s.uint(10)))
    var em_boost = s.nmax(s.float(0.0), s.load_float(b_inst, s.iadd(ib, s.uint(11))))
    var inst_s0 = s.load_float(b_inst, s.iadd(ib, s.uint(12)))
    var inst_s1 = s.load_float(b_inst, s.iadd(ib, s.uint(13)))
    var mesh_cls = s.load_word(b_inst, s.iadd(ib, s.uint(14)))
    var alive = s.flt(age, life)
    var life_t = s.nclamp(s.fdiv(age, life), s.float(0.0), s.float(1.0))
    var s0_eff = s.select_f(s.fgt(inst_s0, s.float(1e-4)), inst_s0, base_scale)
    var s1_eff = s.select_f(s.fgt(inst_s0, s.float(1e-4)), inst_s1, s.fmul(base_scale, s.float(0.35)))
    var sc = s.select_f(alive, s.fma(s.fsub(s1_eff, s0_eff), life_t, s0_eff), s.float(0.0))

    # Mesh-class aspect shaping: 0=shard (1, 1.3, 1), 1=debris (1.15, 0.85, 1.15), 2=ring/disc (1.6, 0.25, 1.6), 3=spike (0.45, 2.2, 0.45)
    var is_c1 = s.ieq(mesh_cls, s.uint(1))
    var is_c2 = s.ieq(mesh_cls, s.uint(2))
    var is_c3 = s.ieq(mesh_cls, s.uint(3))
    var ax_xz = s.select_f(is_c3, s.float(0.45), s.select_f(is_c2, s.float(1.6), s.select_f(is_c1, s.float(1.15), s.float(1.0))))
    var ax_y = s.select_f(is_c3, s.float(2.2), s.select_f(is_c2, s.float(0.25), s.select_f(is_c1, s.float(0.85), s.float(1.3))))

    # 6 unit octahedron vertices modulated by mesh_class_id aspect
    var lx = s.fmul(s.select_f(s.ieq(vid, s.uint(0)), s.float(1.0), s.select_f(s.ieq(vid, s.uint(1)), s.float(-1.0), s.float(0.0))), ax_xz)
    var ly = s.fmul(s.select_f(s.ieq(vid, s.uint(2)), s.float(1.0), s.select_f(s.ieq(vid, s.uint(3)), s.float(-1.0), s.float(0.0))), ax_y)
    var lz = s.fmul(s.select_f(s.ieq(vid, s.uint(4)), s.float(1.0), s.select_f(s.ieq(vid, s.uint(5)), s.float(-1.0), s.float(0.0))), ax_xz)

    # Spin around Y by `age * 5.0 + iid`
    var ang = s.fma(age, s.float(5.0), s.float_from_uint(iid))
    var ca = s.fcos(ang)
    var sa = s.fsin(ang)
    var rx = s.fsub(s.fmul(lx, ca), s.fmul(lz, sa))
    var rz = s.fma(lx, sa, s.fmul(lz, ca))

    var wx = s.fma(rx, sc, px)
    var wy = s.fma(ly, sc, py)
    var wz = s.fma(rz, sc, pz)
    var clip = emit_mat4_mul_point(s, b_globals, s.uint(0), wx, wy, wz)
    var jit_x = s.load_float(b_globals, s.uint(101))
    var jit_y = s.load_float(b_globals, s.uint(102))
    s.write_clip_position(
        s.select_f(alive, s.fma(jit_x, clip[3], clip[0]), s.float(0.0)),
        s.select_f(alive, s.fma(jit_y, clip[3], clip[1]), s.float(0.0)),
        s.select_f(alive, clip[2], s.float(0.0)),
        s.select_f(alive, clip[3], s.float(0.0)),
    )
    emit(s.code, OP_STORE, out_nrm_life[1], s.vec4(rx, ly, rz, s.fsub(s.float(1.0), life_t)))
    emit(s.code, OP_STORE, out_tint_em[1], s.vec4(tint_r, tint_g, tint_b, em_boost))
    return s.finish()


def vfx_mesh_particle_indirect_fragment_shader() -> List[UInt32]:
    """Flint v10 indirect mesh-particle fragment shader: hardware depth-tested against `depth_img`,
    shades class-shaped debris/shards with sun lighting + per-instance tint & emissive boost into `BIND_AAA_HDR_OUT`!
    Push[0]=mesh_inst_off, Push[1]=render_w, Push[2]=render_h, Push[3]=scale_bits.
    """
    var s = AaaSpirvModule(MODEL_FRAGMENT, push_words=AAA_PUSH_WORDS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)

    var in_nl = s.add_stage_io(STORAGE_INPUT, s.type_vec4, location=0, flat=False)
    var in_te = s.add_stage_io(STORAGE_INPUT, s.type_vec4, location=1, flat=False)
    var nl_id = s.fresh()
    emit(s.code, OP_LOAD, s.type_vec4, nl_id, in_nl[1])
    var te_id = s.fresh()
    emit(s.code, OP_LOAD, s.type_vec4, te_id, in_te[1])

    var w_u = s.push_word(1)
    var h_u = s.push_word(2)
    var fc = s.frag_coord()
    var px = s.uint_from_float(s.nmax(s.float(0.0), s.extract_f(fc, 0)))
    var py = s.uint_from_float(s.nmax(s.float(0.0), s.extract_f(fc, 1)))
    s.return_if(s.logical_or(s.uge(px, w_u), s.uge(py, h_u)))

    var nx = s.extract_f(nl_id, 0)
    var ny = s.extract_f(nl_id, 1)
    var nz = s.extract_f(nl_id, 2)
    var fade = s.nclamp(s.extract_f(nl_id, 3), s.float(0.0), s.float(1.0))
    s.return_if(s.fle(fade, s.float(1e-4)))
    var tint_r = s.nmax(s.float(0.0), s.extract_f(te_id, 0))
    var tint_g = s.nmax(s.float(0.0), s.extract_f(te_id, 1))
    var tint_b = s.nmax(s.float(0.0), s.extract_f(te_id, 2))
    var em_boost = s.nmax(s.float(0.0), s.extract_f(te_id, 3))
    var inv_l = s.inverse_sqrt(s.nmax(s.float(1e-6), s.fma(nx, nx, s.fma(ny, ny, s.fmul(nz, nz)))))
    var sun_x = s.load_float(b_globals, s.uint(48))
    var sun_y = s.load_float(b_globals, s.uint(49))
    var sun_z = s.load_float(b_globals, s.uint(50))
    var ndl = s.nmax(s.float(0.15), emit_vec3_dot(s, s.fmul(nx, inv_l), s.fmul(ny, inv_l), s.fmul(nz, inv_l), sun_x, sun_y, sun_z))
    var lum = s.fmul(s.fadd(s.fma(ndl, s.float(1.25), s.float(0.20)), em_boost), fade)

    var pix = s.iadd(s.imul(py, w_u), px)
    var hb = s.imul(pix, s.uint(8))
    var add_r = s.fmul(lum, tint_r)
    var add_g = s.fmul(lum, tint_g)
    var add_b = s.fmul(lum, tint_b)
    _emit_ssbo_atomic_fadd_cas(s, b_hdr, hb, add_r)
    _emit_ssbo_atomic_fadd_cas(s, b_hdr, s.iadd(hb, s.uint(1)), add_g)
    _emit_ssbo_atomic_fadd_cas(s, b_hdr, s.iadd(hb, s.uint(2)), add_b)
    return s.finish()
