"""GPU image effects, neighborhood/G-buffer stylized lookdev passes, and camera views."""
from std.math import abs, isfinite, max, min, sin
from flint.assets.json import JsonDocument, parse_json
from flint.core.math import Vec3
from flint.devtools.tweaks import TweakPanel
from flint.platform.os import read_bytes, write_bytes
from flint.render.aaa_visbuffer import (
    AAA_BACKGROUND_WORD, AAA_INSTANCE_WORDS, AAA_MAX_BINDLESS, AAA_PUSH_WORDS, BIND_AAA_BINDLESS_TEX, BIND_AAA_CLUSTERS,
    BIND_AAA_ENV_CUBE, BIND_AAA_GLOBALS, BIND_AAA_HDR_OUT, BIND_AAA_HISTORY,
    BIND_AAA_INDICES, BIND_AAA_INSTANCES, BIND_AAA_MATERIALS, BIND_AAA_POST_SCRATCH,
    BIND_AAA_SURFCACHE, BIND_AAA_TLAS, BIND_AAA_VERTICES, BIND_AAA_VIS_TEX, BIND_AAA_VSM_TABLE,
    BIND_AAA_VSM_TEX, emit_camera_ray, emit_mat4_mul_dir, emit_mat4_mul_point, emit_vec3_dot, emit_vec3_normalize,
)
from flint.render.aaa_raytracing import emit_rt_textured_hit_shade
from flint.render.aaa_sky_atmosphere import emit_oct_decode_normal_spv
from flint.render.aaa_post_tsr import AAA_POST_BLOOM_BASE
from flint.render.shader_dsl import (
    BufferRef,
    GpuF32,
    GpuU32,
    GpuVec2,
    GpuVec3,
    IR_TYPE_F32,
    ShaderDsl,
    ShaderIrGraph,
    ShaderIrOutput,
    abs_f,
    atan2_f,
    clamp_f,
    cos_f,
    dot,
    floor_f,
    fract_f,
    max_f,
    min_f,
    min_u,
    mix,
    mix_vec3,
    select_f,
    sin_f,
    smoothstep,
    sqrt_f,
)
from flint.render.aaa_bsdf import AAA_MATERIAL_WORDS, AAA_MAT_MAX_TEX_ID, emit_decode_material_tex_ids
from flint.render.spirv import (
    AaaSpirvModule, MODEL_FRAGMENT, MODEL_GL_COMPUTE, MODEL_VERTEX, OP_LOAD, OP_STORE,
    STORAGE_INPUT, STORAGE_OUTPUT, emit,
)


@fieldwise_init
struct ImageEffectInputs(Copyable, ImplicitlyCopyable, Movable):
    var color: GpuVec3
    var previous: GpuVec3
    var uv: GpuVec2
    var time: GpuF32
    var dt: GpuF32


comptime ImageEffectFn = def(mut ShaderDsl, ImageEffectInputs) thin -> GpuVec3


def compile_image_effect(effect: ImageEffectFn) -> List[UInt32]:
    """A pointwise HDR pass. All passes see the previous displayed frame's final chain output."""
    var d = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var hdr = d.buffer[8](BIND_AAA_HDR_OUT)
    var hist = d.buffer[1](BIND_AAA_HISTORY)
    var x = d.global_id_x()
    var y = d.global_id_y()
    var w = d.push_u32(0)
    var h = d.push_u32(1)
    d.return_if(x.ge(w) | y.ge(h))
    var pix = y * w + x
    var base = hdr.base_word(pix)
    var prior = d.var_vec3(d.vec3_const(0, 0, 0))
    var at = d.push_u32(2) + pix * UInt32(3)
    d.if_then(d.push_u32(3).ne(UInt32(0)))
    prior.set(hist.load_vec3(at))
    d.end_if()
    var uv = d.vec2((x.to_f32() + Float32(0.5)) / w.to_f32(), (y.to_f32() + Float32(0.5)) / h.to_f32())
    var out = effect(d, ImageEffectInputs(hdr.load_vec3(base), prior.get(), uv, d.push_f32(5), d.push_f32(6)))
    hdr.store_vec3(base, out)
    d.if_then(d.push_u32(4).ne(UInt32(0)))
    hist.store_vec3(at, out)
    d.end_if()
    return d.finish()


def compile_image_effect_ir(effect: ImageEffectFn, name: String = "effect") -> ShaderIrGraph:
    """Captures an `ImageEffectFn` into structured SSA IR (`ShaderIrGraph`) for WGSL/GLSL ES 3.00 transpilation."""
    var d = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=0)
    d.configure_ir_param_capture()

    var col_r = d.declare_ir_input_f32("color.x")
    var col_g = d.declare_ir_input_f32("color.y")
    var col_b = d.declare_ir_input_f32("color.z")
    var prev_r = d.declare_ir_input_f32("previous.x")
    var prev_g = d.declare_ir_input_f32("previous.y")
    var prev_b = d.declare_ir_input_f32("previous.z")
    var uv_x = d.declare_ir_input_f32("uv.x")
    var uv_y = d.declare_ir_input_f32("uv.y")
    var t_sec = d.declare_ir_input_f32("time")
    var dt_sec = d.declare_ir_input_f32("dt")

    var inp = ImageEffectInputs(
        color=GpuVec3(col_r, col_g, col_b),
        previous=GpuVec3(prev_r, prev_g, prev_b),
        uv=GpuVec2(uv_x, uv_y),
        time=t_sec,
        dt=dt_sec,
    )
    var out_raw = effect(d, inp)
    var out_rgb = out_raw if out_raw.mod_addr != 0 else inp.color

    var outs = List[ShaderIrOutput]()
    outs.append(ShaderIrOutput("out_color.x", out_rgb.x_id, IR_TYPE_F32))
    outs.append(ShaderIrOutput("out_color.y", out_rgb.y_id, IR_TYPE_F32))
    outs.append(ShaderIrOutput("out_color.z", out_rgb.z_id, IR_TYPE_F32))
    return d.build_ir(name, outs)


@fieldwise_init
struct CameraFeed(Copyable, ImplicitlyCopyable, Movable):
    var slot: Int
    var eye: Vec3
    var target: Vec3
    var fov: Float32
    var ortho: Float32


def camera_feed_shader() -> List[UInt32]:
    """Trace the secondary rays against the same current-frame scene TLAS as reflections."""
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8,
                           push_words=AAA_PUSH_WORDS, enable_bindless=True, enable_ray_query=True)
    var verts = s.buffer(BIND_AAA_VERTICES)
    var indices = s.buffer(BIND_AAA_INDICES)
    var instances = s.buffer(BIND_AAA_INSTANCES)
    var materials = s.buffer(BIND_AAA_MATERIALS)
    var globals = s.buffer(BIND_AAA_GLOBALS)
    var vsm = s.buffer(BIND_AAA_VSM_TABLE)
    var cache = s.buffer(BIND_AAA_SURFCACHE)
    var lights = s.buffer(BIND_AAA_CLUSTERS)
    var post = s.buffer(BIND_AAA_POST_SCRATCH)
    var shadows = s.sampled_image_2d(BIND_AAA_VSM_TEX)
    var sky = s.sampled_image_2d(BIND_AAA_ENV_CUBE, is_cube=True)
    var textures = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var tlas = s.acceleration_structure(BIND_AAA_TLAS)
    var local_x = s.invocation_axis(0)
    var local_y = s.invocation_axis(1)
    var low = s.uint(65535)
    var shift = s.uint(16)
    var tile_w = s.shr(s.push_word(0), shift)
    var tile_h = s.shr(s.push_word(1), shift)
    s.return_if(s.logical_or(s.uge(local_x, tile_w), s.uge(local_y, tile_h)))
    var x = s.iadd(local_x, s.bit_and(s.push_word(15), low))
    var y = s.iadd(local_y, s.shr(s.push_word(15), shift))
    var w = s.bit_and(s.push_word(0), low)
    var h = s.bit_and(s.push_word(1), low)
    var nx = s.fsub(s.fdiv(s.fadd(s.float_from_uint(x), s.float(0.5)), s.float_from_uint(w)), s.float(0.5))
    var ny = s.fsub(s.float(0.5), s.fdiv(s.fadd(s.float_from_uint(y), s.float(0.5)), s.float_from_uint(h)))
    var ortho = s.fgt(s.push_float(14), s.float(0))
    var offset = List[UInt32]()
    var origin = List[UInt32]()
    var ray = List[UInt32]()
    comptime for i in range(3):
        offset.append(s.fma(nx, s.push_float(8+i), s.fmul(ny, s.push_float(11+i))))
        origin.append(s.fadd(s.push_float(2+i), s.select_f(ortho, offset[i], s.float(0))))
        ray.append(s.fadd(s.push_float(5+i), s.select_f(ortho, s.float(0), offset[i])))
    var dir = emit_vec3_normalize(s, ray[0], ray[1], ray[2])
    var env = s.sample_cube_lod(sky, s.vec3(dir[0], dir[1], dir[2]), s.float(0))
    var bg_x = s.load_float(globals, s.uint(UInt32(AAA_BACKGROUND_WORD)))
    var solid = s.flt(bg_x, s.float(0))
    var bg_r = s.select_f(solid, s.fsub(s.fneg(bg_x), s.float(1)), s.extract_f(env, 0))
    var bg_g = s.select_f(solid, s.load_float(globals, s.uint(UInt32(AAA_BACKGROUND_WORD + 1))), s.extract_f(env, 1))
    var bg_b = s.select_f(solid, s.load_float(globals, s.uint(UInt32(AAA_BACKGROUND_WORD + 2))), s.extract_f(env, 2))
    var hit = emit_rt_textured_hit_shade(s, tlas, verts, indices, instances, materials, globals,
        vsm, cache, lights, shadows, sky, textures, origin[0], origin[1], origin[2],
        dir[0], dir[1], dir[2], s.float(0.01), s.float(10000), s.float(1), s.float(0),
        bg_r, bg_g, bg_b, prefer_rt_sun_shadow=True)
    var packed = s.uint(0xFF000000)
    comptime for i in range(3):
        var c = s.uint_from_float(s.fma(s.nclamp(hit[i], s.float(0), s.float(1)), s.float(255), s.float(0.5)))
        packed = s.bit_or(packed, s.shl(c, s.uint(UInt32(8*i))))
    s.store_word(post, s.iadd(s.uint(UInt32(AAA_POST_BLOOM_BASE)), s.iadd(s.imul(local_y, tile_w), local_x)), packed)
    return s.finish()

def camera_raster_vertex_shader() -> List[UInt32]:
    """Project the indexed scene geometry from the secondary camera into its own depth buffer."""
    var s = AaaSpirvModule(MODEL_VERTEX, push_words=AAA_PUSH_WORDS)
    var verts = s.buffer(BIND_AAA_VERTICES)
    var indices = s.buffer(BIND_AAA_INDICES)
    var instances = s.buffer(BIND_AAA_INSTANCES)
    var uv = s.add_stage_io(STORAGE_OUTPUT, s.type_vec2, location=0)
    var normal = s.add_stage_io(STORAGE_OUTPUT, s.type_vec3, location=1)
    # A fullscreen triangle supplies the same environment map used by the ray-query feed.
    s.begin_if(s.ieq(s.push_word(13), s.uint(UInt32.MAX)))
    var vi = s.vertex_index()
    var sx = s.select_f(s.ieq(vi, s.uint(1)), s.float(3), s.float(-1))
    var sy = s.select_f(s.ieq(vi, s.uint(2)), s.float(3), s.float(-1))
    var right2 = emit_vec3_dot(s, s.push_float(3), s.push_float(4), s.push_float(5),
                                  s.push_float(3), s.push_float(4), s.push_float(5))
    var up2 = emit_vec3_dot(s, s.push_float(6), s.push_float(7), s.push_float(8),
                               s.push_float(6), s.push_float(7), s.push_float(8))
    var ray = List[UInt32]()
    comptime for i in range(3):
        var delta = s.fma(s.fdiv(sx, right2), s.push_float(3+i), s.fmul(s.fdiv(sy, up2), s.push_float(6+i)))
        ray.append(s.fadd(s.push_float(9+i), s.select_f(s.ieq(s.push_word(12), s.uint(0)), delta, s.float(0))))
    emit(s.code, OP_STORE, normal[1], s.vec3(ray[0], ray[1], ray[2]))
    emit(s.code, OP_STORE, uv[1], s.vec2(s.float(0), s.float(0)))
    s.write_clip_position(sx, sy, s.float(0), s.float(1))
    s.begin_else()
    var v = s.imul(s.load_word(indices, s.vertex_index()), s.uint(12))
    var inst = s.imul(s.instance_index(), s.uint(UInt32(AAA_INSTANCE_WORDS)))
    var world = emit_mat4_mul_point(s, instances, inst, s.load_float(verts, v),
        s.load_float(verts, s.iadd(v, s.uint(1))), s.load_float(verts, s.iadd(v, s.uint(2))))
    var nx = s.load_float(verts, s.iadd(v, s.uint(3)))
    var ny = s.load_float(verts, s.iadd(v, s.uint(4)))
    var nz = s.load_float(verts, s.iadd(v, s.uint(5)))
    var n = emit_mat4_mul_dir(s, instances, inst, nx, ny, nz)
    emit(s.code, OP_STORE, normal[1], s.vec3(n[0], n[1], n[2]))
    emit(s.code, OP_STORE, uv[1], s.vec2(s.load_float(verts, s.iadd(v, s.uint(9))),
                                         s.load_float(verts, s.iadd(v, s.uint(10)))))
    var dx = s.fsub(world[0], s.push_float(0))
    var dy = s.fsub(world[1], s.push_float(1))
    var dz = s.fsub(world[2], s.push_float(2))
    var x = emit_vec3_dot(s, dx, dy, dz, s.push_float(3), s.push_float(4), s.push_float(5))
    var y = emit_vec3_dot(s, dx, dy, dz, s.push_float(6), s.push_float(7), s.push_float(8))
    var z = emit_vec3_dot(s, dx, dy, dz, s.push_float(9), s.push_float(10), s.push_float(11))
    var ortho = s.ine(s.push_word(12), s.uint(0))
    var ortho_z = s.fdiv(s.fsub(s.float(10000), z), s.float(9999.99))
    s.write_clip_position(x, y, s.select_f(ortho, ortho_z, s.float(0.01)),
                          s.select_f(ortho, s.float(1), z))
    s.end_if()
    return s.finish()


def camera_raster_fragment_shader() -> List[UInt32]:
    """Linear diffuse sunlight, albedo and emission for secondary views on raster GPUs."""
    var s = AaaSpirvModule(MODEL_FRAGMENT, push_words=AAA_PUSH_WORDS, enable_bindless=True, early_depth=False)
    var mats = s.buffer(BIND_AAA_MATERIALS)
    var globals = s.buffer(BIND_AAA_GLOBALS)
    var textures = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var uv = s.add_stage_io(STORAGE_INPUT, s.type_vec2, location=0)
    var normal = s.add_stage_io(STORAGE_INPUT, s.type_vec3, location=1)
    var target = s.add_stage_io(STORAGE_OUTPUT, s.type_vec4, location=0)
    var sky = s.sampled_image_2d(BIND_AAA_ENV_CUBE, is_cube=True)
    var n = s.fresh()
    emit(s.code, OP_LOAD, s.type_vec3, n, normal[1])
    var unit = emit_vec3_normalize(s, s.extract_f(n, 0), s.extract_f(n, 1), s.extract_f(n, 2))
    s.begin_if(s.ieq(s.push_word(13), s.uint(UInt32.MAX)))
    emit(s.code, OP_STORE, target[1], s.sample_cube_lod(sky, s.vec3(unit[0], unit[1], unit[2]), s.float(0)))
    s.begin_else()
    var mb = s.imul(s.push_word(13), s.uint(UInt32(AAA_MATERIAL_WORDS)))
    var sun = emit_vec3_dot(s, unit[0], unit[1], unit[2], s.load_float(globals, s.uint(48)),
                            s.load_float(globals, s.uint(49)), s.load_float(globals, s.uint(50)))
    var light = s.fmul(s.nmax(s.float(0), sun), s.float(0.31830989))
    var tex_ids = emit_decode_material_tex_ids(s, mats, mb)
    var slot = tex_ids[0]
    var texel = [s.fvar(s.float(1)), s.fvar(s.float(1)), s.fvar(s.float(1))]
    var alpha = s.fvar(s.float(1))
    # The output attachment cannot also be sampled by its own monitor mesh.
    # Full 16-bit bindless slot validity (`0..AAA_MAT_MAX_TEX_ID-1`, `0xFFFF` = unbound).
    s.begin_if(s.logical_and(s.ult(slot, s.uint(UInt32(AAA_MAT_MAX_TEX_ID))), s.ine(slot, s.push_word(14))))
    var coord = s.fresh()
    emit(s.code, OP_LOAD, s.type_vec2, coord, uv[1])
    var color = s.sample_bindless_lod(textures, slot, coord, s.float(0))
    comptime for i in range(3):
        s.store(texel[i], s.extract_f(color, i))
    s.store(alpha, s.extract_f(color, 3))
    s.end_if()
    s.discard_if(s.flt(s.load_f(alpha), s.push_float(15)))
    var unlit = s.flt(s.load_float(mats, s.iadd(mb, s.uint(19))), s.float(0))
    var rgb = List[UInt32]()
    comptime for i in range(3):
        var albedo = s.fmul(s.load_float(mats, s.iadd(mb, s.uint(UInt32(i)))), s.load_f(texel[i]))
        var irradiance = s.fma(light, s.load_float(globals, s.uint(UInt32(52+i))), s.float(0.25))
        var emission = s.load_float(mats, s.iadd(mb, s.uint(UInt32(8+i))))
        rgb.append(s.fma(albedo, s.select_f(unlit, s.float(1), irradiance), emission))
    emit(s.code, OP_STORE, target[1], s.vec4(rgb[0], rgb[1], rgb[2], s.float(1)))
    s.end_if()
    return s.finish()


# ============================================================================
# Stylized Lookdev Opt-In Flags, Config, Neighborhood PostPass v2 & Passes
# ============================================================================

comptime STYLIZED_FX_NONE: UInt32 = 0
comptime STYLIZED_FX_CREASE_INK: UInt32 = 1
comptime STYLIZED_FX_KUWAHARA: UInt32 = 2
comptime STYLIZED_FX_CROSS_HATCH: UInt32 = 4
comptime STYLIZED_FX_HALFTONE: UInt32 = 8
comptime STYLIZED_FX_LUT3D: UInt32 = 16
comptime STYLIZED_FX_OBJECT_ANCHORED_HATCH: UInt32 = 32
comptime STYLIZED_FX_CHROMATIC_SHADOW: UInt32 = 64
comptime FLOOK_SCHEMA_VERSION: Int = 2


struct StylizedLookdevConfig(Copyable, Movable):
    """Strictly opt-in stylized lookdev & 3D LUT configuration (`flags = 0` by default -> bit-exact golden renders)."""
    var flags: UInt32
    # Depth / Normal / VisBuffer-ID crease ink outline
    var ink_color: Vec3
    var ink_thickness_px: Float32
    var ink_depth_thresh: Float32
    var ink_normal_thresh: Float32
    var ink_strength: Float32
    var ink_use_visbuffer_id: Bool
    # Anisotropic Kuwahara painterly filter
    var kuwahara_radius_px: Int
    var kuwahara_anisotropy: Float32
    var kuwahara_sharpness: Float32
    var kuwahara_strength: Float32
    # Screen-space cross-hatch & Ben-Day halftone
    var hatch_density: Float32
    var hatch_strength: Float32
    var halftone_dot_scale: Float32
    var halftone_strength: Float32
    var paper_tint: Vec3
    # 32^3 .cube 3D LUT lookdev grading
    var lut_slot: Int
    var lut_intensity: Float32
    var lut_preset: String

    def __init__(out self):
        self.flags = STYLIZED_FX_NONE
        self.ink_color = Vec3(0.06, 0.05, 0.08)
        self.ink_thickness_px = Float32(1.0)
        self.ink_depth_thresh = Float32(0.06)
        self.ink_normal_thresh = Float32(0.35)
        self.ink_strength = Float32(0.85)
        self.ink_use_visbuffer_id = True
        self.kuwahara_radius_px = 3
        self.kuwahara_anisotropy = Float32(0.65)
        self.kuwahara_sharpness = Float32(8.0)
        self.kuwahara_strength = Float32(0.85)
        self.hatch_density = Float32(0.55)
        self.hatch_strength = Float32(0.45)
        self.halftone_dot_scale = Float32(6.0)
        self.halftone_strength = Float32(0.40)
        self.paper_tint = Vec3(1.0, 0.98, 0.94)
        self.lut_slot = -1
        self.lut_intensity = Float32(0.0)
        self.lut_preset = String("identity")

    def is_active(self) -> Bool:
        return self.flags != STYLIZED_FX_NONE

    def has_flag(self, bit: UInt32) -> Bool:
        return (self.flags & bit) != UInt32(0)

    def enable(mut self, bit: UInt32):
        self.flags |= bit

    def disable(mut self, bit: UInt32):
        self.flags &= ~bit

    @staticmethod
    def preset_default_off() -> Self:
        return Self()

    @staticmethod
    def preset_ghibli_watercolor() -> Self:
        var cfg = Self()
        cfg.flags = STYLIZED_FX_KUWAHARA | STYLIZED_FX_CREASE_INK | STYLIZED_FX_LUT3D
        cfg.kuwahara_radius_px = 3
        cfg.kuwahara_anisotropy = Float32(0.75)
        cfg.kuwahara_sharpness = Float32(7.0)
        cfg.kuwahara_strength = Float32(0.80)
        cfg.ink_color = Vec3(0.14, 0.10, 0.08)
        cfg.ink_strength = Float32(0.55)
        cfg.lut_preset = String("anime_pastel")
        cfg.lut_intensity = Float32(0.75)
        return cfg^

    @staticmethod
    def preset_moebius_ink() -> Self:
        var cfg = Self()
        cfg.flags = STYLIZED_FX_CREASE_INK | STYLIZED_FX_CROSS_HATCH | STYLIZED_FX_LUT3D
        cfg.ink_color = Vec3(0.04, 0.04, 0.06)
        cfg.ink_thickness_px = Float32(1.5)
        cfg.ink_strength = Float32(0.95)
        cfg.hatch_density = Float32(0.65)
        cfg.hatch_strength = Float32(0.55)
        cfg.lut_preset = String("warm_filmic")
        cfg.lut_intensity = Float32(0.65)
        return cfg^

    @staticmethod
    def preset_comic_halftone() -> Self:
        var cfg = Self()
        cfg.flags = STYLIZED_FX_CREASE_INK | STYLIZED_FX_HALFTONE | STYLIZED_FX_LUT3D
        cfg.ink_color = Vec3(0.02, 0.02, 0.03)
        cfg.ink_thickness_px = Float32(2.0)
        cfg.ink_strength = Float32(1.0)
        cfg.halftone_dot_scale = Float32(5.0)
        cfg.halftone_strength = Float32(0.55)
        cfg.lut_preset = String("teal_orange")
        cfg.lut_intensity = Float32(0.70)
        return cfg^

    def register_into_tweak_panel(self, mut panel: TweakPanel, prefix: String = "lookdev") -> Int:
        var p = prefix + "." if prefix.byte_length() > 0 else String("")
        _ = panel.toggle(p + "crease_ink", self.has_flag(STYLIZED_FX_CREASE_INK))
        _ = panel.number(p + "ink_strength", self.ink_strength, Float32(0.0), Float32(1.0), Float32(0.05))
        _ = panel.color(p + "ink_color", self.ink_color)
        _ = panel.toggle(p + "kuwahara", self.has_flag(STYLIZED_FX_KUWAHARA))
        _ = panel.number(p + "kuwahara_strength", self.kuwahara_strength, Float32(0.0), Float32(1.0), Float32(0.05))
        _ = panel.toggle(p + "cross_hatch", self.has_flag(STYLIZED_FX_CROSS_HATCH))
        _ = panel.number(p + "hatch_strength", self.hatch_strength, Float32(0.0), Float32(1.0), Float32(0.05))
        _ = panel.toggle(p + "halftone", self.has_flag(STYLIZED_FX_HALFTONE))
        _ = panel.number(p + "halftone_strength", self.halftone_strength, Float32(0.0), Float32(1.0), Float32(0.05))
        _ = panel.toggle(p + "lut3d", self.has_flag(STYLIZED_FX_LUT3D))
        _ = panel.number(p + "lut_intensity", self.lut_intensity, Float32(0.0), Float32(1.0), Float32(0.05))
        return 11

    def sync_from_tweak_panel(mut self, panel: TweakPanel, prefix: String = "lookdev") -> Bool:
        var p = prefix + "." if prefix.byte_length() > 0 else String("")
        var old_flags = self.flags
        var new_flags: UInt32 = STYLIZED_FX_NONE
        if panel.on(p + "crease_ink"):
            new_flags |= STYLIZED_FX_CREASE_INK
        if panel.on(p + "kuwahara"):
            new_flags |= STYLIZED_FX_KUWAHARA
        if panel.on(p + "cross_hatch"):
            new_flags |= STYLIZED_FX_CROSS_HATCH
        if panel.on(p + "halftone"):
            new_flags |= STYLIZED_FX_HALFTONE
        if panel.on(p + "lut3d"):
            new_flags |= STYLIZED_FX_LUT3D
        self.flags = new_flags
        var changed = new_flags != old_flags
        var ink_s = panel.get(p + "ink_strength")
        if isfinite(ink_s) and ink_s != self.ink_strength:
            self.ink_strength = max(Float32(0.0), min(Float32(1.0), ink_s))
            changed = True
        var ink_c = panel.get_color(p + "ink_color")
        if ink_c.x != self.ink_color.x or ink_c.y != self.ink_color.y or ink_c.z != self.ink_color.z:
            self.ink_color = ink_c
            changed = True
        var kuw_s = panel.get(p + "kuwahara_strength")
        if isfinite(kuw_s) and kuw_s != self.kuwahara_strength:
            self.kuwahara_strength = max(Float32(0.0), min(Float32(1.0), kuw_s))
            changed = True
        var hat_s = panel.get(p + "hatch_strength")
        if isfinite(hat_s) and hat_s != self.hatch_strength:
            self.hatch_strength = max(Float32(0.0), min(Float32(1.0), hat_s))
            changed = True
        var hal_s = panel.get(p + "halftone_strength")
        if isfinite(hal_s) and hal_s != self.halftone_strength:
            self.halftone_strength = max(Float32(0.0), min(Float32(1.0), hal_s))
            changed = True
        var lut_i = panel.get(p + "lut_intensity")
        if isfinite(lut_i) and lut_i != self.lut_intensity:
            self.lut_intensity = max(Float32(0.0), min(Float32(1.0), lut_i))
            changed = True
        return changed


@always_inline
def _clamp_pixel_offset(coord: GpuU32, limit: GpuU32, delta: Int) -> GpuU32:
    var mod_addr = coord.mod_addr
    var m = Pointer[AaaSpirvModule, MutAnyOrigin](unsafe_from_address=mod_addr)
    var max_c = limit - UInt32(1)
    if delta < 0:
        var d = UInt32(-delta)
        return GpuU32(mod_addr, m[].select_u(coord.ge(d).id, (coord - d).id, m[].uint(0)))
    if delta > 0:
        return min_u(max_c, coord + UInt32(delta))
    return coord


@always_inline
def _clamp_pixel_offset_dyn(coord: GpuU32, limit: GpuU32, step: GpuU32, neg: Bool) -> GpuU32:
    var mod_addr = coord.mod_addr
    var m = Pointer[AaaSpirvModule, MutAnyOrigin](unsafe_from_address=mod_addr)
    var max_c = limit - UInt32(1)
    if neg:
        return GpuU32(mod_addr, m[].select_u(coord.ge(step).id, (coord - step).id, m[].uint(0)))
    return min_u(max_c, coord + step)


@always_inline
def _map_output_to_vis_coord(coord: GpuU32, out_dim: GpuU32, vis_dim: GpuU32) -> GpuU32:
    """Maps native-output pixel `(px, py)` into VisBuffer `(render_w, render_h)` safely under TSR upscaling."""
    var m = Pointer[AaaSpirvModule, MutAnyOrigin](unsafe_from_address=coord.mod_addr)
    var max_v = vis_dim - UInt32(1)
    var mapped = GpuU32(coord.mod_addr, m[].udiv((coord * vis_dim).id, out_dim.id))
    return min_u(max_v, mapped)


@always_inline
def _reconstruct_normal_from_xy(ox_in: GpuF32, oy_in: GpuF32) -> GpuVec3:
    """Decode disk-inscribed signed octahedral normal `(ox, oy)` -> unit 3D normal (preserves `-Z`!)."""
    var m = Pointer[AaaSpirvModule, MutAnyOrigin](unsafe_from_address=ox_in.mod_addr)
    var f1 = GpuF32(ox_in.mod_addr, m[].float(1.0))
    var fm1 = GpuF32(ox_in.mod_addr, m[].float(-1.0))
    var upk = GpuF32(ox_in.mod_addr, m[].float(Float32(1.0 / 0.70703125)))
    var ox = clamp_f(ox_in * upk, fm1, f1)
    var oy = clamp_f(oy_in * upk, fm1, f1)
    var ax = abs_f(ox)
    var ay = abs_f(oy)
    var nz = f1 - ax - ay
    var sx = select_f(ox.ge(Float32(0.0)), f1, fm1)
    var sy = select_f(oy.ge(Float32(0.0)), f1, fm1)
    var rx = select_f(nz.lt(Float32(0.0)), (f1 - ay) * sx, ox)
    var ry = select_f(nz.lt(Float32(0.0)), (f1 - ax) * sy, oy)
    return GpuVec3(rx, ry, nz).normalized()


@fieldwise_init
struct PostPassInputs(Copyable, ImplicitlyCopyable, Movable):
    """Neighborhood & G-buffer-aware post-processing inputs (`color`, `depth`, `normal`, `VisBuffer` IDs)."""
    var color: GpuVec3
    var depth: GpuF32
    var normal: GpuVec3
    var object_id: GpuU32
    var material_id: GpuU32
    var uv: GpuVec2
    var pixel_size: GpuVec2
    var px: GpuU32
    var py: GpuU32
    var width: GpuU32
    var height: GpuU32
    var vis_width: GpuU32
    var vis_height: GpuU32
    var flags: GpuU32
    var _src_post: BufferRef[1]
    var _vis_samp_type: UInt32
    var _vis_var_id: UInt32

    def _tap_word(self, dx: Int, dy: Int) -> GpuU32:
        var sx = _clamp_pixel_offset(self.px, self.width, dx)
        var sy = _clamp_pixel_offset(self.py, self.height, dy)
        return (sy * self.width + sx) * UInt32(8) + UInt32(AAA_POST_BLOOM_BASE)

    def sample_color_offset(self, dx: Int, dy: Int) -> GpuVec3:
        return self._src_post.load_vec3(self._tap_word(dx, dy))

    def sample_depth_offset(self, dx: Int, dy: Int) -> GpuF32:
        return self._src_post.load_f32(self._tap_word(dx, dy) + UInt32(3))

    def sample_normal_offset(self, dx: Int, dy: Int) -> GpuVec3:
        var base = self._tap_word(dx, dy)
        var nx = self._src_post.load_f32(base + UInt32(6))
        var ny = self._src_post.load_f32(base + UInt32(7))
        return _reconstruct_normal_from_xy(nx, ny)

    def sample_object_id_offset(self, dx: Int, dy: Int) -> GpuU32:
        var sx = _map_output_to_vis_coord(_clamp_pixel_offset(self.px, self.width, dx), self.width, self.vis_width)
        var sy = _map_output_to_vis_coord(_clamp_pixel_offset(self.py, self.height, dy), self.height, self.vis_height)
        var m = Pointer[AaaSpirvModule, MutAnyOrigin](unsafe_from_address=self.px.mod_addr)
        var vis_uv4 = m[].texel_fetch_u2d((self._vis_samp_type, self._vis_var_id), m[].uvec2(sx.id, sy.id), m[].uint(0))
        var vis0 = m[].extract_u(vis_uv4, 0)
        return GpuU32(self.px.mod_addr, m[].shr(vis0, m[].uint(16)))

    def sample_material_id_offset(self, dx: Int, dy: Int) -> GpuU32:
        var sx = _map_output_to_vis_coord(_clamp_pixel_offset(self.px, self.width, dx), self.width, self.vis_width)
        var sy = _map_output_to_vis_coord(_clamp_pixel_offset(self.py, self.height, dy), self.height, self.vis_height)
        var m = Pointer[AaaSpirvModule, MutAnyOrigin](unsafe_from_address=self.px.mod_addr)
        var vis_uv4 = m[].texel_fetch_u2d((self._vis_samp_type, self._vis_var_id), m[].uvec2(sx.id, sy.id), m[].uint(0))
        var vis1 = m[].extract_u(vis_uv4, 1)
        return GpuU32(self.px.mod_addr, m[].shr(vis1, m[].uint(16)))


comptime PostPassFn = def(mut ShaderDsl, PostPassInputs) thin -> GpuVec3


def compile_post_pass(pass_fn: PostPassFn) -> List[UInt32]:
    """Compiles a neighborhood + G-buffer-aware post pass reading ping-pong HDR (`BIND_AAA_POST_SCRATCH`)
    and `BIND_AAA_VIS_TEX` (safely mapped across TSR upscaling via optional `Push[11..12]=render_w,render_h`),
    writing to `BIND_AAA_HDR_OUT`."""
    var d = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS, ir_only=False)
    var b_hdr = d.buffer[8](BIND_AAA_HDR_OUT)
    var b_post = d.buffer[1](BIND_AAA_POST_SCRATCH)
    var vis_pair = d.raw_module()[].sampled_image_2d(BIND_AAA_VIS_TEX, is_uint=True)

    var px = d.global_id_x()
    var py = d.global_id_y()
    var w = d.push_u32(0)
    var h = d.push_u32(1)
    var flags = d.push_u32(2)
    d.return_if(px.ge(w) | py.ge(h))

    var m = d.raw_module()
    var rw_raw = d.push_u32(11)
    var rh_raw = d.push_u32(12)
    var vis_w = GpuU32(d.mod_addr, m[].select_u(rw_raw.ne(UInt32(0)).id, rw_raw.id, w.id))
    var vis_h = GpuU32(d.mod_addr, m[].select_u(rh_raw.ne(UInt32(0)).id, rh_raw.id, h.id))

    var pix = py * w + px
    var src_off = pix * UInt32(8) + UInt32(AAA_POST_BLOOM_BASE)
    var col = b_post.load_vec3(src_off)
    var dep = b_post.load_f32(src_off + UInt32(3))
    var nrm = _reconstruct_normal_from_xy(
        b_post.load_f32(src_off + UInt32(6)),
        b_post.load_f32(src_off + UInt32(7)),
    )

    var vx = _map_output_to_vis_coord(px, w, vis_w)
    var vy = _map_output_to_vis_coord(py, h, vis_h)
    var vis_uv4 = m[].texel_fetch_u2d(vis_pair, m[].uvec2(vx.id, vy.id), m[].uint(0))
    var obj_id = GpuU32(d.mod_addr, m[].shr(m[].extract_u(vis_uv4, 0), m[].uint(16)))
    var mat_id = GpuU32(d.mod_addr, m[].shr(m[].extract_u(vis_uv4, 1), m[].uint(16)))

    var fw = max_f(w.to_f32(), Float32(1.0))
    var fh = max_f(h.to_f32(), Float32(1.0))
    var uv = d.vec2((px.to_f32() + Float32(0.5)) / fw, (py.to_f32() + Float32(0.5)) / fh)
    var psize = d.vec2(Float32(1.0) / fw, Float32(1.0) / fh)

    var inp = PostPassInputs(
        col,
        dep,
        nrm,
        obj_id,
        mat_id,
        uv,
        psize,
        px,
        py,
        w,
        h,
        vis_w,
        vis_h,
        flags,
        b_post,
        vis_pair[0],
        vis_pair[1],
    )
    var out_rgb = pass_fn(d, inp)
    b_hdr.store_vec3(b_hdr.base_word(pix), out_rgb)
    return d.finish()


def stylized_crease_ink_shader() -> List[UInt32]:
    """Opt-in Screen-Space Depth + Normal + VisBuffer-ID Crease & Silhouette Ink Outline Pass.
    Early-outs untouched when `(Push[2] & STYLIZED_FX_CREASE_INK) == 0` so default renders are bit-exact!
    Push[0]=w, Push[1]=h, Push[2]=flags, Push[3]=strength (0..1), Push[4]=depth_thresh,
    Push[5]=normal_thresh, Push[6]=thickness_px (1..6), Push[7..9]=ink_rgb, Push[10]=use_visbuffer_id (0|1),
    Push[11]=render_w (0->w), Push[12]=render_h (0->h)."""
    var d = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS, ir_only=False)
    var b_hdr = d.buffer[8](BIND_AAA_HDR_OUT)
    var b_post = d.buffer[1](BIND_AAA_POST_SCRATCH)
    var vis_pair = d.raw_module()[].sampled_image_2d(BIND_AAA_VIS_TEX, is_uint=True)

    var px = d.global_id_x()
    var py = d.global_id_y()
    var w = d.push_u32(0)
    var h = d.push_u32(1)
    var flags = d.push_u32(2)
    var strength = clamp_f(d.push_f32(3), Float32(0.0), Float32(1.0))
    d.return_if(
        ((flags & STYLIZED_FX_CREASE_INK).eq(UInt32(0)))
        | strength.le(Float32(0.001))
        | px.ge(w)
        | py.ge(h)
    )

    var m = d.raw_module()
    var depth_th = max_f(d.push_f32(4), Float32(0.005))
    var norm_th = max_f(d.push_f32(5), Float32(0.05))
    var thickness_f = clamp_f(d.push_f32(6), Float32(1.0), Float32(6.0))
    var step_px_raw = GpuU32(d.mod_addr, m[].saturate_uint((thickness_f + Float32(0.5)).id))
    var step_px = GpuU32(d.mod_addr, m[].select_u(step_px_raw.ne(UInt32(0)).id, step_px_raw.id, m[].uint(1)))
    var ink_rgb = d.vec3(d.push_f32(7), d.push_f32(8), d.push_f32(9))
    var use_vis_id = d.push_u32(10).ne(UInt32(0))
    var rw_raw = d.push_u32(11)
    var rh_raw = d.push_u32(12)
    var vis_w = GpuU32(d.mod_addr, m[].select_u(rw_raw.ne(UInt32(0)).id, rw_raw.id, w.id))
    var vis_h = GpuU32(d.mod_addr, m[].select_u(rh_raw.ne(UInt32(0)).id, rh_raw.id, h.id))

    var pix = py * w + px
    var c_off = pix * UInt32(8) + UInt32(AAA_POST_BLOOM_BASE)
    var center_rgb = b_post.load_vec3(c_off)
    var center_z = max_f(b_post.load_f32(c_off + UInt32(3)), Float32(0.05))
    var center_n = _reconstruct_normal_from_xy(
        b_post.load_f32(c_off + UInt32(6)),
        b_post.load_f32(c_off + UInt32(7)),
    )

    var x_l = _clamp_pixel_offset_dyn(px, w, step_px, True)
    var x_r = _clamp_pixel_offset_dyn(px, w, step_px, False)
    var y_u = _clamp_pixel_offset_dyn(py, h, step_px, True)
    var y_d = _clamp_pixel_offset_dyn(py, h, step_px, False)

    var o_l = (py * w + x_l) * UInt32(8) + UInt32(AAA_POST_BLOOM_BASE)
    var o_r = (py * w + x_r) * UInt32(8) + UInt32(AAA_POST_BLOOM_BASE)
    var o_u = (y_u * w + px) * UInt32(8) + UInt32(AAA_POST_BLOOM_BASE)
    var o_d = (y_d * w + px) * UInt32(8) + UInt32(AAA_POST_BLOOM_BASE)

    # 1. Depth discontinuity edge with smooth distance taper
    var zl = b_post.load_f32(o_l + UInt32(3))
    var zr = b_post.load_f32(o_r + UInt32(3))
    var zu = b_post.load_f32(o_u + UInt32(3))
    var zd = b_post.load_f32(o_d + UInt32(3))
    var dz_max = max_f(abs_f(zl - zr), abs_f(zu - zd)) / max_f(center_z, Float32(0.1))
    var dist_taper = clamp_f(Float32(1.0) - center_z * Float32(0.008), Float32(0.25), Float32(1.0))
    var depth_edge = smoothstep(depth_th, depth_th * Float32(2.5), dz_max) * dist_taper

    # 2. Surface normal crease edge
    var nl = _reconstruct_normal_from_xy(b_post.load_f32(o_l + UInt32(6)), b_post.load_f32(o_l + UInt32(7)))
    var nr = _reconstruct_normal_from_xy(b_post.load_f32(o_r + UInt32(6)), b_post.load_f32(o_r + UInt32(7)))
    var nu = _reconstruct_normal_from_xy(b_post.load_f32(o_u + UInt32(6)), b_post.load_f32(o_u + UInt32(7)))
    var nd = _reconstruct_normal_from_xy(b_post.load_f32(o_d + UInt32(6)), b_post.load_f32(o_d + UInt32(7)))
    var dn_lr = Float32(1.0) - clamp_f(dot(nl, nr), Float32(-1.0), Float32(1.0))
    var dn_ud = Float32(1.0) - clamp_f(dot(nu, nd), Float32(-1.0), Float32(1.0))
    var dn_c = Float32(1.0) - min_f(
        clamp_f(dot(center_n, nl), Float32(-1.0), Float32(1.0)),
        clamp_f(dot(center_n, nu), Float32(-1.0), Float32(1.0)),
    )
    var norm_edge = smoothstep(norm_th, norm_th * Float32(2.2), max_f(max_f(dn_lr, dn_ud), dn_c))

    # 3. VisBuffer Object-ID & Material-ID silhouette edge (TSR-safe render-res coordinate mapping)
    var id_edge_var = d.var_f32_const(0.0)
    d.if_then(use_vis_id)
    var vx_c = _map_output_to_vis_coord(px, w, vis_w)
    var vy_c = _map_output_to_vis_coord(py, h, vis_h)
    var vx_r = _map_output_to_vis_coord(x_r, w, vis_w)
    var vy_d = _map_output_to_vis_coord(y_d, h, vis_h)
    var vc = m[].texel_fetch_u2d(vis_pair, m[].uvec2(vx_c.id, vy_c.id), m[].uint(0))
    var vr = m[].texel_fetch_u2d(vis_pair, m[].uvec2(vx_r.id, vy_c.id), m[].uint(0))
    var vd = m[].texel_fetch_u2d(vis_pair, m[].uvec2(vx_c.id, vy_d.id), m[].uint(0))
    var obj_c = GpuU32(d.mod_addr, m[].shr(m[].extract_u(vc, 0), m[].uint(16)))
    var obj_r = GpuU32(d.mod_addr, m[].shr(m[].extract_u(vr, 0), m[].uint(16)))
    var obj_d = GpuU32(d.mod_addr, m[].shr(m[].extract_u(vd, 0), m[].uint(16)))
    var mat_c = GpuU32(d.mod_addr, m[].shr(m[].extract_u(vc, 1), m[].uint(16)))
    var mat_r = GpuU32(d.mod_addr, m[].shr(m[].extract_u(vr, 1), m[].uint(16)))
    var mat_d = GpuU32(d.mod_addr, m[].shr(m[].extract_u(vd, 1), m[].uint(16)))
    var obj_diff = obj_c.ne(obj_r) | obj_c.ne(obj_d)
    var mat_diff = mat_c.ne(mat_r) | mat_c.ne(mat_d)
    var id_e = select_f(obj_diff, d.f32(1.0), select_f(mat_diff, d.f32(0.65), d.f32(0.0)))
    id_edge_var.set(id_e * dist_taper)
    d.end_if()

    var edge = clamp_f(max_f(max_f(depth_edge, norm_edge), id_edge_var.get()) * strength, Float32(0.0), Float32(1.0))
    var final_rgb = mix_vec3(center_rgb, ink_rgb, edge)
    b_hdr.store_vec3(b_hdr.base_word(pix), final_rgb)
    return d.finish()


def stylized_kuwahara_painterly_shader() -> List[UInt32]:
    """Opt-in Anisotropic Kuwahara Painterly Filter in Linear HDR Space with Depth-Aware Clamping.
    Early-outs untouched when `(Push[2] & STYLIZED_FX_KUWAHARA) == 0` so default renders are bit-exact!
    Push[0]=w, Push[1]=h, Push[2]=flags, Push[3]=strength (0..1), Push[4]=radius_px (1..4),
    Push[5]=anisotropy (0..1), Push[6]=sharpness (2..16)."""
    var d = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_hdr = d.buffer[8](BIND_AAA_HDR_OUT)
    var b_post = d.buffer[1](BIND_AAA_POST_SCRATCH)

    var px = d.global_id_x()
    var py = d.global_id_y()
    var w = d.push_u32(0)
    var h = d.push_u32(1)
    var flags = d.push_u32(2)
    var strength = clamp_f(d.push_f32(3), Float32(0.0), Float32(1.0))
    d.return_if(
        ((flags & STYLIZED_FX_KUWAHARA).eq(UInt32(0)))
        | strength.le(Float32(0.001))
        | px.ge(w)
        | py.ge(h)
    )

    var radius = clamp_f(d.push_f32(4), Float32(1.0), Float32(4.0))
    var aniso_scale = clamp_f(d.push_f32(5), Float32(0.0), Float32(1.0))
    var sharpness = clamp_f(d.push_f32(6), Float32(1.0), Float32(16.0))

    var pix = py * w + px
    var c_off = pix * UInt32(8) + UInt32(AAA_POST_BLOOM_BASE)
    var center_rgb = b_post.load_vec3(c_off)
    var center_z = max_f(b_post.load_f32(c_off + UInt32(3)), Float32(0.05))
    var luma_w = d.vec3_const(0.2126, 0.7152, 0.0722)

    # 1. Local 3x3 Sobel luminance structure tensor `(gx, gy)` -> orientation angle & anisotropy
    var xl = _clamp_pixel_offset(px, w, -1)
    var xr = _clamp_pixel_offset(px, w, 1)
    var yu = _clamp_pixel_offset(py, h, -1)
    var yd = _clamp_pixel_offset(py, h, 1)
    var l_tl = dot(b_post.load_vec3((yu * w + xl) * UInt32(8) + UInt32(AAA_POST_BLOOM_BASE)), luma_w)
    var l_tc = dot(b_post.load_vec3((yu * w + px) * UInt32(8) + UInt32(AAA_POST_BLOOM_BASE)), luma_w)
    var l_tr = dot(b_post.load_vec3((yu * w + xr) * UInt32(8) + UInt32(AAA_POST_BLOOM_BASE)), luma_w)
    var l_ml = dot(b_post.load_vec3((py * w + xl) * UInt32(8) + UInt32(AAA_POST_BLOOM_BASE)), luma_w)
    var l_mr = dot(b_post.load_vec3((py * w + xr) * UInt32(8) + UInt32(AAA_POST_BLOOM_BASE)), luma_w)
    var l_bl = dot(b_post.load_vec3((yd * w + xl) * UInt32(8) + UInt32(AAA_POST_BLOOM_BASE)), luma_w)
    var l_bc = dot(b_post.load_vec3((yd * w + px) * UInt32(8) + UInt32(AAA_POST_BLOOM_BASE)), luma_w)
    var l_br = dot(b_post.load_vec3((yd * w + xr) * UInt32(8) + UInt32(AAA_POST_BLOOM_BASE)), luma_w)

    var gx = (l_tr + Float32(2.0) * l_mr + l_br) - (l_tl + Float32(2.0) * l_ml + l_bl)
    var gy = (l_bl + Float32(2.0) * l_bc + l_br) - (l_tl + Float32(2.0) * l_tc + l_tr)
    var jxx = gx * gx
    var jyy = gy * gy
    var jxy = gx * gy
    var trace = jxx + jyy
    var diff = jxx - jyy
    var disc = sqrt_f(max_f(diff * diff + Float32(4.0) * jxy * jxy, Float32(1e-8)))
    var l1 = (trace + disc) * Float32(0.5)
    var l2 = max_f((trace - disc) * Float32(0.5), Float32(0.0))
    var aniso = clamp_f((l1 - l2) / max_f(l1 + l2, Float32(1e-5)), Float32(0.0), Float32(1.0)) * aniso_scale
    var phi = Float32(0.5) * atan2_f(Float32(2.0) * jxy, diff + Float32(1e-6))
    var c_phi = cos_f(phi)
    var s_phi = sin_f(phi)

    var maj_r = radius * (Float32(1.0) + aniso * Float32(0.65))
    var min_r = radius / (Float32(1.0) + aniso * Float32(0.65))
    var fw_m1 = max_f(w.to_f32() - Float32(1.0), Float32(0.0))
    var fh_m1 = max_f(h.to_f32() - Float32(1.0), Float32(0.0))
    var fpx = px.to_f32()
    var fpy = py.to_f32()

    # 2. Evaluate 4 oriented elliptical quadrants with depth-aware clamping & smooth generalized Kuwahara blend
    var out_num = d.var_vec3(d.vec3_const(0.0, 0.0, 0.0))
    var out_den = d.var_f32_const(0.0)

    for q in range(4):
        var sx_sign = Float32(-1.0) if (q == 0 or q == 2) else Float32(1.0)
        var sy_sign = Float32(-1.0) if (q == 0 or q == 1) else Float32(1.0)
        var q_sum = d.var_vec3(center_rgb)
        var q_sq = d.var_f32(dot(center_rgb, center_rgb))
        var q_cnt = d.var_f32_const(1.0)

        for iy in range(1, 3):
            for ix in range(1, 3):
                var u_loc = Float32(ix) * Float32(0.5) * sx_sign * maj_r
                var v_loc = Float32(iy) * Float32(0.5) * sy_sign * min_r
                var ox = c_phi * u_loc - s_phi * v_loc
                var oy = s_phi * u_loc + c_phi * v_loc
                var tx_u = min_u(w - UInt32(1), clamp_f(fpx + ox + Float32(0.5), d.f32(0.0), fw_m1).saturate_u32())
                var ty_u = min_u(h - UInt32(1), clamp_f(fpy + oy + Float32(0.5), d.f32(0.0), fh_m1).saturate_u32())
                var t_off = (ty_u * w + tx_u) * UInt32(8) + UInt32(AAA_POST_BLOOM_BASE)
                var t_z = max_f(b_post.load_f32(t_off + UInt32(3)), Float32(0.05))
                var rel_dz = abs_f(t_z - center_z) / max_f(center_z, Float32(0.1))
                var w_tap = select_f(rel_dz.lt(Float32(0.14)), d.f32(1.0), d.f32(0.0))
                var t_rgb = b_post.load_vec3(t_off)
                q_sum.set(q_sum.get() + t_rgb * w_tap)
                q_sq.set(q_sq.get() + dot(t_rgb, t_rgb) * w_tap)
                q_cnt.set(q_cnt.get() + w_tap)

        var inv_cnt = Float32(1.0) / max_f(q_cnt.get(), Float32(1.0))
        var mu = q_sum.get() * inv_cnt
        var var_k = max_f(q_sq.get() * inv_cnt - dot(mu, mu), Float32(0.0))
        var w_k = Float32(1.0) / (Float32(1.0) + sharpness * var_k)
        out_num.set(out_num.get() + mu * w_k)
        out_den.set(out_den.get() + w_k)

    var kuw_rgb = out_num.get() * (Float32(1.0) / max_f(out_den.get(), Float32(1e-4)))
    b_hdr.store_vec3(b_hdr.base_word(pix), mix_vec3(center_rgb, kuw_rgb, strength))
    return d.finish()


def stylized_hatch_halftone_shader() -> List[UInt32]:
    """Opt-in Screen-Space Cross-Hatching & Rotated Ben-Day Halftone Lookdev Pass.
    Early-outs untouched when `(Push[2] & (STYLIZED_FX_CROSS_HATCH | STYLIZED_FX_HALFTONE)) == 0`!
    Push[0]=w, Push[1]=h, Push[2]=flags, Push[3]=hatch_strength (0..1), Push[4]=hatch_density,
    Push[5]=halftone_strength (0..1), Push[6]=halftone_dot_scale, Push[7..9]=paper_tint_rgb."""
    var d = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_hdr = d.buffer[8](BIND_AAA_HDR_OUT)
    var b_post = d.buffer[1](BIND_AAA_POST_SCRATCH)

    var px = d.global_id_x()
    var py = d.global_id_y()
    var w = d.push_u32(0)
    var h = d.push_u32(1)
    var flags = d.push_u32(2)
    var mask = STYLIZED_FX_CROSS_HATCH | STYLIZED_FX_HALFTONE
    d.return_if(((flags & mask).eq(UInt32(0))) | px.ge(w) | py.ge(h))

    var hatch_str = clamp_f(d.push_f32(3), Float32(0.0), Float32(1.0))
    var hatch_dens = clamp_f(d.push_f32(4), Float32(0.15), Float32(2.0))
    var half_str = clamp_f(d.push_f32(5), Float32(0.0), Float32(1.0))
    var dot_scale = max_f(d.push_f32(6), Float32(2.0))
    var paper_tint = d.vec3(
        max_f(d.push_f32(7), Float32(0.5)),
        max_f(d.push_f32(8), Float32(0.5)),
        max_f(d.push_f32(9), Float32(0.5)),
    )

    var pix = py * w + px
    var c_off = pix * UInt32(8) + UInt32(AAA_POST_BLOOM_BASE)
    var base_rgb = b_post.load_vec3(c_off)
    var luma_raw = dot(base_rgb, d.vec3_const(0.2126, 0.7152, 0.0722))
    # Reinhard display-like luminance [0..1] for tonal hatching / halftone dot sizing
    var tone = luma_raw / (Float32(1.0) + max_f(luma_raw, Float32(0.0)))

    var fpx = px.to_f32()
    var fpy = py.to_f32()
    var shade_var = d.var_f32_const(1.0)

    # 1. 4-tier luminance-driven cross-hatching (+45 deg, -45 deg, horizontal, vertical)
    d.if_then(((flags & STYLIZED_FX_CROSS_HATCH).ne(UInt32(0))) & hatch_str.gt(Float32(0.001)))
    var freq = hatch_dens * Float32(0.85)
    var l0 = abs_f(sin_f((fpx + fpy) * freq))
    var l1 = abs_f(sin_f((fpx - fpy) * freq))
    var l2 = abs_f(sin_f(fpy * freq * Float32(1.15)))
    var l3 = abs_f(sin_f(fpx * freq * Float32(1.15)))

    var m0 = smoothstep(Float32(0.62), Float32(0.38), tone) * smoothstep(Float32(0.26), Float32(0.12), l0)
    var m1 = smoothstep(Float32(0.46), Float32(0.24), tone) * smoothstep(Float32(0.26), Float32(0.12), l1)
    var m2 = smoothstep(Float32(0.30), Float32(0.12), tone) * smoothstep(Float32(0.24), Float32(0.10), l2)
    var m3 = smoothstep(Float32(0.18), Float32(0.05), tone) * smoothstep(Float32(0.24), Float32(0.10), l3)
    var ink_cov = clamp_f(max_f(max_f(m0, m1), max_f(m2, m3)), Float32(0.0), Float32(1.0))
    shade_var.set(shade_var.get() * (Float32(1.0) - ink_cov * hatch_str * Float32(0.85)))
    d.end_if()

    # 2. Rotated 22.5-degree Ben-Day halftone dot screen
    d.if_then(((flags & STYLIZED_FX_HALFTONE).ne(UInt32(0))) & half_str.gt(Float32(0.001)))
    var rx = (fpx * Float32(0.9238795) - fpy * Float32(0.3826834)) / dot_scale
    var ry = (fpx * Float32(0.3826834) + fpy * Float32(0.9238795)) / dot_scale
    var cx = fract_f(rx) - Float32(0.5)
    var cy = fract_f(ry) - Float32(0.5)
    var dist = sqrt_f(max_f(cx * cx + cy * cy, Float32(1e-7)))
    var dot_r = clamp_f((Float32(1.0) - tone) * Float32(0.52), Float32(0.04), Float32(0.48))
    var dot_hit = smoothstep(dot_r + Float32(0.06), dot_r - Float32(0.06), dist)
    shade_var.set(shade_var.get() * mix(d.f32(1.0), Float32(0.28) + Float32(0.72) * (Float32(1.0) - dot_hit), half_str))
    d.end_if()

    var out_rgb = base_rgb * paper_tint * shade_var.get()
    b_hdr.store_vec3(b_hdr.base_word(pix), out_rgb)
    return d.finish()


# ============================================================================
# Stylized Lookdev 2.0: Zero-Swimming Triplanar Object-Anchored Hatching & `.flook`
# ============================================================================


@always_inline
def _smoothstep_f32(e0: Float32, e1: Float32, x: Float32) -> Float32:
    var t = max(Float32(0.0), min(Float32(1.0), (x - e0) / (e1 - e0)))
    return t * t * (Float32(3.0) - Float32(2.0) * t)


def eval_triplanar_object_hatch_cpu(
    world_pos: Vec3,
    world_normal: Vec3,
    luma_linear: Float32,
    hatch_scale: Float32 = 14.0,
) -> Float32:
    """View-invariant triplanar world/object-anchored 3-tier cross-hatching (zero shower-door swimming).

    Returns ink coverage in `[0..1]`; depends strictly on 3D surface position, surface normal, and tone,
    NOT on screen pixel coordinates `(px, py)`.
    """
    var n = world_normal.normalized()
    var ax = abs(n.x) * abs(n.x) * abs(n.x) * abs(n.x)
    var ay = abs(n.y) * abs(n.y) * abs(n.y) * abs(n.y)
    var az = abs(n.z) * abs(n.z) * abs(n.z) * abs(n.z)
    var inv_w = Float32(1.0) / max(Float32(1.0e-5), ax + ay + az)
    var wx = ax * inv_w
    var wy = ay * inv_w
    var wz = az * inv_w

    var tone = max(Float32(0.0), luma_linear) / (Float32(1.0) + max(Float32(0.0), luma_linear))
    var sc = max(Float32(1.0), hatch_scale)

    def _plane_hatch(u: Float32, v: Float32, t: Float32, f: Float32) -> Float32:
        var l0 = abs(sin((u + v) * f))
        var l1 = abs(sin((u - v) * f))
        var l2 = abs(sin(v * f * Float32(1.25)))
        var m0 = _smoothstep_f32(Float32(0.65), Float32(0.35), t) * _smoothstep_f32(Float32(0.28), Float32(0.10), l0)
        var m1 = _smoothstep_f32(Float32(0.45), Float32(0.20), t) * _smoothstep_f32(Float32(0.26), Float32(0.10), l1)
        var m2 = _smoothstep_f32(Float32(0.26), Float32(0.08), t) * _smoothstep_f32(Float32(0.24), Float32(0.08), l2)
        return max(m0, max(m1, m2))

    var h_yz = _plane_hatch(world_pos.z, world_pos.y, tone, sc)
    var h_xz = _plane_hatch(world_pos.x, world_pos.z, tone, sc)
    var h_xy = _plane_hatch(world_pos.x, world_pos.y, tone, sc)
    return max(Float32(0.0), min(Float32(1.0), wx * h_yz + wy * h_xz + wz * h_xy))


def stylized_object_anchored_hatch_shader() -> List[UInt32]:
    """Stylized Lookdev 2.0: Zero-Swimming Triplanar World/Object-Anchored Hatching & Chromatic Shadow Pass.

    Reconstructs 3D world position from `BIND_AAA_GLOBALS` + linear depth and evaluates normal-weighted
    triplanar Tonal Art Map strokes so hatching stays anchored to 3D forms during camera orbits.
    Early-outs untouched when `(Push[2] & (STYLIZED_FX_OBJECT_ANCHORED_HATCH | STYLIZED_FX_CHROMATIC_SHADOW)) == 0`.
    Push[0]=w, Push[1]=h, Push[2]=flags, Push[3]=hatch_strength, Push[4]=triplanar_scale,
    Push[5..7]=shadow_tint_rgb, Push[8]=shadow_tint_strength, Push[9..11]=ink_rgb.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var flags = s.push_word(2)
    var active_mask = s.uint(STYLIZED_FX_OBJECT_ANCHORED_HATCH | STYLIZED_FX_CHROMATIC_SHADOW)
    s.return_if(
        s.logical_or(
            s.ieq(s.bit_and(flags, active_mask), s.uint(0)),
            s.logical_or(s.uge(px, w_u), s.uge(py, h_u)),
        )
    )

    var hatch_str = s.nclamp(s.push_float(3), s.float(0.0), s.float(1.0))
    var hatch_sc = s.nmax(s.float(1.0), s.push_float(4))
    var sh_r = s.push_float(5)
    var sh_g = s.push_float(6)
    var sh_b = s.push_float(7)
    var sh_str = s.nclamp(s.push_float(8), s.float(0.0), s.float(1.0))
    var ink_r = s.push_float(9)
    var ink_g = s.push_float(10)
    var ink_b = s.push_float(11)
    var rim_r = s.push_float(12)
    var rim_g = s.push_float(13)
    var rim_b = s.push_float(14)
    var rim_str = s.nclamp(s.push_float(15), s.float(0.0), s.float(1.0))

    var pix = s.iadd(s.imul(py, w_u), px)
    var src_off = s.iadd(s.imul(pix, s.uint(8)), s.uint(UInt32(AAA_POST_BLOOM_BASE)))
    var cr = s.load_float(b_post, src_off)
    var cg = s.load_float(b_post, s.iadd(src_off, s.uint(1)))
    var cb = s.load_float(b_post, s.iadd(src_off, s.uint(2)))
    var cz = s.load_float(b_post, s.iadd(src_off, s.uint(3)))
    var out_r = s.fvar(cr)
    var out_g = s.fvar(cg)
    var out_b = s.fvar(cb)

    s.begin_if(s.flt(cz, s.float(1e5)))
    var oct_x = s.load_float(b_post, s.iadd(src_off, s.uint(6)))
    var oct_y = s.load_float(b_post, s.iadd(src_off, s.uint(7)))
    var n_dec = emit_oct_decode_normal_spv(s, oct_x, oct_y)
    var nx = n_dec[0]
    var ny = n_dec[1]
    var nz = n_dec[2]

    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)
    var ndc_x = s.fsub(s.fmul(s.fdiv(s.fadd(s.float_from_uint(px), s.float(0.5)), fw), s.float(2.0)), s.float(1.0))
    var ndc_y = s.fsub(s.float(1.0), s.fmul(s.fdiv(s.fadd(s.float_from_uint(py), s.float(0.5)), fh), s.float(2.0)))
    var ray = emit_camera_ray(s, b_globals, ndc_x, ndc_y)
    var fwd_x = s.load_float(b_globals, s.uint(36))
    var fwd_y = s.load_float(b_globals, s.uint(37))
    var fwd_z = s.load_float(b_globals, s.uint(38))
    var cos_fwd = s.nmax(s.float(0.05), emit_vec3_dot(s, ray.direction[0], ray.direction[1], ray.direction[2], fwd_x, fwd_y, fwd_z))
    var t_hit = s.fdiv(cz, cos_fwd)
    var wx_p = s.fma(ray.direction[0], t_hit, ray.origin[0])
    var wy_p = s.fma(ray.direction[1], t_hit, ray.origin[1])
    var wz_p = s.fma(ray.direction[2], t_hit, ray.origin[2])

    var luma = s.nmax(s.float(0.0), s.fma(cr, s.float(0.2126), s.fma(cg, s.float(0.7152), s.fmul(cb, s.float(0.0722)))))
    var tone = s.fdiv(luma, s.fadd(s.float(1.0), luma))

    # 1. Chromatic shadow ramp (cool violet/teal shadow tinting without muddying highlights)
    s.begin_if(s.logical_and(s.ine(s.bit_and(flags, s.uint(STYLIZED_FX_CHROMATIC_SHADOW)), s.uint(0)), s.fgt(sh_str, s.float(0.001))))
    var sh_w = s.fmul(s.nclamp(s.fsub(s.float(1.0), s.fmul(tone, s.float(2.2))), s.float(0.0), s.float(1.0)), sh_str)
    s.store(out_r, s.fma(s.fsub(s.fmul(s.load_f(out_r), sh_r), s.load_f(out_r)), sh_w, s.load_f(out_r)))
    s.store(out_g, s.fma(s.fsub(s.fmul(s.load_f(out_g), sh_g), s.load_f(out_g)), sh_w, s.load_f(out_g)))
    s.store(out_b, s.fma(s.fsub(s.fmul(s.load_f(out_b), sh_b), s.load_f(out_b)), sh_w, s.load_f(out_b)))
    s.end_if()

    # 2. Zero-swimming world/object-anchored triplanar hatching
    s.begin_if(s.logical_and(s.ine(s.bit_and(flags, s.uint(STYLIZED_FX_OBJECT_ANCHORED_HATCH)), s.uint(0)), s.fgt(hatch_str, s.float(0.001))))
    var ax2 = s.fmul(nx, nx); var ax4 = s.fmul(ax2, ax2)
    var ay2 = s.fmul(ny, ny); var ay4 = s.fmul(ay2, ay2)
    var az2 = s.fmul(nz, nz); var az4 = s.fmul(az2, az2)
    var inv_tw = s.fdiv(s.float(1.0), s.nmax(s.float(1e-5), s.fadd(ax4, s.fadd(ay4, az4))))
    var tx_w = s.fmul(ax4, inv_tw)
    var ty_w = s.fmul(ay4, inv_tw)
    var tz_w = s.fmul(az4, inv_tw)

    var s_yz = s.fabs(s.fsin(s.fmul(s.fadd(wz_p, wy_p), hatch_sc)))
    var s_xz = s.fabs(s.fsin(s.fmul(s.fadd(wx_p, wz_p), hatch_sc)))
    var s_xy = s.fabs(s.fsin(s.fmul(s.fadd(wx_p, wy_p), hatch_sc)))
    var c_yz = s.fabs(s.fsin(s.fmul(s.fsub(wz_p, wy_p), hatch_sc)))
    var c_xz = s.fabs(s.fsin(s.fmul(s.fsub(wx_p, wz_p), hatch_sc)))
    var c_xy = s.fabs(s.fsin(s.fmul(s.fsub(wx_p, wy_p), hatch_sc)))

    var line0 = s.fma(tx_w, s_yz, s.fma(ty_w, s_xz, s.fmul(tz_w, s_xy)))
    var line1 = s.fma(tx_w, c_yz, s.fma(ty_w, c_xz, s.fmul(tz_w, c_xy)))
    var dark0 = s.nclamp(s.fmul(s.fsub(s.float(0.62), tone), s.float(3.0)), s.float(0.0), s.float(1.0))
    var dark1 = s.nclamp(s.fmul(s.fsub(s.float(0.38), tone), s.float(3.5)), s.float(0.0), s.float(1.0))
    var stroke0 = s.fmul(dark0, s.nclamp(s.fmul(s.fsub(s.float(0.28), line0), s.float(5.5)), s.float(0.0), s.float(1.0)))
    var stroke1 = s.fmul(dark1, s.nclamp(s.fmul(s.fsub(s.float(0.26), line1), s.float(5.5)), s.float(0.0), s.float(1.0)))
    var cov = s.fmul(s.nmax(stroke0, stroke1), hatch_str)
    s.store(out_r, s.fma(s.fsub(ink_r, s.load_f(out_r)), cov, s.load_f(out_r)))
    s.store(out_g, s.fma(s.fsub(ink_g, s.load_f(out_g)), cov, s.load_f(out_g)))
    s.store(out_b, s.fma(s.fsub(ink_b, s.load_f(out_b)), cov, s.load_f(out_b)))
    s.end_if()

    # 3. Optional stylized Fresnel rim tint (from `.flook` `rim_tint`)
    s.begin_if(s.fgt(rim_str, s.float(0.001)))
    var ndv = s.nclamp(emit_vec3_dot(s, nx, ny, nz, s.fneg(ray.direction[0]), s.fneg(ray.direction[1]), s.fneg(ray.direction[2])), s.float(0.0), s.float(1.0))
    var om_r = s.fsub(s.float(1.0), ndv)
    var rim_w = s.fmul(s.fmul(s.fmul(om_r, om_r), om_r), rim_str)
    s.store(out_r, s.fma(rim_r, rim_w, s.load_f(out_r)))
    s.store(out_g, s.fma(rim_g, rim_w, s.load_f(out_g)))
    s.store(out_b, s.fma(rim_b, rim_w, s.load_f(out_b)))
    s.end_if()
    s.end_if()

    var dst_base = s.imul(pix, s.uint(8))
    s.store_float(b_hdr, dst_base, s.load_f(out_r))
    s.store_float(b_hdr, s.iadd(dst_base, s.uint(1)), s.load_f(out_g))
    s.store_float(b_hdr, s.iadd(dst_base, s.uint(2)), s.load_f(out_b))
    return s.finish()


struct FlookLookdevProfile(Copyable, Movable):
    """Portable `<4 KB` `.flook` Stylized Lookdev 2.0 Profile (Native Vulkan + WebGPU/WebGL2 parity)."""

    var version: Int
    var name: String
    var tonemapper: String
    var exposure_bias: Float32
    var config: StylizedLookdevConfig
    var object_hatch_scale: Float32
    var shadow_tint: Vec3
    var shadow_tint_strength: Float32
    var rim_tint: Vec3
    var selective_kuwahara_mask: UInt32
    var lut_cube_path: String

    def __init__(out self, name: String = "default"):
        self.version = FLOOK_SCHEMA_VERSION
        self.name = name
        self.tonemapper = String("agx")
        self.exposure_bias = Float32(0.0)
        self.config = StylizedLookdevConfig()
        self.object_hatch_scale = Float32(14.0)
        self.shadow_tint = Vec3(0.68, 0.62, 0.92)
        self.shadow_tint_strength = Float32(0.0)
        self.rim_tint = Vec3(1.0, 0.94, 0.84)
        self.selective_kuwahara_mask = UInt32(0xFFFFFFFF)
        self.lut_cube_path = String("")

    @staticmethod
    def preset_spiderverse_halftone() -> Self:
        var p = Self("spiderverse_halftone")
        p.tonemapper = String("agx")
        p.config = StylizedLookdevConfig.preset_comic_halftone()
        p.config.enable(STYLIZED_FX_OBJECT_ANCHORED_HATCH | STYLIZED_FX_CHROMATIC_SHADOW)
        p.object_hatch_scale = Float32(16.0)
        p.shadow_tint = Vec3(0.58, 0.45, 0.88)
        p.shadow_tint_strength = Float32(0.45)
        p.rim_tint = Vec3(1.0, 0.55, 0.78)
        return p^

    @staticmethod
    def preset_arcane_painterly() -> Self:
        var p = Self("arcane_painterly")
        p.tonemapper = String("aces")
        p.config = StylizedLookdevConfig.preset_ghibli_watercolor()
        p.config.enable(STYLIZED_FX_OBJECT_ANCHORED_HATCH | STYLIZED_FX_CHROMATIC_SHADOW)
        p.object_hatch_scale = Float32(11.0)
        p.shadow_tint = Vec3(0.48, 0.62, 0.86)
        p.shadow_tint_strength = Float32(0.55)
        p.selective_kuwahara_mask = UInt32(0xFFFF00FF)
        return p^

    def to_flook_json(self) -> String:
        """Serialize into a portable `<4 KB` `.flook` JSON lookdev document."""
        var c = self.config.copy()
        return (
            "{\"format\":\"flook\",\"version\":" + String(self.version)
            + ",\"name\":\"" + self.name
            + "\",\"tonemapper\":\"" + self.tonemapper
            + "\",\"exposure_bias\":" + String(Float64(self.exposure_bias))
            + ",\"flags\":" + String(Int(c.flags))
            + ",\"ink_color\":[" + String(Float64(c.ink_color.x)) + "," + String(Float64(c.ink_color.y)) + "," + String(Float64(c.ink_color.z)) + "]"
            + ",\"ink_thickness_px\":" + String(Float64(c.ink_thickness_px))
            + ",\"ink_depth_thresh\":" + String(Float64(c.ink_depth_thresh))
            + ",\"ink_normal_thresh\":" + String(Float64(c.ink_normal_thresh))
            + ",\"ink_strength\":" + String(Float64(c.ink_strength))
            + ",\"ink_use_visbuffer_id\":" + ("true" if c.ink_use_visbuffer_id else "false")
            + ",\"kuwahara_radius_px\":" + String(c.kuwahara_radius_px)
            + ",\"kuwahara_anisotropy\":" + String(Float64(c.kuwahara_anisotropy))
            + ",\"kuwahara_sharpness\":" + String(Float64(c.kuwahara_sharpness))
            + ",\"kuwahara_strength\":" + String(Float64(c.kuwahara_strength))
            + ",\"hatch_density\":" + String(Float64(c.hatch_density))
            + ",\"hatch_strength\":" + String(Float64(c.hatch_strength))
            + ",\"halftone_dot_scale\":" + String(Float64(c.halftone_dot_scale))
            + ",\"halftone_strength\":" + String(Float64(c.halftone_strength))
            + ",\"paper_tint\":[" + String(Float64(c.paper_tint.x)) + "," + String(Float64(c.paper_tint.y)) + "," + String(Float64(c.paper_tint.z)) + "]"
            + ",\"lut_preset\":\"" + c.lut_preset
            + "\",\"lut_intensity\":" + String(Float64(c.lut_intensity))
            + ",\"lut_cube_path\":\"" + self.lut_cube_path
            + "\",\"object_hatch_scale\":" + String(Float64(self.object_hatch_scale))
            + ",\"shadow_tint\":[" + String(Float64(self.shadow_tint.x)) + "," + String(Float64(self.shadow_tint.y)) + "," + String(Float64(self.shadow_tint.z)) + "]"
            + ",\"shadow_tint_strength\":" + String(Float64(self.shadow_tint_strength))
            + ",\"rim_tint\":[" + String(Float64(self.rim_tint.x)) + "," + String(Float64(self.rim_tint.y)) + "," + String(Float64(self.rim_tint.z)) + "]"
            + ",\"selective_kuwahara_mask\":" + String(Int(self.selective_kuwahara_mask))
            + "}"
        )

    @staticmethod
    def from_flook_json(text: String) raises -> FlookLookdevProfile:
        """Parse a portable `.flook` JSON string into a `FlookLookdevProfile`."""
        var raw = text.as_bytes()
        var buf = List[UInt8](capacity=len(raw))
        for i in range(len(raw)):
            buf.append(raw[i])
        var doc = parse_json(buf)
        if not doc.valid or doc.root < 0:
            raise Error("FlookLookdevProfile.from_flook_json: invalid JSON")
        var fmt = doc.text(doc.object_get(doc.root, "format"), "")
        if fmt != "flook":
            raise Error("FlookLookdevProfile.from_flook_json: missing format='flook'")

        def _read_vec3(d: JsonDocument, parent: Int, key: String, fallback: Vec3) -> Vec3:
            var n = d.object_get(parent, key)
            if n < 0 or d.array_size(n) < 3:
                return fallback
            return Vec3(
                Float32(d.number(d.at(n, 0), Float64(fallback.x))),
                Float32(d.number(d.at(n, 1), Float64(fallback.y))),
                Float32(d.number(d.at(n, 2), Float64(fallback.z))),
            )

        var p = FlookLookdevProfile(doc.text(doc.object_get(doc.root, "name"), "unnamed"))
        p.version = doc.integer(doc.object_get(doc.root, "version"), FLOOK_SCHEMA_VERSION)
        p.tonemapper = doc.text(doc.object_get(doc.root, "tonemapper"), "agx")
        p.exposure_bias = Float32(doc.number(doc.object_get(doc.root, "exposure_bias"), 0.0))
        p.config.flags = UInt32(max(0, doc.integer(doc.object_get(doc.root, "flags"), 0)))
        p.config.ink_color = _read_vec3(doc, doc.root, "ink_color", p.config.ink_color)
        p.config.ink_thickness_px = Float32(doc.number(doc.object_get(doc.root, "ink_thickness_px"), 1.0))
        p.config.ink_depth_thresh = Float32(doc.number(doc.object_get(doc.root, "ink_depth_thresh"), 0.06))
        p.config.ink_normal_thresh = Float32(doc.number(doc.object_get(doc.root, "ink_normal_thresh"), 0.35))
        p.config.ink_strength = Float32(doc.number(doc.object_get(doc.root, "ink_strength"), 0.85))
        p.config.ink_use_visbuffer_id = doc.boolean(doc.object_get(doc.root, "ink_use_visbuffer_id"), True)
        p.config.kuwahara_radius_px = doc.integer(doc.object_get(doc.root, "kuwahara_radius_px"), 3)
        p.config.kuwahara_anisotropy = Float32(doc.number(doc.object_get(doc.root, "kuwahara_anisotropy"), 0.65))
        p.config.kuwahara_sharpness = Float32(doc.number(doc.object_get(doc.root, "kuwahara_sharpness"), 8.0))
        p.config.kuwahara_strength = Float32(doc.number(doc.object_get(doc.root, "kuwahara_strength"), 0.85))
        p.config.hatch_density = Float32(doc.number(doc.object_get(doc.root, "hatch_density"), 0.55))
        p.config.hatch_strength = Float32(doc.number(doc.object_get(doc.root, "hatch_strength"), 0.45))
        p.config.halftone_dot_scale = Float32(doc.number(doc.object_get(doc.root, "halftone_dot_scale"), 6.0))
        p.config.halftone_strength = Float32(doc.number(doc.object_get(doc.root, "halftone_strength"), 0.40))
        p.config.paper_tint = _read_vec3(doc, doc.root, "paper_tint", p.config.paper_tint)
        p.config.lut_preset = doc.text(doc.object_get(doc.root, "lut_preset"), "identity")
        p.config.lut_intensity = Float32(doc.number(doc.object_get(doc.root, "lut_intensity"), 0.0))
        p.lut_cube_path = doc.text(doc.object_get(doc.root, "lut_cube_path"), "")
        p.object_hatch_scale = Float32(doc.number(doc.object_get(doc.root, "object_hatch_scale"), 14.0))
        p.shadow_tint = _read_vec3(doc, doc.root, "shadow_tint", p.shadow_tint)
        p.shadow_tint_strength = Float32(doc.number(doc.object_get(doc.root, "shadow_tint_strength"), 0.0))
        p.rim_tint = _read_vec3(doc, doc.root, "rim_tint", p.rim_tint)
        p.selective_kuwahara_mask = UInt32(doc.integer(doc.object_get(doc.root, "selective_kuwahara_mask"), Int(0xFFFFFFFF)))
        return p^

    def save_flook(self, path: String) raises:
        var s = self.to_flook_json()
        var raw = s.as_bytes()
        var out = List[UInt8](capacity=len(raw))
        for i in range(len(raw)):
            out.append(raw[i])
        if not write_bytes(path, out):
            raise Error("FlookLookdevProfile.save_flook: failed to write " + path)

    @staticmethod
    def load_flook(path: String) raises -> FlookLookdevProfile:
        var raw = read_bytes(path)
        if len(raw) == 0:
            raise Error("FlookLookdevProfile.load_flook: empty or missing file " + path)
        return FlookLookdevProfile.from_flook_json(String(unsafe_from_utf8=raw))

    def to_web_uniform_json(self) -> String:
        """Emit compact flat uniform payload for WebGPU/WebGL2 `<flint-stage>` post-FX parity."""
        var c = self.config.copy()
        return (
            "{\"u_lookdev_flags\":" + String(Int(c.flags))
            + ",\"u_ink_params\":[" + String(Float64(c.ink_strength)) + "," + String(Float64(c.ink_thickness_px))
            + "," + String(Float64(c.ink_depth_thresh)) + "," + String(Float64(c.ink_normal_thresh)) + "]"
            + ",\"u_hatch_params\":[" + String(Float64(c.hatch_strength)) + "," + String(Float64(self.object_hatch_scale))
            + "," + String(Float64(c.halftone_strength)) + "," + String(Float64(c.halftone_dot_scale)) + "]"
            + ",\"u_shadow_tint\":[" + String(Float64(self.shadow_tint.x)) + "," + String(Float64(self.shadow_tint.y))
            + "," + String(Float64(self.shadow_tint.z)) + "," + String(Float64(self.shadow_tint_strength)) + "]"
            + ",\"u_lut_intensity\":" + String(Float64(c.lut_intensity))
            + ",\"tonemapper\":\"" + self.tonemapper + "\"}"
        )
