"""GPU image effects and camera views for the sketch renderer."""
from flint.core.math import Vec3
from flint.render.aaa_visbuffer import (
    AAA_BACKGROUND_WORD, AAA_INSTANCE_WORDS, AAA_MAX_BINDLESS, AAA_PUSH_WORDS, BIND_AAA_BINDLESS_TEX, BIND_AAA_CLUSTERS,
    BIND_AAA_ENV_CUBE, BIND_AAA_GLOBALS, BIND_AAA_HDR_OUT, BIND_AAA_HISTORY,
    BIND_AAA_INDICES, BIND_AAA_INSTANCES, BIND_AAA_MATERIALS, BIND_AAA_POST_SCRATCH,
    BIND_AAA_SURFCACHE, BIND_AAA_TLAS, BIND_AAA_VERTICES, BIND_AAA_VSM_TABLE,
    BIND_AAA_VSM_TEX, emit_mat4_mul_dir, emit_mat4_mul_point, emit_vec3_dot, emit_vec3_normalize,
)
from flint.render.aaa_raytracing import emit_rt_textured_hit_shade
from flint.render.aaa_post_tsr import AAA_POST_BLOOM_BASE
from flint.render.shader_dsl import GpuF32, GpuVec2, GpuVec3, ShaderDsl
from flint.render.aaa_bsdf import AAA_MATERIAL_WORDS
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
    var slot = s.bit_and(s.load_word(mats, s.iadd(mb, s.uint(23))), s.uint(255))
    var texel = [s.fvar(s.float(1)), s.fvar(s.float(1)), s.fvar(s.float(1))]
    var alpha = s.fvar(s.float(1))
    # The output attachment cannot also be sampled by its own monitor mesh.
    s.begin_if(s.logical_and(s.ine(slot, s.uint(255)), s.ine(slot, s.push_word(14))))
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
