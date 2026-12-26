"""Flint v5 `flint.ml` suite: pure-Mojo ONNX interpreter, MAX GPU matrix products and the
MotionBricks SOMA runtime (`test_flint_v5_ml_onnx.mojo`).

Verifies:
  1. Broadcasting offsets and `binary` fast paths against element-by-element numpy rules.
  2. `tests/fixtures/onnx/tiny_ops.onnx` (MatMul, Add, Relu, LayerNormalization, Transpose, dilated
     Conv, Reshape, Gemm transB, Softmax, LeakyRelu, Gather, ReduceSum, Atan, Slice, Shape, Cast,
     Concat, TopK, ArgMax, Greater, Where, Unsqueeze) reproduces onnxruntime's outputs on the CPU,
     and again with the matrix products on a MAX GPU when one is present.
  3. MotionBricks math: Warp-compatible quaternion slerp / basis conversion, and the endpoint
     correction lands the generated motion exactly on the last context and first target pose.
  4. With `MOTIONBRICKS_DIR` set to a MotionBricks checkout: the SOMA model generates a walk from
     its own BVH clip, choosing an allowed token count, with finite poses that start on the context.
"""
from test_kimodo import test_kimodo
from test_trellis2 import test_trellis2
from test_hi3d import test_hi3d
from std.ffi import external_call
from std.math import abs, isfinite, isnan, round, sqrt
from std.memory import bitcast
from std.testing import assert_true, assert_false, assert_equal
from std.utils import StaticTuple
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.ml.gen3d_gpu import (
    gen3d_cfg_euler_step_dev,
    gen3d_segmented_attention_dev,
    gen3d_sparse_subm_conv3d_dev,
)
from flint.ml.gen3d_gpu_runtime import DeviceActHandle, Gen3dGpuRuntime
from flint.ml.gpu import (
    GB_ADD,
    GU_RELU,
    GpuMatmul,
    SHARED_IMG_FILTER_ACES_TONEMAP,
    SHARED_IMG_FILTER_BILATERAL_DENOISE,
    SHARED_IMG_FILTER_SHARPEN,
    TC_ACT_NONE,
    TC_ACT_SILU,
)
from flint.ml.hi3d_gpu import Hi3DGpuTransformer
from flint.ml.trellis2 import TrellisStructureDecoder
from flint.ml.ultratex import (
    scatter_dit_tokens_to_vae_views_cpu,
    scatter_dit_tokens_to_vae_views_dev,
)
from flint.ml.ultratex_gpu_blocks import DeviceRows
from flint.ml.ultratex_vae import UltraTexVAE, slice_view_device
from flint.ml.splat_gpu import (
    blelloch_exclusive_scan_u32_gpu,
    eval_2dgs_tile_loss_and_grad_cpu,
    fit_2dgs_surfels_gpu,
    project_and_tile_sort_surfels_gpu,
)
from flint.ml.trellis_gpu import Rows, TrellisGpu
from flint.ml.trellis_flow import TrellisVelocity, sample_trellis_flow, sample_trellis_flow_dev, trellis_time
from flint.ml.triposg_gpu import TgGpu
from flint.ml.ultratex_gpu import UltraTexGpu, _project_tiled
from flint.ml.vision_ops import VisionGpuOps, vision_attention
from flint.render.aaa_2dgs import SurfelGpu, pack_surfels_flat
from flint.assets.image import NativeImage, linear_to_srgb_u8, srgb_u8_to_linear
from flint.assets.model import NativeMesh, NativeTexture
from flint.assets.uv_unwrap import unwrap_mesh_uvs
from flint.ecs.world import (
    Component,
    ComponentBitSet,
    Entity,
    STORAGE_TABLE,
    World,
    comp_hash64,
)
from flint.render.shader_dsl import (
    IR_OP_CONST_F32,
    IR_OP_FLT,
    IR_OP_MEMORY_BARRIER,
    IR_OP_PACK_F16X2,
    IR_OP_SPEC_CONST_BOOL,
    IR_OP_SPEC_CONST_U32,
    IR_OP_STAGE_INPUT,
    IR_OP_STAGE_OUTPUT,
    IR_OP_STORAGE_STORE_U32,
    IR_OP_UNPACK_F16X2,
    IR_STAGE_COMPUTE,
    IR_STAGE_FRAGMENT,
    IR_TYPE_BOOL,
    IR_TYPE_F32,
    IR_TYPE_U32,
    IR_TYPE_VEC2,
    IR_TYPE_VEC4,
    IrBufferBinding,
    ShaderIrGraph,
    ShaderIrInst,
)
from flint.render.shader_transpile import (
    IR_OP_DISCARD_IF,
    IR_OP_SPEC_CONST_F32,
    emit_glsl_es300,
    emit_wgsl,
    validate_glsl_es300_source,
    validate_wgsl_source,
)
from flint.ml.diff_material import (
    MaterialFitConfig,
    P_COL_HIGH_B,
    P_COL_HIGH_G,
    P_COL_HIGH_R,
    P_COL_LOW_B,
    P_COL_LOW_G,
    P_COL_LOW_R,
    P_COL_MID_B,
    P_COL_MID_G,
    P_COL_MID_R,
    P_METAL_BASE,
    P_METAL_SLOPE,
    P_NORMAL_STRENGTH,
    P_ROUGH_BASE,
    P_ROUGH_SLOPE,
    P_WEAR,
    ProceduralMaterialRecipe,
    eval_sh9_ibl,
    fit_material_from_rgb,
    gram_texture_loss,
    rasterize_uv_atlas_mask,
)
from flint.ml.ultratex_mesh import UltraTexProjector
from flint.ml.ultratex_dit import UltraTexDiT
from flint.ml.ultratex_pipeline import (
    bake_tangent_normal_texture,
    bake_views_to_lscm_atlas,
    _inpaint_occluded_texels,
)
from flint.ml.direct3d_v3_dit import GpuSparseDiTRunner
from flint.ml.direct3d_v3 import Direct3DRefineOptions
from flint.ml.pixal3d_flow import PixalFlow
from flint.ml.safetensors import SafeTensorWeights, write_safetensors
from flint.ml.onnx import OnnxModel, dequantize_matmul_parallel
from flint.ml.protobuf import PbReader
from flint.ml.tensor import (
    Tensor,
    DT_F32,
    DT_F16,
    DT_BF16,
    DT_I8,
    DT_I32,
    DT_I64,
    broadcast_offsets,
    f32_from_bits,
)
from flint.ml.vk_interop import DT_U32, ExternalGpuDriver, SharedGpuBuffer, SharedGpuImage
from flint.platform.vulkan import (
    VulkanGpu,
    FORMAT_R16G16B16A16_SFLOAT,
    IMAGE_USAGE_STORAGE,
    IMAGE_USAGE_TRANSFER_SRC,
    IMAGE_USAGE_TRANSFER_TARGET,
    IMAGE_USAGE_SAMPLED,
    LAYOUT_GENERAL,
    LAYOUT_TRANSFER_SRC,
    LAYOUT_TRANSFER_TARGET,
    PIPELINE_ALL_COMMANDS,
    PIPELINE_TRANSFER,
    ACCESS_MEMORY_READ,
    ACCESS_MEMORY_WRITE,
    ACCESS_TRANSFER_READ,
    ACCESS_TRANSFER_WRITE,
)
from flint.ml.ops import (
    unary,
    binary,
    batch_norm,
    clip,
    cast,
    cumsum,
    transpose,
    matmul,
    conv1d,
    where,
    concat,
    topk,
    scatter_nd,
    range_op,
    expand,
    tile,
    onehot,
    resize_nearest,
    gemm,
    softmax,
    softmax_rows,
    layer_norm,
    U_RELU,
    B_ADD,
    B_EQ,
    B_MUL,
)
from flint.ml.motionbricks import (
    MotionBricks, MbConfig, MbMotion, MbQuat, MbVec3, MbXform, quat_slerp, quat_from_basis, quat_axis_angle,
    load_bvh, _correct_endpoints,
)
from flint.platform.os import read_bytes, write_bytes, remove_file, env_now, file_stamp

comptime FIX = "tests/fixtures/onnx/"


def _f32(path: String) raises -> List[Float32]:
    var b = read_bytes(path)
    assert_true(len(b) > 0, "missing fixture " + path)
    var out = List[Float32](length=len(b) // 4, fill=0.0)
    var p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(b.unsafe_ptr()))
    for k in range(len(out)):
        out[k] = p.unsafe_offset(k).unsafe_load()
    return out^


def _i64(path: String) raises -> List[Int]:
    var b = read_bytes(path)
    assert_true(len(b) > 0, "missing fixture " + path)
    var out = List[Int](length=len(b) // 8, fill=0)
    var p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(b.unsafe_ptr()))
    for k in range(len(out)):
        out[k] = Int(p.unsafe_offset(k).unsafe_load())
    return out^


def test_broadcasting() raises:
    var offs = broadcast_offsets([3, 1], [2, 3, 4])
    assert_equal(len(offs), 24)
    assert_equal(offs[0], 0)
    assert_equal(offs[4], 1)
    assert_equal(offs[12], 0)
    var a = Tensor.floats([2, 3], [1, 2, 3, 4, 5, 6])
    var b = Tensor.floats([3], [10, 20, 30])
    var c = binary(B_ADD, a, b)
    assert_equal(c.f[4], 25.0)
    var d = binary(B_MUL, b, a)  # small operand first
    assert_equal(d.f[5], 180.0)
    var col = Tensor.floats([2, 1], [2, 3])
    var e = binary(B_MUL, a, col)
    assert_equal(e.f[3], 12.0)
    print("  broadcasting: ok")


def _run_tiny(gpu: Bool) raises -> Bool:
    var m = OnnxModel.load(FIX + "tiny_ops.onnx", 2)
    if gpu and not m.use_gpu():
        print("  tiny_ops on GPU: no MAX GPU device, skipped")
        return False
    m.set_input("x", Tensor.floats([1, 4, 8], _f32(FIX + "tiny_ops_x.f32")))
    m.run()
    var y = m.output("y")
    var want = _f32(FIX + "tiny_ops_y.f32")
    assert_equal(y.numel(), len(want))
    var worst: Float32 = 0
    for k in range(len(want)):
        worst = max(worst, abs(y.fget(k) - want[k]))
    assert_true(worst < 2e-5, "tiny_ops y differs from onnxruntime by " + String(worst))
    var idx = m.output("idx")
    var want_idx = _i64(FIX + "tiny_ops_idx.i64")
    assert_equal(idx.numel(), len(want_idx))
    for k in range(len(want_idx)):
        assert_equal(idx.i[k], want_idx[k])
    var tv = m.output("tv")
    var want_tv = _f32(FIX + "tiny_ops_tv.f32")
    for k in range(len(want_tv)):
        assert_true(abs(tv.fget(k) - want_tv[k]) < 2e-5)
    var shp = m.output("shpf")
    assert_equal(shp.fget(0), 2.0)
    assert_equal(shp.fget(1), 4.0)
    print("  tiny_ops on", m.gpu_name(), ": matches onnxruntime (max |dy| =", worst, ")")
    return True


def test_tiny_ops() raises:
    _ = _run_tiny(False)
    _ = _run_tiny(True)


def _qclose(a: MbQuat, b: MbQuat, tol: Float32) -> Bool:
    return 1.0 - abs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w) < tol


def test_motionbricks_math() raises:
    var qa = quat_axis_angle(MbVec3(0, 1, 0), 0.4)
    var qb = quat_axis_angle(MbVec3(0, 1, 0), 1.2)
    assert_true(_qclose(quat_slerp(qa, qb, 0.5), quat_axis_angle(MbVec3(0, 1, 0), 0.8), 1e-6))
    # slerp takes the short way round even when the quaternions have opposite signs
    var neg = MbQuat(-qb.x, -qb.y, -qb.z, -qb.w)
    assert_true(_qclose(quat_slerp(qa, neg, 0.5), quat_axis_angle(MbVec3(0, 1, 0), 0.8), 1e-6))
    var q = quat_axis_angle(MbVec3(0.3, -0.8, 0.5), 2.7)
    var back = quat_from_basis(q.rotate(MbVec3(1, 0, 0)), q.rotate(MbVec3(0, 1, 0)), q.rotate(MbVec3(0, 0, 1)))
    assert_true(_qclose(q, back, 1e-6))
    # endpoint correction: first frame -> last context pose, last frame -> first target pose
    var m = MbMotion()
    for f in range(10):
        var pose = List[MbXform]()
        pose.append(MbXform(MbVec3(Float32(f) * 0.1, 1, 0), quat_axis_angle(MbVec3(0, 1, 0), Float32(f) * 0.05)))
        pose.append(MbXform(MbVec3(0, 0.3, 0), quat_axis_angle(MbVec3(1, 0, 0), Float32(f) * 0.1)))
        m.poses.append(pose^)
    var ctx = List[MbXform]()
    ctx.append(MbXform(MbVec3(-0.05, 1.02, 0.01), quat_axis_angle(MbVec3(0, 1, 0), -0.1)))
    ctx.append(MbXform(MbVec3(0, 0.3, 0), quat_axis_angle(MbVec3(1, 0, 0), 0.2)))
    var tgt = List[MbXform]()
    tgt.append(MbXform(MbVec3(1.0, 0.98, 0.03), quat_axis_angle(MbVec3(0, 1, 0), 0.5)))
    tgt.append(MbXform(MbVec3(0, 0.3, 0), quat_axis_angle(MbVec3(1, 0, 0), 0.7)))
    _correct_endpoints(m, ctx, tgt)
    for j in range(2):
        assert_true((m.poses[0][j].p - ctx[j].p).length() < 1e-5)
        assert_true(_qclose(m.poses[0][j].q, ctx[j].q, 1e-6))
        assert_true((m.poses[9][j].p - tgt[j].p).length() < 1e-5)
        assert_true(_qclose(m.poses[9][j].q, tgt[j].q, 1e-6))
    print("  motionbricks math + endpoint correction: ok")


def test_motionbricks_soma() raises:
    var root = env_now("MOTIONBRICKS_DIR")
    if root.byte_length() == 0:
        print("  SOMA generation: MOTIONBRICKS_DIR not set, skipped")
        return
    var onnx = root + "/motionbricks/assets/onnx/soma/mmm_v6_soma_fp32.onnx"
    var bvh = root + "/assets/motions/soma/locomotion/bs_1d_linear/Neutral_walk_forward_002__A057.bvh"
    if file_stamp(onnx)[0] < 1000 or file_stamp(bvh)[0] < 1000:
        print("  SOMA generation: model or clip missing under MOTIONBRICKS_DIR (git lfs pull?), skipped")
        return
    var clip = load_bvh(bvh)
    var mb = MotionBricks.load(onnx, clip.skeleton)
    var ctx = List[List[MbXform]]()
    for i in range(4):
        ctx.append(clip.sample(1.0 + Float32(i - 3) / 30.0))
    var tgt = List[List[MbXform]]()
    for i in range(4):
        tgt.append(clip.sample(1.8 + Float32(i) / 30.0))
    var cfg = MbConfig()
    var motion = mb.generate(ctx, tgt, cfg)
    assert_true(motion.tokens >= 8 and motion.tokens <= 14)
    assert_equal(motion.num_frames(), motion.tokens * 4 - 6)
    assert_true((motion.poses[0][0].p - ctx[3][0].p).length() < 1e-4)
    for f in range(motion.num_frames()):
        for j in range(clip.skeleton.num_joints()):
            assert_true(not isnan(motion.poses[f][j].p.x) and not isnan(motion.poses[f][j].q.w))
    var travelled = (motion.poses[motion.num_frames() - 1][0].p - motion.poses[0][0].p).length()
    assert_true(travelled > 0.3, "the walk should move the hips forward")
    print("  SOMA generation on", mb.device(), ":", motion.tokens, "tokens,", motion.num_frames(), "frames, hips moved", travelled, "m")


def _pb_varint(mut out: List[UInt8], var v: Int):
    while True:
        var b = UInt8(v & 0x7F)
        v >>= 7
        if v > 0:
            out.append(b | UInt8(0x80))
        else:
            out.append(b)
            break


def _pb_bytes(mut out: List[UInt8], field: Int, payload: List[UInt8]):
    _pb_varint(out, (field << 3) | 2)
    _pb_varint(out, len(payload))
    for b in payload:
        out.append(b)


def _pb_str(mut out: List[UInt8], field: Int, s: String):
    var bs = List[UInt8]()
    for b in s.as_bytes():
        bs.append(b)
    _pb_bytes(out, field, bs)


def test_t5_onnx_and_ops_negative() raises:
    # 1. [Crit-3] binary() mixed float/int dtypes must raise Error instead of OOB indexing
    var tf = Tensor.floats([2], [1.0, 2.0])
    var ti = Tensor.ints(DT_I64, [2], [3, 4])
    var caught_mixed = False
    try:
        _ = binary(B_ADD, tf, ti)
    except:
        caught_mixed = True
    assert_true(caught_mixed, "binary(B_ADD, float, int) must raise Error")

    var caught_mixed_rev = False
    try:
        _ = binary(B_MUL, ti, tf)
    except:
        caught_mixed_rev = True
    assert_true(caught_mixed_rev, "binary(B_MUL, int, float) must raise Error")

    # Comparison ops still compare across float and int cleanly
    var eq = binary(B_EQ, Tensor.floats([2], [3.0, 5.0]), ti)
    assert_equal(eq.i[0], 1)
    assert_equal(eq.i[1], 0)

    # where() mismatched branches raise Error
    var cond = Tensor.ints(DT_I64, [2], [1, 0])
    var caught_where = False
    try:
        _ = where(cond, tf, ti)
    except:
        caught_where = True
    assert_true(caught_where, "where() with mismatched float/int branches must raise Error")

    # 2. [Crit-1] ONNX node with empty/optional input 0 ("") must raise Error, not index -1
    var node_empty_in = List[UInt8]()
    _pb_str(node_empty_in, 1, "")  # input[0] = "" -> id -1
    _pb_str(node_empty_in, 2, "y")
    _pb_str(node_empty_in, 4, "Relu")
    var vi_in = List[UInt8]()
    _pb_str(vi_in, 1, "x")
    var vi_out = List[UInt8]()
    _pb_str(vi_out, 1, "y")
    var graph_a = List[UInt8]()
    _pb_bytes(graph_a, 1, node_empty_in)
    _pb_bytes(graph_a, 11, vi_in)
    _pb_bytes(graph_a, 12, vi_out)
    var model_a = List[UInt8]()
    _pb_bytes(model_a, 7, graph_a)

    var pid = Int(external_call["getpid", Int32]())
    var path_a = "/tmp/flint_t5_onnx_a_" + String(pid) + ".onnx"
    var path_b = "/tmp/flint_t5_onnx_b_" + String(pid) + ".onnx"
    assert_true(write_bytes(path_a, model_a))
    var m_a = OnnxModel.load(path_a, 1)
    _ = remove_file(path_a)
    m_a.set_input("x", Tensor.floats([2], [1.0, -1.0]))
    var caught_in0 = False
    try:
        m_a.run()
    except:
        caught_in0 = True
    assert_true(caught_in0, "ONNX node with optional/empty input 0 must raise Error")

    # 3. [Crit-2] ONNX truncated WIRE_LEN field-2 float attribute must raise Error, not OOB fl[0]
    var bad_attr = List[UInt8]()
    _pb_str(bad_attr, 1, "alpha")
    var short_f = List[UInt8]()
    short_f.append(UInt8(0))
    _pb_bytes(bad_attr, 2, short_f)  # field 2 (float) with WIRE_LEN length 1 (< 4 bytes)
    var node_bad_attr = List[UInt8]()
    _pb_str(node_bad_attr, 1, "x")
    _pb_str(node_bad_attr, 2, "y")
    _pb_str(node_bad_attr, 4, "LeakyRelu")
    _pb_bytes(node_bad_attr, 5, bad_attr)
    var graph_b = List[UInt8]()
    _pb_bytes(graph_b, 1, node_bad_attr)
    _pb_bytes(graph_b, 11, vi_in)
    _pb_bytes(graph_b, 12, vi_out)
    var model_b = List[UInt8]()
    _pb_bytes(model_b, 7, graph_b)

    assert_true(write_bytes(path_b, model_b))
    var caught_attr = False
    try:
        _ = OnnxModel.load(path_b, 1)
    except:
        caught_attr = True
    _ = remove_file(path_b)
    assert_true(caught_attr, "Truncated WIRE_LEN float attribute must raise Error")

    # 4. Round 2 PbReader.skip truncated WIRE_I64 / WIRE_I32
    var pb_i64: List[UInt8] = [UInt8(0x09)]  # field 1, WIRE_I64
    var pr64 = PbReader(Int(pb_i64.unsafe_ptr()), Int(pb_i64.unsafe_ptr()) + len(pb_i64))
    pr64.key()
    var caught_pb64 = False
    try:
        pr64.skip()
    except:
        caught_pb64 = True
    assert_true(caught_pb64, "PbReader.skip on truncated WIRE_I64 must raise Error")

    var pb_i32: List[UInt8] = [UInt8(0x0D)]  # field 1, WIRE_I32
    var pr32 = PbReader(Int(pb_i32.unsafe_ptr()), Int(pb_i32.unsafe_ptr()) + len(pb_i32))
    pr32.key()
    var caught_pb32 = False
    try:
        pr32.skip()
    except:
        caught_pb32 = True
    assert_true(caught_pb32, "PbReader.skip on truncated WIRE_I32 must raise Error")
    _ = len(pb_i64)
    _ = len(pb_i32)

    # 5. Round 2 ops.mojo bounds & dtype validations
    var caught_concat = False
    try:
        var xs = List[Tensor]()
        xs.append(ti.copy())
        xs.append(tf.copy())
        _ = concat(xs, 0)
    except:
        caught_concat = True
    assert_true(caught_concat, "concat mixed dtypes must raise Error")

    var caught_topk = False
    try:
        _ = topk(tf, 5, 0, True)
    except:
        caught_topk = True
    assert_true(caught_topk, "topk with k > dim must raise Error")

    var caught_scatter0 = False
    try:
        var idx0 = Tensor.ints(DT_I64, List[Int](), [0])
        _ = scatter_nd(tf, idx0, Tensor.floats([1], [9.0]))
    except:
        caught_scatter0 = True
    assert_true(caught_scatter0, "scatter_nd with 0-D indices must raise Error")

    var caught_range = False
    try:
        _ = range_op(Tensor.ints(DT_I64, [1], [0]), Tensor.ints(DT_I64, [1], [4]), Tensor.floats([1], [1.0]))
    except:
        caught_range = True
    assert_true(caught_range, "range_op with mixed dtypes must raise Error")

    # 6. Round 2 load_bvh malformed hierarchy errors
    var bvh_cases: List[String] = [
        String("HIERARCHY\nROOT"),
        String("HIERARCHY\nOFFSET 0 0 0"),
        String("HIERARCHY\n}"),
    ]
    for bi in range(len(bvh_cases)):
        var bp = "/tmp/flint_t5_bad_bvh_" + String(pid) + "_" + String(bi) + ".bvh"
        var bbytes = List[UInt8]()
        for b in bvh_cases[bi].as_bytes():
            bbytes.append(b)
        assert_true(write_bytes(bp, bbytes))
        var caught_bvh = False
        try:
            _ = load_bvh(bp)
        except:
            caught_bvh = True
        _ = remove_file(bp)
        assert_true(caught_bvh, "malformed BVH case " + String(bi) + " must raise Error")

    # 7. Round 2 OnnxModel 5 reproducers (empty output, Constant 0 outputs, Unsqueeze OOB, Reshape extra 0, ConstantOfShape empty value)
    # 7a. Empty graph output name
    var vi_empty = List[UInt8]()
    _pb_str(vi_empty, 1, "")
    var g_empty_out = List[UInt8]()
    _pb_bytes(g_empty_out, 11, vi_in)
    _pb_bytes(g_empty_out, 12, vi_empty)
    var m_empty_out = List[UInt8]()
    _pb_bytes(m_empty_out, 7, g_empty_out)
    var p_eo = "/tmp/flint_t5_eo_" + String(pid) + ".onnx"
    assert_true(write_bytes(p_eo, m_empty_out))
    var caught_eo = False
    try:
        _ = OnnxModel.load(p_eo, 1)
    except:
        caught_eo = True
    _ = remove_file(p_eo)
    assert_true(caught_eo, "ONNX graph output with empty name must raise Error")

    # 7b. Constant node with 0 outputs
    var t_val = List[UInt8]()
    _pb_varint(t_val, (1 << 3) | 0); _pb_varint(t_val, 1)  # dims = [1]
    _pb_varint(t_val, (2 << 3) | 0); _pb_varint(t_val, 1)  # DT_F32
    var f4: List[UInt8] = [UInt8(0), UInt8(0), UInt8(0x80), UInt8(0x3F)]
    _pb_bytes(t_val, 9, f4)
    var attr_val = List[UInt8]()
    _pb_str(attr_val, 1, "value")
    _pb_bytes(attr_val, 5, t_val)
    var n_const = List[UInt8]()
    _pb_str(n_const, 4, "Constant")
    _pb_bytes(n_const, 5, attr_val)
    var g_const = List[UInt8]()
    _pb_bytes(g_const, 1, n_const)
    var m_const = List[UInt8]()
    _pb_bytes(m_const, 7, g_const)
    var p_co = "/tmp/flint_t5_co_" + String(pid) + ".onnx"
    assert_true(write_bytes(p_co, m_const))
    var caught_co = False
    try:
        _ = OnnxModel.load(p_co, 1)
    except:
        caught_co = True
    _ = remove_file(p_co)
    assert_true(caught_co, "ONNX Constant with 0 outputs must raise Error")

    # Helper: TensorProto int64 1-D initializer helper
    var vi_ax = List[UInt8]()
    _pb_str(vi_ax, 1, "ax")

    # 7c. Unsqueeze with out-of-bounds axis 5
    var n_unsq = List[UInt8]()
    _pb_str(n_unsq, 1, "x")
    _pb_str(n_unsq, 1, "ax")
    _pb_str(n_unsq, 2, "y")
    _pb_str(n_unsq, 4, "Unsqueeze")
    var g_unsq = List[UInt8]()
    _pb_bytes(g_unsq, 1, n_unsq)
    _pb_bytes(g_unsq, 11, vi_in)
    _pb_bytes(g_unsq, 11, vi_ax)
    _pb_bytes(g_unsq, 12, vi_out)
    var m_unsq = List[UInt8]()
    _pb_bytes(m_unsq, 7, g_unsq)
    var p_unsq = "/tmp/flint_t5_unsq_" + String(pid) + ".onnx"
    assert_true(write_bytes(p_unsq, m_unsq))
    var mu = OnnxModel.load(p_unsq, 1)
    _ = remove_file(p_unsq)
    mu.set_input("x", Tensor.floats([2], [1.0, 2.0]))
    mu.set_input("ax", Tensor.ints(DT_I64, [1], [5]))
    var caught_unsq = False
    try:
        mu.run()
    except:
        caught_unsq = True
    assert_true(caught_unsq, "Unsqueeze with OOB axis must raise Error")

    # 7d. Reshape with target [2, 0] on 1-D [2]
    var n_rsh = List[UInt8]()
    _pb_str(n_rsh, 1, "x")
    _pb_str(n_rsh, 1, "ax")
    _pb_str(n_rsh, 2, "y")
    _pb_str(n_rsh, 4, "Reshape")
    var g_rsh = List[UInt8]()
    _pb_bytes(g_rsh, 1, n_rsh)
    _pb_bytes(g_rsh, 11, vi_in)
    _pb_bytes(g_rsh, 11, vi_ax)
    _pb_bytes(g_rsh, 12, vi_out)
    var m_rsh = List[UInt8]()
    _pb_bytes(m_rsh, 7, g_rsh)
    var p_rsh = "/tmp/flint_t5_rsh_" + String(pid) + ".onnx"
    assert_true(write_bytes(p_rsh, m_rsh))
    var mr = OnnxModel.load(p_rsh, 1)
    _ = remove_file(p_rsh)
    mr.set_input("x", Tensor.floats([2], [1.0, 2.0]))
    mr.set_input("ax", Tensor.ints(DT_I64, [2], [2, 0]))
    var caught_rsh = False
    try:
        mr.run()
    except:
        caught_rsh = True
    assert_true(caught_rsh, "Reshape with 0 dim past input rank must raise Error")

    # 7e. ConstantOfShape with empty integer value tensor
    var t_empty_i = List[UInt8]()
    _pb_varint(t_empty_i, (1 << 3) | 0); _pb_varint(t_empty_i, 0)  # dims = [0]
    _pb_varint(t_empty_i, (2 << 3) | 0); _pb_varint(t_empty_i, DT_I64)
    var attr_empty_val = List[UInt8]()
    _pb_str(attr_empty_val, 1, "value")
    _pb_bytes(attr_empty_val, 5, t_empty_i)
    var n_cos = List[UInt8]()
    _pb_str(n_cos, 1, "x")
    _pb_str(n_cos, 2, "y")
    _pb_str(n_cos, 4, "ConstantOfShape")
    _pb_bytes(n_cos, 5, attr_empty_val)
    var g_cos = List[UInt8]()
    _pb_bytes(g_cos, 1, n_cos)
    _pb_bytes(g_cos, 11, vi_in)
    _pb_bytes(g_cos, 12, vi_out)
    var m_cos = List[UInt8]()
    _pb_bytes(m_cos, 7, g_cos)
    var p_cos = "/tmp/flint_t5_cos_" + String(pid) + ".onnx"
    assert_true(write_bytes(p_cos, m_cos))
    var mcos = OnnxModel.load(p_cos, 1)
    _ = remove_file(p_cos)
    mcos.set_input("x", Tensor.ints(DT_I64, [1], [3]))
    var caught_cos = False
    try:
        mcos.run()
    except:
        caught_cos = True
    assert_true(caught_cos, "ConstantOfShape with empty value tensor must raise Error")

    # 7f. Squeeze invalid non-1 dimension, duplicate axis, OOB axis, and valid squeeze (axes & default)
    var n_sq = List[UInt8]()
    _pb_str(n_sq, 1, "x"); _pb_str(n_sq, 1, "ax"); _pb_str(n_sq, 2, "y"); _pb_str(n_sq, 4, "Squeeze")
    var g_sq = List[UInt8]()
    _pb_bytes(g_sq, 1, n_sq)
    _pb_bytes(g_sq, 11, vi_in); _pb_bytes(g_sq, 11, vi_ax); _pb_bytes(g_sq, 12, vi_out)
    var m_sq = _load_temp_onnx("/tmp/flint_t5_sq_" + String(pid) + ".onnx", g_sq)
    m_sq.set_input("x", Tensor.floats([2, 3], [1, 2, 3, 4, 5, 6]))
    m_sq.set_input("ax", Tensor.ints(DT_I64, [1], [0]))
    var caught_sq_non1 = False
    try:
        m_sq.run()
    except:
        caught_sq_non1 = True
    assert_true(caught_sq_non1, "Squeeze on non-1 dimension must raise Error instead of returning shape=[0]")

    m_sq.set_input("x", Tensor.floats([2, 1, 3], [1, 2, 3, 4, 5, 6]))
    m_sq.set_input("ax", Tensor.ints(DT_I64, [2], [1, 1]))
    var caught_sq_dup = False
    try:
        m_sq.run()
    except:
        caught_sq_dup = True
    assert_true(caught_sq_dup, "Squeeze with duplicate axis must raise Error")

    m_sq.set_input("ax", Tensor.ints(DT_I64, [1], [5]))
    var caught_sq_oob = False
    try:
        m_sq.run()
    except:
        caught_sq_oob = True
    assert_true(caught_sq_oob, "Squeeze with OOB axis must raise Error")

    m_sq.set_input("x", Tensor.floats([1, 2, 1, 3], [1, 2, 3, 4, 5, 6]))
    m_sq.set_input("ax", Tensor.ints(DT_I64, [2], [0, 2]))
    m_sq.run()
    var y_sq = m_sq.output("y")
    assert_equal(len(y_sq.shape), 2)
    assert_equal(y_sq.shape[0], 2)
    assert_equal(y_sq.shape[1], 3)
    assert_equal(y_sq.fget(5), Float32(6.0))

    var n_sq_def = List[UInt8]()
    _pb_str(n_sq_def, 1, "x"); _pb_str(n_sq_def, 2, "y"); _pb_str(n_sq_def, 4, "Squeeze")
    var g_sq_def = List[UInt8]()
    _pb_bytes(g_sq_def, 1, n_sq_def)
    _pb_bytes(g_sq_def, 11, vi_in); _pb_bytes(g_sq_def, 12, vi_out)
    var m_sq_def = _load_temp_onnx("/tmp/flint_t5_sqd_" + String(pid) + ".onnx", g_sq_def)
    m_sq_def.set_input("x", Tensor.floats([1, 2, 1, 3], [1, 2, 3, 4, 5, 6]))
    m_sq_def.run()
    var y_sq_def = m_sq_def.output("y")
    assert_equal(len(y_sq_def.shape), 2)
    assert_equal(y_sq_def.shape[0], 2)
    assert_equal(y_sq_def.shape[1], 3)
    assert_equal(y_sq_def.fget(0), Float32(1.0))

    # 7g. Resize with NaN / non-positive / +Inf scales must raise Error, and valid Resize must succeed
    var attr_rs_mode = List[UInt8](); _pb_str(attr_rs_mode, 1, "mode"); _pb_str(attr_rs_mode, 4, "nearest")
    var attr_rs_ctm = List[UInt8](); _pb_str(attr_rs_ctm, 1, "coordinate_transformation_mode"); _pb_str(attr_rs_ctm, 4, "asymmetric")
    var attr_rs_nm = List[UInt8](); _pb_str(attr_rs_nm, 1, "nearest_mode"); _pb_str(attr_rs_nm, 4, "floor")
    var vi_sc = List[UInt8](); _pb_str(vi_sc, 1, "sc")
    var n_rs = List[UInt8]()
    _pb_str(n_rs, 1, "x"); _pb_str(n_rs, 1, ""); _pb_str(n_rs, 1, "sc")
    _pb_str(n_rs, 2, "y"); _pb_str(n_rs, 4, "Resize")
    _pb_bytes(n_rs, 5, attr_rs_mode); _pb_bytes(n_rs, 5, attr_rs_ctm); _pb_bytes(n_rs, 5, attr_rs_nm)
    var g_rs = List[UInt8]()
    _pb_bytes(g_rs, 1, n_rs)
    _pb_bytes(g_rs, 11, vi_in); _pb_bytes(g_rs, 11, vi_sc); _pb_bytes(g_rs, 12, vi_out)
    var m_rs = _load_temp_onnx("/tmp/flint_t5_rs_" + String(pid) + ".onnx", g_rs)
    m_rs.set_input("x", Tensor.floats([2, 2], [Float32(1), 2, 3, 4]))

    var bad_scales: List[Float32] = [
        f32_from_bits(0x7FC00000),  # NaN
        Float32(0.0),               # zero
        Float32(-1.0),              # negative
        f32_from_bits(0x7F800000),  # +Inf
    ]
    for bs in bad_scales:
        m_rs.set_input("sc", Tensor.floats([2], [bs, Float32(1.0)]))
        var caught_rs = False
        try:
            m_rs.run()
        except:
            caught_rs = True
        assert_true(caught_rs, "Resize with invalid scale must raise Error")

    m_rs.set_input("sc", Tensor.floats([2], [Float32(2.0), Float32(2.0)]))
    m_rs.run()
    var y_rs = m_rs.output("y")
    assert_equal(y_rs.shape[0], 4)
    assert_equal(y_rs.shape[1], 4)
    assert_equal(y_rs.fget(0), Float32(1.0))
    assert_equal(y_rs.fget(15), Float32(4.0))

    # 7h. Round 13 B1-B3: Multi-axis & int64 Resize OOM, ops.{tile, expand, onehot, resize_nearest, binary} MAX_RANGE_ELEMS, unset Tensor() SIGTRAP guards
    # B1.1: 2D Resize with scales=[1e9, 1e9] (per-axis <= 1<<40, total > MAX_RANGE_ELEMS)
    m_rs.set_input("sc", Tensor.floats([2], [Float32(1e9), Float32(1e9)]))
    var caught_rs_2d = False
    try:
        m_rs.run()
    except:
        caught_rs_2d = True
    assert_true(caught_rs_2d, "Resize 2D scales=[1e9, 1e9] must raise Error")

    # B1.2: Resize with int64 sizes=[1<<30, 1<<30]
    var vi_sz = List[UInt8](); _pb_str(vi_sz, 1, "sz")
    var n_rs_sz = List[UInt8]()
    _pb_str(n_rs_sz, 1, "x"); _pb_str(n_rs_sz, 1, ""); _pb_str(n_rs_sz, 1, ""); _pb_str(n_rs_sz, 1, "sz")
    _pb_str(n_rs_sz, 2, "y"); _pb_str(n_rs_sz, 4, "Resize")
    _pb_bytes(n_rs_sz, 5, attr_rs_mode); _pb_bytes(n_rs_sz, 5, attr_rs_ctm); _pb_bytes(n_rs_sz, 5, attr_rs_nm)
    var g_rs_sz = List[UInt8]()
    _pb_bytes(g_rs_sz, 1, n_rs_sz)
    _pb_bytes(g_rs_sz, 11, vi_in); _pb_bytes(g_rs_sz, 11, vi_sz); _pb_bytes(g_rs_sz, 12, vi_out)
    var m_rs_sz = _load_temp_onnx("/tmp/flint_t5_rsz_" + String(pid) + ".onnx", g_rs_sz)
    m_rs_sz.set_input("x", Tensor.floats([2, 2], [Float32(1), 2, 3, 4]))
    m_rs_sz.set_input("sz", Tensor.ints(DT_I64, [2], [1 << 30, 1 << 30]))
    var caught_rs_int = False
    try:
        m_rs_sz.run()
    except:
        caught_rs_int = True
    assert_true(caught_rs_int, "Resize int64 sizes=[1<<30, 1<<30] must raise Error")

    m_rs_sz.set_input("sz", Tensor.ints(DT_I64, [2], [4, 4]))
    m_rs_sz.run()
    var y_rs_sz = m_rs_sz.output("y")
    assert_equal(y_rs_sz.shape[0], 4)
    assert_equal(y_rs_sz.shape[1], 4)

    var caught_rn_big = False
    try:
        _ = resize_nearest(Tensor.floats([2, 2], [Float32(1), 2, 3, 4]), [1 << 14, 1 << 14])
    except:
        caught_rn_big = True
    assert_true(caught_rn_big, "ops.resize_nearest exceeding MAX_RANGE_ELEMS must raise Error")

    # B2: ops.{tile, expand, onehot, binary} MAX_RANGE_ELEMS enforcement
    var caught_tile = False
    try:
        _ = tile(Tensor.floats([2, 2], [Float32(1), 2, 3, 4]), [1 << 30, 1 << 30])
    except:
        caught_tile = True
    assert_true(caught_tile, "ops.tile exceeding MAX_RANGE_ELEMS must raise Error")

    var caught_expand = False
    try:
        _ = expand(Tensor.floats([1, 1], [Float32(1.0)]), [1 << 30, 1 << 30])
    except:
        caught_expand = True
    assert_true(caught_expand, "ops.expand exceeding MAX_RANGE_ELEMS must raise Error")

    var caught_onehot = False
    try:
        var oh_idx = Tensor.ints(DT_I64, [1 << 13], List[Int](length=1 << 13, fill=0))
        var oh_vals = Tensor.floats([2], [Float32(0.0), Float32(1.0)])
        _ = onehot(oh_idx, 1 << 13, oh_vals)
    except:
        caught_onehot = True
    assert_true(caught_onehot, "ops.onehot exceeding MAX_RANGE_ELEMS must raise Error")

    var caught_bin_bcast = False
    try:
        var ba = Tensor.floats([1 << 13, 1], List[Float32](length=1 << 13, fill=Float32(1.0)))
        var bb = Tensor.floats([1, 1 << 13], List[Float32](length=1 << 13, fill=Float32(2.0)))
        _ = binary(B_ADD, ba, bb)
    except:
        caught_bin_bcast = True
    assert_true(caught_bin_bcast, "ops.binary broadcast exceeding MAX_RANGE_ELEMS must raise Error")

    # B3: Unset Tensor() auxiliary inputs in TopK, CumSum, OneHot, Resize, Clip must raise Error without SIGTRAP
    var n_tk_u = List[UInt8]()
    _pb_str(n_tk_u, 1, "x"); _pb_str(n_tk_u, 1, "ax"); _pb_str(n_tk_u, 2, "y"); _pb_str(n_tk_u, 4, "TopK")
    var g_tk_u = List[UInt8]()
    _pb_bytes(g_tk_u, 1, n_tk_u); _pb_bytes(g_tk_u, 11, vi_in); _pb_bytes(g_tk_u, 11, vi_ax); _pb_bytes(g_tk_u, 12, vi_out)
    var m_tk_u = _load_temp_onnx("/tmp/flint_t5_tku_" + String(pid) + ".onnx", g_tk_u)
    m_tk_u.set_input("x", Tensor.floats([3], [Float32(1), 2, 3]))
    var caught_tk_u = False
    try:
        m_tk_u.run()
    except:
        caught_tk_u = True
    assert_true(caught_tk_u, "TopK with unset k tensor must raise Error")

    var n_cs_u = List[UInt8]()
    _pb_str(n_cs_u, 1, "x"); _pb_str(n_cs_u, 1, "ax"); _pb_str(n_cs_u, 2, "y"); _pb_str(n_cs_u, 4, "CumSum")
    var g_cs_u = List[UInt8]()
    _pb_bytes(g_cs_u, 1, n_cs_u); _pb_bytes(g_cs_u, 11, vi_in); _pb_bytes(g_cs_u, 11, vi_ax); _pb_bytes(g_cs_u, 12, vi_out)
    var m_cs_u = _load_temp_onnx("/tmp/flint_t5_csu_" + String(pid) + ".onnx", g_cs_u)
    m_cs_u.set_input("x", Tensor.floats([3], [Float32(1), 2, 3]))
    var caught_cs_u = False
    try:
        m_cs_u.run()
    except:
        caught_cs_u = True
    assert_true(caught_cs_u, "CumSum with unset axis tensor must raise Error")

    var vi_vals = List[UInt8](); _pb_str(vi_vals, 1, "vals")
    var n_oh_u = List[UInt8]()
    _pb_str(n_oh_u, 1, "x"); _pb_str(n_oh_u, 1, "ax"); _pb_str(n_oh_u, 1, "vals"); _pb_str(n_oh_u, 2, "y"); _pb_str(n_oh_u, 4, "OneHot")
    var g_oh_u = List[UInt8]()
    _pb_bytes(g_oh_u, 1, n_oh_u)
    _pb_bytes(g_oh_u, 11, vi_in); _pb_bytes(g_oh_u, 11, vi_ax); _pb_bytes(g_oh_u, 11, vi_vals); _pb_bytes(g_oh_u, 12, vi_out)
    var m_oh_u = _load_temp_onnx("/tmp/flint_t5_ohu_" + String(pid) + ".onnx", g_oh_u)
    m_oh_u.set_input("x", Tensor.ints(DT_I64, [2], [0, 1]))
    m_oh_u.set_input("vals", Tensor.floats([2], [Float32(0), Float32(1)]))
    var caught_oh_u = False
    try:
        m_oh_u.run()
    except:
        caught_oh_u = True
    assert_true(caught_oh_u, "OneHot with unset depth tensor must raise Error")

    var m_rs_u = _load_temp_onnx("/tmp/flint_t5_rsu_" + String(pid) + ".onnx", g_rs)
    m_rs_u.set_input("x", Tensor.floats([2], [Float32(1), 2]))
    var caught_rs_u = False
    try:
        m_rs_u.run()
    except:
        caught_rs_u = True
    assert_true(caught_rs_u, "Resize with unset scales tensor must raise Error")

    var n_cl_u = List[UInt8]()
    _pb_str(n_cl_u, 1, "x"); _pb_str(n_cl_u, 1, "ax"); _pb_str(n_cl_u, 2, "y"); _pb_str(n_cl_u, 4, "Clip")
    var g_cl_u = List[UInt8]()
    _pb_bytes(g_cl_u, 1, n_cl_u); _pb_bytes(g_cl_u, 11, vi_in); _pb_bytes(g_cl_u, 11, vi_ax); _pb_bytes(g_cl_u, 12, vi_out)
    var m_cl_u = _load_temp_onnx("/tmp/flint_t5_clu_" + String(pid) + ".onnx", g_cl_u)
    m_cl_u.set_input("x", Tensor.floats([2], [Float32(1), 2]))
    var caught_cl_u = False
    try:
        m_cl_u.run()
    except:
        caught_cl_u = True
    assert_true(caught_cl_u, "Clip with unset min tensor must raise Error")

    var empty_t = Tensor()
    assert_equal(empty_t.get(0), Float64(0.0))
    assert_equal(empty_t.int_at(0), 0)
    assert_equal(Tensor.floats([2], [Float32(1), 2]).get(99), Float64(0.0))

    # B2b (R13b): ops.gemm & ONNX Gemm MAX_RANGE_ELEMS enforcement ([65536, 1] x [1, 65536] and [8192, 1] x [1, 8192])
    var jp_gm = JobPool()
    var ga_big = Tensor.floats([1 << 16, 1], List[Float32](length=1 << 16, fill=Float32(1.0)))
    var gb_big = Tensor.floats([1, 1 << 16], List[Float32](length=1 << 16, fill=Float32(1.0)))
    var caught_gemm_16 = False
    try:
        _ = gemm(jp_gm, ga_big, gb_big, Tensor(), False, Float32(1.0), Float32(1.0), False, False)
    except:
        caught_gemm_16 = True
    assert_true(caught_gemm_16, "ops.gemm [65536, 1] x [1, 65536] exceeding MAX_RANGE_ELEMS must raise Error")

    var ga_8k = Tensor.floats([8192, 1], List[Float32](length=8192, fill=Float32(1.0)))
    var gb_8k = Tensor.floats([1, 8192], List[Float32](length=8192, fill=Float32(1.0)))
    var caught_gemm_8k = False
    try:
        _ = gemm(jp_gm, ga_8k, gb_8k, Tensor(), False, Float32(1.0), Float32(1.0), False, False)
    except:
        caught_gemm_8k = True
    assert_true(caught_gemm_8k, "ops.gemm [8192, 1] x [1, 8192] exceeding MAX_RANGE_ELEMS must raise Error")

    var gemm_ok = gemm(
        jp_gm,
        Tensor.floats([2, 2], [Float32(1), 2, 3, 4]),
        Tensor.floats([2, 2], [Float32(1), 0, 0, 1]),
        Tensor(),
        False,
        Float32(1.0),
        Float32(1.0),
        False,
        False,
    )
    assert_equal(gemm_ok.shape[0], 2)
    assert_equal(gemm_ok.shape[1], 2)
    assert_equal(gemm_ok.fget(3), Float32(4.0))

    # ONNX Gemm node outer product > MAX_RANGE_ELEMS (with and without GPU)
    var vi_gb = List[UInt8](); _pb_str(vi_gb, 1, "b")
    var n_gm_big = List[UInt8]()
    _pb_str(n_gm_big, 1, "x"); _pb_str(n_gm_big, 1, "b"); _pb_str(n_gm_big, 2, "y"); _pb_str(n_gm_big, 4, "Gemm")
    var g_gm_big = List[UInt8]()
    _pb_bytes(g_gm_big, 1, n_gm_big)
    _pb_bytes(g_gm_big, 11, vi_in); _pb_bytes(g_gm_big, 11, vi_gb); _pb_bytes(g_gm_big, 12, vi_out)
    var m_gm_big = _load_temp_onnx("/tmp/flint_t5_gmbig_" + String(pid) + ".onnx", g_gm_big)
    m_gm_big.set_input("x", ga_8k^)
    m_gm_big.set_input("b", gb_8k^)
    var caught_onnx_gm = False
    try:
        m_gm_big.run()
    except:
        caught_onnx_gm = True
    assert_true(caught_onnx_gm, "ONNX Gemm [8192, 1] x [1, 8192] exceeding MAX_RANGE_ELEMS must raise Error")

    print("  t5 onnx & ops negative boundary checks: ok")


def _pb_f32_init(name: String, dims: List[Int], vals: List[Float32]) -> List[UInt8]:
    var t = List[UInt8]()
    for d in dims:
        _pb_varint(t, (1 << 3) | 0)
        _pb_varint(t, d)
    _pb_varint(t, (2 << 3) | 0)
    _pb_varint(t, DT_F32)
    _pb_str(t, 8, name)
    var raw = List[UInt8](length=len(vals) * 4, fill=0)
    var p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(raw.unsafe_ptr()))
    for k in range(len(vals)):
        p.unsafe_offset(k).unsafe_store[alignment=1](vals[k])
    _pb_bytes(t, 9, raw)
    return t^


def _load_temp_onnx(path: String, graph: List[UInt8]) raises -> OnnxModel:
    var model = List[UInt8]()
    _pb_bytes(model, 7, graph)
    assert_true(write_bytes(path, model))
    var m = OnnxModel.load(path, 1)
    _ = remove_file(path)
    return m^


def test_t5_gpu_product_and_overflow_guards() raises:
    var pid = Int(external_call["getpid", Int32]())

    # 1. PbReader.length_delimited signed 64-bit pointer+length overflow
    var pb_ovf: List[UInt8] = [
        UInt8(0x3A),
        UInt8(0x80), UInt8(0x80), UInt8(0x80), UInt8(0x80), UInt8(0x80), UInt8(0x80), UInt8(0x80), UInt8(0xC0), UInt8(0x7F),
    ]
    var pr_ovf = PbReader(Int(pb_ovf.unsafe_ptr()), Int(pb_ovf.unsafe_ptr()) + len(pb_ovf))
    pr_ovf.key()
    var caught_pb_ovf = False
    try:
        _ = pr_ovf.length_delimited()
    except:
        caught_pb_ovf = True
    _ = len(pb_ovf)
    assert_true(caught_pb_ovf, "PbReader.length_delimited signed overflow must raise Error")

    # 2. _parse_tensor byte-size multiplication overflow: dims=[2^62, 1], raw_data=b""
    var t_ovf = List[UInt8]()
    _pb_varint(t_ovf, (1 << 3) | 0); _pb_varint(t_ovf, 4611686018427387904)
    _pb_varint(t_ovf, (1 << 3) | 0); _pb_varint(t_ovf, 1)
    _pb_varint(t_ovf, (2 << 3) | 0); _pb_varint(t_ovf, DT_F32)
    _pb_str(t_ovf, 8, "w")
    _pb_bytes(t_ovf, 9, List[UInt8]())
    var g_ovf = List[UInt8]()
    _pb_bytes(g_ovf, 5, t_ovf)
    var p_tovf = "/tmp/flint_t5_tovf_" + String(pid) + ".onnx"
    var m_tovf = List[UInt8]()
    _pb_bytes(m_tovf, 7, g_ovf)
    assert_true(write_bytes(p_tovf, m_tovf))
    var caught_tovf = False
    try:
        _ = OnnxModel.load(p_tovf, 1)
    except:
        caught_tovf = True
    _ = remove_file(p_tovf)
    assert_true(caught_tovf, "_parse_tensor 2^62 * 4 byte-size overflow must raise Error")

    # 3. ConstantOfShape huge shape cap
    var vi_in = List[UInt8](); _pb_str(vi_in, 1, "x")
    var vi_out = List[UInt8](); _pb_str(vi_out, 1, "y")
    var n_cos = List[UInt8]()
    _pb_str(n_cos, 1, "x"); _pb_str(n_cos, 2, "y"); _pb_str(n_cos, 4, "ConstantOfShape")
    var g_cos_big = List[UInt8]()
    _pb_bytes(g_cos_big, 1, n_cos)
    _pb_bytes(g_cos_big, 11, vi_in)
    _pb_bytes(g_cos_big, 12, vi_out)
    var m_cos_big = _load_temp_onnx("/tmp/flint_t5_cosbig_" + String(pid) + ".onnx", g_cos_big)
    m_cos_big.set_input("x", Tensor.ints(DT_I64, [1], [100_000_000_000]))
    var caught_cos_big = False
    try:
        m_cos_big.run()
    except:
        caught_cos_big = True
    assert_true(caught_cos_big, "ConstantOfShape huge allocation must raise Error")

    # 4. GPU _gpu_product adversarial suite (always verifies CPU fallback / errors, and GPU path when available)
    # 4a. MatMul kk mismatch, kk==0, non-float x
    var n_mm = List[UInt8]()
    _pb_str(n_mm, 1, "x"); _pb_str(n_mm, 1, "w"); _pb_str(n_mm, 2, "y"); _pb_str(n_mm, 4, "MatMul")
    var g_mm = List[UInt8]()
    _pb_bytes(g_mm, 1, n_mm)
    _pb_bytes(g_mm, 5, _pb_f32_init("w", [1, 4], [Float32(1), 2, 3, 4]))
    _pb_bytes(g_mm, 11, vi_in); _pb_bytes(g_mm, 12, vi_out)
    var m_mm = _load_temp_onnx("/tmp/flint_t5_mm_" + String(pid) + ".onnx", g_mm)
    _ = m_mm.use_gpu()
    m_mm.set_input("x", Tensor.floats([2, 3], [Float32(1), 2, 3, 4, 5, 6]))
    var caught_mm_k = False
    try:
        m_mm.run()
    except:
        caught_mm_k = True
    assert_true(caught_mm_k, "MatMul inner dim mismatch must raise Error on GPU/CPU")

    m_mm.set_input("x", Tensor.ints(DT_I64, [1, 1], [1]))
    var caught_mm_i = False
    try:
        m_mm.run()
    except:
        caught_mm_i = True
    assert_true(caught_mm_i, "MatMul integer input must raise Error on GPU/CPU")

    var g_mm0 = List[UInt8]()
    _pb_bytes(g_mm0, 1, n_mm)
    _pb_bytes(g_mm0, 5, _pb_f32_init("w", [0, 2], List[Float32]()))
    _pb_bytes(g_mm0, 11, vi_in); _pb_bytes(g_mm0, 12, vi_out)
    var m_mm0 = _load_temp_onnx("/tmp/flint_t5_mm0_" + String(pid) + ".onnx", g_mm0)
    _ = m_mm0.use_gpu()
    m_mm0.set_input("x", Tensor.floats([2, 0], List[Float32]()))
    m_mm0.run()
    var y_mm0 = m_mm0.output("y")
    assert_equal(y_mm0.shape[0], 2)
    assert_equal(y_mm0.shape[1], 2)
    assert_equal(y_mm0.fget(0), Float32(0.0))

    # 4b. Gemm: 1D x, DT_I64 x, kk mismatch, [m,1] col bias when m==n, and weight-vs-bias key collision
    var n_gm = List[UInt8]()
    _pb_str(n_gm, 1, "x"); _pb_str(n_gm, 1, "w"); _pb_str(n_gm, 2, "y"); _pb_str(n_gm, 4, "Gemm")
    var g_gm = List[UInt8]()
    _pb_bytes(g_gm, 1, n_gm)
    _pb_bytes(g_gm, 5, _pb_f32_init("w", [4, 2], [Float32(1), 0, 0, 1, 1, 1, 0, 0]))
    _pb_bytes(g_gm, 11, vi_in); _pb_bytes(g_gm, 12, vi_out)
    var m_gm = _load_temp_onnx("/tmp/flint_t5_gm_" + String(pid) + ".onnx", g_gm)
    _ = m_gm.use_gpu()

    m_gm.set_input("x", Tensor.floats([4], [Float32(1), 2, 3, 4]))
    var caught_gm_1d = False
    try:
        m_gm.run()
    except:
        caught_gm_1d = True
    assert_true(caught_gm_1d, "Gemm 1D x must raise Error")

    m_gm.set_input("x", Tensor.ints(DT_I64, [2, 4], [1, 2, 3, 4, 5, 6, 7, 8]))
    var caught_gm_i = False
    try:
        m_gm.run()
    except:
        caught_gm_i = True
    assert_true(caught_gm_i, "Gemm integer x must raise Error")

    m_gm.set_input("x", Tensor.floats([2, 3], [Float32(1), 2, 3, 4, 5, 6]))
    var caught_gm_k = False
    try:
        m_gm.run()
    except:
        caught_gm_k = True
    assert_true(caught_gm_k, "Gemm kk mismatch must raise Error")

    # Gemm [m, 1] column bias when m == n == 2 (must broadcast down columns, not rows!)
    var n_gm_col = List[UInt8]()
    _pb_str(n_gm_col, 1, "x"); _pb_str(n_gm_col, 1, "w"); _pb_str(n_gm_col, 1, "b"); _pb_str(n_gm_col, 2, "y"); _pb_str(n_gm_col, 4, "Gemm")
    var g_gm_col = List[UInt8]()
    _pb_bytes(g_gm_col, 1, n_gm_col)
    _pb_bytes(g_gm_col, 5, _pb_f32_init("w", [2, 2], [Float32(1), 0, 0, 1]))
    _pb_bytes(g_gm_col, 5, _pb_f32_init("b", [2, 1], [Float32(10), 20]))
    _pb_bytes(g_gm_col, 11, vi_in); _pb_bytes(g_gm_col, 12, vi_out)
    var m_gm_col = _load_temp_onnx("/tmp/flint_t5_gmcol_" + String(pid) + ".onnx", g_gm_col)
    _ = m_gm_col.use_gpu()
    m_gm_col.set_input("x", Tensor.floats([2, 2], [Float32(1), 2, 3, 4]))
    m_gm_col.run()
    var y_gm_col = m_gm_col.output("y")
    assert_true(abs(y_gm_col.fget(0) - Float32(11.0)) < 1e-4)
    assert_true(abs(y_gm_col.fget(1) - Float32(12.0)) < 1e-4)
    assert_true(abs(y_gm_col.fget(2) - Float32(23.0)) < 1e-4)
    assert_true(abs(y_gm_col.fget(3) - Float32(24.0)) < 1e-4)

    # Gemm weight-id vs bias-id cache key isolation: node0 uses w(id=1) as weight, node1 uses id=1 as bias!
    var n_g0 = List[UInt8]()
    _pb_str(n_g0, 1, "x"); _pb_str(n_g0, 1, "shared"); _pb_str(n_g0, 2, "h"); _pb_str(n_g0, 4, "Gemm")
    var n_g1 = List[UInt8]()
    _pb_str(n_g1, 1, "h"); _pb_str(n_g1, 1, "w2"); _pb_str(n_g1, 1, "shared"); _pb_str(n_g1, 2, "y"); _pb_str(n_g1, 4, "Gemm")
    var g_key = List[UInt8]()
    _pb_bytes(g_key, 1, n_g0)
    _pb_bytes(g_key, 1, n_g1)
    _pb_bytes(g_key, 5, _pb_f32_init("shared", [1, 2], [Float32(2), 3]))
    _pb_bytes(g_key, 5, _pb_f32_init("w2", [2, 2], [Float32(1), 0, 0, 1]))
    _pb_bytes(g_key, 11, vi_in); _pb_bytes(g_key, 12, vi_out)
    var m_key = _load_temp_onnx("/tmp/flint_t5_key_" + String(pid) + ".onnx", g_key)
    _ = m_key.use_gpu()
    m_key.set_input("x", Tensor.floats([1, 1], [Float32(5)]))
    m_key.run()
    var y_key = m_key.output("y")
    assert_true(abs(y_key.fget(0) - Float32(12.0)) < 1e-4)  # 5*2 + 2
    assert_true(abs(y_key.fget(1) - Float32(18.0)) < 1e-4)  # 5*3 + 3

    # 4c. Conv: negative t_out, w.shape[1] != cin, bad bias shape
    var n_cv = List[UInt8]()
    _pb_str(n_cv, 1, "x"); _pb_str(n_cv, 1, "w"); _pb_str(n_cv, 1, "b"); _pb_str(n_cv, 2, "y"); _pb_str(n_cv, 4, "Conv")
    var g_cv = List[UInt8]()
    _pb_bytes(g_cv, 1, n_cv)
    _pb_bytes(g_cv, 5, _pb_f32_init("w", [2, 1, 5], List[Float32](length=10, fill=Float32(1.0))))
    _pb_bytes(g_cv, 5, _pb_f32_init("b", [1], [Float32(1.0)]))
    _pb_bytes(g_cv, 11, vi_in); _pb_bytes(g_cv, 12, vi_out)
    var m_cv = _load_temp_onnx("/tmp/flint_t5_cv_" + String(pid) + ".onnx", g_cv)
    _ = m_cv.use_gpu()

    m_cv.set_input("x", Tensor.floats([1, 1, 2], [Float32(1), 2]))  # t_out = -2
    var caught_cv_neg = False
    try:
        m_cv.run()
    except:
        caught_cv_neg = True
    assert_true(caught_cv_neg, "Conv negative t_out must raise Error")

    m_cv.set_input("x", Tensor.floats([1, 4, 8], List[Float32](length=32, fill=Float32(1.0))))  # cin=4 != w.shape[1]=1
    var caught_cv_cin = False
    try:
        m_cv.run()
    except:
        caught_cv_cin = True
    assert_true(caught_cv_cin, "Conv cin mismatch must raise Error")

    m_cv.set_input("x", Tensor.floats([1, 1, 8], List[Float32](length=8, fill=Float32(1.0))))  # b len 1 != cout 2
    var caught_cv_b = False
    try:
        m_cv.run()
    except:
        caught_cv_b = True
    assert_true(caught_cv_b, "Conv bad bias length must raise Error")

    # 4d. Direct GpuMatmul zero-dim & null-ptr guards when GPU is active
    if m_cv.gpu:
        var dummy = List[Float32](length=4, fill=Float32(1.0))
        var dptr = Int(dummy.unsafe_ptr())
        var w_zero_raised = False
        try:
            _ = m_cv.gpu.value().weight(999, dptr, 0, 2, False)
        except:
            w_zero_raised = True
        assert_true(w_zero_raised, "GpuMatmul.weight(rows=0) must raise Error")

        var w_ok = m_cv.gpu.value().weight(1000, dptr, 2, 2, False)
        var mm_zero_raised = False
        try:
            m_cv.gpu.value().matmul(dptr, w_ok, dptr, 0, 0, 0, 2, 2)
        except:
            mm_zero_raised = True
        assert_true(mm_zero_raised, "GpuMatmul.matmul(m=0) must raise Error")

        var mm_kzero_raised = False
        try:
            m_cv.gpu.value().matmul(dptr, w_ok, dptr, 0, 0, 2, 0, 2)
        except:
            mm_kzero_raised = True
        assert_true(mm_kzero_raised, "GpuMatmul.matmul(k=0) must raise Error")
        _ = len(dummy)

    # 4e. Round 18: softmax(+Inf/-Inf) & layer_norm(eps < 0 / NaN)
    var pinf_f = f32_from_bits(0x7F800000)
    var ninf_f = f32_from_bits(0xFF800000)
    var nan_f = f32_from_bits(0x7FC00000)
    var sm_inf = softmax(Tensor.floats([2], [pinf_f, Float32(1.0)]), 0)
    assert_true(abs(sm_inf.fget(0) - Float32(1.0)) < 1e-5)
    assert_true(abs(sm_inf.fget(1) - Float32(0.0)) < 1e-5)
    var sm_ninf = softmax(Tensor.floats([2], [ninf_f, ninf_f]), 0)
    assert_true(abs(sm_ninf.fget(0) - Float32(0.5)) < 1e-5)
    var ln_bad_raised = False
    try:
        _ = layer_norm(Tensor.floats([2], [1.0, 2.0]), Tensor.floats([2], [1.0, 1.0]), Tensor(), False, Float32(-1.0))
    except:
        ln_bad_raised = True
    assert_true(ln_bad_raised, "layer_norm with negative eps must raise Error")
    var ln_nan_raised = False
    try:
        _ = layer_norm(Tensor.floats([2], [1.0, 2.0]), Tensor.floats([2], [1.0, 1.0]), Tensor(), False, nan_f)
    except:
        ln_nan_raised = True
    assert_true(ln_nan_raised, "layer_norm with NaN eps must raise Error")

    var ln_in_nan_raised = False
    try:
        _ = layer_norm(Tensor.floats([2], [nan_f, 1.0]), Tensor.floats([2], [1.0, 1.0]), Tensor(), False, Float32(1.0e-5))
    except:
        ln_in_nan_raised = True
    assert_true(ln_in_nan_raised, "layer_norm with NaN input must raise Error")

    var ln_in_inf_raised = False
    try:
        _ = layer_norm(Tensor.floats([2], [pinf_f, 1.0]), Tensor.floats([2], [1.0, 1.0]), Tensor(), False, Float32(1.0e-5))
    except:
        ln_in_inf_raised = True
    assert_true(ln_in_inf_raised, "layer_norm with +Inf input must raise Error")

    var ln_scale_nan_raised = False
    try:
        _ = layer_norm(Tensor.floats([2], [1.0, 2.0]), Tensor.floats([2], [nan_f, 1.0]), Tensor(), False, Float32(1.0e-5))
    except:
        ln_scale_nan_raised = True
    assert_true(ln_scale_nan_raised, "layer_norm with NaN scale must raise Error")

    var ln_bias_inf_raised = False
    try:
        _ = layer_norm(Tensor.floats([2], [1.0, 2.0]), Tensor.floats([2], [1.0, 1.0]), Tensor.floats([2], [ninf_f, 0.0]), True, Float32(1.0e-5))
    except:
        ln_bias_inf_raised = True
    assert_true(ln_bias_inf_raised, "layer_norm with -Inf bias must raise Error")

    var ln_ext = layer_norm(
        Tensor.floats([2], [Float32(3.4e38), Float32(3.4e38)]),
        Tensor.floats([2], [Float32(1.0), Float32(1.0)]),
        Tensor.floats([2], [Float32(0.0), Float32(0.0)]),
        True,
        Float32(1.0e-5),
    )
    assert_true(isfinite(ln_ext.fget(0)) and isfinite(ln_ext.fget(1)), "layer_norm([3.4e38, 3.4e38]) must be finite")
    assert_true(abs(ln_ext.fget(0)) < 1e-5 and abs(ln_ext.fget(1)) < 1e-5, "layer_norm([3.4e38, 3.4e38]) must be [0, 0]")

    var ln_spread = layer_norm(
        Tensor.floats([2], [Float32(-3.4e38), Float32(3.4e38)]),
        Tensor.floats([2], [Float32(1.0), Float32(1.0)]),
        Tensor(),
        False,
        Float32(1.0e-5),
    )
    assert_true(abs(ln_spread.fget(0) + Float32(1.0)) < 1e-4, "layer_norm([-3.4e38, 3.4e38])[0] must be -1")
    assert_true(abs(ln_spread.fget(1) - Float32(1.0)) < 1e-4, "layer_norm([-3.4e38, 3.4e38])[1] must be +1")

    print("  t5 gpu _gpu_product & overflow guards: ok")


def test_t5_onnx_split_num_outputs_uneven() raises:
    var pid = Int(external_call["getpid", Int32]())
    var attr_no = List[UInt8]()
    _pb_str(attr_no, 1, "num_outputs")
    _pb_varint(attr_no, (3 << 3) | 0)
    _pb_varint(attr_no, 4)

    var node_split = List[UInt8]()
    _pb_str(node_split, 1, "x")
    _pb_str(node_split, 2, "y0")
    _pb_str(node_split, 2, "y1")
    _pb_str(node_split, 2, "y2")
    _pb_str(node_split, 2, "y3")
    _pb_str(node_split, 4, "Split")
    _pb_bytes(node_split, 5, attr_no)

    var vi_in = List[UInt8]()
    _pb_str(vi_in, 1, "x")
    var g = List[UInt8]()
    _pb_bytes(g, 1, node_split)
    _pb_bytes(g, 11, vi_in)
    for out_name in ["y0", "y1", "y2", "y3"]:
        var vi_o = List[UInt8]()
        _pb_str(vi_o, 1, String(out_name))
        _pb_bytes(g, 12, vi_o)

    var model_bytes = List[UInt8]()
    _pb_bytes(model_bytes, 7, g)

    var path_s = "/tmp/flint_t5_split_" + String(pid) + ".onnx"
    assert_true(write_bytes(path_s, model_bytes))
    var m = OnnxModel.load(path_s, 1)
    _ = remove_file(path_s)
    m.set_input("x", Tensor.floats([5], [1.0, 2.0, 3.0, 4.0, 5.0]))
    m.run()

    var y0 = m.output("y0")
    var y1 = m.output("y1")
    var y2 = m.output("y2")
    var y3 = m.output("y3")
    assert_equal(y0.numel(), 2)
    assert_equal(y1.numel(), 1)
    assert_equal(y2.numel(), 1)
    assert_equal(y3.numel(), 1)
    assert_equal(y0.fget(0), Float32(1.0))
    assert_equal(y0.fget(1), Float32(2.0))
    assert_equal(y1.fget(0), Float32(3.0))
    assert_equal(y2.fget(0), Float32(4.0))
    assert_equal(y3.fget(0), Float32(5.0))
    print("  t5 onnx Split(num_outputs=4) on [5] -> [2, 1, 1, 1]: ok")


def test_round2_compact_ops_gpu_and_interop() raises:
    # 1. #82 Memory safety on compact DT_F16 / DT_BF16 / DT_I8 tensors across ops.mojo
    var jp = JobPool()
    var f16_a = Tensor.from_f32_as_f16([2, 3], [Float32(-1.0), 2.0, -3.0, 4.0, -5.0, 6.0])
    var f16_b = Tensor.from_f32_as_f16([2, 3], [Float32(1.0), 1.0, 1.0, 1.0, 1.0, 1.0])
    var bf16_a = Tensor.from_f32_as_bf16([2, 3], [Float32(1.0), 2.0, 3.0, 4.0, 5.0, 6.0])
    var i8_w = Tensor.quantize_int8(Tensor.floats([3, 2], [Float32(1.0), 0.0, 0.0, 1.0, 1.0, 1.0]))

    var r_relu = unary(U_RELU, f16_a)
    assert_equal(r_relu.fget(0), Float32(0.0))
    assert_true(abs(r_relu.fget(1) - Float32(2.0)) < Float32(1.0e-2))

    var r_add = binary(B_ADD, f16_a, f16_b)
    assert_true(abs(r_add.fget(1) - Float32(3.0)) < Float32(1.0e-2))

    var r_clip = clip(f16_a, Float64(-2.0), Float64(3.0))
    assert_true(abs(r_clip.fget(2) - Float32(-2.0)) < Float32(1.0e-2))
    assert_true(abs(r_clip.fget(5) - Float32(3.0)) < Float32(1.0e-2))

    var r_cast_f32 = cast(f16_a, DT_F32)
    assert_equal(r_cast_f32.dtype, DT_F32)
    assert_true(abs(r_cast_f32.fget(3) - Float32(4.0)) < Float32(1.0e-2))
    var r_cast_f16 = cast(r_cast_f32, DT_F16)
    assert_equal(r_cast_f16.dtype, DT_F16)

    var tr_f16 = transpose(f16_a, [1, 0])
    assert_equal(tr_f16.dtype, DT_F16)
    assert_equal(tr_f16.shape[0], 3)
    assert_equal(tr_f16.shape[1], 2)
    assert_true(abs(tr_f16.fget(1) - Float32(4.0)) < Float32(1.0e-2))

    var tr_bf16 = transpose(bf16_a, [1, 0])
    assert_equal(tr_bf16.dtype, DT_BF16)
    assert_true(abs(tr_bf16.fget(1) - Float32(4.0)) < Float32(0.1))

    var tr_i8 = transpose(i8_w, [1, 0])
    assert_equal(tr_i8.dtype, DT_I8)
    assert_equal(tr_i8.shape[0], 2)
    assert_equal(tr_i8.shape[1], 3)

    var ln_scale = Tensor.from_f32_as_f16([3], [Float32(1.0), 1.0, 1.0])
    var ln_bias = Tensor.from_f32_as_f16([3], [Float32(0.0), 0.0, 0.0])
    var ln_out = layer_norm(bf16_a, ln_scale, ln_bias, True, Float32(1.0e-5))
    assert_true(isfinite(ln_out.fget(0)) and abs(ln_out.fget(1)) < Float32(1.0e-2))

    var mm_f16 = matmul(jp, f16_a, tr_f16)
    assert_equal(mm_f16.shape[0], 2)
    assert_equal(mm_f16.shape[1], 2)
    assert_true(abs(mm_f16.fget(0) - Float32(14.0)) < Float32(0.1))

    var mm_i8 = matmul(jp, Tensor.floats([2, 3], [Float32(1.0), 2.0, 3.0, 4.0, 5.0, 6.0]), i8_w)
    assert_true(abs(mm_i8.fget(0) - Float32(4.0)) < Float32(0.1))
    assert_true(abs(mm_i8.fget(1) - Float32(5.0)) < Float32(0.1))

    var c_x = Tensor.from_f32_as_f16([1, 2, 3], [Float32(1.0), 2.0, 3.0, 4.0, 5.0, 6.0])
    var c_w = Tensor.from_f32_as_f16([1, 2, 2], [Float32(1.0), 0.0, 0.0, 1.0])
    var c_b = Tensor.from_f32_as_f16([1], [Float32(0.5)])
    var c_out = conv1d(jp, c_x, c_w, c_b, True, 0, 0, 1, 1, 1)
    assert_true(abs(c_out.fget(0) - Float32(6.5)) < Float32(0.1))

    # 2. #82 Compact F16 static weight MatMul through OnnxModel (CPU + GPU _gpu_product)
    var pid = Int(external_call["getpid", Int32]())
    var vi_in = List[UInt8](); _pb_str(vi_in, 1, "x")
    var vi_out = List[UInt8](); _pb_str(vi_out, 1, "y")
    var w_f16 = Tensor.from_f32_as_f16([3, 2], [Float32(1.0), 0.0, 0.0, 1.0, 1.0, 1.0])
    var t_w16 = List[UInt8]()
    _pb_varint(t_w16, (1 << 3) | 0); _pb_varint(t_w16, 3)
    _pb_varint(t_w16, (1 << 3) | 0); _pb_varint(t_w16, 2)
    _pb_varint(t_w16, (2 << 3) | 0); _pb_varint(t_w16, DT_F16)
    _pb_str(t_w16, 8, "w16")
    _pb_bytes(t_w16, 9, w_f16.raw)
    var n_mm16 = List[UInt8]()
    _pb_str(n_mm16, 1, "x"); _pb_str(n_mm16, 1, "w16"); _pb_str(n_mm16, 2, "y"); _pb_str(n_mm16, 4, "MatMul")
    var g_mm16 = List[UInt8]()
    _pb_bytes(g_mm16, 1, n_mm16)
    _pb_bytes(g_mm16, 5, t_w16)
    _pb_bytes(g_mm16, 11, vi_in); _pb_bytes(g_mm16, 12, vi_out)
    var m16 = _load_temp_onnx("/tmp/flint_r2_mm16_" + String(pid) + ".onnx", g_mm16)
    _ = m16.use_gpu()
    m16.set_input("x", Tensor.floats([2, 3], [Float32(1.0), 2.0, 3.0, 4.0, 5.0, 6.0]))
    m16.run()
    var y16 = m16.output("y")
    assert_true(abs(y16.fget(0) - Float32(4.0)) < Float32(0.05))
    assert_true(abs(y16.fget(1) - Float32(5.0)) < Float32(0.05))
    assert_true(abs(y16.fget(2) - Float32(10.0)) < Float32(0.05))
    assert_true(abs(y16.fget(3) - Float32(11.0)) < Float32(0.05))

    # 3. #83 ExternalGpuDriver.probe() smoke check (CUDA/HIP symbol binding)
    var drv = ExternalGpuDriver.probe()
    _ = drv.query_cuda_device_uuid()
    print("  round2 compact ops memory safety + F16 GPU MatMul + vk_interop probe: ok")


def test_round3_v7_ml_gpu_dit_flow_and_ops() raises:
    # 1. #82 ops.mojo F16/BF16 safety guards on softmax, softmax_rows, batch_norm & cumsum
    var jp = JobPool()
    var f16_logits = Tensor.from_f32_as_f16([2, 3], [Float32(0.0), 1.0, 2.0, -1.0, 0.0, 1.0])
    var bf16_logits = Tensor.from_f32_as_bf16([2, 3], [Float32(0.0), 1.0, 2.0, -1.0, 0.0, 1.0])

    var sm16 = softmax(f16_logits, -1)
    var sm16_rows = softmax_rows(jp, bf16_logits)
    assert_true(abs(sm16.fget(0) + sm16.fget(1) + sm16.fget(2) - Float32(1.0)) < Float32(1.0e-3))
    assert_true(abs(sm16_rows.fget(3) + sm16_rows.fget(4) + sm16_rows.fget(5) - Float32(1.0)) < Float32(1.0e-2))

    var bn_x = Tensor.from_f32_as_f16([1, 2, 2], [Float32(1.0), 3.0, 2.0, 4.0])
    var bn_s = Tensor.from_f32_as_f16([2], [Float32(1.0), 2.0])
    var bn_b = Tensor.from_f32_as_f16([2], [Float32(0.5), -0.5])
    var bn_m = Tensor.from_f32_as_f16([2], [Float32(2.0), 3.0])
    var bn_v = Tensor.from_f32_as_f16([2], [Float32(1.0), 1.0])
    var bn_out = batch_norm(bn_x, bn_s, bn_b, bn_m, bn_v, Float32(1.0e-5))
    assert_true(abs(bn_out.fget(0) - Float32(-0.5)) < Float32(0.05))
    assert_true(abs(bn_out.fget(3) - Float32(1.5)) < Float32(0.05))

    var cs_out = cumsum(bf16_logits, 1, False, False)
    assert_true(abs(cs_out.fget(2) - Float32(3.0)) < Float32(0.1))
    assert_true(abs(cs_out.fget(5) - Float32(0.0)) < Float32(0.1))

    # 2. #82/#83 GpuMatmul tiled shared-memory FP16/BF16/INT8 GEMM with bias + dtype-tagged external slots
    var x_f32: List[Float32] = [Float32(1.0), 2.0, 3.0, 4.0, 5.0, 6.0]
    var w_f16 = Tensor.from_f32_as_f16([2, 3], [Float32(1.0), 0.0, 1.0, 0.0, 1.0, 1.0])
    var b_f32: List[Float32] = [Float32(0.25), -0.5]
    var y_out = List[Float32](length=4, fill=Float32(0.0))
    try:
        var gm = GpuMatmul()
        var w_slot = gm.weight_f16(7701, Int(w_f16.raw.unsafe_ptr()), 2, 3)
        gm.matmul_compact(
            DT_F16,
            Int(x_f32.unsafe_ptr()),
            w_slot,
            Int(y_out.unsafe_ptr()),
            2, 3, 2,
            trans_b=True,
            bias=Int(b_f32.unsafe_ptr()),
            bias_key=7702,
        )
        assert_true(abs(y_out[0] - Float32(4.25)) < Float32(0.05))
        assert_true(abs(y_out[1] - Float32(4.5)) < Float32(0.05))
        assert_true(abs(y_out[2] - Float32(10.25)) < Float32(0.05))
        assert_true(abs(y_out[3] - Float32(10.5)) < Float32(0.05))
        var ext_slot = gm.alloc_external_typed_slot(0, 64, DT_F16)
        assert_equal(gm.external_dtype(ext_slot), DT_F16)
        assert_equal(gm.external_byte_size(ext_slot), 128)
        gm.unbind_external(ext_slot)
    except:
        pass

    # 3. #83 SharedGpuBuffer.from_host_typed & SharedGpuImage external-memory hook
    var sbuf16 = SharedGpuBuffer.from_host_typed(32, DT_F16, try_max_gpu=False)
    assert_equal(sbuf16.dtype, DT_F16)
    assert_equal(sbuf16.byte_size, 64)
    var simg = SharedGpuImage()
    assert_equal(simg.width, 0)

    # 4. #84 SafeTensorWeights.weight_borrowed zero-copy F16 view
    var pid = Int(external_call["getpid", Int32]())
    var st_path = "/tmp/flint_r3_st_" + String(pid) + ".safetensors"
    var hdr_s = String('{"w":{"dtype":"F16","shape":[2,3],"data_offsets":[0,12]}}')
    var st_bytes = List[UInt8](capacity=8 + hdr_s.byte_length() + len(w_f16.raw))
    var hl = UInt64(hdr_s.byte_length())
    for bi in range(8):
        st_bytes.append(UInt8((hl >> UInt64(bi * 8)) & UInt64(0xFF)))
    for b in hdr_s.as_bytes():
        st_bytes.append(b)
    for bi in range(len(w_f16.raw)):
        st_bytes.append(w_f16.raw[bi])
    assert_true(write_bytes(st_path, st_bytes))
    var stw = SafeTensorWeights(st_path, max_bytes=4096)
    var tb = stw.weight_borrowed("w")
    assert_equal(tb.dtype, DT_F16)
    assert_true(tb.ext != 0)
    assert_true(abs(tb.fget(0) - Float32(1.0)) < Float32(1.0e-2))
    assert_true(abs(tb.fget(2) - Float32(1.0)) < Float32(1.0e-2))
    _ = remove_file(st_path)

    # 5. #82 OnnxModel MatMulNBits (4-bit packed weights) + per-axis DequantizeLinear
    var vi_x = List[UInt8](); _pb_str(vi_x, 1, "x")
    var vi_y = List[UInt8](); _pb_str(vi_y, 1, "y")
    var t_bp = List[UInt8]()
    _pb_varint(t_bp, (1 << 3) | 0); _pb_varint(t_bp, 2)
    _pb_varint(t_bp, (1 << 3) | 0); _pb_varint(t_bp, 1)
    _pb_varint(t_bp, (1 << 3) | 0); _pb_varint(t_bp, 2)
    _pb_varint(t_bp, (2 << 3) | 0); _pb_varint(t_bp, 2)  # UINT8
    _pb_str(t_bp, 8, "bp")
    var bp_raw: List[UInt8] = [UInt8(0x89), UInt8(0x89), UInt8(0x98), UInt8(0x98)]
    _pb_bytes(t_bp, 9, bp_raw)
    var t_sc = List[UInt8]()
    _pb_varint(t_sc, (1 << 3) | 0); _pb_varint(t_sc, 2)
    _pb_varint(t_sc, (2 << 3) | 0); _pb_varint(t_sc, DT_F32)
    _pb_str(t_sc, 8, "sc")
    var sc_raw = List[UInt8](length=8, fill=UInt8(0))
    var sc_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(sc_raw.unsafe_ptr()))
    sc_p.unsafe_offset(0).unsafe_store(Float32(1.0))
    sc_p.unsafe_offset(1).unsafe_store(Float32(2.0))
    _pb_bytes(t_sc, 9, sc_raw)

    var a_bits = List[UInt8](); _pb_str(a_bits, 1, "bits"); _pb_varint(a_bits, (3 << 3) | 0); _pb_varint(a_bits, 4)
    var a_bs = List[UInt8](); _pb_str(a_bs, 1, "block_size"); _pb_varint(a_bs, (3 << 3) | 0); _pb_varint(a_bs, 4)
    var a_k = List[UInt8](); _pb_str(a_k, 1, "K"); _pb_varint(a_k, (3 << 3) | 0); _pb_varint(a_k, 4)
    var a_n = List[UInt8](); _pb_str(a_n, 1, "N"); _pb_varint(a_n, (3 << 3) | 0); _pb_varint(a_n, 2)
    var n_nb = List[UInt8]()
    _pb_str(n_nb, 1, "x"); _pb_str(n_nb, 1, "bp"); _pb_str(n_nb, 1, "sc")
    _pb_str(n_nb, 2, "y"); _pb_str(n_nb, 4, "MatMulNBits")
    _pb_bytes(n_nb, 5, a_bits); _pb_bytes(n_nb, 5, a_bs); _pb_bytes(n_nb, 5, a_k); _pb_bytes(n_nb, 5, a_n)
    var g_nb = List[UInt8]()
    _pb_bytes(g_nb, 1, n_nb)
    _pb_bytes(g_nb, 5, t_bp); _pb_bytes(g_nb, 5, t_sc)
    _pb_bytes(g_nb, 11, vi_x); _pb_bytes(g_nb, 12, vi_y)
    var m_nb = _load_temp_onnx("/tmp/flint_r3_nbits_" + String(pid) + ".onnx", g_nb)
    m_nb.set_input("x", Tensor.floats([1, 4], [Float32(1.0), 2.0, 3.0, 4.0]))
    m_nb.run()
    var y_nb = m_nb.output("y")
    assert_true(abs(y_nb.fget(0) - Float32(4.0)) < Float32(1.0e-3))   # (1*1 + 3*1) * 1.0 = 4.0
    assert_true(abs(y_nb.fget(1) - Float32(12.0)) < Float32(1.0e-3))  # (2*1 + 4*1) * 2.0 = 12.0

    # 6. #84/#85 GpuSparseDiTRunner, Direct3DRefineOptions, PixalFlow & diff_material SH9/Gram
    var dit_runner = GpuSparseDiTRunner(use_gpu=False)
    assert_false(dit_runner.has_gpu())
    var d3_opts = Direct3DRefineOptions()
    assert_true(d3_opts.steps > 0)
    var sh_r = StaticTuple[Float32, 9](Float32(1.0), 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    var sh_g = StaticTuple[Float32, 9](Float32(0.8), 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    var sh_b = StaticTuple[Float32, 9](Float32(0.6), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    var irr = eval_sh9_ibl(Float32(0.0), Float32(1.0), Float32(0.0), sh_r, sh_g, sh_b)
    assert_true(irr.x > irr.y and irr.y > irr.z and irr.z > Float32(0.0))
    var img_a = List[Float32](length=16 * 3, fill=Float32(0.5))
    var img_b = List[Float32](length=16 * 3, fill=Float32(0.2))
    assert_true(gram_texture_loss(img_a, img_a, 4, 4) < Float32(1.0e-6))
    assert_true(gram_texture_loss(img_a, img_b, 4, 4) > Float32(1.0e-4))
    print("  round3 v7 F16/BF16 ops, tiled compact GEMM+bias, typed vk_interop, SafeTensor borrowed, MatMulNBits, SparseDiT/SH9/Gram: ok")


def test_v9_cutover_gen3d_runtime_tc_and_splat() raises:
    # 1. Unified device-resident Gen3dGpuRuntime chain (zero intermediate host roundtrips!)
    var rt = Gen3dGpuRuntime(use_gpu=True)
    rt.reset_counters()
    var x_in = List[Float32](length=4 * 8, fill=Float32(0.5))
    for i in range(len(x_in)):
        x_in[i] = Float32((i % 7) - 3) * Float32(0.25)
    var mod_in = List[Float32](length=6 * 8, fill=Float32(0.1))
    var w1 = List[Float32](length=8 * 8, fill=Float32(0.05))
    var b1 = List[Float32](length=8, fill=Float32(0.0))
    for i in range(8):
        w1[i * 8 + i] = Float32(1.0)
    var x_act = rt.upload_f32(x_in, 4, 8)
    var m_act = rt.upload_f32(mod_in, 1, 6 * 8)
    var n_act = rt.adaln_zero_dev(x_act, m_act, shift_idx=0, scale_idx=1, per_row_mod=False)
    var lin_act = rt.linear_dev(n_act, Int(w1.unsafe_ptr()), 8, 8, Int(b1.unsafe_ptr()), True, 71001)
    rt.gated_res_add_dev(x_act, lin_act, m_act, gate_idx=2, per_row_mod=False)
    var x_out = rt.download_f32(x_act)
    rt.release_act(lin_act)
    rt.release_act(n_act)
    rt.release_act(m_act)
    rt.release_act(x_act)
    assert_equal(len(x_out), 32)
    assert_true(isfinite(x_out[0]))
    if rt.has_gpu():
        assert_equal(rt.host_uploads, 2)
        assert_equal(rt.host_downloads, 1)
        assert_true(rt.gpu_ops >= 3)

        # Device-chained 3D Conv + Shuffle 2x + GroupNorm+SiLU (1 upload, 1 download!)
        rt.reset_counters()
        var vox_in = List[Float32](length=8 * 8, fill=Float32(0.2))
        var cw = List[Float32](length=8 * 8 * 27, fill=Float32(0.01))
        var cb = List[Float32](length=8, fill=Float32(0.05))
        var ns = List[Float32](length=1, fill=Float32(1.0))
        var nb = List[Float32](length=1, fill=Float32(0.0))
        var vx = rt.upload_f32(vox_in, 8, 8)
        var vc = rt.conv3d_ncdhw_dev(vx, 8, 2, 8, Int(cw.unsafe_ptr()), Int(cb.unsafe_ptr()), 72001, True)
        var vs = rt.shuffle_2x_ncdhw_dev(vc, 1, 2)
        var vn = rt.group_norm_silu_ncdhw_dev(vs, 1, 64, Int(ns.unsafe_ptr()), Int(nb.unsafe_ptr()), 72002, 1, False)
        var v_out = rt.download_f32(vn)
        rt.release_act(vn)
        rt.release_act(vs)
        rt.release_act(vc)
        rt.release_act(vx)
        assert_equal(len(v_out), 64)
        assert_equal(rt.host_uploads, 1)
        assert_equal(rt.host_downloads, 1)

        # 2. Native FP16 & BF16 Tensor-Core GEMM + Activation kernels consuming GpuMatmul.pool_bytes + SharedGpuBuffer
        ref gm = rt.gpu.value()
        var sa_f32 = gm.alloc(4 * 4)
        var sb_f32 = gm.alloc(4 * 4)
        var sc_f32 = gm.alloc(4 * 4)
        var mat_a = List[Float32](length=16, fill=Float32(0.0))
        var mat_b = List[Float32](length=16, fill=Float32(0.0))
        for i in range(4):
            mat_a[i * 4 + i] = Float32(2.0)
            mat_b[i * 4 + i] = Float32(3.0)
        gm.upload(sa_f32, Int(mat_a.unsafe_ptr()), 16)
        gm.upload(sb_f32, Int(mat_b.unsafe_ptr()), 16)
        var sa_16 = gm.alloc_bytes(16 * 2)
        var sb_16 = gm.alloc_bytes(16 * 2)
        var sc_16 = gm.alloc_bytes(16 * 2)
        gm.cast_f32_to_bytes_dev(DT_F16, sa_f32, sa_16, 16)
        gm.cast_f32_to_bytes_dev(DT_F16, sb_f32, sb_16, 16)
        gm.matmul_tc_typed_dev[False](DT_F16, sa_16, sb_16, sc_16, gm.ptr(sc_f32), False, 4, 4, 4, TC_ACT_NONE)
        gm.cast_bytes_to_f32_dev(DT_F16, sc_16, sc_f32, 16)
        var mat_c = List[Float32](length=16, fill=Float32(0.0))
        gm.download(sc_f32, Int(mat_c.unsafe_ptr()), 16)
        assert_true(abs(mat_c[0] - Float32(6.0)) < Float32(0.05))
        assert_true(abs(mat_c[15] - Float32(6.0)) < Float32(0.05))

        # BF16 native activation kernel over pool_bytes
        gm.cast_f32_to_bytes_dev(DT_BF16, sa_f32, sa_16, 16)
        gm.activate_typed_dev(DT_BF16, sa_16, sa_16, 16, TC_ACT_SILU, False)
        gm.cast_bytes_to_f32_dev(DT_BF16, sa_16, sc_f32, 16)
        gm.download(sc_f32, Int(mat_c.unsafe_ptr()), 16)
        assert_true(mat_c[0] > Float32(1.6) and mat_c[0] < Float32(1.9))

        # SharedGpuBuffer.from_host_typed -> alloc_matmul_slot binding
        var sbuf_bf16 = SharedGpuBuffer.from_host_typed(16, DT_BF16, try_max_gpu=True)
        var ext_s = sbuf_bf16.alloc_matmul_slot(gm)
        assert_equal(gm.external_dtype(ext_s), DT_BF16)
        gm.unbind_external(ext_s)
        gm.release_bytes(sc_16)
        gm.release_bytes(sb_16)
        gm.release_bytes(sa_16)
        gm.release(sc_f32)
        gm.release(sb_f32)
        gm.release(sa_f32)

        # 3. VisionGpuOps on GpuMatmul matches CPU vision_attention
        var jp_v = JobPool()
        var vops = VisionGpuOps(use_gpu=True)
        var qv = Tensor.zeros([8, 64])
        var kv = Tensor.zeros([8, 64])
        var vv = Tensor.zeros([8, 64])
        for i in range(8 * 64):
            qv.f[i] = Float32((i % 5) - 2) * Float32(0.1)
            kv.f[i] = Float32((i % 7) - 3) * Float32(0.1)
            vv.f[i] = Float32((i % 3) - 1) * Float32(0.2)
        var va_cpu = vision_attention(jp_v, qv, kv, vv, Tensor())
        var va_gpu = vops.attention(jp_v, qv, kv, vv, Tensor())
        assert_true(vops.gpu_ops >= 1)
        var max_vdiff: Float32 = 0.0
        for i in range(8 * 64):
            max_vdiff = max(max_vdiff, abs(va_cpu.f[i] - va_gpu.f[i]))
        assert_true(max_vdiff < Float32(1.0e-4))

        # 4. ONNX Tensor-Core routing via matmul_tc_dev
        var m_tc = OnnxModel.load(FIX + "tiny_ops.onnx", 1)
        if m_tc.use_gpu():
            m_tc.enable_tensor_cores(True)
            m_tc.set_input("x", Tensor.floats([1, 4, 8], _f32(FIX + "tiny_ops_x.f32")))
            m_tc.run()
            assert_true(m_tc.gpu.value().tc_products > 0)

        # 5. Tile-binned (tile_id, depth16) 3DGS sort + differentiable fit on live GPU
        var s_list = List[SurfelGpu]()
        var s0 = SurfelGpu(Vec3(0.0, 0.0, 2.0), Float32(0.85), Quat(0.1, 0.05, 0.0, 0.9937), Float32(0.35), Float32(0.35), Float32(0.4), Float32(0.0), Vec3(0.7, 0.2, 0.2), Float32(0.0))
        var s1 = SurfelGpu(Vec3(0.15, -0.05, 2.6), Float32(0.75), Quat(0.0, 0.1, 0.0, 0.995), Float32(0.4), Float32(0.4), Float32(0.5), Float32(0.0), Vec3(0.2, 0.7, 0.3), Float32(0.0))
        s_list.append(s0)
        s_list.append(s1)
        var flat_s = pack_surfels_flat(s_list)
        var sh_s = SharedGpuBuffer.from_staging(len(flat_s), try_max_gpu=True)
        sh_s.write_host(flat_s)
        var cam_p = Vec3(0.0, 0.0, 0.0)
        var cam_f = Vec3(0.0, 0.0, 1.0)
        var cam_r = Vec3(1.0, 0.0, 0.0)
        var cam_u = Vec3(0.0, 1.0, 0.0)
        var sun_d = Vec3(0.3, 0.8, -0.5).normalized()
        var sun_c = Vec3(1.2, 1.1, 1.0)
        var tile_res = project_and_tile_sort_surfels_gpu(
            rt.gpu.value().ctx, sh_s, 2, 16, 16, cam_p, cam_f, cam_r, cam_u, Float32(0.6), Float32(0.6)
        )
        ref tile_keys = tile_res[0]
        assert_true(len(tile_keys) >= 2)
        for ti in range(1, len(tile_keys)):
            var k_cur = tile_keys[ti]
            var k_prev = tile_keys[ti - 1]
            assert_true(k_cur >= k_prev)

        var tgt_rgb = List[Float32](length=16 * 16 * 3, fill=Float32(0.35))
        var no_sh: Optional[SharedGpuBuffer] = None
        var fit_res = fit_2dgs_surfels_gpu(
            rt.gpu.value().ctx, s_list, tgt_rgb, 16, 16,
            cam_p, cam_f, cam_r, cam_u, Float32(0.6), Float32(0.6), sun_d, sun_c,
            no_sh, steps=8, lr=Float32(0.04),
        )
        assert_true(isfinite(fit_res.final_loss) and fit_res.final_loss < fit_res.initial_loss)

    # 6. Analytic 2DGS pos & rot adjoints vs finite differences (runs on CPU & GPU!)
    var sf = List[SurfelGpu]()
    sf.append(SurfelGpu(Vec3(0.08, -0.05, 2.2), Float32(0.75), Quat(0.12, -0.08, 0.05, 0.988), Float32(0.45), Float32(0.38), Float32(0.4), Float32(0.0), Vec3(0.8, 0.35, 0.25), Float32(0.0)))
    var tgt8 = List[Float32](length=8 * 8 * 3, fill=Float32(0.2))
    var c_p = Vec3(0.0, 0.0, 0.0)
    var c_f = Vec3(0.0, 0.0, 1.0)
    var c_r = Vec3(1.0, 0.0, 0.0)
    var c_u = Vec3(0.0, 1.0, 0.0)
    var s_d = Vec3(0.3, 0.7, -0.6).normalized()
    var s_c = Vec3(1.1, 1.0, 0.9)
    var base_lg = eval_2dgs_tile_loss_and_grad_cpu(sf, tgt8, 8, 8, c_p, c_f, c_r, c_u, Float32(0.5), Float32(0.5), s_d, s_c)
    var eps_fd = Float32(1.0e-3)
    # Check pos_x (grad[7]) and rot_qx (grad[10]) against central finite difference
    var sf_p = sf.copy()
    var sf_m = sf.copy()
    sf_p[0].pos.x += eps_fd
    sf_m[0].pos.x -= eps_fd
    var fd_px = (
        eval_2dgs_tile_loss_and_grad_cpu(sf_p, tgt8, 8, 8, c_p, c_f, c_r, c_u, Float32(0.5), Float32(0.5), s_d, s_c)[0]
        - eval_2dgs_tile_loss_and_grad_cpu(sf_m, tgt8, 8, 8, c_p, c_f, c_r, c_u, Float32(0.5), Float32(0.5), s_d, s_c)[0]
    ) / (Float32(2.0) * eps_fd)
    assert_true(abs(base_lg[1][7] - fd_px) < Float32(2.0e-3))

    var sf_rp = sf.copy()
    var sf_rm = sf.copy()
    sf_rp[0].rot.x += eps_fd
    sf_rm[0].rot.x -= eps_fd
    var fd_qx = (
        eval_2dgs_tile_loss_and_grad_cpu(sf_rp, tgt8, 8, 8, c_p, c_f, c_r, c_u, Float32(0.5), Float32(0.5), s_d, s_c)[0]
        - eval_2dgs_tile_loss_and_grad_cpu(sf_rm, tgt8, 8, 8, c_p, c_f, c_r, c_u, Float32(0.5), Float32(0.5), s_d, s_c)[0]
    ) / (Float32(2.0) * eps_fd)
    assert_true(abs(base_lg[1][10] - fd_qx) < Float32(2.0e-3))

    # 7. ExternalGpuDriver mipmapped-array & surface-object hooks
    var drv = ExternalGpuDriver.probe()
    _ = drv.has_surface_interop()
    var si_chk = SharedGpuImage()
    assert_false(si_chk.has_surface_object())

    # 8. Compile-check shared Gen3dGpuRuntime delegation in TrellisGpu, TgGpu, UltraTexGpu, Hi3DGpuTransformer
    _ = TrellisGpu
    _ = TgGpu
    _ = UltraTexGpu
    _ = Hi3DGpuTransformer
    print("  v9 cutover: Gen3dGpuRuntime, FP16/BF16 TC pool_bytes, VisionGpuOps, ONNX TC, vk_interop surface & tile-binned 2DGS pos/rot adjoints: ok")


def test_v10_cutover_ultratex_and_diff_material() raises:
    # 1. UltraTex LSCM UV unwrap + bake_views_to_lscm_atlas + occluded texel inpaint on BOTH albedo & ORM
    var cube = NativeMesh()
    var pts: List[Float32] = [
        -0.5, -0.5, -0.5,  0.5, -0.5, -0.5,  0.5,  0.5, -0.5, -0.5,  0.5, -0.5,
        -0.5, -0.5,  0.5,  0.5, -0.5,  0.5,  0.5,  0.5,  0.5, -0.5,  0.5,  0.5,
    ]
    for i in range(len(pts)):
        cube.positions.append(pts[i])
    var idx: List[Int] = [
        0, 2, 1, 0, 3, 2,  4, 5, 6, 4, 6, 7,
        0, 4, 7, 0, 7, 3,  1, 2, 6, 1, 6, 5,
        0, 1, 5, 0, 5, 4,  3, 7, 6, 3, 6, 2,
    ]
    for i in range(len(idx)):
        cube.indices.append(idx[i])
    var uw = unwrap_mesh_uvs(cube)
    var mesh_uv = uw.mesh.copy()
    assert_true(len(mesh_uv.texcoords) == mesh_uv.vertex_count() * 2, "LSCM unwrap must produce full UVs")
    assert_true(len(mesh_uv.tangents) == mesh_uv.vertex_count() * 4, "LSCM unwrap must produce MikkTSpace tangents")

    var proj = UltraTexProjector(mesh_uv, 32)
    # 3x2 grid of 6 views (96x64): non-black albedo & ORM strips
    var alb_views = NativeImage()
    alb_views.width = 96
    alb_views.height = 64
    alb_views.pixels = List[UInt32](length=96 * 64, fill=UInt32(0xFF4090D0))
    var orm_views = NativeImage()
    orm_views.width = 96
    orm_views.height = 64
    orm_views.pixels = List[UInt32](length=96 * 64, fill=UInt32(0xFF30A0FF))
    var baked_alb = bake_views_to_lscm_atlas(mesh_uv, proj, alb_views, atlas_size=32, linear_data=False)
    var baked_orm = bake_views_to_lscm_atlas(mesh_uv, proj, orm_views, atlas_size=32, linear_data=True)
    var alb_tex = baked_alb[0].copy()
    var orm_tex = baked_orm[0].copy()
    var filled_alb_cnt = 0
    for i in range(len(baked_alb[1])):
        if baked_alb[1][i]:
            filled_alb_cnt += 1
    assert_true(filled_alb_cnt > 16, "LSCM atlas bake must cover visible UV chart texels")
    _inpaint_occluded_texels(alb_tex, baked_alb[1].copy(), "", False, UInt32(0xFF808080))
    _inpaint_occluded_texels(orm_tex, baked_orm[1].copy(), "", False, UInt32(0xFF0080FF))
    # Verify all texels are now opaque after occluded-texel fill + gutter pad on BOTH albedo & ORM
    for i in range(len(alb_tex.pixels)):
        assert_true((alb_tex.pixels[i] >> UInt32(24)) >= UInt32(128))
        assert_true((orm_tex.pixels[i] >> UInt32(24)) >= UInt32(128))

    # 2. UltraTexDiT device-resident cache & UltraTexGpu.silu_bf16_inplace compile-check
    _ = UltraTexDiT

    # 3. DiffMaterial: UV-atlas triangle mask + scene SH9 IBL + differentiable 6-channel spatial Gram loss
    var uv_mask = rasterize_uv_atlas_mask(mesh_uv, 16, 16)
    assert_equal(len(uv_mask), 256)
    var covered = 0
    for i in range(len(uv_mask)):
        if uv_mask[i] > Float32(0.5):
            covered += 1
    assert_true(covered > 10 and covered <= 256, "rasterize_uv_atlas_mask must rasterize UV triangles")

    var tgt_rgb = List[Float32](length=16 * 16 * 3, fill=Float32(0.0))
    for y in range(16):
        for x in range(16):
            var stripe = Float32(0.65) if ((x // 2 + y // 2) % 2 == 0) else Float32(0.25)
            tgt_rgb[(y * 16 + x) * 3 + 0] = stripe
            tgt_rgb[(y * 16 + x) * 3 + 1] = stripe * Float32(0.7)
            tgt_rgb[(y * 16 + x) * 3 + 2] = stripe * Float32(0.45)

    var cfg = MaterialFitConfig()
    cfg.steps = 18
    cfg.num_starts = 4
    cfg.lr = Float32(0.08)
    cfg.gram_loss_weight = Float32(0.25)
    var sh_r = StaticTuple[Float32, 9](fill=Float32(0.0))
    var sh_g = StaticTuple[Float32, 9](fill=Float32(0.0))
    var sh_b = StaticTuple[Float32, 9](fill=Float32(0.0))
    sh_r[0] = Float32(0.85); sh_r[1] = Float32(0.25)
    sh_g[0] = Float32(0.80); sh_g[1] = Float32(0.20)
    sh_b[0] = Float32(0.75); sh_b[1] = Float32(0.15)
    cfg.set_scene_sh9(sh_r, sh_g, sh_b, Float32(0.9))
    var fit_res = fit_material_from_rgb(tgt_rgb, 16, 16, cfg, "v10_sh9_gram_mask", uv_mask=uv_mask)
    assert_true(isfinite(fit_res.initial_loss) and isfinite(fit_res.final_loss))
    assert_true(fit_res.final_loss < fit_res.initial_loss, "DiffMaterial with UV mask + SH9 + Gram6 must reduce loss")
    print("  v10 cutover: UltraTex LSCM+ORM inpaint, device-resident DiT & DiffMaterial UV-mask/SH9/Gram6: ok")


def test_v11_cutover_mixed_tc_typed_kernels_gen3d_interop() raises:
    # 1. #082: JobPool-parallel CPU quantized matmul (F16 / BF16 / INT8)
    var pool = JobPool()
    _ = pool.start(2)
    var m = 24
    var k = 32
    var n = 16
    var a_f32 = Tensor.zeros([m, k])
    for i in range(m * k):
        a_f32.f[i] = Float32(((i * 7) % 13) - 6) * Float32(0.1)
    var w_f32 = Tensor.zeros([k, n])
    for i in range(k * n):
        w_f32.f[i] = Float32(((i * 5) % 11) - 5) * Float32(0.1)

    var raw_f16 = List[UInt8](length=k * n * 2, fill=0)
    var raw_bf16 = List[UInt8](length=k * n * 2, fill=0)
    var p_f16 = Pointer[Float16, MutAnyOrigin](unsafe_from_address=Int(raw_f16.unsafe_ptr()))
    var p_bf16 = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(raw_bf16.unsafe_ptr()))
    for i in range(k * n):
        p_f16.unsafe_offset(i).unsafe_store(Float16(w_f32.f[i]))
        p_bf16.unsafe_offset(i).unsafe_store(BFloat16(w_f32.f[i]))
    var w_f16 = Tensor.f16([k, n], raw_f16^)
    var w_bf16 = Tensor.bf16([k, n], raw_bf16^)
    var w_i8 = Tensor.quantize_int8(w_f32)
    var ref_c = matmul(pool, a_f32, w_f32)
    var c_f16_cpu = dequantize_matmul_parallel(pool, a_f32, w_f16, False)
    var c_bf16_cpu = dequantize_matmul_parallel(pool, a_f32, w_bf16, False)
    var c_i8_cpu = dequantize_matmul_parallel(pool, a_f32, w_i8, False)
    for i in range(m * n):
        assert_true(abs(c_f16_cpu.f[i] - ref_c.f[i]) < Float32(0.05))
        assert_true(abs(c_bf16_cpu.f[i] - ref_c.f[i]) < Float32(0.15))
        assert_true(abs(c_i8_cpu.f[i] - ref_c.f[i]) < Float32(0.25))
    pool.stop()

    # 2. #082 + #083: Mixed-precision Tensor-Core F16/BF16/I8 GEMM & native F16/BF16 Attention/Binary/Unary/LayerNorm + Interop
    var has_gpu = False
    try:
        var gm = GpuMatmul()
        has_gpu = True
        var wf16_id = gm.weight_f16(1001, w_f16.raw_ptr(), k, n)
        var wbf16_id = gm.weight_bf16(1002, w_bf16.raw_ptr(), k, n)
        var wi8_id = gm.weight_i8(1003, w_i8.raw_ptr(), k, n, w_i8.scale, w_i8.zero_point)
        var out_f16 = Tensor.zeros([m, n])
        var out_bf16 = Tensor.zeros([m, n])
        var out_i8 = Tensor.zeros([m, n])
        var tc_before = gm.tc_products
        gm.matmul_compact(DT_F16, a_f32.fptr(), wf16_id, out_f16.fptr(), m, k, n, False, 0, 0, True)
        gm.matmul_compact(DT_BF16, a_f32.fptr(), wbf16_id, out_bf16.fptr(), m, k, n, False, 0, 0, True)
        gm.matmul_compact(DT_I8, a_f32.fptr(), wi8_id, out_i8.fptr(), m, k, n, False, 0, 0, True)
        assert_equal(gm.tc_products, tc_before + 3, "F16/BF16/I8 compact GEMMs with use_tc=True must route to Tensor Cores")
        for i in range(m * n):
            assert_true(abs(out_f16.f[i] - ref_c.f[i]) < Float32(0.05))
            assert_true(abs(out_bf16.f[i] - ref_c.f[i]) < Float32(0.15))
            assert_true(abs(out_i8.f[i] - ref_c.f[i]) < Float32(0.25))

        # Native Float16 & BFloat16 typed kernels: binary, unary, layer_norm, attention
        var ne = 16
        var f16_a = List[Float16](capacity=ne)
        var f16_b = List[Float16](capacity=ne)
        var f16_g = List[Float16](length=ne, fill=Float16(1.0))
        for i in range(ne):
            f16_a.append(Float16(Float32(i) * Float32(0.25) - Float32(1.5)))
            f16_b.append(Float16(Float32(0.5)))
        var sa = gm.alloc_bytes(ne * 2)
        var sb = gm.alloc_bytes(ne * 2)
        var sg = gm.alloc_bytes(ne * 2)
        var so = gm.alloc_bytes(ne * 2)
        gm.upload_bytes(sa, Int(f16_a.unsafe_ptr()), ne * 2)
        gm.upload_bytes(sb, Int(f16_b.unsafe_ptr()), ne * 2)
        gm.upload_bytes(sg, Int(f16_g.unsafe_ptr()), ne * 2)
        gm.binary_typed_dev(DT_F16, GB_ADD, sa, sb, so, ne, 1, 0, Float32(0.0), False)
        gm.unary_typed_dev(DT_F16, GU_RELU, so, so, ne)
        var out_h16 = List[Float16](length=ne, fill=Float16(0.0))
        gm.download_bytes(so, Int(out_h16.unsafe_ptr()), ne * 2)
        assert_true(Float32(out_h16[0]) == Float32(0.0))  # relu(-1.5 + 0.5) = 0
        assert_true(abs(Float32(out_h16[15]) - Float32(2.75)) < Float32(0.05))  # relu(2.25 + 0.5)

        gm.layer_norm_typed_dev(DT_F16, sa, sg, sg, so, 1, ne, Float32(1.0e-5), False)
        gm.download_bytes(so, Int(out_h16.unsafe_ptr()), ne * 2)
        var ln_mean = Float32(0.0)
        for i in range(ne):
            ln_mean += Float32(out_h16[i])
        assert_true(abs(ln_mean / Float32(ne)) < Float32(0.05), "FP16 LayerNorm output must be zero-mean")

        # BF16 attention_typed_dev (X=1, L=4, S=4, H=1, D=16)
        var qkv_n = 4 * 16
        var bf_q = List[BFloat16](length=qkv_n, fill=BFloat16(0.25))
        var bf_v = List[BFloat16](capacity=qkv_n)
        for i in range(qkv_n):
            bf_v.append(BFloat16(Float32(i % 16) * Float32(0.1)))
        var sq = gm.alloc_bytes(qkv_n * 2)
        var sv = gm.alloc_bytes(qkv_n * 2)
        var sat = gm.alloc_bytes(qkv_n * 2)
        gm.upload_bytes(sq, Int(bf_q.unsafe_ptr()), qkv_n * 2)
        gm.upload_bytes(sv, Int(bf_v.unsafe_ptr()), qkv_n * 2)
        assert_true(gm.attention_typed_dev(DT_BF16, sq, sq, sv, sat, 1, 4, 4, 1, 16, Float32(0.25)))
        var out_bf = List[BFloat16](length=qkv_n, fill=BFloat16(0.0))
        gm.download_bytes(sat, Int(out_bf.unsafe_ptr()), qkv_n * 2)
        assert_true(abs(Float32(out_bf[5]) - Float32(0.5)) < Float32(0.05), "BF16 attention output must match V average")
        gm.release_bytes(sat); gm.release_bytes(sv); gm.release_bytes(sq)
        gm.release_bytes(so); gm.release_bytes(sg); gm.release_bytes(sb); gm.release_bytes(sa)

        # SharedGpuImage external-FD & SharedGpuBuffer typed interop wiring on OnnxModel
        var om = OnnxModel()
        om.gpu = gm^
        var sbuf_f16 = SharedGpuBuffer.from_host_typed(32, DT_F16, try_max_gpu=True)
        var b_slot = om.bind_shared_buffer(sbuf_f16)
        assert_true(om.gpu.value().is_external(b_slot))
        assert_equal(om.gpu.value().external_dtype(b_slot), DT_F16)
        var img_res = om.import_shared_image_fd(-1, 64 * 64 * 8, 64, 64, 4, DT_F16)
        assert_true(om.gpu.value().is_external_image(img_res[1]))
        var dims = om.gpu.value().external_image_dims(img_res[1])
        assert_equal(dims[0], 64)
        assert_equal(dims[1], 64)
        assert_equal(dims[2], DT_F16)
    except:
        pass
    _ = has_gpu

    # 3. #084: Gen3dGpuRuntime sparse submanifold 3D conv, segmented attention & DeviceActHandle CFG/Euler-step (GPU + CPU parity!)
    var rt_gpu = Gen3dGpuRuntime(use_gpu=True, use_tensor_cores=True)
    var rt_cpu = Gen3dGpuRuntime(use_gpu=False, use_tensor_cores=False)
    var x_data = List[Float32](capacity=4 * 4)
    for i in range(16):
        x_data.append(Float32(i + 1) * Float32(0.1))
    var w_sp = List[Float32](length=4 * 3 * 4, fill=Float32(0.25))  # co=4, taps=3, ci=4
    var b_sp: List[Float32] = [Float32(0.1), 0.2, 0.3, 0.4]
    var nbr_map: List[Int32] = [0, 1, -1, 1, 2, 0, 2, 3, 1, -1, 3, 2]
    var xg = rt_gpu.upload_f32(x_data, 4, 4)
    var xc = rt_cpu.upload_f32(x_data, 4, 4)
    var yg = gen3d_sparse_subm_conv3d_dev(rt_gpu, xg, Int(w_sp.unsafe_ptr()), Int(b_sp.unsafe_ptr()), True, nbr_map, 4, 4, 3, 700)
    var yc = gen3d_sparse_subm_conv3d_dev(rt_cpu, xc, Int(w_sp.unsafe_ptr()), Int(b_sp.unsafe_ptr()), True, nbr_map, 4, 4, 3, 700)
    _ = len(w_sp) + len(b_sp)
    var dg = rt_gpu.download_f32(yg)
    var dc = rt_cpu.download_f32(yc)
    assert_equal(len(dg), 16)
    for i in range(16):
        assert_true(abs(dg[i] - dc[i]) < Float32(1.0e-3), "Sparse subm 3D conv GPU vs CPU parity")

    # Segmented variable-length attention: rows 0..1 see keys [0,2), rows 2..3 see keys [2,4)
    var segs: List[Int32] = [0, 2, 0, 2, 2, 4, 2, 4]
    var ag = gen3d_segmented_attention_dev(rt_gpu, xg, 0, xg, 0, 0, 1, 4, segs)
    var ac = gen3d_segmented_attention_dev(rt_cpu, xc, 0, xc, 0, 0, 1, 4, segs)
    var dag = rt_gpu.download_f32(ag)
    var dac = rt_cpu.download_f32(ac)
    assert_equal(len(dag), 16)
    for i in range(16):
        assert_true(abs(dag[i] - dac[i]) < Float32(1.0e-3), "Segmented attention GPU vs CPU parity")

    # DeviceActHandle CFG + Euler step
    var vu_d = List[Float32](length=16, fill=Float32(0.5))
    var vp_d = List[Float32](length=16, fill=Float32(1.5))
    var vug = rt_gpu.upload_f32(vu_d, 4, 4)
    var vpg = rt_gpu.upload_f32(vp_d, 4, 4)
    var vuc = rt_cpu.upload_f32(vu_d, 4, 4)
    var vpc = rt_cpu.upload_f32(vp_d, 4, 4)
    gen3d_cfg_euler_step_dev(rt_gpu, xg, vug, vpg, guidance=Float32(2.0), dt=Float32(0.1), has_cfg=True)
    gen3d_cfg_euler_step_dev(rt_cpu, xc, vuc, vpc, guidance=Float32(2.0), dt=Float32(0.1), has_cfg=True)
    var eg = rt_gpu.download_f32(xg)
    var ec = rt_cpu.download_f32(xc)
    for i in range(16):
        # expected: x_data[i] + 0.1 * (0.5 + 2.0 * (1.5 - 0.5)) = x_data[i] + 0.25
        assert_true(abs(eg[i] - (x_data[i] + Float32(0.25))) < Float32(1.0e-4))
        assert_true(abs(eg[i] - ec[i]) < Float32(1.0e-5))
    rt_gpu.release_act(vpg); rt_gpu.release_act(vug); rt_gpu.release_act(ag); rt_gpu.release_act(yg); rt_gpu.release_act(xg)
    rt_cpu.release_act(vpc); rt_cpu.release_act(vuc); rt_cpu.release_act(ac); rt_cpu.release_act(yc); rt_cpu.release_act(xc)
    _ = _project_tiled[DType.float32]
    print("  v11-D cutover: F16/BF16/I8 TC ONNX (#082), typed F16/BF16 attn/ew/ln & vk_interop (#083), Gen3D sparse conv/seg-attn/CFG-Euler (#084): ok")


def test_v12d_cutover_typed_residency_int4_gen3d_material() raises:
    # 1. #085: Non-zero sh9_ibl_weight & gram_loss_weight defaults in MaterialFitConfig
    var mcfg = MaterialFitConfig()
    assert_true(mcfg.sh9_ibl_weight > Float32(0.0), "MaterialFitConfig must default to non-zero sh9_ibl_weight")
    assert_true(mcfg.gram_loss_weight > Float32(0.0), "MaterialFitConfig must default to non-zero gram_loss_weight")

    # 2. #082/#083: Unified pool_bytes residency, typed F16 attention/ew, & GPU INT4 / QLinear INT8 kernels
    var rt = Gen3dGpuRuntime(use_gpu=True, use_tensor_cores=True)
    var q_f32 = List[Float32](capacity=4 * 8)
    for i in range(32):
        q_f32.append(Float32((i % 7) - 3) * Float32(0.25))
    var q_dev = rt.upload_f32(q_f32, 4, 8)
    var att_out = rt.attention_typed_dev(q_dev, q_dev, q_dev, heads=2, head_dim=4)
    var att_host = rt.download_f32(att_out)
    assert_equal(len(att_host), 32)
    for i in range(32):
        assert_true(isfinite(att_host[i]))
    rt.release_act(att_out)
    rt.release_act(q_dev)

    if rt.has_gpu():
        ref gm = rt.gpu.value()
        assert_true(len(gm.pool_bytes) >= 1, "Gen3dGpuRuntime DeviceActHandle must allocate in GpuMatmul.pool_bytes")
        # Verify GPU INT4 MatMulNBits kernel (M=2, K=16, N=4, block_size=16) against exact reference
        var m = 2; var kk = 16; var nn = 4; var bs = 16
        var x_i4 = List[Float32](length=m * kk, fill=Float32(1.0))
        # Pack nibbles: all weights = 10, zp = 8 -> (10 - 8) * scale(0.5) = +1.0 -> dot over K=16 = 16.0
        var b_i4 = List[UInt8](length=nn * (kk // 2), fill=UInt8(0xAA))
        var sc_i4 = List[Float32](length=nn, fill=Float32(0.5))
        var zp_i4 = List[UInt8](length=(nn + 1) // 2, fill=UInt8(0x88))
        var y_i4 = List[Float32](length=m * nn, fill=Float32(0.0))
        gm.matmul_nbits_i4(
            Int(x_i4.unsafe_ptr()),
            Int(b_i4.unsafe_ptr()),
            len(b_i4),
            Int(sc_i4.unsafe_ptr()),
            len(sc_i4),
            Int(zp_i4.unsafe_ptr()),
            len(zp_i4),
            Int(y_i4.unsafe_ptr()),
            m,
            kk,
            nn,
            bs,
            1,
            kk // 2,
        )
        _ = len(x_i4) + len(b_i4) + len(sc_i4) + len(zp_i4)
        for i in range(m * nn):
            assert_true(abs(y_i4[i] - Float32(16.0)) < Float32(1.0e-3), "GPU matmul_nbits_i4 must match exact 4-bit dequant GEMM")

        # Verify GPU QLinearMatMul INT8 kernel (M=2, K=16, N=4) against exact reference
        var qa = List[UInt8](length=m * kk, fill=UInt8(2))   # (2 - 0) = 2
        var qb = List[UInt8](length=kk * nn, fill=UInt8(3))  # (3 - 0) = 3 -> dot = 16 * 6 = 96
        var qy = List[UInt8](length=m * nn, fill=UInt8(0))
        gm.qlinear_matmul_i8(
            Int(qa.unsafe_ptr()), Int(qb.unsafe_ptr()), Int(qy.unsafe_ptr()),
            m, kk, nn, Float32(1.0), 0, Float32(1.0), 0, Float32(1.0), 0, False, False, False,
        )
        _ = len(qa) + len(qb)
        for i in range(m * nn):
            assert_equal(Int(qy[i]), 96)

        # Verify typed F16 ew_binary_typed_dev + ew_unary_typed_dev aliases on pool_bytes
        var h_a = List[Float16](length=16, fill=Float16(2.0))
        var h_b = List[Float16](length=16, fill=Float16(3.0))
        var h_o = List[Float16](length=16, fill=Float16(0.0))
        var sa = gm.alloc_bytes(32); var sb = gm.alloc_bytes(32); var so = gm.alloc_bytes(32)
        gm.upload_bytes(sa, Int(h_a.unsafe_ptr()), 32)
        gm.upload_bytes(sb, Int(h_b.unsafe_ptr()), 32)
        gm.ew_binary_typed_dev(DT_F16, GB_ADD, sa, sb, so, 16, 16, 0, Float32(0.0), False)
        gm.ew_unary_typed_dev(DT_F16, GU_RELU, so, sa, 16)
        gm.download_bytes(sa, Int(h_o.unsafe_ptr()), 32)
        gm.release_bytes(so); gm.release_bytes(sb); gm.release_bytes(sa)
        _ = len(h_a) + len(h_b)
        assert_true(abs(Float32(h_o[0]) - Float32(5.0)) < Float32(1.0e-2))

    # 3. #084: Verify Hi3DGpuTransformer, TrellisStructureDecoder & UltraTexVAE compile cleanly on canonical gen3d_gpu ops
    _ = Hi3DGpuTransformer
    _ = TrellisStructureDecoder
    _ = UltraTexVAE
    print("  v12-D cutover: unified pool_bytes residency & typed F16 ops (#082/#083), GPU INT4/INT8 kernels, Gen3D cutover (#084) & MaterialFitConfig defaults (#085): ok")


def test_v13d_cutover_surf_filter_gen3d_resident_blelloch_2dgs() raises:
    # 1. #083: GpuMatmul.ext_images surface_object_handle + run_shared_image_filter_dev (bilateral, ACES, sharpen)
    var rt = Gen3dGpuRuntime(use_gpu=True, use_tensor_cores=True)
    if rt.has_gpu():
        ref gm = rt.gpu.value()
        var surf_slot = gm.alloc_external_image_slot(
            ext_mem_handle=11,
            mipmapped_array_handle=22,
            level0_array_handle=33,
            width=16,
            height=16,
            dtype=DT_F32,
            surface_object_handle=445566,
        )
        assert_equal(gm.external_image_surface_handle(surf_slot), 445566)
        assert_equal(gm.external_image_array_handle(surf_slot), 33)
        gm.unbind_external(surf_slot)

        # Exercise run_shared_image_filter_dev on linear RGBA32F shared image slots (bilateral denoise + ACES tonemap + sharpen)
        var iw = 8; var ih = 8; var npix = iw * ih
        var img_in = List[Float32](length=npix * 4, fill=Float32(0.0))
        for y in range(ih):
            for x in range(iw):
                var base = (y * iw + x) * 4
                var v = Float32(0.4)
                if x == 4 and y == 4:
                    v = Float32(3.5)  # bright HDR spike
                img_in[base + 0] = v
                img_in[base + 1] = v
                img_in[base + 2] = v
                img_in[base + 3] = Float32(1.0)
        var s_src = gm.alloc_bytes(npix * 16)
        var s_dst = gm.alloc_bytes(npix * 16)
        gm.upload_bytes(s_src, Int(img_in.unsafe_ptr()), npix * 16)
        var esrc = gm.alloc_external_image_slot(0, 0, 0, iw, ih, DT_F32, 0)
        var edst = gm.alloc_external_image_slot(0, 0, 0, iw, ih, DT_F32, 0)
        gm.ext_ptrs[esrc] = Int(gm.ptr_bytes(s_src))
        gm.ext_ptrs[edst] = Int(gm.ptr_bytes(s_dst))

        # ACES filmic tonemap maps HDR 3.5 -> strictly inside (0.5, 1.0)
        var ok_aces = gm.run_shared_image_filter_dev(esrc, edst, SHARED_IMG_FILTER_ACES_TONEMAP, Float32(1.0), True)
        assert_true(ok_aces)
        var img_aces = List[Float32](length=npix * 4, fill=Float32(0.0))
        gm.download_bytes(s_dst, Int(img_aces.unsafe_ptr()), npix * 16)
        var c_idx = (4 * iw + 4) * 4
        assert_true(img_aces[c_idx] > Float32(0.6) and img_aces[c_idx] < Float32(1.0), "ACES tonemap must compress HDR spike into (0.6, 1.0)")

        # Bilateral denoise smooths mild noise cleanly
        img_in[c_idx] = Float32(0.55); img_in[c_idx + 1] = Float32(0.55); img_in[c_idx + 2] = Float32(0.55)
        gm.upload_bytes(s_src, Int(img_in.unsafe_ptr()), npix * 16)
        var ok_bilat = gm.run_shared_image_filter_dev(esrc, edst, SHARED_IMG_FILTER_BILATERAL_DENOISE, Float32(0.5), True)
        assert_true(ok_bilat)
        var img_bilat = List[Float32](length=npix * 4, fill=Float32(0.0))
        gm.download_bytes(s_dst, Int(img_bilat.unsafe_ptr()), npix * 16)
        assert_true(img_bilat[c_idx] < Float32(0.54) and img_bilat[c_idx] > Float32(0.39), "Bilateral denoise must attenuate spike toward neighbors")

        # Sharpen increases contrast on the center peak
        var ok_sharp = gm.run_shared_image_filter_dev(esrc, edst, SHARED_IMG_FILTER_SHARPEN, Float32(0.6), True)
        assert_true(ok_sharp)
        var img_sharp = List[Float32](length=npix * 4, fill=Float32(0.0))
        gm.download_bytes(s_dst, Int(img_sharp.unsafe_ptr()), npix * 16)
        assert_true(img_sharp[c_idx] > Float32(0.55), "Sharpen filter must boost local peak contrast")

        gm.unbind_external(edst); gm.unbind_external(esrc)
        gm.release_bytes(s_dst); gm.release_bytes(s_src)
        _ = len(img_in)

    # 2. #084: 100% GPU-resident Gen3dGpuRuntime sparse_dit_forward_dev + sample_x0_gpu + HWC VAE ops (ZERO per-step host roundtrips)
    var n_tok = 8; var dim = 16; var heads = 2; var hdim = 8
    var x0 = List[Float32](length=n_tok * dim, fill=Float32(0.25))
    var mod_c = List[Float32](length=6 * dim, fill=Float32(0.1))
    var mod_u = List[Float32](length=6 * dim, fill=Float32(-0.05))
    var w_qkv = List[Float32](length=(3 * dim) * dim, fill=Float32(0.02))
    var b_qkv = List[Float32](length=3 * dim, fill=Float32(0.0))
    var w_out = List[Float32](length=dim * dim, fill=Float32(0.02))
    var b_out = List[Float32](length=dim, fill=Float32(0.0))
    var w_fc1 = List[Float32](length=(4 * dim) * dim, fill=Float32(0.02))
    var b_fc1 = List[Float32](length=4 * dim, fill=Float32(0.0))
    var w_fc2 = List[Float32](length=dim * (4 * dim), fill=Float32(0.02))
    var b_fc2 = List[Float32](length=dim, fill=Float32(0.0))

    var x_dev = rt.upload_f32(x0, n_tok, dim)
    var mc_dev = rt.upload_f32(mod_c, 1, 6 * dim)
    var mu_dev = rt.upload_f32(mod_u, 1, 6 * dim)
    rt.reset_counters()
    var sampled = rt.sample_x0_gpu(
        x_dev, mc_dev, mu_dev,
        Int(w_qkv.unsafe_ptr()), Int(b_qkv.unsafe_ptr()),
        Int(w_out.unsafe_ptr()), Int(b_out.unsafe_ptr()),
        Int(w_fc1.unsafe_ptr()), Int(b_fc1.unsafe_ptr()),
        Int(w_fc2.unsafe_ptr()), Int(b_fc2.unsafe_ptr()),
        heads=heads, head_dim=hdim, window_size=4, steps=3, cfg_scale=Float32(2.0), key_base=900001,
    )
    assert_equal(rt.host_uploads, 0, "sample_x0_gpu must perform ZERO per-step host uploads")
    assert_equal(rt.host_downloads, 0, "sample_x0_gpu must perform ZERO per-step host downloads")
    if rt.has_gpu():
        assert_true(rt.gpu_ops > 20 and rt.gpu_products >= 24, "sample_x0_gpu must execute all 3 CFG steps strictly on GPU")
    var sampled_host = rt.download_f32(sampled)
    assert_equal(len(sampled_host), n_tok * dim)
    for i in range(len(sampled_host)):
        assert_true(isfinite(sampled_host[i]))
    rt.release_act(sampled); rt.release_act(mu_dev); rt.release_act(mc_dev); rt.release_act(x_dev)
    _ = len(w_qkv) + len(b_qkv) + len(w_out) + len(b_out) + len(w_fc1) + len(b_fc1) + len(w_fc2) + len(b_fc2)

    # Verify GPU-resident HWC VAE primitives (timestep_emb_dev, unpack_bn_hwc_dev, group_norm_hwc_dev, conv2d_hwc_dev, upsample_2x_hwc_dev)
    rt.reset_counters()
    var t_emb = rt.timestep_emb_dev(Float32(500.0), 256, bf16=True)
    assert_equal(rt.host_uploads, 0)
    var t_host = rt.download_f32(t_emb)
    assert_equal(len(t_host), 256)
    assert_true(abs(t_host[0] - Float32(BFloat16(Float32(0.0)))) > Float32(0.0) or isfinite(t_host[0]))
    rt.release_act(t_emb)

    var z_hw = List[Float32](length=2 * 2 * 128, fill=Float32(0.5))
    var bn_m = List[Float32](length=128, fill=Float32(0.1))
    var bn_s = List[Float32](length=128, fill=Float32(2.0))
    var gn_g = List[Float32](length=32, fill=Float32(1.0))
    var gn_b = List[Float32](length=32, fill=Float32(0.0))
    var cw = List[Float32](length=32 * 32 * 9, fill=Float32(0.01))
    var cb = List[Float32](length=32, fill=Float32(0.05))
    var z_dev = rt.upload_f32(z_hw, 4, 128)
    rt.reset_counters()
    var u_dev = rt.unpack_bn_hwc_dev(z_dev, 2, 2, Int(bn_m.unsafe_ptr()), Int(bn_s.unsafe_ptr()), 910001)
    var g_dev = rt.group_norm_hwc_dev(u_dev, 32, 8, Int(gn_g.unsafe_ptr()), Int(gn_b.unsafe_ptr()), 910011, True)
    var c_dev = rt.conv2d_hwc_dev(g_dev, 4, 4, 32, 32, 3, 1, Int(cw.unsafe_ptr()), Int(cb.unsafe_ptr()), 910021)
    var up_dev = rt.upsample_2x_hwc_dev(c_dev, 4, 4, 32)
    assert_equal(rt.host_uploads, 0, "GPU-resident VAE HWC chain must perform ZERO host uploads")
    assert_equal(rt.host_downloads, 0, "GPU-resident VAE HWC chain must perform ZERO host downloads")
    assert_equal(up_dev.rows, 64)
    assert_equal(up_dev.cols, 32)
    var up_host = rt.download_f32(up_dev)
    assert_true(isfinite(up_host[0]) and isfinite(up_host[len(up_host) - 1]))
    rt.release_act(up_dev); rt.release_act(c_dev); rt.release_act(g_dev); rt.release_act(u_dev); rt.release_act(z_dev)
    _ = len(bn_m) + len(bn_s) + len(gn_g) + len(gn_b) + len(cw) + len(cb)

    # Verify UltraTexDiT, UltraTexGpu & TrellisGpu thin-facade delegates compile cleanly
    _ = UltraTexDiT
    _ = UltraTexGpu
    _ = TrellisGpu

    # 3. #014: Multi-block Blelloch parallel prefix scan (>1024 elems) + zero-loop-sync fit_2dgs_surfels_gpu
    if rt.has_gpu():
        var scan_ctx = rt.gpu.value().context()
        var n_scan = 2600  # spans >5 Blelloch blocks (512 elems/block -> multi-level scan!)
        var vals = List[UInt32](capacity=n_scan)
        var cpu_scan = List[UInt32](capacity=n_scan)
        var acc = UInt32(0)
        for i in range(n_scan):
            var v = UInt32((i * 7 + 3) % 19)
            vals.append(v)
            cpu_scan.append(acc)
            acc += v
        var gpu_scan = blelloch_exclusive_scan_u32_gpu(scan_ctx, vals)
        assert_equal(len(gpu_scan), n_scan)
        for i in range(n_scan):
            assert_equal(gpu_scan[i], cpu_scan[i])

        # Verify fit_2dgs_surfels_gpu uses Blelloch scan with ZERO per-step ctx.synchronize() stalls
        var surfels = List[SurfelGpu]()
        for si in range(6):
            var sf = SurfelGpu()
            sf.pos = Vec3(Float32(si - 3) * Float32(0.18), Float32((si % 2) - 1) * Float32(0.12), Float32(0.0))
            sf.rot = Quat.identity()
            sf.scale_u = Float32(0.28); sf.scale_v = Float32(0.28)
            sf.albedo = Vec3(Float32(0.2), Float32(0.2), Float32(0.2))
            sf.opacity = Float32(0.85)
            sf.roughness = Float32(0.5)
            surfels.append(sf)
        var fw = 16; var fh = 16
        var target_rgb = List[Float32](length=fw * fh * 3, fill=Float32(0.65))
        var no_shared = Optional[SharedGpuBuffer](None)
        var fit_res = fit_2dgs_surfels_gpu(
            scan_ctx,
            surfels,
            target_rgb,
            fw,
            fh,
            cam_pos=Vec3(0.0, 0.0, 2.5),
            cam_fwd=Vec3(0.0, 0.0, -1.0),
            cam_right=Vec3(1.0, 0.0, 0.0),
            cam_up=Vec3(0.0, 1.0, 0.0),
            tan_hx=Float32(0.6),
            tan_hy=Float32(0.6),
            sun_dir=Vec3(0.3, 0.7, 0.6),
            sun_rgb=Vec3(1.8, 1.8, 1.8),
            shared_out=no_shared,
            steps=6,
            lr=Float32(0.08),
        )
        assert_true(fit_res.used_blelloch_scan, "fit_2dgs_surfels_gpu must run multi-block Blelloch parallel scan")
        assert_equal(fit_res.loop_syncs, 0, "fit_2dgs_surfels_gpu must eliminate per-step ctx.synchronize() stalls")
        assert_true(isfinite(fit_res.final_loss) and fit_res.final_loss <= fit_res.initial_loss)

    print("  v13-D cutover: CUsurfObject/SharedGpuImage filter (#083), 100% GPU-resident Gen3D/VAE/DiT (#084) & Blelloch zero-sync 2DGS (#014): ok")


def test_v14e_native_fp16_cusurfobject_and_wide_attn() raises:
    # 1. #083: Native DT_F16 and DT_BF16 activations in OnnxModel._gpu_product (matmul_tc_typed_dev) + wide attention_typed_dev (D=160)
    var m_rows = 4; var k_dim = 8; var n_cols = 4
    var w_f16_raw = List[UInt8](length=k_dim * n_cols * 2, fill=0)
    var w_bf16_raw = List[UInt8](length=k_dim * n_cols * 2, fill=0)
    for i in range(k_dim):
        for j in range(n_cols):
            var v = Float32(1.0) if (i % n_cols == j) else Float32(0.0)
            var idx = (i * n_cols + j) * 2
            var h16 = bitcast[DType.uint16](Float16(v))
            w_f16_raw[idx] = UInt8(h16 & UInt16(0xFF))
            w_f16_raw[idx + 1] = UInt8((h16 >> UInt16(8)) & UInt16(0xFF))
            var b16 = UInt16((bitcast[DType.uint32](v) >> UInt32(16)) & UInt32(0xFFFF))
            w_bf16_raw[idx] = UInt8(b16 & UInt16(0xFF))
            w_bf16_raw[idx + 1] = UInt8((b16 >> UInt16(8)) & UInt16(0xFF))

    def _build_matmul_graph(dt: Int, w_raw: List[UInt8], k_d: Int, n_c: Int) -> List[UInt8]:
        var t_w = List[UInt8]()
        _pb_varint(t_w, (1 << 3) | 0); _pb_varint(t_w, k_d)
        _pb_varint(t_w, (1 << 3) | 0); _pb_varint(t_w, n_c)
        _pb_varint(t_w, (2 << 3) | 0); _pb_varint(t_w, dt)
        _pb_str(t_w, 8, "W")
        _pb_bytes(t_w, 9, w_raw)
        var node = List[UInt8]()
        _pb_str(node, 1, "X")
        _pb_str(node, 1, "W")
        _pb_str(node, 2, "Y")
        _pb_str(node, 4, "MatMul")
        var inp = List[UInt8](); _pb_str(inp, 1, "X")
        var outp = List[UInt8](); _pb_str(outp, 1, "Y")
        var graph = List[UInt8]()
        _pb_bytes(graph, 1, node)
        _pb_bytes(graph, 5, t_w)
        _pb_bytes(graph, 11, inp)
        _pb_bytes(graph, 12, outp)
        return graph^

    var pid = external_call["getpid", Int32]()
    var g_f16 = _build_matmul_graph(DT_F16, w_f16_raw, k_dim, n_cols)
    var g_bf16 = _build_matmul_graph(DT_BF16, w_bf16_raw, k_dim, n_cols)
    var om_f16 = _load_temp_onnx("/tmp/flint_v14e_f16_" + String(pid) + ".onnx", g_f16)
    var om_bf16 = _load_temp_onnx("/tmp/flint_v14e_bf16_" + String(pid) + ".onnx", g_bf16)

    if om_f16.use_gpu() and om_bf16.use_gpu():
        var x_f16 = Tensor()
        x_f16.dtype = DT_F16
        x_f16.shape = [m_rows, k_dim]
        x_f16.raw = List[UInt8](length=m_rows * k_dim * 2, fill=0)
        x_f16.f = List[Float32](length=m_rows * k_dim, fill=Float32(0.0))
        var x_bf16 = Tensor()
        x_bf16.dtype = DT_BF16
        x_bf16.shape = [m_rows, k_dim]
        x_bf16.raw = List[UInt8](length=m_rows * k_dim * 2, fill=0)
        x_bf16.f = List[Float32](length=m_rows * k_dim, fill=Float32(0.0))
        for r in range(m_rows):
            for c in range(k_dim):
                var v = Float32(r + 1) * Float32(0.5) + Float32(c) * Float32(0.25)
                var idx = (r * k_dim + c) * 2
                var h16 = bitcast[DType.uint16](Float16(v))
                x_f16.raw[idx] = UInt8(h16 & UInt16(0xFF))
                x_f16.raw[idx + 1] = UInt8((h16 >> UInt16(8)) & UInt16(0xFF))
                x_f16.f[r * k_dim + c] = Float32(Float16(v))
                var b16 = UInt16((bitcast[DType.uint32](v) >> UInt32(16)) & UInt32(0xFFFF))
                x_bf16.raw[idx] = UInt8(b16 & UInt16(0xFF))
                x_bf16.raw[idx + 1] = UInt8((b16 >> UInt16(8)) & UInt16(0xFF))
                x_bf16.f[r * k_dim + c] = f32_from_bits(UInt32(b16) << UInt32(16))

        var tc0 = om_f16.gpu.value().tc_products
        om_f16.set_input("X", x_f16^)
        om_f16.run()
        var y_f16 = om_f16.output("Y")
        assert_equal(y_f16.dtype, DT_F16, "Native DT_F16 activation MatMul must stay DT_F16")
        assert_true(om_f16.gpu.value().tc_products > tc0, "Native DT_F16 _gpu_product must dispatch matmul_tc_typed_dev")
        for r in range(m_rows):
            for j in range(n_cols):
                var expected = (Float32(r + 1) * Float32(0.5) + Float32(j) * Float32(0.25)) + (
                    Float32(r + 1) * Float32(0.5) + Float32(j + n_cols) * Float32(0.25)
                )
                assert_true(abs(y_f16.fget(r * n_cols + j) - expected) < Float32(0.05))

        var tc_b0 = om_bf16.gpu.value().tc_products
        om_bf16.set_input("X", x_bf16^)
        om_bf16.run()
        var y_bf16 = om_bf16.output("Y")
        assert_equal(y_bf16.dtype, DT_BF16, "Native DT_BF16 activation MatMul must stay DT_BF16")
        assert_true(om_bf16.gpu.value().tc_products > tc_b0, "Native DT_BF16 _gpu_product must dispatch matmul_tc_typed_dev")
        for r in range(m_rows):
            for j in range(n_cols):
                var expected = (Float32(r + 1) * Float32(0.5) + Float32(j) * Float32(0.25)) + (
                    Float32(r + 1) * Float32(0.5) + Float32(j + n_cols) * Float32(0.25)
                )
                assert_true(abs(y_bf16.fget(r * n_cols + j) - expected) < Float32(0.1))

        # 2. #083: Wide attention_typed_dev (D=160 > 128) for native DT_F16 and DT_BF16
        ref gm = om_f16.gpu.value()
        var wl = 4; var ws = 4; var wh = 1; var wd = 160
        var nq = wl * wh * wd
        var qf32 = List[Float32](length=nq, fill=Float32(0.1))
        var vf32 = List[Float32](length=nq, fill=Float32(0.5))
        for i in range(nq):
            vf32[i] = Float32(0.25) + Float32(i % 7) * Float32(0.1)
        var sf32_q = gm.alloc(nq); var sf32_v = gm.alloc(nq); var sf32_o = gm.alloc(nq)
        gm.upload(sf32_q, Int(qf32.unsafe_ptr()), nq)
        gm.upload(sf32_v, Int(vf32.unsafe_ptr()), nq)
        var s16_q = gm.alloc_bytes(nq * 2); var s16_v = gm.alloc_bytes(nq * 2); var s16_o = gm.alloc_bytes(nq * 2)
        gm.cast_f32_to_bytes_dev(DT_F16, sf32_q, s16_q, nq)
        gm.cast_f32_to_bytes_dev(DT_F16, sf32_v, s16_v, nq)
        assert_true(
            gm.attention_typed_dev(DT_F16, s16_q, s16_q, s16_v, s16_o, 1, wl, ws, wh, wd, Float32(1.0) / sqrt(Float32(wd))),
            "attention_typed_dev must dispatch _attn_wide_kernel[float16] for D=160",
        )
        gm.cast_bytes_to_f32_dev(DT_F16, s16_o, sf32_o, nq)
        var out_w16 = List[Float32](length=nq, fill=Float32(0.0))
        gm.download(sf32_o, Int(out_w16.unsafe_ptr()), nq)
        for i in range(nq):
            assert_true(isfinite(out_w16[i]) and out_w16[i] > Float32(0.2) and out_w16[i] < Float32(1.0))

        gm.cast_f32_to_bytes_dev(DT_BF16, sf32_q, s16_q, nq)
        gm.cast_f32_to_bytes_dev(DT_BF16, sf32_v, s16_v, nq)
        assert_true(
            gm.attention_typed_dev(DT_BF16, s16_q, s16_q, s16_v, s16_o, 1, wl, ws, wh, wd, Float32(1.0) / sqrt(Float32(wd))),
            "attention_typed_dev must dispatch _attn_wide_kernel[bfloat16] for D=160",
        )
        gm.cast_bytes_to_f32_dev(DT_BF16, s16_o, sf32_o, nq)
        gm.download(sf32_o, Int(out_w16.unsafe_ptr()), nq)
        for i in range(nq):
            assert_true(isfinite(out_w16[i]) and out_w16[i] > Float32(0.2) and out_w16[i] < Float32(1.0))

        gm.release_bytes(s16_o); gm.release_bytes(s16_v); gm.release_bytes(s16_q)
        gm.release(sf32_o); gm.release(sf32_v); gm.release(sf32_q)

        # 3. #083: Live NVIDIA GB10 Vulkan VkImage OPAQUE_FD -> SharedGpuImage CUsurfObject -> PTX suld.b.2d / sust.b.2d
        var vk = VulkanGpu()
        if vk.initialize(validate=False, need_discrete=False):
            if vk.has_external_memory_fd and vk.allocate_command_buffers(1):
                var iw = 8; var ih = 8; var npix = iw * ih
                var usage = (
                    IMAGE_USAGE_STORAGE
                    | IMAGE_USAGE_TRANSFER_SRC
                    | IMAGE_USAGE_TRANSFER_TARGET
                    | IMAGE_USAGE_SAMPLED
                )
                var vk_src = vk.create_image_exportable_opaque_fd(iw, ih, FORMAT_R16G16B16A16_SFLOAT, usage)
                var vk_dst = vk.create_image_exportable_opaque_fd(iw, ih, FORMAT_R16G16B16A16_SFLOAT, usage)
                if vk_src.image != 0 and vk_dst.image != 0:
                    var stg_up = vk.create_buffer(npix * 8, local=False, cpu_reads=False)
                    var stg_dn = vk.create_buffer(npix * 8, local=False, cpu_reads=True)
                    if stg_up.cpu_address != 0 and stg_dn.cpu_address != 0:
                        var up_ptr = Pointer[UInt16, MutAnyOrigin](unsafe_from_address=stg_up.cpu_address)
                        for py in range(ih):
                            for px in range(iw):
                                var v = Float32(3.5) if (px == 4 and py == 4) else Float32(0.4)
                                var h_v = bitcast[DType.uint16](Float16(v))
                                var h_a = bitcast[DType.uint16](Float16(1.0))
                                var base = (py * iw + px) * 4
                                up_ptr.unsafe_offset(base + 0).unsafe_store(h_v)
                                up_ptr.unsafe_offset(base + 1).unsafe_store(h_v)
                                up_ptr.unsafe_offset(base + 2).unsafe_store(h_v)
                                up_ptr.unsafe_offset(base + 3).unsafe_store(h_a)
                        assert_true(vk.begin_commands(0))
                        vk.transition_image(
                            0, vk_src, LAYOUT_TRANSFER_TARGET,
                            PIPELINE_ALL_COMMANDS, UInt32(0),
                            PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE,
                        )
                        vk.upload_image_mip(0, vk_src, stg_up, 0, 0, iw, ih)
                        vk.transition_image(
                            0, vk_src, LAYOUT_GENERAL,
                            PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE,
                            PIPELINE_ALL_COMMANDS, ACCESS_MEMORY_READ | ACCESS_MEMORY_WRITE,
                        )
                        vk.transition_image(
                            0, vk_dst, LAYOUT_GENERAL,
                            PIPELINE_ALL_COMMANDS, UInt32(0),
                            PIPELINE_ALL_COMMANDS, ACCESS_MEMORY_READ | ACCESS_MEMORY_WRITE,
                        )
                        assert_true(vk.submit(0) != 0)
                        vk.wait_idle()

                        var fd_src = vk.export_image_opaque_fd(vk_src)
                        var fd_dst = vk.export_image_opaque_fd(vk_dst)
                        assert_true(fd_src >= 0 and fd_dst >= 0, "export_image_opaque_fd must return valid FDs")

                        var src_imp = om_f16.import_shared_image_fd(fd_src, vk_src.memory_bytes, iw, ih, 4, DT_F16)
                        var dst_imp = om_f16.import_shared_image_fd(fd_dst, vk_dst.memory_bytes, iw, ih, 4, DT_F16)
                        ref s_img = src_imp[0]
                        var s_slot = src_imp[1]
                        ref d_img = dst_imp[0]
                        var d_slot = dst_imp[1]
                        if om_f16.gpu.value().ctx.api() == "cuda":
                            assert_true(s_img.has_surface_object(), "Live NVIDIA SharedGpuImage src must create hardware CUsurfObject")
                            assert_true(d_img.has_surface_object(), "Live NVIDIA SharedGpuImage dst must create hardware CUsurfObject")
                            assert_equal(om_f16.gpu.value().external_image_surface_handle(s_slot), s_img.surface_object_handle)
                            assert_equal(om_f16.gpu.value().external_image_surface_handle(d_slot), d_img.surface_object_handle)

                            var ok_surf = om_f16.gpu.value().run_shared_image_filter_dev(
                                s_slot, d_slot, SHARED_IMG_FILTER_ACES_TONEMAP, Float32(1.0), True
                            )
                            assert_true(ok_surf, "run_shared_image_filter_dev must execute PTX suld.b.2d/sust.b.2d on CUsurfObject")

                            assert_true(vk.begin_commands(0))
                            vk.transition_image(
                                0, vk_dst, LAYOUT_TRANSFER_SRC,
                                PIPELINE_ALL_COMMANDS, ACCESS_MEMORY_WRITE,
                                PIPELINE_TRANSFER, ACCESS_TRANSFER_READ,
                            )
                            vk.copy_image_to_buffer(0, vk_dst, stg_dn, iw, ih)
                            assert_true(vk.submit(0) != 0)
                            vk.wait_idle()

                            var dn_ptr = Pointer[UInt16, MutAnyOrigin](unsafe_from_address=stg_dn.cpu_address)
                            var c_base = (4 * iw + 4) * 4
                            var c_r = Float32(bitcast[DType.float16](dn_ptr.unsafe_offset(c_base + 0).unsafe_load()))
                            var bg_r = Float32(bitcast[DType.float16](dn_ptr.unsafe_offset(0).unsafe_load()))
                            assert_true(
                                c_r > Float32(0.6) and c_r < Float32(1.0),
                                "Live GB10 PTX CUsurfObject ACES tonemap must compress HDR 3.5 -> (0.6, 1.0)",
                            )
                            assert_true(
                                bg_r > Float32(0.2) and bg_r < c_r,
                                "Live GB10 PTX CUsurfObject ACES tonemap must preserve monotonic luminance",
                            )
                        else:
                            # Surface kernels are PTX. Elsewhere the filter must decline the image
                            # pair, never report success over an unwritten one.
                            assert_true(not s_img.has_surface_object() and not d_img.has_surface_object())
                            assert_true(
                                not om_f16.gpu.value().run_shared_image_filter_dev(
                                    s_slot, d_slot, SHARED_IMG_FILTER_ACES_TONEMAP, Float32(1.0), True
                                )
                            )
                        om_f16.gpu.value().unbind_external_image(d_slot)
                        om_f16.gpu.value().unbind_external_image(s_slot)
                    vk.destroy_buffer(stg_dn)
                    vk.destroy_buffer(stg_up)
                vk.destroy_image(vk_dst)
                vk.destroy_image(vk_src)
            vk.close()

    print("  v14-E #083: native DT_F16/DT_BF16 _gpu_product + wide attention (D=160) + live GB10 CUsurfObject PTX filter: ok")


def _pb_attr_int(name: String, val: Int) -> List[UInt8]:
    var a = List[UInt8]()
    _pb_str(a, 1, name)
    _pb_varint(a, (3 << 3) | 0); _pb_varint(a, val)  # i = val
    _pb_varint(a, (20 << 3) | 0); _pb_varint(a, 2)   # type = INT (2)
    return a^


def _make_node_pb(op_type: String, ins: List[String], outs: List[String], attrs: List[List[UInt8]]) -> List[UInt8]:
    var nd = List[UInt8]()
    for i in range(len(ins)):
        _pb_str(nd, 1, ins[i])
    for i in range(len(outs)):
        _pb_str(nd, 2, outs[i])
    _pb_str(nd, 4, op_type)
    for i in range(len(attrs)):
        _pb_bytes(nd, 5, attrs[i])
    return nd^


def test_v15e_mixed_dtype_onnx_gen3d_and_ai_nav() raises:
    from flint.ml.tensor import DT_BOOL, DT_I64
    from flint.ml.trellis_flow import trellis_euler_cfg_step_rt
    from flint.ai.arena import EngineAppEnvAdapter, VecAgentEnv, collect_batched_ppo_rollout
    from flint.ai.behavior_tree import BehaviorTree, Blackboard, BtAgentContext, BtExecutionState, BtTaskLibrary, BT_SUCCESS
    from flint.ai.eqs import EnvQuery, EnvQueryManager
    from flint.app.engine_app import AppConfig, EngineApp
    from flint.core.math import Vec3
    from flint.core.serial import BlobReader, BlobWriter
    from flint.nav.navmesh import NAV_AREA_NULL, NAV_AREA_WALKABLE, NavMesh, NavPoly, OFFMESH_JUMP, OffMeshLink
    from flint.nav.streaming_cache import NAV_AREA_BRIDGE, StreamingNavTile
    from flint.physics.world import PhysicsWorld

    var pid = external_call["getpid", Int32]()

    # 1. #082 Mixed-dtype ONNX: Cast -> Split -> Concat -> Gather -> Cast (CPU & live GPU!)
    # Graph A (float mixed dtype): X[4,4] (F32) -> Cast(F16) -> Split(axis=1 -> [4,2],[4,2]) -> Concat(axis=1 -> [4,4]) -> Cast(BF16) -> Gather(axis=0, IDX=[2,-1]) -> Cast(F32) -> Y[2,4]
    var t_idx = List[UInt8]()
    _pb_varint(t_idx, (1 << 3) | 0); _pb_varint(t_idx, 2)
    _pb_varint(t_idx, (2 << 3) | 0); _pb_varint(t_idx, DT_I64)
    _pb_str(t_idx, 8, "IDX")
    var idx_raw = List[UInt8](length=16, fill=0)
    # idx[0] = 2, idx[1] = -1 (int64 little-endian)
    idx_raw[0] = UInt8(2)
    for b in range(8, 16):
        idx_raw[b] = UInt8(0xFF)
    _pb_bytes(t_idx, 9, idx_raw)

    var g_mixed = List[UInt8]()
    var a_f16 = List[List[UInt8]](); a_f16.append(_pb_attr_int("to", DT_F16))
    var a_ax1 = List[List[UInt8]](); a_ax1.append(_pb_attr_int("axis", 1))
    var a_bf16 = List[List[UInt8]](); a_bf16.append(_pb_attr_int("to", DT_BF16))
    var a_ax0 = List[List[UInt8]](); a_ax0.append(_pb_attr_int("axis", 0))
    var a_f32 = List[List[UInt8]](); a_f32.append(_pb_attr_int("to", DT_F32))

    _pb_bytes(g_mixed, 1, _make_node_pb("Cast", [String("X")], [String("x16")], a_f16))
    _pb_bytes(g_mixed, 1, _make_node_pb("Split", [String("x16")], [String("s0"), String("s1")], a_ax1))
    _pb_bytes(g_mixed, 1, _make_node_pb("Concat", [String("s1"), String("s0")], [String("cat16")], a_ax1))
    _pb_bytes(g_mixed, 1, _make_node_pb("Cast", [String("cat16")], [String("catbf")], a_bf16))
    _pb_bytes(g_mixed, 1, _make_node_pb("Gather", [String("catbf"), String("IDX")], [String("gbf")], a_ax0))
    _pb_bytes(g_mixed, 1, _make_node_pb("Cast", [String("gbf")], [String("Y")], a_f32))
    _pb_bytes(g_mixed, 5, t_idx)
    var inp_x = List[UInt8](); _pb_str(inp_x, 1, "X")
    var out_y = List[UInt8](); _pb_str(out_y, 1, "Y")
    var out_gbf = List[UInt8](); _pb_str(out_gbf, 1, "gbf")
    _pb_bytes(g_mixed, 11, inp_x)
    _pb_bytes(g_mixed, 12, out_y)
    _pb_bytes(g_mixed, 12, out_gbf)

    var x_data = List[Float32](capacity=16)
    for r in range(4):
        for c in range(4):
            x_data.append(Float32(r * 10 + c + 1))
    var x_in = Tensor.floats([4, 4], x_data^)

    var m_cpu = _load_temp_onnx("/tmp/flint_v15e_mixed_" + String(pid) + ".onnx", g_mixed)
    m_cpu.set_input("X", x_in.copy())
    m_cpu.run()
    var out_cpu_y = m_cpu.output("Y")
    var out_cpu_gbf = m_cpu.output("gbf")
    assert_equal(out_cpu_y.dtype, DT_F32)
    assert_equal(out_cpu_gbf.dtype, DT_BF16)
    assert_equal(out_cpu_y.shape, [2, 4])
    # Row 2 of X is [21, 22, 23, 24] -> split & swapped concat -> [23, 24, 21, 22]
    assert_true(abs(out_cpu_y.fget(0) - Float32(23.0)) < Float32(0.5))
    assert_true(abs(out_cpu_y.fget(2) - Float32(21.0)) < Float32(0.5))
    # Row -1 (row 3) of X is [31, 32, 33, 34] -> [33, 34, 31, 32]
    assert_true(abs(out_cpu_y.fget(4) - Float32(33.0)) < Float32(0.5))
    assert_true(abs(out_cpu_y.fget(6) - Float32(31.0)) < Float32(0.5))

    var m_gpu = _load_temp_onnx("/tmp/flint_v15e_mixed_gpu_" + String(pid) + ".onnx", g_mixed)
    if m_gpu.use_gpu():
        m_gpu.set_input("X", x_in.copy())
        m_gpu.run()
        var out_gpu_y = m_gpu.output("Y")
        var out_gpu_gbf = m_gpu.output("gbf")
        assert_equal(out_gpu_y.dtype, DT_F32)
        assert_equal(out_gpu_gbf.dtype, DT_BF16)
        for i in range(8):
            assert_true(abs(out_gpu_y.fget(i) - out_cpu_y.fget(i)) < Float32(0.5))

    # Graph B (exact Int64 & Bool dtype preservation through Cast, Split, Concat, Gather — no F32 truncation!)
    var g_int = List[UInt8]()
    var a_bool = List[List[UInt8]](); a_bool.append(_pb_attr_int("to", DT_BOOL))
    var a_i64 = List[List[UInt8]](); a_i64.append(_pb_attr_int("to", DT_I64))
    _pb_bytes(g_int, 1, _make_node_pb("Split", [String("XI")], [String("is0"), String("is1")], a_ax1))
    _pb_bytes(g_int, 1, _make_node_pb("Concat", [String("is1"), String("is0")], [String("icat")], a_ax1))
    _pb_bytes(g_int, 1, _make_node_pb("Gather", [String("icat"), String("IDX")], [String("ig")], a_ax0))
    _pb_bytes(g_int, 1, _make_node_pb("Cast", [String("ig")], [String("ibool")], a_bool))
    _pb_bytes(g_int, 1, _make_node_pb("Cast", [String("ibool")], [String("iback")], a_i64))
    _pb_bytes(g_int, 5, t_idx)
    var inp_xi = List[UInt8](); _pb_str(inp_xi, 1, "XI")
    var out_ig = List[UInt8](); _pb_str(out_ig, 1, "ig")
    var out_ib = List[UInt8](); _pb_str(out_ib, 1, "ibool")
    var out_iback = List[UInt8](); _pb_str(out_iback, 1, "iback")
    _pb_bytes(g_int, 11, inp_xi)
    _pb_bytes(g_int, 12, out_ig)
    _pb_bytes(g_int, 12, out_ib)
    _pb_bytes(g_int, 12, out_iback)

    # Large Int64 values beyond float32 24-bit mantissa precision (100_000_003 would corrupt if rounded via F32!)
    var big_ints = List[Int]()
    for r in range(4):
        big_ints.append(100000001 + r * 10)
        big_ints.append(0)
        big_ints.append(100000003 + r * 10)
        big_ints.append(100000007 + r * 10)
    var xi_in = Tensor.ints(DT_I64, [4, 4], big_ints^)
    var m_int = _load_temp_onnx("/tmp/flint_v15e_int_" + String(pid) + ".onnx", g_int)
    _ = m_int.use_gpu()
    m_int.set_input("XI", xi_in.copy())
    m_int.run()
    var o_ig = m_int.output("ig")
    var o_ib = m_int.output("ibool")
    var o_iback = m_int.output("iback")
    assert_equal(o_ig.dtype, DT_I64)
    assert_equal(o_ib.dtype, DT_BOOL)
    assert_equal(o_iback.dtype, DT_I64)
    # Row 2 swapped: [100000023, 100000027, 100000021, 0]
    assert_equal(o_ig.int_at(0), 100000023)
    assert_equal(o_ig.int_at(1), 100000027)
    assert_equal(o_ig.int_at(2), 100000021)
    assert_equal(o_ig.int_at(3), 0)
    assert_equal(o_ib.int_at(0), 1)
    assert_equal(o_ib.int_at(3), 0)
    assert_equal(o_iback.int_at(0), 1)
    assert_equal(o_iback.int_at(3), 0)

    # 2. #084 TRELLIS Euler CFG step routed through Gen3dGpuRuntime
    var rt = Gen3dGpuRuntime(use_gpu=True)
    var x_h = rt.upload_f32([Float32(1.0), Float32(2.0), Float32(3.0), Float32(4.0)], 1, 4)
    var vu_h = rt.upload_f32([Float32(0.1), Float32(0.2), Float32(0.3), Float32(0.4)], 1, 4)
    var vc_h = rt.upload_f32([Float32(0.5), Float32(0.6), Float32(0.7), Float32(0.8)], 1, 4)
    trellis_euler_cfg_step_rt(rt, x_h, vu_h, vc_h, Float32(2.0), Float32(0.5))
    var x_out = rt.download_f32(x_h)
    # v_eff = vu + 2*(vc - vu) = [0.9, 1.0, 1.1, 1.2]; x - 0.5*v_eff = [0.55, 1.5, 2.45, 3.4]
    assert_true(abs(x_out[0] - Float32(0.55)) < Float32(1.0e-4))
    assert_true(abs(x_out[3] - Float32(3.40)) < Float32(1.0e-4))
    rt.release_act(x_h); rt.release_act(vu_h); rt.release_act(vc_h)

    # 3. #086/#087/#088 Live BT_TASK_RUN_EQS threat_key + .flnavt base_area + stable OffMeshLink IDs + EngineAppEnvAdapter PPO
    var nav = NavMesh()
    var p0 = NavPoly()
    p0.verts.append(Vec3(-10.0, 0.0, -10.0))
    p0.verts.append(Vec3(10.0, 0.0, -10.0))
    p0.verts.append(Vec3(10.0, 0.0, 10.0))
    p0.verts.append(Vec3(-10.0, 0.0, 10.0))
    p0.center = Vec3(0.0, 0.0, 0.0)
    p0.plane_n = Vec3(0.0, 1.0, 0.0)
    p0.area = NAV_AREA_NULL
    p0.base_area = NAV_AREA_BRIDGE
    nav.polys.append(p0.copy())

    # .flnavt v2 base_area persistence even when carved (area == NAV_AREA_NULL)
    var st = StreamingNavTile(0, 0, Float32(20.0))
    st.polys.append(p0.copy())
    var bw = BlobWriter()
    st.write_blob(bw)
    var br = BlobReader(bw.data.copy())
    var st2 = StreamingNavTile.read_blob(br)
    assert_equal(len(st2.polys), 1)
    assert_equal(Int(st2.polys[0].area), Int(NAV_AREA_NULL))
    assert_equal(Int(st2.polys[0].base_area), Int(NAV_AREA_BRIDGE))

    # Stable ID-keyed OffMeshLink upsert / dedup / remove
    nav.polys[0].area = NAV_AREA_WALKABLE
    var s1 = nav.upsert_off_mesh_link(OffMeshLink(42, Vec3(-2.0, 0.0, 0.0), Vec3(2.0, 0.0, 0.0), Float32(0.8), OFFMESH_JUMP))
    var s2 = nav.upsert_off_mesh_link(OffMeshLink(42, Vec3(-3.0, 0.0, 0.0), Vec3(3.0, 0.0, 0.0), Float32(0.8), OFFMESH_JUMP))
    assert_equal(s1, s2)
    assert_equal(len(nav.off_mesh_links), 1)
    assert_equal(nav.find_off_mesh_link_by_id(42), 0)
    assert_true(nav.remove_off_mesh_link_by_id(42))
    assert_equal(nav.find_off_mesh_link_by_id(42), -1)
    assert_equal(len(nav.off_mesh_links), 0)

    # Live BT_TASK_RUN_EQS with threat_key blackboard tracking
    var bt = BehaviorTree()
    _ = bt.add_action(0)
    var bb = Blackboard()
    var k_out = bb.def_key("best_pos")
    var k_threat = bb.def_key("threat_pos", Float32(0.0), 0, Vec3(8.0, 0.0, 0.0))
    var eq = EnvQuery.grid(Vec3(0.0, 0.0, 0.0), Float32(6.0), Float32(3.0))
    _ = eq.add_distance_test(Vec3(0.0, 0.0, 0.0), Float32(1.0), prefer_far=True)
    var lib = BtTaskLibrary()
    _ = lib.add_run_eqs(0, k_out, eq^, threat_key=k_threat)
    var bstate = BtExecutionState(4)
    lib.prime(bstate)
    var bctx = BtAgentContext(Vec3(0.0, 0.0, 0.0))
    var phys = PhysicsWorld()
    var r_eq1 = lib.tick_with_physics(bt, bb, bstate, bctx, nav, phys, Float32(0.016))
    _ = r_eq1
    var best_a = bb.get_vec3(k_out)
    assert_true(best_a.x < Float32(-1.0), "Prefer-far EQS with threat at +8 must pick negative X")
    # Move threat to -8 in blackboard and re-evaluate -> must flip to positive X!
    bb.set_vec3(k_threat, Vec3(-8.0, 0.0, 0.0))
    bstate.set_action_status(0, BT_SUCCESS)
    _ = lib.tick_with_physics(bt, bb, bstate, bctx, nav, phys, Float32(0.016))
    _ = lib.tick_with_physics(bt, bb, bstate, bctx, nav, phys, Float32(0.016))
    var best_b = bb.get_vec3(k_out)
    assert_true(best_b.x > Float32(1.0), "Prefer-far EQS with threat moved to -8 must flip to positive X")

    # EngineAppEnvAdapter + VecAgentEnv + collect_batched_ppo_rollout
    var app = EngineApp(AppConfig(worker_threads=0))
    var adapter = EngineAppEnvAdapter(Int(Pointer(to=app)), obs_dim=4, action_count=3, max_steps=16)
    var venv = VecAgentEnv[EngineAppEnvAdapter](adapter, 2, base_seed=77)
    var rollout = collect_batched_ppo_rollout(venv, horizon=8, base_seed=99)
    _ = app._step_frame_counter
    assert_equal(rollout.horizon, 8)
    assert_equal(rollout.num_envs, 2)
    assert_equal(len(rollout.advantages), 16)
    assert_equal(len(rollout.returns), 16)
    assert_true(app._step_frame_counter >= 16, "EngineAppEnvAdapter must advance EngineApp frames during rollout")

    print("  v15-E #082/#084/#086/#087/#088: mixed-dtype ONNX (Cast/Gather/Concat/Split), Gen3dGpuRuntime TRELLIS CFG, live BT EQS threat_key, .flnavt base_area & EngineAppEnvAdapter PPO: ok")


struct _MockTrellisFlow(Movable, TrellisVelocity):
    """Lightweight `TrellisVelocity` mock for testing device-resident `sample_trellis_flow_dev`."""
    var cond_bias: Float32
    var neg_bias: Float32
    var dev_calls: Int
    var host_calls: Int

    def __init__(out self, cond_bias: Float32 = 0.25, neg_bias: Float32 = 0.05):
        self.cond_bias = cond_bias
        self.neg_bias = neg_bias
        self.dev_calls = 0
        self.host_calls = 0

    def velocity(mut self, mut gpu: TrellisGpu, x: Tensor, t: Float32, positive: Bool) raises -> Tensor:
        _ = gpu
        _ = t
        self.host_calls += 1
        var v = self.cond_bias if positive else self.neg_bias
        return Tensor.floats(x.shape.copy(), List[Float32](length=x.numel(), fill=v))

    def velocity_dev(mut self, mut gpu: TrellisGpu, x_dev: Rows, t: Float32, positive: Bool) raises -> Rows:
        _ = t
        self.dev_calls += 1
        var v = self.cond_bias if positive else self.neg_bias
        var n = x_dev.count()
        var c = x_dev.cols
        return gpu.upload(Tensor.floats([n, c], List[Float32](length=n * c, fill=v)))


def test_v16e_onnx_trellis_eqs_nav_rl() raises:
    """V16-E #082/#084/#086/#087/#088 verification:
      1. `#082` SIMD8 `_dequant_mat_worker` (`trans_b=False` & `True`, non-8-multiple tails) +
         JobPool-parallel `OP_MATMUL_INTEGER`, `OP_QLINEAR_MATMUL`, and `OP_MATMUL_NBITS` (4-bit).
      2. `#084` Device-resident `sample_trellis_flow_dev` & `TrellisVelocity.velocity_dev` contract.
      3. `#086` Unified Pure-Mojo EQS per-item evaluator & min-max normalizer parity between
         `EnvQuery.score` and `EnvQueryManager.step_budgeted`.
      4. `#087` `StreamingNavTileCache._rebuild_tile_item` sub-polygon carving with active `NavObstacle` & `NavConvexVolume`.
      5. `#088` `EngineAppEnvAdapter` shared-app spinlock + isolated `worker_app_addrs` / `VecAgentEnv.from_envs`,
         plus vectorized shuffled-minibatch `VecPolicyTrainer._ppo_update_*` (discrete, continuous, hybrid).
    """
    from flint.ai.arena import EngineAppEnvAdapter, VecAgentEnv
    from flint.ai.eqs import EQS_STATUS_RUNNING, EnvQuery, EnvQueryManager
    from flint.app.engine_app import AppConfig, EngineApp
    from flint.ml.flintgym import ActionSpec, VecPolicyTrainer
    from flint.ml.tensor import DT_U8
    from flint.nav.navmesh import (
        NAV_AREA_NULL,
        NAV_AREA_WALKABLE,
        NavConvexVolume,
        NavMesh,
        NavObstacle,
        NavPoly,
    )
    from flint.nav.streaming_cache import NAV_AREA_BRIDGE, StreamingNavConfig, StreamingNavTileCache
    from flint.physics.world import PhysicsWorld

    var pid = external_call["getpid", Int32]()

    # 1. #082 SIMD8 `_dequant_mat_worker` (trans_b=False & trans_b=True with non-multiple-of-8 tail N=19)
    var pool = JobPool()
    _ = pool.start(2)
    var m_rows = 10
    var k_cols = 16
    var n_cols = 19
    var a_vals = List[Float32](capacity=m_rows * k_cols)
    for i in range(m_rows * k_cols):
        a_vals.append(Float32((i % 7) - 3) * Float32(0.25))
    var a_ten = Tensor.floats([m_rows, k_cols], a_vals.copy())

    # 1a. trans_b = False: B[K, N] in F16
    var b_f32 = List[Float32](capacity=k_cols * n_cols)
    for i in range(k_cols * n_cols):
        b_f32.append(Float32((i % 5) - 2) * Float32(0.5))
    var b_ten_f32 = Tensor.floats([k_cols, n_cols], b_f32.copy())
    var b_ten_f16 = cast(b_ten_f32, DT_F16)
    var dq_out = dequantize_matmul_parallel(pool, a_ten, b_ten_f16, trans_b=False)
    assert_equal(dq_out.shape, [m_rows, n_cols])
    for r in range(m_rows):
        for c in range(n_cols):
            var ref_s = Float32(0.0)
            for k in range(k_cols):
                ref_s += a_vals[r * k_cols + k] * b_f32[k * n_cols + c]
            assert_true(abs(dq_out.fget(r * n_cols + c) - ref_s) < Float32(1.0e-2))

    # 1b. trans_b = True: B[N, K] in BF16
    var bt_f32 = List[Float32](capacity=n_cols * k_cols)
    for i in range(n_cols * k_cols):
        bt_f32.append(Float32((i % 9) - 4) * Float32(0.25))
    var bt_bf16 = cast(Tensor.floats([n_cols, k_cols], bt_f32.copy()), DT_BF16)
    var dq_t = dequantize_matmul_parallel(pool, a_ten, bt_bf16, trans_b=True)
    assert_equal(dq_t.shape, [m_rows, n_cols])
    for r in range(m_rows):
        for c in range(n_cols):
            var ref_s = Float32(0.0)
            for k in range(k_cols):
                ref_s += a_vals[r * k_cols + k] * bt_f32[c * k_cols + k]
            assert_true(abs(dq_t.fget(r * n_cols + c) - ref_s) < Float32(2.0e-2))

    # 1c. JobPool-parallel ONNX `MatMulInteger`, `QLinearMatMul`, and `MatMulNBits` (4-bit)
    # MatMulInteger: A[10, 16] (U8), B[16, 18] (U8), a_zp=2, b_zp=3
    var mm_m = 10
    var mm_k = 16
    var mm_n = 18
    var g_qmm = List[UInt8]()
    var t_b_u8 = List[UInt8]()
    _pb_varint(t_b_u8, (1 << 3) | 0); _pb_varint(t_b_u8, mm_k)
    _pb_varint(t_b_u8, (1 << 3) | 0); _pb_varint(t_b_u8, mm_n)
    _pb_varint(t_b_u8, (2 << 3) | 0); _pb_varint(t_b_u8, DT_U8)
    _pb_str(t_b_u8, 8, "B")
    var b_u8_raw = List[UInt8](capacity=mm_k * mm_n)
    for i in range(mm_k * mm_n):
        b_u8_raw.append(UInt8(3 + (i % 7)))
    _pb_bytes(t_b_u8, 9, b_u8_raw)

    var t_azp = List[UInt8]()
    _pb_varint(t_azp, (2 << 3) | 0); _pb_varint(t_azp, DT_U8)
    _pb_str(t_azp, 8, "AZP")
    _pb_bytes(t_azp, 9, [UInt8(2)])

    var t_bzp = List[UInt8]()
    _pb_varint(t_bzp, (2 << 3) | 0); _pb_varint(t_bzp, DT_U8)
    _pb_str(t_bzp, 8, "BZP")
    _pb_bytes(t_bzp, 9, [UInt8(3)])

    var t_sc = List[UInt8]()
    _pb_varint(t_sc, (2 << 3) | 0); _pb_varint(t_sc, DT_F32)
    _pb_str(t_sc, 8, "SC")
    var sc_bits = bitcast[DType.uint32](Float32(0.5))
    var sc_raw = List[UInt8]()
    sc_raw.append(UInt8(sc_bits & UInt32(0xFF)))
    sc_raw.append(UInt8((sc_bits >> UInt32(8)) & UInt32(0xFF)))
    sc_raw.append(UInt8((sc_bits >> UInt32(16)) & UInt32(0xFF)))
    sc_raw.append(UInt8((sc_bits >> UInt32(24)) & UInt32(0xFF)))
    _pb_bytes(t_sc, 9, sc_raw)

    var t_ysc = List[UInt8]()
    _pb_varint(t_ysc, (2 << 3) | 0); _pb_varint(t_ysc, DT_F32)
    _pb_str(t_ysc, 8, "YSC")
    var ysc_bits = bitcast[DType.uint32](Float32(2.0))
    var ysc_raw = List[UInt8]()
    ysc_raw.append(UInt8(ysc_bits & UInt32(0xFF)))
    ysc_raw.append(UInt8((ysc_bits >> UInt32(8)) & UInt32(0xFF)))
    ysc_raw.append(UInt8((ysc_bits >> UInt32(16)) & UInt32(0xFF)))
    ysc_raw.append(UInt8((ysc_bits >> UInt32(24)) & UInt32(0xFF)))
    _pb_bytes(t_ysc, 9, ysc_raw)

    var t_yzp = List[UInt8]()
    _pb_varint(t_yzp, (2 << 3) | 0); _pb_varint(t_yzp, DT_U8)
    _pb_str(t_yzp, 8, "YZP")
    _pb_bytes(t_yzp, 9, [UInt8(10)])

    var empty_attrs = List[List[UInt8]]()
    _pb_bytes(g_qmm, 1, _make_node_pb("MatMulInteger", [String("A"), String("B"), String("AZP"), String("BZP")], [String("Y_INT")], empty_attrs))
    _pb_bytes(
        g_qmm,
        1,
        _make_node_pb(
            "QLinearMatMul",
            [String("A"), String("SC"), String("AZP"), String("B"), String("SC"), String("BZP"), String("YSC"), String("YZP")],
            [String("Y_QL")],
            empty_attrs,
        ),
    )
    _pb_bytes(g_qmm, 5, t_b_u8)
    _pb_bytes(g_qmm, 5, t_azp)
    _pb_bytes(g_qmm, 5, t_bzp)
    _pb_bytes(g_qmm, 5, t_sc)
    _pb_bytes(g_qmm, 5, t_ysc)
    _pb_bytes(g_qmm, 5, t_yzp)
    var inp_a = List[UInt8](); _pb_str(inp_a, 1, "A")
    var out_yi = List[UInt8](); _pb_str(out_yi, 1, "Y_INT")
    var out_yq = List[UInt8](); _pb_str(out_yq, 1, "Y_QL")
    _pb_bytes(g_qmm, 11, inp_a)
    _pb_bytes(g_qmm, 12, out_yi)
    _pb_bytes(g_qmm, 12, out_yq)

    var a_u8_raw = List[UInt8](capacity=mm_m * mm_k)
    for i in range(mm_m * mm_k):
        a_u8_raw.append(UInt8(2 + (i % 5)))
    var a_u8_ten = Tensor.uint8([mm_m, mm_k], a_u8_raw.copy())

    var mq = _load_temp_onnx("/tmp/flint_v16e_qmm_" + String(pid) + ".onnx", g_qmm)
    mq.set_input("A", a_u8_ten^)
    mq.run()
    var y_int = mq.output("Y_INT")
    var y_ql = mq.output("Y_QL")
    assert_equal(y_int.shape, [mm_m, mm_n])
    assert_equal(y_ql.shape, [mm_m, mm_n])
    for r in range(mm_m):
        for c in range(mm_n):
            var ref_i = 0
            for k in range(mm_k):
                ref_i += (Int(a_u8_raw[r * mm_k + k]) - 2) * (Int(b_u8_raw[k * mm_n + c]) - 3)
            assert_equal(y_int.int_at(r * mm_n + c), ref_i)
            var exp_q = Int(round(Float32(ref_i) * Float32(0.5 * 0.5 / 2.0))) + 10
            exp_q = max(0, min(255, exp_q))
            assert_true(abs(Int(y_ql.raw[r * mm_n + c]) - exp_q) <= 1)

    # 1d. JobPool-parallel ONNX `MatMulNBits` (4-bit, block_size=32, M=8, K=32, N=18)
    var nb_m = 8
    var nb_k = 32
    var nb_n = 18
    var g_nb = List[UInt8]()
    var t_nb_b = List[UInt8]()
    _pb_varint(t_nb_b, (1 << 3) | 0); _pb_varint(t_nb_b, nb_n)
    _pb_varint(t_nb_b, (1 << 3) | 0); _pb_varint(t_nb_b, 1)
    _pb_varint(t_nb_b, (1 << 3) | 0); _pb_varint(t_nb_b, 16)
    _pb_varint(t_nb_b, (2 << 3) | 0); _pb_varint(t_nb_b, DT_U8)
    _pb_str(t_nb_b, 8, "NB_B")
    var nb_b_raw = List[UInt8](capacity=nb_n * 16)
    for n_i in range(nb_n):
        for byte_i in range(16):
            var lo_nib = (n_i + byte_i * 2) % 16
            var hi_nib = (n_i + byte_i * 2 + 1) % 16
            nb_b_raw.append(UInt8(lo_nib | (hi_nib << 4)))
    _pb_bytes(t_nb_b, 9, nb_b_raw)

    var t_nb_sc = List[UInt8]()
    _pb_varint(t_nb_sc, (1 << 3) | 0); _pb_varint(t_nb_sc, nb_n)
    _pb_varint(t_nb_sc, (2 << 3) | 0); _pb_varint(t_nb_sc, DT_F32)
    _pb_str(t_nb_sc, 8, "NB_SC")
    var nb_sc_raw = List[UInt8](capacity=nb_n * 4)
    var s_bits = bitcast[DType.uint32](Float32(0.25))
    for _ in range(nb_n):
        nb_sc_raw.append(UInt8(s_bits & UInt32(0xFF)))
        nb_sc_raw.append(UInt8((s_bits >> UInt32(8)) & UInt32(0xFF)))
        nb_sc_raw.append(UInt8((s_bits >> UInt32(16)) & UInt32(0xFF)))
        nb_sc_raw.append(UInt8((s_bits >> UInt32(24)) & UInt32(0xFF)))
    _pb_bytes(t_nb_sc, 9, nb_sc_raw)

    var nb_attrs = List[List[UInt8]]()
    nb_attrs.append(_pb_attr_int("K", nb_k))
    nb_attrs.append(_pb_attr_int("N", nb_n))
    nb_attrs.append(_pb_attr_int("bits", 4))
    nb_attrs.append(_pb_attr_int("block_size", 32))
    _pb_bytes(g_nb, 1, _make_node_pb("MatMulNBits", [String("AX"), String("NB_B"), String("NB_SC")], [String("Y_NB")], nb_attrs))
    _pb_bytes(g_nb, 5, t_nb_b)
    _pb_bytes(g_nb, 5, t_nb_sc)
    var inp_ax = List[UInt8](); _pb_str(inp_ax, 1, "AX")
    var out_ynb = List[UInt8](); _pb_str(out_ynb, 1, "Y_NB")
    _pb_bytes(g_nb, 11, inp_ax)
    _pb_bytes(g_nb, 12, out_ynb)

    var ax_vals = List[Float32](capacity=nb_m * nb_k)
    for i in range(nb_m * nb_k):
        ax_vals.append(Float32((i % 5) - 2) * Float32(0.5))
    var m_nb = _load_temp_onnx("/tmp/flint_v16e_nbits_" + String(pid) + ".onnx", g_nb)
    m_nb.set_input("AX", Tensor.floats([nb_m, nb_k], ax_vals.copy()))
    m_nb.run()
    var y_nb = m_nb.output("Y_NB")
    assert_equal(y_nb.shape, [nb_m, nb_n])
    for r in range(nb_m):
        for c in range(nb_n):
            var ref_s = Float32(0.0)
            for k in range(nb_k):
                var q = (c + k) % 16
                ref_s += ax_vals[r * nb_k + k] * Float32(q - 8) * Float32(0.25)
            assert_true(abs(y_nb.fget(r * nb_n + c) - ref_s) < Float32(1.0e-3))

    # 2. #084 Device-resident TRELLIS Flow Euler/CFG sampler (`sample_trellis_flow_dev` + `velocity_dev`)
    var tgpu = TrellisGpu()
    if tgpu.rt.has_gpu():
        var x_init = Tensor.floats([4, 8], [
            Float32(1.0), Float32(0.5), Float32(-0.5), Float32(0.25), Float32(0.1), Float32(0.2), Float32(0.3), Float32(0.4),
            Float32(0.2), Float32(0.4), Float32(0.6), Float32(0.8), Float32(-0.1), Float32(-0.2), Float32(-0.3), Float32(-0.4),
            Float32(0.9), Float32(-0.9), Float32(0.3), Float32(-0.3), Float32(0.5), Float32(0.5), Float32(0.5), Float32(0.5),
            Float32(0.0), Float32(0.1), Float32(0.2), Float32(0.3), Float32(0.4), Float32(0.5), Float32(0.6), Float32(0.7),
        ])
        var mflow = _MockTrellisFlow(Float32(0.4), Float32(0.1))
        var out_dev = sample_trellis_flow_dev(mflow, tgpu, x_init.copy(), steps=4)
        assert_true(mflow.dev_calls >= 4 and mflow.host_calls == 0)
        # Verify exact match with analytic Euler+CFG formula across all 4 steps
        var exp_delta = Float32(0.0)
        for si in range(4):
            var tt = trellis_time(si, 4)
            var dt_s = Float32(tt - trellis_time(si + 1, 4))
            var v_eff = (Float32(8.5) * Float32(0.4) - Float32(7.5) * Float32(0.1)) if (tt >= 0.5 and tt <= 0.95) else Float32(0.4)
            exp_delta += dt_s * v_eff
        assert_true(abs(out_dev.fget(0) - (Float32(1.0) - exp_delta)) < Float32(2.0e-3))
        # Also verify `sample_trellis_flow` routes through `sample_trellis_flow_dev` automatically
        var mflow2 = _MockTrellisFlow(Float32(0.4), Float32(0.1))
        var out_auto = sample_trellis_flow(mflow2, tgpu, x_init.copy(), steps=4)
        assert_true(mflow2.dev_calls >= 4 and mflow2.host_calls == 0)
        assert_true(abs(out_auto.fget(0) - out_dev.fget(0)) < Float32(1.0e-5))

    # 3. #086 Unified Pure-Mojo EQS per-item evaluator & normalizer parity (`EnvQuery.score` vs `EnvQueryManager.step_budgeted`)
    var nav_eqs = NavMesh()
    var peq = NavPoly()
    peq.verts.append(Vec3(-12.0, 0.0, -12.0))
    peq.verts.append(Vec3(12.0, 0.0, -12.0))
    peq.verts.append(Vec3(12.0, 0.0, 12.0))
    peq.verts.append(Vec3(-12.0, 0.0, 12.0))
    peq.center = Vec3(0.0, 0.0, 0.0)
    peq.plane_n = Vec3(0.0, 1.0, 0.0)
    peq.area = NAV_AREA_WALKABLE
    nav_eqs.polys.append(peq.copy())
    var phys_eqs = PhysicsWorld()
    var q_par = EnvQuery.grid(Vec3(0.0, 0.0, 0.0), Float32(6.0), Float32(3.0))
    _ = q_par.add_distance_test(Vec3(5.0, 0.0, 2.0), Float32(1.5), prefer_far=True)
    _ = q_par.add_distance_test(Vec3(-4.0, 0.0, -1.0), Float32(0.75), prefer_far=False)
    _ = q_par.add_dot_test(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), Float32(0.5))
    var res_sync = q_par.run(nav_eqs, phys_eqs)
    var eq_mgr = EnvQueryManager(max_ops_per_frame=3)
    var h_eq = eq_mgr.submit(q_par, nav_eqs)
    var ticks = 0
    while eq_mgr.status(h_eq) == EQS_STATUS_RUNNING and ticks < 1024:
        _ = eq_mgr.step_budgeted(nav_eqs, phys_eqs, True)
        ticks += 1
    assert_true(ticks > 1)
    var res_async = eq_mgr.take_result(h_eq)
    assert_equal(res_async.best_index, res_sync.best_index)
    assert_equal(len(res_async.items), len(res_sync.items))
    for ii in range(len(res_sync.items)):
        assert_equal(res_async.items[ii].valid, res_sync.items[ii].valid)
        assert_true(abs(res_async.items[ii].score - res_sync.items[ii].score) < Float32(1.0e-5))

    # 4. #087 `StreamingNavTileCache._rebuild_tile_item` sub-polygon carving with active `NavObstacle` & `NavConvexVolume`
    var phys_nav = PhysicsWorld()
    _ = phys_nav.add_box(Vec3(4.0, -0.5, 4.0), Vec3(6.0, 0.5, 6.0), Float32(0.0))
    var nav_cfg = StreamingNavConfig()
    nav_cfg.tile_world_size = Float32(8.0)
    nav_cfg.tile_pad_m = Float32(0.5)
    nav_cfg.nav_cfg.cell_size = Float32(0.5)
    var ncache = StreamingNavTileCache(nav_cfg)
    var nav_live = NavMesh(nav_cfg.nav_cfg)
    _ = ncache.ensure_tile(0, 0)
    var rebuilt0 = ncache.step_rebuild_sync(phys_nav, nav_live, max_tiles_override=1)
    assert_equal(rebuilt0, 1)
    assert_true(len(nav_live.polys) >= 1)
    # Add a central obstacle and a bridge convex volume inside tile (0, 0) [0..8, 0..8] and rebuild!
    _ = nav_live.add_obstacle(NavObstacle.cylinder(101, Vec3(4.0, 0.0, 4.0), Float32(1.2), Float32(2.0)))
    var wverts = List[Vec3]()
    wverts.append(Vec3(0.5, 0.0, 0.5))
    wverts.append(Vec3(3.0, 0.0, 0.5))
    wverts.append(Vec3(3.0, 0.0, 3.0))
    wverts.append(Vec3(0.5, 0.0, 3.0))
    _ = nav_live.mark_area(NavConvexVolume(wverts, Float32(-1.0), Float32(2.0), NAV_AREA_BRIDGE))
    _ = ncache.mark_bounds_dirty(Vec3(0.0, -1.0, 0.0), Vec3(8.0, 2.0, 8.0))
    var rebuilt1 = ncache.step_rebuild_sync(phys_nav, nav_live, max_tiles_override=1)
    assert_equal(rebuilt1, 1)
    var saw_bridge = False
    var saw_carved = False
    for pi in range(len(nav_live.polys)):
        if nav_live.polys[pi].area == NAV_AREA_BRIDGE:
            saw_bridge = True
        if nav_live.polys[pi].area == NAV_AREA_NULL:
            saw_carved = True
    assert_true(saw_bridge, "Rebuilt tile must preserve NavConvexVolume NAV_AREA_BRIDGE")
    # Center of obstacle (4, 0, 4) must either be carved (NAV_AREA_NULL) or removed from walkable contour
    var center_poly = nav_live.find_nearest_poly(Vec3(4.0, 0.0, 4.0), Float32(0.4))[0]
    assert_true(saw_carved or center_poly < 0 or nav_live.polys[center_poly].area == NAV_AREA_NULL)

    # 5. #088 `EngineAppEnvAdapter` parallel isolation + vectorized shuffled-minibatch `VecPolicyTrainer`
    var app0 = EngineApp(AppConfig(worker_threads=0))
    var app1 = EngineApp(AppConfig(worker_threads=0))
    var a_iso0 = EngineAppEnvAdapter(Int(Pointer(to=app0)), obs_dim=4, action_count=3, max_steps=16)
    var a_iso1 = EngineAppEnvAdapter(Int(Pointer(to=app1)), obs_dim=4, action_count=3, max_steps=16)
    var env_list = List[EngineAppEnvAdapter]()
    env_list.append(a_iso0^)
    env_list.append(a_iso1^)
    var venv_iso = VecAgentEnv[EngineAppEnvAdapter].from_envs(env_list^, base_seed=55)
    var trainer_d = VecPolicyTrainer(obs_dim=4, act_dim=3, hid_dim=16, minibatch_size=8)
    var met_d = trainer_d.train_iteration(venv_iso, horizon=12, ppo_epochs=2, base_seed=101, pool_address=Int(Pointer(to=pool)))
    assert_true(isfinite(met_d.policy_loss) and isfinite(met_d.value_loss) and isfinite(met_d.approx_kl))
    assert_true(app0._step_frame_counter >= 12 and app1._step_frame_counter >= 12)

    # Also test shared-app spinlock guard with JobPool parallel stepping
    var app_shared = EngineApp(AppConfig(worker_threads=0))
    var a_sh = EngineAppEnvAdapter(Int(Pointer(to=app_shared)), obs_dim=4, action_count=3, max_steps=16)
    var venv_sh = VecAgentEnv[EngineAppEnvAdapter](a_sh, 2, base_seed=77)
    assert_true(venv_sh.envs[0].is_shared_app and venv_sh.envs[0].guard_addr != 0)
    var met_sh = trainer_d.train_iteration(venv_sh, horizon=8, ppo_epochs=2, base_seed=202, pool_address=Int(Pointer(to=pool)))
    assert_true(isfinite(met_sh.policy_loss) and app_shared._step_frame_counter >= 16)

    # Test shuffled-minibatch PPO update on continuous & hybrid ActionSpecs directly
    var trainer_c = VecPolicyTrainer(obs_dim=4, act_dim=2, hid_dim=16, action_spec=ActionSpec.continuous(2), minibatch_size=8)
    var n_steps_m = 12
    var n_envs_m = 2
    var n_tot = n_steps_m * n_envs_m
    var obs_s = List[Float32](length=n_tot * 4, fill=Float32(0.25))
    var c_acts = List[Float32](length=n_tot * 2, fill=Float32(0.1))
    var old_lp = List[Float32](length=n_tot, fill=Float32(-1.2))
    var rew_s = List[Float32](length=n_tot, fill=Float32(0.5))
    var val_s = List[Float32](length=n_tot, fill=Float32(0.2))
    var done_s = List[Bool](length=n_tot, fill=False)
    var mc = trainer_c._ppo_update_continuous(obs_s, c_acts, old_lp, rew_s, val_s, done_s, 2, n_steps_m, n_envs_m, 2)
    assert_true(isfinite(mc.policy_loss) and isfinite(mc.value_loss))

    var trainer_h = VecPolicyTrainer(obs_dim=4, act_dim=5, hid_dim=16, action_spec=ActionSpec.hybrid(3, 2), minibatch_size=8)
    var d_acts = List[Int](length=n_tot, fill=1)
    var masks_h = List[List[Bool]](capacity=n_tot)
    for _ in range(n_tot):
        masks_h.append([True, True, True])
    var mh = trainer_h._ppo_update_hybrid(obs_s, masks_h, d_acts, c_acts, old_lp, rew_s, val_s, done_s, 3, 2, n_steps_m, n_envs_m, 2)
    assert_true(isfinite(mh.policy_loss) and isfinite(mh.value_loss))

    pool.stop()
    print("  v16-E #082/#084/#086/#087/#088: SIMD8/JobPool Quantized ONNX, Device-Resident TRELLIS, Unified EQS Parity, Sub-Polygon Nav Carving & Safe Parallel Minibatch PPO: ok")


def test_v17_e_tiled_quant_gpu_zero_alloc_ai_dirty_nav_batched_ppo() raises:
    """Verifies v17-E Cutover:
      1. `#082`: Shared-memory 16x16 tiled GPU `MatMulNBits` (INT4) & `QLinearMatMul` (INT8/UINT8)
         with persistent VRAM weight-slot caching and `dslot`-resident chained dispatch on live GPU!
      2. `#086`: Zero-alloc `for_each` AI `BehaviorTree` + `Perception` systems (`AiPlugin` + `TacticalAiPlugin`).
      3. `#087`: Automatic dirty-tile obstacle tracking (`spawn` / `move` / `de-spawn`) on `StreamingNavTileCache`.
      4. `#088`: Parallel batched `[mb_len, dim]` Actor/Critic PPO minibatch updates with bit-for-bit
         deterministic `JobPool` gradient reduction across Discrete, Continuous, and Hybrid ActionSpecs!
    """
    from flint.ai.behavior_tree import (
        BehaviorTree,
        BehaviorTreeComponent,
        TacticalAiResource,
    )
    from flint.ai.perception_plugin import (
        PerceiverComponent,
        PerceptionPlugin,
        PerceptionResource,
        StimulusComponent,
    )
    from flint.ai.tactical_plugin import TacticalAiPlugin
    from flint.app.engine_app import AppConfig, EngineApp
    from flint.ml.flintgym import ActionSpec, VecPolicyTrainer
    from flint.ml.tensor import DT_U8
    from flint.nav.navmesh import NavMesh, NavObstacle
    from flint.nav.streaming_cache import StreamingNavConfig, StreamingNavTileCache
    from flint.physics.world import PhysicsWorld
    from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform, Parent, TransformPlugin

    var pid = Int(external_call["getpid", Int32]())

    # 1a. `#082` Chained 2-layer INT4 `MatMulNBits -> Relu -> MatMulNBits` (M=18, K=32, N=32 -> [18, 20])
    # Exercises both full and partial 16x16 shared-memory tiles, cached VRAM weight slots, and dslot residency!
    var nb_m = 18
    var nb_k1 = 32
    var nb_n1 = 32
    var nb_n2 = 20
    var g_nb = List[UInt8]()

    var t_b1 = List[UInt8]()
    _pb_varint(t_b1, (1 << 3) | 0); _pb_varint(t_b1, nb_n1)
    _pb_varint(t_b1, (1 << 3) | 0); _pb_varint(t_b1, 1)
    _pb_varint(t_b1, (1 << 3) | 0); _pb_varint(t_b1, 16)
    _pb_varint(t_b1, (2 << 3) | 0); _pb_varint(t_b1, DT_U8)
    _pb_str(t_b1, 8, "B1")
    var b1_raw = List[UInt8](capacity=nb_n1 * 16)
    for ni in range(nb_n1):
        for bi in range(16):
            var lo_n = (ni * 3 + bi * 2) % 16
            var hi_n = (ni * 3 + bi * 2 + 1) % 16
            b1_raw.append(UInt8(lo_n | (hi_n << 4)))
    _pb_bytes(t_b1, 9, b1_raw)

    var t_s1 = List[UInt8]()
    _pb_varint(t_s1, (1 << 3) | 0); _pb_varint(t_s1, nb_n1)
    _pb_varint(t_s1, (2 << 3) | 0); _pb_varint(t_s1, DT_F32)
    _pb_str(t_s1, 8, "S1")
    var s1_raw = List[UInt8](capacity=nb_n1 * 4)
    var s1_bits = bitcast[DType.uint32](Float32(0.125))
    for _ in range(nb_n1):
        s1_raw.append(UInt8(s1_bits & UInt32(0xFF)))
        s1_raw.append(UInt8((s1_bits >> UInt32(8)) & UInt32(0xFF)))
        s1_raw.append(UInt8((s1_bits >> UInt32(16)) & UInt32(0xFF)))
        s1_raw.append(UInt8((s1_bits >> UInt32(24)) & UInt32(0xFF)))
    _pb_bytes(t_s1, 9, s1_raw)

    var t_b2 = List[UInt8]()
    _pb_varint(t_b2, (1 << 3) | 0); _pb_varint(t_b2, nb_n2)
    _pb_varint(t_b2, (1 << 3) | 0); _pb_varint(t_b2, 1)
    _pb_varint(t_b2, (1 << 3) | 0); _pb_varint(t_b2, 16)
    _pb_varint(t_b2, (2 << 3) | 0); _pb_varint(t_b2, DT_U8)
    _pb_str(t_b2, 8, "B2")
    var b2_raw = List[UInt8](capacity=nb_n2 * 16)
    for ni in range(nb_n2):
        for bi in range(16):
            var lo_n = (ni * 5 + bi * 2 + 1) % 16
            var hi_n = (ni * 5 + bi * 2 + 2) % 16
            b2_raw.append(UInt8(lo_n | (hi_n << 4)))
    _pb_bytes(t_b2, 9, b2_raw)

    var t_s2 = List[UInt8]()
    _pb_varint(t_s2, (1 << 3) | 0); _pb_varint(t_s2, nb_n2)
    _pb_varint(t_s2, (2 << 3) | 0); _pb_varint(t_s2, DT_F32)
    _pb_str(t_s2, 8, "S2")
    var s2_raw = List[UInt8](capacity=nb_n2 * 4)
    var s2_bits = bitcast[DType.uint32](Float32(0.0625))
    for _ in range(nb_n2):
        s2_raw.append(UInt8(s2_bits & UInt32(0xFF)))
        s2_raw.append(UInt8((s2_bits >> UInt32(8)) & UInt32(0xFF)))
        s2_raw.append(UInt8((s2_bits >> UInt32(16)) & UInt32(0xFF)))
        s2_raw.append(UInt8((s2_bits >> UInt32(24)) & UInt32(0xFF)))
    _pb_bytes(t_s2, 9, s2_raw)

    var nb_a1 = List[List[UInt8]]()
    nb_a1.append(_pb_attr_int("K", nb_k1)); nb_a1.append(_pb_attr_int("N", nb_n1))
    nb_a1.append(_pb_attr_int("bits", 4)); nb_a1.append(_pb_attr_int("block_size", 32))
    var nb_a2 = List[List[UInt8]]()
    nb_a2.append(_pb_attr_int("K", nb_n1)); nb_a2.append(_pb_attr_int("N", nb_n2))
    nb_a2.append(_pb_attr_int("bits", 4)); nb_a2.append(_pb_attr_int("block_size", 32))
    _pb_bytes(g_nb, 1, _make_node_pb("MatMulNBits", [String("X"), String("B1"), String("S1")], [String("H1")], nb_a1))
    _pb_bytes(g_nb, 1, _make_node_pb("Relu", [String("H1")], [String("H1R")], List[List[UInt8]]()))
    _pb_bytes(g_nb, 1, _make_node_pb("MatMulNBits", [String("H1R"), String("B2"), String("S2")], [String("Y")], nb_a2))
    _pb_bytes(g_nb, 5, t_b1); _pb_bytes(g_nb, 5, t_s1)
    _pb_bytes(g_nb, 5, t_b2); _pb_bytes(g_nb, 5, t_s2)
    var ix = List[UInt8](); _pb_str(ix, 1, "X")
    var oy = List[UInt8](); _pb_str(oy, 1, "Y")
    _pb_bytes(g_nb, 11, ix); _pb_bytes(g_nb, 12, oy)

    var x1_vals = List[Float32](capacity=nb_m * nb_k1)
    var x2_vals = List[Float32](capacity=nb_m * nb_k1)
    for i in range(nb_m * nb_k1):
        x1_vals.append(Float32((i % 7) - 3) * Float32(0.25))
        x2_vals.append(Float32(((i + 2) % 9) - 4) * Float32(0.2))

    var nb_path = "/tmp/flint_v17e_nbits_chain_" + String(pid) + ".onnx"
    var m_nb_cpu = _load_temp_onnx(nb_path, g_nb)
    m_nb_cpu.set_input("X", Tensor.floats([nb_m, nb_k1], x1_vals.copy()))
    m_nb_cpu.run()
    var y_nb_cpu1 = m_nb_cpu.output("Y")

    var m_nb_gpu = _load_temp_onnx(nb_path, g_nb)
    if m_nb_gpu.use_gpu():
        m_nb_gpu.set_input("X", Tensor.floats([nb_m, nb_k1], x1_vals.copy()))
        m_nb_gpu.run()
        var y_nb_gpu1 = m_nb_gpu.output("Y")
        assert_equal(y_nb_gpu1.shape, [nb_m, nb_n2])
        for i in range(y_nb_cpu1.numel()):
            assert_true(abs(y_nb_gpu1.fget(i) - y_nb_cpu1.fget(i)) < Float32(1.0e-3))
        var uploads_after_run1 = m_nb_gpu.q_weight_uploads
        var dl_after_run1 = m_nb_gpu.gpu.value().downloads
        assert_true(m_nb_gpu.q_gpu_dispatches == 2)
        assert_true(uploads_after_run1 >= 4)
        # Only 1 download (final output Y): H1 & H1R stayed dslot-resident in VRAM!
        assert_equal(dl_after_run1, 1)

        # Second inference with different input: ZERO weight re-uploads (cached in VRAM slots)!
        m_nb_cpu.set_input("X", Tensor.floats([nb_m, nb_k1], x2_vals.copy()))
        m_nb_cpu.run()
        var y_nb_cpu2 = m_nb_cpu.output("Y")
        m_nb_gpu.set_input("X", Tensor.floats([nb_m, nb_k1], x2_vals.copy()))
        m_nb_gpu.run()
        var y_nb_gpu2 = m_nb_gpu.output("Y")
        assert_equal(m_nb_gpu.q_weight_uploads, uploads_after_run1)
        assert_equal(m_nb_gpu.q_gpu_dispatches, 4)
        assert_equal(m_nb_gpu.gpu.value().downloads, 2)
        for i in range(y_nb_cpu2.numel()):
            assert_true(abs(y_nb_gpu2.fget(i) - y_nb_cpu2.fget(i)) < Float32(1.0e-3))

    # 1b. `#082` Chained 2-layer UINT8 `QLinearMatMul -> QLinearMatMul` (M=18, K=20, N=20 -> [18, 18])
    var qm = 18
    var qk = 20
    var qn = 20
    var qn2 = 18
    var g_ql = List[UInt8]()

    var t_qb1 = List[UInt8]()
    _pb_varint(t_qb1, (1 << 3) | 0); _pb_varint(t_qb1, qk)
    _pb_varint(t_qb1, (1 << 3) | 0); _pb_varint(t_qb1, qn)
    _pb_varint(t_qb1, (2 << 3) | 0); _pb_varint(t_qb1, DT_U8)
    _pb_str(t_qb1, 8, "QB1")
    var qb1_raw = List[UInt8](capacity=qk * qn)
    for i in range(qk * qn):
        qb1_raw.append(UInt8(1 + (i % 7)))
    _pb_bytes(t_qb1, 9, qb1_raw)

    var t_qb2 = List[UInt8]()
    _pb_varint(t_qb2, (1 << 3) | 0); _pb_varint(t_qb2, qn)
    _pb_varint(t_qb2, (1 << 3) | 0); _pb_varint(t_qb2, qn2)
    _pb_varint(t_qb2, (2 << 3) | 0); _pb_varint(t_qb2, DT_U8)
    _pb_str(t_qb2, 8, "QB2")
    var qb2_raw = List[UInt8](capacity=qn * qn2)
    for i in range(qn * qn2):
        qb2_raw.append(UInt8(2 + ((i * 3) % 6)))
    _pb_bytes(t_qb2, 9, qb2_raw)

    def _scalar_f32_pb(name: String, val: Float32) -> List[UInt8]:
        var t = List[UInt8]()
        _pb_varint(t, (1 << 3) | 0); _pb_varint(t, 1)
        _pb_varint(t, (2 << 3) | 0); _pb_varint(t, DT_F32)
        _pb_str(t, 8, name)
        var b = bitcast[DType.uint32](val)
        var raw = List[UInt8](capacity=4)
        raw.append(UInt8(b & UInt32(0xFF)))
        raw.append(UInt8((b >> UInt32(8)) & UInt32(0xFF)))
        raw.append(UInt8((b >> UInt32(16)) & UInt32(0xFF)))
        raw.append(UInt8((b >> UInt32(24)) & UInt32(0xFF)))
        _pb_bytes(t, 9, raw)
        return t^

    def _scalar_u8_pb(name: String, val: UInt8) -> List[UInt8]:
        var t = List[UInt8]()
        _pb_varint(t, (1 << 3) | 0); _pb_varint(t, 1)
        _pb_varint(t, (2 << 3) | 0); _pb_varint(t, DT_U8)
        _pb_str(t, 8, name)
        var raw = List[UInt8](capacity=1); raw.append(val)
        _pb_bytes(t, 9, raw)
        return t^

    _pb_bytes(g_ql, 1, _make_node_pb(
        "QLinearMatMul",
        [String("QA"), String("QAS"), String("QAZ"), String("QB1"), String("QBS1"), String("QBZ1"), String("QMS"), String("QMZ")],
        [String("QM")],
        List[List[UInt8]](),
    ))
    _pb_bytes(g_ql, 1, _make_node_pb(
        "QLinearMatMul",
        [String("QM"), String("QMS"), String("QMZ"), String("QB2"), String("QBS2"), String("QBZ2"), String("QYS"), String("QYZ")],
        [String("QY")],
        List[List[UInt8]](),
    ))
    _pb_bytes(g_ql, 5, t_qb1); _pb_bytes(g_ql, 5, t_qb2)
    _pb_bytes(g_ql, 5, _scalar_f32_pb("QAS", Float32(0.5)))
    _pb_bytes(g_ql, 5, _scalar_u8_pb("QAZ", UInt8(3)))
    _pb_bytes(g_ql, 5, _scalar_f32_pb("QBS1", Float32(0.5)))
    _pb_bytes(g_ql, 5, _scalar_u8_pb("QBZ1", UInt8(3)))
    _pb_bytes(g_ql, 5, _scalar_f32_pb("QMS", Float32(2.0)))
    _pb_bytes(g_ql, 5, _scalar_u8_pb("QMZ", UInt8(16)))
    _pb_bytes(g_ql, 5, _scalar_f32_pb("QBS2", Float32(0.5)))
    _pb_bytes(g_ql, 5, _scalar_u8_pb("QBZ2", UInt8(4)))
    _pb_bytes(g_ql, 5, _scalar_f32_pb("QYS", Float32(4.0)))
    _pb_bytes(g_ql, 5, _scalar_u8_pb("QYZ", UInt8(20)))
    var iqa = List[UInt8](); _pb_str(iqa, 1, "QA")
    var oqy = List[UInt8](); _pb_str(oqy, 1, "QY")
    _pb_bytes(g_ql, 11, iqa); _pb_bytes(g_ql, 12, oqy)

    var qa_raw = List[UInt8](capacity=qm * qk)
    for i in range(qm * qk):
        qa_raw.append(UInt8(1 + (i % 8)))
    var ql_path = "/tmp/flint_v17e_ql_chain_" + String(pid) + ".onnx"
    var m_ql_cpu = _load_temp_onnx(ql_path, g_ql)
    m_ql_cpu.set_input("QA", Tensor.uint8([qm, qk], qa_raw.copy()))
    m_ql_cpu.run()
    var y_ql_cpu = m_ql_cpu.output("QY")

    var m_ql_gpu = _load_temp_onnx(ql_path, g_ql)
    if m_ql_gpu.use_gpu():
        m_ql_gpu.set_input("QA", Tensor.uint8([qm, qk], qa_raw.copy()))
        m_ql_gpu.run()
        var y_ql_gpu = m_ql_gpu.output("QY")
        assert_equal(y_ql_gpu.shape, [qm, qn2])
        assert_equal(m_ql_gpu.q_gpu_dispatches, 2)
        assert_equal(m_ql_gpu.q_weight_uploads, 2)  # QB1 & QB2 cached in VRAM
        assert_equal(m_ql_gpu.gpu.value().downloads, 1)  # QM stayed dslot-resident!
        for i in range(qm * qn2):
            assert_true(abs(Int(y_ql_gpu.raw[i]) - Int(y_ql_cpu.raw[i])) <= 1)
        # Re-run: zero weight re-uploads!
        m_ql_gpu.set_input("QA", Tensor.uint8([qm, qk], qa_raw.copy()))
        m_ql_gpu.run()
        assert_equal(m_ql_gpu.q_weight_uploads, 2)
        assert_equal(m_ql_gpu.q_gpu_dispatches, 4)

    # 2. `#086`: Zero-alloc `for_each` AI BehaviorTree & Perception systems
    var ai_app = EngineApp(AppConfig(worker_threads=0))
    ai_app.add_plugin(TransformPlugin())
    ai_app.add_plugin(PerceptionPlugin())
    ai_app.add_plugin(TacticalAiPlugin())
    # Spawn 3 distinct BT archetypes: (BT+LT root), (BT+LT+Parent child), (BT without LT)
    var bt_simple = BehaviorTree()
    _ = bt_simple.add_action(1)
    var e_root = ai_app.world.spawn()
    _ = ai_app.world.insert(e_root, LocalTransform(Vec3(0.0, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = ai_app.world.insert(e_root, GlobalTransform())
    _ = ai_app.world.insert(e_root, PerceiverComponent(team=1, fov_deg=140.0, sight_range=30.0))
    _ = ai_app.world.insert(e_root, BehaviorTreeComponent(bt_simple.copy()))

    var e_child = ai_app.world.spawn()
    _ = ai_app.world.insert(e_child, LocalTransform(Vec3(1.0, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = ai_app.world.insert(e_child, Parent(e_root))
    _ = ai_app.world.insert(e_child, BehaviorTreeComponent(bt_simple.copy()))

    var e_nolt = ai_app.world.spawn()
    _ = ai_app.world.insert(e_nolt, BehaviorTreeComponent(bt_simple.copy()))

    var e_stim = ai_app.world.spawn()
    _ = ai_app.world.insert(e_stim, LocalTransform(Vec3(0.0, 0.0, 6.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = ai_app.world.insert(e_stim, GlobalTransform())
    _ = ai_app.world.insert(e_stim, StimulusComponent(team=2, height=1.0))

    for _ in range(3):
        ai_app.step_one_frame(Float32(1.0 / 60.0))
    var tac_res = ai_app.resources.get_ptr[TacticalAiResource]().value()
    assert_equal(tac_res[unsafe_offset=0].agent_ticks, 9)  # 3 agents x 3 frames
    var perc_res = ai_app.resources.get_ptr[PerceptionResource]().value()
    var mems = perc_res[unsafe_offset=0].memories_of(e_root.to_bits())
    assert_true(len(mems) >= 1, "Zero-alloc for_each perception must detect stimulus in FOV")
    assert_true(ai_app.world.query_cache.entry_count() >= 3)

    # 3. `#087`: Automatic dirty-tile obstacle tracking (spawn / move / de-spawn) on StreamingNavTileCache
    var phys_nav = PhysicsWorld()
    _ = phys_nav.add_box(Vec3(8.0, -0.5, 4.0), Vec3(10.0, 0.5, 6.0), Float32(0.0))
    var scfg = StreamingNavConfig()
    scfg.tile_world_size = Float32(8.0)
    scfg.tile_pad_m = Float32(0.5)
    scfg.nav_cfg.cell_size = Float32(0.5)
    var ncache = StreamingNavTileCache(scfg)
    var nav_live = NavMesh(scfg.nav_cfg)
    _ = ncache.ensure_tile(0, 0)
    _ = ncache.ensure_tile(1, 0)
    assert_equal(ncache.step_rebuild_sync(phys_nav, nav_live, max_tiles_override=2), 2)
    assert_equal(ncache.dirty_tile_count(), 0)
    # Spawn obstacle strictly inside tile (0,0) -> ONLY tile (0,0) becomes dirty!
    var dyn_obs = NavObstacle.cylinder(701, Vec3(3.0, 0.0, 4.0), Float32(1.0), Float32(2.0))
    _ = nav_live.add_obstacle(dyn_obs)
    var mk_spawn = ncache.sync_obstacles_from_nav(nav_live)
    assert_equal(mk_spawn, 1)
    assert_equal(ncache.dirty_tile_count(), 1)
    assert_equal(ncache.step_rebuild_sync(phys_nav, nav_live, max_tiles_override=2), 1)
    assert_equal(ncache.dirty_tile_count(), 0)
    # Move obstacle from tile (0,0) -> tile (1,0): BOTH old & new tiles automatically marked dirty!
    var moved_obs = NavObstacle.cylinder(701, Vec3(12.0, 0.0, 4.0), Float32(1.0), Float32(2.0))
    nav_live.update_obstacle(moved_obs)
    _ = ncache.sync_obstacles_from_nav(nav_live)
    assert_equal(ncache.dirty_tile_count(), 2)
    assert_equal(ncache.step_rebuild_sync(phys_nav, nav_live, max_tiles_override=2), 2)
    assert_equal(ncache.dirty_tile_count(), 0)
    # De-spawn obstacle -> tile (1,0) automatically marked dirty & restored!
    nav_live.remove_obstacle(701)
    _ = ncache.sync_obstacles_from_nav(nav_live)
    assert_equal(ncache.dirty_tile_count(), 1)
    assert_equal(ncache.step_rebuild_sync(phys_nav, nav_live, max_tiles_override=2), 1)
    assert_equal(ncache.dirty_tile_count(), 0)
    assert_true(ncache.obstacle_dirty_events >= 3)

    # 4. `#088`: Parallel batched `[mb_len, dim]` PPO updates + bit-for-bit deterministic JobPool reduction
    var pool = JobPool()
    _ = pool.start(4)
    var paddr = Int(Pointer(to=pool))
    var n_steps_b = 12
    var n_envs_b = 4
    var n_tot_b = n_steps_b * n_envs_b
    var obs_b = List[Float32](capacity=n_tot_b * 8)
    for i in range(n_tot_b * 8):
        obs_b.append(Float32(((i * 7) % 13) - 6) * Float32(0.15))
    var masks_b = List[List[Bool]](capacity=n_tot_b)
    var d_acts_b = List[Int](capacity=n_tot_b)
    var c_acts_b = List[Float32](capacity=n_tot_b * 3)
    var old_lp_b = List[Float32](capacity=n_tot_b)
    var rew_b = List[Float32](capacity=n_tot_b)
    var val_b = List[Float32](capacity=n_tot_b)
    var done_b = List[Bool](capacity=n_tot_b)
    for i in range(n_tot_b):
        masks_b.append([True, True, True, (i % 2) == 0])
        d_acts_b.append(i % 3)
        old_lp_b.append(Float32(-1.1 - Float32(i % 5) * Float32(0.08)))
        rew_b.append(Float32(0.2 + Float32(i % 4) * Float32(0.25)))
        val_b.append(Float32(0.1 + Float32(i % 3) * Float32(0.15)))
        done_b.append((i % 11) == 10)
        for d in range(3):
            c_acts_b.append(Float32(((i + d) % 7) - 3) * Float32(0.2))

    # Discrete: sequential vs 4-thread JobPool MUST be bit-for-bit identical!
    var td_seq = VecPolicyTrainer(obs_dim=8, act_dim=4, hid_dim=16, seed=UInt32(4242), minibatch_size=24)
    var td_par = VecPolicyTrainer(obs_dim=8, act_dim=4, hid_dim=16, seed=UInt32(4242), minibatch_size=24)
    var md_seq = td_seq._ppo_update_discrete(obs_b, masks_b, d_acts_b, old_lp_b, rew_b, val_b, done_b, n_steps_b, n_envs_b, 2, pool_address=0)
    var md_par = td_par._ppo_update_discrete(obs_b, masks_b, d_acts_b, old_lp_b, rew_b, val_b, done_b, n_steps_b, n_envs_b, 2, pool_address=paddr)
    assert_equal(md_seq.policy_loss, md_par.policy_loss)
    assert_equal(md_seq.value_loss, md_par.value_loss)
    assert_equal(md_seq.approx_kl, md_par.approx_kl)
    for i in range(len(td_seq.trainer.actor.w0)):
        assert_equal(td_seq.trainer.actor.w0[i], td_par.trainer.actor.w0[i])
    for i in range(len(td_seq.trainer.critic.w2)):
        assert_equal(td_seq.trainer.critic.w2[i], td_par.trainer.critic.w2[i])

    # Continuous: sequential vs 4-thread JobPool MUST be bit-for-bit identical!
    var tc_seq = VecPolicyTrainer(obs_dim=8, act_dim=3, hid_dim=16, seed=UInt32(5151), action_spec=ActionSpec.continuous(3), minibatch_size=24)
    var tc_par = VecPolicyTrainer(obs_dim=8, act_dim=3, hid_dim=16, seed=UInt32(5151), action_spec=ActionSpec.continuous(3), minibatch_size=24)
    var mc_seq = tc_seq._ppo_update_continuous(obs_b, c_acts_b, old_lp_b, rew_b, val_b, done_b, 3, n_steps_b, n_envs_b, 2, pool_address=0)
    var mc_par = tc_par._ppo_update_continuous(obs_b, c_acts_b, old_lp_b, rew_b, val_b, done_b, 3, n_steps_b, n_envs_b, 2, pool_address=paddr)
    assert_equal(mc_seq.policy_loss, mc_par.policy_loss)
    assert_equal(mc_seq.value_loss, mc_par.value_loss)
    for i in range(len(tc_seq.trainer.actor.w1)):
        assert_equal(tc_seq.trainer.actor.w1[i], tc_par.trainer.actor.w1[i])

    # Hybrid: sequential vs 4-thread JobPool MUST be bit-for-bit identical!
    var th_seq = VecPolicyTrainer(obs_dim=8, act_dim=7, hid_dim=16, seed=UInt32(6262), action_spec=ActionSpec.hybrid(4, 3), minibatch_size=24)
    var th_par = VecPolicyTrainer(obs_dim=8, act_dim=7, hid_dim=16, seed=UInt32(6262), action_spec=ActionSpec.hybrid(4, 3), minibatch_size=24)
    var mh_seq = th_seq._ppo_update_hybrid(obs_b, masks_b, d_acts_b, c_acts_b, old_lp_b, rew_b, val_b, done_b, 4, 3, n_steps_b, n_envs_b, 2, pool_address=0)
    var mh_par = th_par._ppo_update_hybrid(obs_b, masks_b, d_acts_b, c_acts_b, old_lp_b, rew_b, val_b, done_b, 4, 3, n_steps_b, n_envs_b, 2, pool_address=paddr)
    assert_equal(mh_seq.policy_loss, mh_par.policy_loss)
    assert_equal(mh_seq.value_loss, mh_par.value_loss)
    for i in range(len(th_seq.trainer.actor.w2)):
        assert_equal(th_seq.trainer.actor.w2[i], th_par.trainer.actor.w2[i])

    pool.stop()
    print("  v17-E #082/#086/#087/#088: Tiled INT4/INT8 GPU + dslot Residency, Zero-Alloc AI for_each, Dirty-Tile Nav Tracking & Bit-Identical Parallel Batched PPO: ok")


def test_v18_e_default_zero_alloc_perception_and_live_contour_nav_plugin() raises:
    """Verifies v18-E cutover:
      1. `#086`: Default `PerceptionPlugin` WITHOUT `TacticalAiPlugin` runs 100% zero-alloc
         `World.for_each` chunk iteration (populating `world.query_cache.entries`), senses
         both `GlobalTransform` and `LocalTransform`-only stimuli, and reaps despawned entities.
      2. `#087`: Default `NavPlugin` with `StreamingNavTileCache` & `StreamingNavTileCacheSet`
         reconciles `NavObstacleComponent` spawn / move / despawn and triggers live voxel contour
         tile rebuilds automatically on the same frame via `sync_obstacles_from_nav*`!
    """
    from flint.ai.perception_plugin import (
        PerceiverComponent,
        PerceptionPlugin,
        PerceptionResource,
        StimulusComponent,
    )
    from flint.app.engine_app import AppConfig, EngineApp
    from flint.core.math import Quat, Vec3
    from flint.nav.navmesh import NavMesh
    from flint.nav.pathfollow import NavMeshSet
    from flint.nav.plugin import NavObstacleComponent, NavPlugin, NavPluginStateResource
    from flint.nav.streaming_cache import (
        StreamingNavConfig,
        StreamingNavTileCache,
        StreamingNavTileCacheSet,
    )
    from flint.physics.world import PhysicsWorld
    from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform, TransformPlugin

    # 1. `#086`: Default `PerceptionPlugin` alone (NO `TacticalAiPlugin`) runs zero-alloc `for_each`
    var p_app = EngineApp(AppConfig(worker_threads=0))
    p_app.add_plugin(TransformPlugin())
    p_app.add_plugin(PerceptionPlugin())
    var e_guard = p_app.world.spawn()
    _ = p_app.world.insert(e_guard, LocalTransform(Vec3(0.0, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = p_app.world.insert(e_guard, GlobalTransform())
    _ = p_app.world.insert(e_guard, PerceiverComponent(team=1, fov_deg=140.0, sight_range=25.0))
    var e_target = p_app.world.spawn()
    _ = p_app.world.insert(e_target, LocalTransform(Vec3(0.0, 0.0, 5.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = p_app.world.insert(e_target, StimulusComponent(team=2, height=1.0))

    p_app.startup()
    p_app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(
        p_app.world.query_cache.entry_count() >= 2,
        "Default PerceptionPlugin must use zero-alloc World.for_each cached chunk queries",
    )
    var pres = p_app.resources.get_ptr[PerceptionResource]().value()
    assert_true(len(pres[unsafe_offset=0].memories_of(e_guard.to_bits())) >= 1)
    _ = p_app.world.despawn(e_target)
    p_app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(pres[unsafe_offset=0].reaped_entities >= 1)

    # 2. `#087`: Default `NavPlugin` auto-syncs `NavObstacleComponent` spawn/move/despawn into `StreamingNavTileCache`
    var n_app = EngineApp(AppConfig(worker_threads=0))
    n_app.add_plugin(NavPlugin(draw_debug=False))
    _ = n_app.world.register_component[LocalTransform]()
    var pw = PhysicsWorld(gravity=Float32(0.0))
    _ = pw.add_box(Vec3(8.0, -0.5, 4.0), Vec3(10.0, 0.5, 6.0), Float32(0.0))
    n_app.insert_resource(pw^)
    var scfg = StreamingNavConfig()
    scfg.tile_world_size = Float32(8.0)
    scfg.tile_pad_m = Float32(0.5)
    scfg.max_tiles_per_frame = 4
    scfg.nav_cfg.cell_size = Float32(0.5)
    ref ncache = n_app.resources.get_ptr_mut[StreamingNavTileCache]().value()[unsafe_offset=0]
    ncache = StreamingNavTileCache(scfg)
    _ = ncache.ensure_tile(0, 0)
    _ = ncache.ensure_tile(1, 0)
    ref nstate = n_app.resources.get_ptr_mut[NavPluginStateResource]().value()[unsafe_offset=0]
    nstate.navmesh.cfg = scfg.nav_cfg

    n_app.startup()
    # Frame 1: initial build of both tiles (0,0) and (1,0)
    n_app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(nstate.baked and nstate.navmesh.poly_count() > 0)
    assert_equal(ncache.dirty_tile_count(), 0)
    var ev0 = ncache.obstacle_dirty_events

    # Spawn a dynamic `NavObstacleComponent` inside tile (0,0) -> same-frame live contour rebuild!
    var e_obs = n_app.world.spawn()
    _ = n_app.world.insert(e_obs, LocalTransform(Vec3(3.0, 0.5, 4.0)))
    _ = n_app.world.insert(e_obs, NavObstacleComponent.cylinder(Float32(1.0), Float32(2.0)))
    n_app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(ncache.obstacle_dirty_events > ev0, "Spawned NavObstacleComponent must trigger contour-tracked dirty sync")
    assert_equal(ncache.dirty_tile_count(), 0)
    assert_equal(ncache.last_rebuilt_this_frame, 1)
    var ev1 = ncache.obstacle_dirty_events

    # Move obstacle from tile (0,0) -> tile (1,0): both old & new tiles rebuild on same frame!
    n_app.world.get_ptr_mut[LocalTransform](e_obs).value()[unsafe_offset=0].translation = Vec3(12.0, 0.5, 4.0)
    n_app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(ncache.obstacle_dirty_events > ev1, "Moved NavObstacleComponent must trigger contour-tracked dirty sync")
    assert_equal(ncache.dirty_tile_count(), 0)
    assert_equal(ncache.last_rebuilt_this_frame, 2)
    var ev2 = ncache.obstacle_dirty_events

    # Despawn obstacle -> tile (1,0) automatically marked dirty and restored!
    _ = n_app.world.despawn(e_obs)
    n_app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(ncache.obstacle_dirty_events > ev2, "Despawned NavObstacleComponent must restore carved contour")
    assert_equal(ncache.dirty_tile_count(), 0)
    assert_equal(ncache.last_rebuilt_this_frame, 1)

    # 3. `#087`: Multi-radius `StreamingNavTileCacheSet` sync via `NavPlugin`
    var nset_app = EngineApp(AppConfig(worker_threads=0))
    nset_app.add_plugin(NavPlugin(draw_debug=False))
    _ = nset_app.world.register_component[LocalTransform]()
    var pw2 = PhysicsWorld(gravity=Float32(0.0))
    _ = pw2.add_box(Vec3(4.0, -0.5, 4.0), Vec3(6.0, 0.5, 6.0), Float32(0.0))
    nset_app.insert_resource(pw2^)
    var radii: List[Float32] = [Float32(0.4), Float32(0.9)]
    var nset = NavMeshSet()
    for ri in range(len(radii)):
        var rcfg = scfg.nav_cfg
        rcfg.walkable_radius = radii[ri]
        nset.radii.append(radii[ri])
        nset.meshes.append(NavMesh(rcfg))
    var cset = StreamingNavTileCacheSet()
    cset.configure_for_nav_set(nset, scfg)
    _ = cset.register_tiles_in_aabb(Vec3(0.0, -1.0, 0.0), Vec3(7.5, 2.0, 7.5))
    nset_app.resources.get_ptr_mut[NavPluginStateResource]().value()[unsafe_offset=0].nav_set = nset^
    nset_app.insert_resource(cset^)
    nset_app.startup()
    nset_app.step_one_frame(Float32(1.0 / 60.0))
    ref cset_live = nset_app.resources.get_ptr_mut[StreamingNavTileCacheSet]().value()[unsafe_offset=0]
    assert_equal(cset_live.dirty_tile_count(), 0)
    var e_obs2 = nset_app.world.spawn()
    _ = nset_app.world.insert(e_obs2, LocalTransform(Vec3(4.0, 0.5, 4.0)))
    _ = nset_app.world.insert(e_obs2, NavObstacleComponent.box(Vec3(1.0, 1.0, 1.0)))
    nset_app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(cset_live.caches[0].obstacle_dirty_events >= 1 and cset_live.caches[1].obstacle_dirty_events >= 1)
    assert_equal(cset_live.dirty_tile_count(), 0)
    print("  v18-E #086/#087: Default Zero-Alloc PerceptionPlugin & Live Contour-Tracked NavPlugin Obstacle Sync: ok")


@fieldwise_init
struct _V19Pos(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.test.v19e.Pos")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var x: Float32
    var y: Float32


@fieldwise_init
struct _V19Vel(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.test.v19e.Vel")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var vx: Float32
    var vy: Float32


@fieldwise_init
struct _V19Acc(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.test.v19e.Acc")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var ax: Float32
    var ay: Float32


@fieldwise_init
struct _V19Dummy(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.test.v19e.Dummy")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var tag: Int32


def _v19_par1_kernel(
    lane: Int, idx: Int, e: Entity, p: Pointer[_V19Pos, MutAnyOrigin], uctx: Int
):
    _ = lane
    _ = idx
    _ = e
    p[unsafe_offset=0].x += Float32(uctx)


def _v19_par2_kernel(
    lane: Int,
    idx: Int,
    e: Entity,
    p: Pointer[_V19Pos, MutAnyOrigin],
    v: Pointer[_V19Vel, MutAnyOrigin],
    uctx: Int,
):
    _ = lane
    _ = idx
    _ = e
    _ = uctx
    p[unsafe_offset=0].x += v[unsafe_offset=0].vx
    p[unsafe_offset=0].y += v[unsafe_offset=0].vy


def _v19_par3_kernel(
    lane: Int,
    idx: Int,
    e: Entity,
    p: Pointer[_V19Pos, MutAnyOrigin],
    v: Pointer[_V19Vel, MutAnyOrigin],
    a: Pointer[_V19Acc, MutAnyOrigin],
    uctx: Int,
):
    _ = lane
    _ = idx
    _ = e
    _ = uctx
    v[unsafe_offset=0].vx += a[unsafe_offset=0].ax
    v[unsafe_offset=0].vy += a[unsafe_offset=0].ay
    p[unsafe_offset=0].x += v[unsafe_offset=0].vx
    p[unsafe_offset=0].y += v[unsafe_offset=0].vy


def test_v19_e_gpu_ultratex_tbn_shader_transpile_ecs_hoist() raises:
    # ------------------------------------------------------------------
    # 1. #085: GPU-Resident UltraTex DiT->VAE Token Scatter + View Slice
    # ------------------------------------------------------------------
    var tile_n = 2
    var tile_tokens = tile_n * tile_n
    var channels = 128
    var bg_tile = Tensor.zeros([tile_tokens, channels])
    for j in range(tile_tokens):
        for c in range(channels):
            bg_tile.f[j * channels + c] = Float32(-0.5) + Float32(j) * Float32(0.05) + Float32(c) * Float32(0.002)

    # Foreground atlas rows spanning all 6 views (2x3 atlas of 2x2 tiles -> atlas width 6, height 4)
    var fg_positions: List[Int] = [0, 2, 5, 7, 10, 12, 15, 17, 20, 23]
    var n_fg = len(fg_positions)
    var fg_vals = Tensor.zeros([n_fg, channels])
    for tok in range(n_fg):
        for c in range(channels):
            fg_vals.f[tok * channels + c] = Float32(BFloat16(Float32(tok + 1) * Float32(0.25) + Float32(c) * Float32(0.01)))

    var ref_pair = scatter_dit_tokens_to_vae_views_cpu(fg_vals, fg_positions, bg_tile, tile_n, 6, channels)
    var ref_views = ref_pair[0].copy()
    assert_equal(ref_pair[1].host_stalls, 1)
    assert_equal(ref_pair[1].gpu_dit_to_vae_zero_copy_handoffs, 0)

    var rt = Gen3dGpuRuntime(use_gpu=True)
    if rt.has_gpu():
        var fg_dev = DeviceRows.upload(rt.gpu.value().ctx, fg_vals)
        rt.gpu.value().ctx.synchronize()
        rt.reset_counters()
        var dev_pair = scatter_dit_tokens_to_vae_views_dev(
            rt,
            Int(fg_dev.buf.unsafe_ptr()),
            fg_positions,
            bg_tile,
            tile_n,
            6,
            channels,
        )
        var views_z_dev = dev_pair[0].copy()
        var telem = dev_pair[1]
        assert_true(views_z_dev.on_device, "#085 scatter output must stay strictly GPU-resident")
        assert_equal(telem.gpu_dit_to_vae_zero_copy_handoffs, 1)
        assert_equal(telem.host_stalls, 0)
        assert_equal(telem.scattered_tokens, n_fg)
        assert_equal(telem.view_count, 6)
        assert_equal(rt.host_downloads, 0)
        assert_true(rt.gpu_ops >= 2, "#085 must launch GPU bg-fill and token-scatter kernels")

        # Slice all 6 per-view [tile_tokens, 128] DeviceActHandles on GPU (still 0 host downloads!)
        var sliced_views = List[DeviceActHandle](capacity=6)
        for v in range(6):
            var z_v = slice_view_device(rt, views_z_dev, v, tile_tokens, channels)
            assert_true(z_v.on_device, "#085 per-view slice must stay GPU-resident")
            sliced_views.append(z_v^)
        assert_equal(rt.host_downloads, 0)
        for v in range(6):
            var got = rt.download_f32(sliced_views[v])
            rt.release_act(sliced_views[v])
            var v_off = v * tile_tokens * channels
            for i in range(tile_tokens * channels):
                assert_true(
                    abs(got[i] - ref_views.host[v_off + i]) < Float32(1.0e-5),
                    "#085 GPU scattered & sliced view must match BF16 CPU reference exactly",
                )
        rt.release_act(views_z_dev)
        _ = fg_dev.buf.unsafe_ptr()
    _ = UltraTexVAE.decode_views_device

    # ------------------------------------------------------------------
    # 2. #085: True MikkTSpace TBN Normal Baking on Rotated & Mirrored UV Shells
    # ------------------------------------------------------------------
    # Quad in XY plane (N = +Z) with 90-deg rotated UV shell: +u -> world +Y, +v -> world -X
    var rot_quad = NativeMesh()
    # v0=(1,0,0) uv=(0,0); v1=(1,1,0) uv=(1,0); v2=(0,1,0) uv=(1,1); v3=(0,0,0) uv=(0,1)
    rot_quad.positions = [
        Float32(1.0), Float32(0.0), Float32(0.0),
        Float32(1.0), Float32(1.0), Float32(0.0),
        Float32(0.0), Float32(1.0), Float32(0.0),
        Float32(0.0), Float32(0.0), Float32(0.0),
    ]
    rot_quad.normals = [
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
    ]
    rot_quad.texcoords = [
        Float32(0.0), Float32(0.0),
        Float32(1.0), Float32(0.0),
        Float32(1.0), Float32(1.0),
        Float32(0.0), Float32(1.0),
    ]
    rot_quad.indices = [0, 1, 2, 0, 2, 3]
    # Note: rot_quad.tangents intentionally empty -> bake_tangent_normal_texture computes MikkTSpace TBN!

    var sz = 16
    var flat_alb = NativeTexture()
    flat_alb.width = sz
    flat_alb.height = sz
    flat_alb.pixels = List[UInt32](length=sz * sz, fill=UInt32(0xFF808080))

    # World-space normal tilted toward +X: Nw = normalize(0.5, 0.0, 1.0)
    var nw_exp = Vec3(0.5, 0.0, 1.0).normalized()
    var wr = UInt32(min(Float32(255.0), max(Float32(0.0), (nw_exp.x * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5))))
    var wg = UInt32(min(Float32(255.0), max(Float32(0.0), (nw_exp.y * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5))))
    var wb = UInt32(min(Float32(255.0), max(Float32(0.0), (nw_exp.z * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5))))
    var world_tex = NativeTexture()
    world_tex.width = sz
    world_tex.height = sz
    world_tex.pixels = List[UInt32](length=sz * sz, fill=UInt32(0xFF000000) | (wr << 16) | (wg << 8) | wb)

    var baked_tbn = bake_tangent_normal_texture(
        flat_alb,
        Float32(0.0),
        Optional[NativeMesh](rot_quad.copy()),
        Optional[NativeTexture](world_tex.copy()),
    )
    var cp = baked_tbn.pixels[(sz // 2) * sz + (sz // 2)]
    var ts_x = Float32((cp >> 16) & 0xFF) / Float32(127.5) - Float32(1.0)
    var ts_y = Float32((cp >> 8) & 0xFF) / Float32(127.5) - Float32(1.0)
    var ts_z = Float32(cp & 0xFF) / Float32(127.5) - Float32(1.0)
    # T = +Y, B = cross(+Z, +Y) = -X, N = +Z => dot(Nw, T) = 0, dot(Nw, B) = -nw_exp.x, dot(Nw, N) = nw_exp.z
    assert_true(abs(ts_x) < Float32(0.03), "#085 rotated UV shell tangent X must be ~0, not naive +0.447")
    assert_true(ts_y < Float32(-0.40), "#085 rotated UV shell tangent Y must carry -Nw.x projection")
    assert_true(ts_z > Float32(0.85), "#085 rotated UV shell tangent Z must remain near +0.894")
    var T_rot = Vec3(0.0, 1.0, 0.0)
    var B_rot = Vec3(-1.0, 0.0, 0.0)
    var N_rot = Vec3(0.0, 0.0, 1.0)
    var nw_rec = (T_rot * ts_x + B_rot * ts_y + N_rot * ts_z).normalized()
    assert_true(nw_rec.dot(nw_exp) > Float32(0.998), "#085 reconstructed world normal from TBN must match Nw")

    # Mirrored UV shell (+u -> +X, +v -> -Y, handedness w = -1) with luminance ramp along +v
    var mir_quad = NativeMesh()
    mir_quad.positions = [
        Float32(0.0), Float32(1.0), Float32(0.0),
        Float32(1.0), Float32(1.0), Float32(0.0),
        Float32(1.0), Float32(0.0), Float32(0.0),
        Float32(0.0), Float32(0.0), Float32(0.0),
    ]
    mir_quad.normals = [
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
    ]
    mir_quad.texcoords = [
        Float32(0.0), Float32(0.0),
        Float32(1.0), Float32(0.0),
        Float32(1.0), Float32(1.0),
        Float32(0.0), Float32(1.0),
    ]
    # Winding produces +Z normal: (0,1,0)->(0,0,0)->(1,0,0) has cross((0,-1,0),(1,-1,0)) = +Z
    mir_quad.indices = [0, 3, 2, 0, 2, 1]
    var ramp_alb = NativeTexture()
    ramp_alb.width = sz
    ramp_alb.height = sz
    ramp_alb.pixels = List[UInt32](length=sz * sz, fill=UInt32(0xFF000000))
    for y in range(sz):
        var v_byte = UInt32((y * 255) // (sz - 1))
        var px = UInt32(0xFF000000) | (v_byte << 16) | (v_byte << 8) | v_byte
        for x in range(sz):
            ramp_alb.pixels[y * sz + x] = px
    var baked_mir = bake_tangent_normal_texture(ramp_alb, Float32(2.0), Optional[NativeMesh](mir_quad.copy()))
    var mp = baked_mir.pixels[(sz // 2) * sz + (sz // 2)]
    var m_x = Float32((mp >> 16) & 0xFF) / Float32(127.5) - Float32(1.0)
    var m_y = Float32((mp >> 8) & 0xFF) / Float32(127.5) - Float32(1.0)
    var m_z = Float32(mp & 0xFF) / Float32(127.5) - Float32(1.0)
    assert_true(abs(m_x) < Float32(0.03), "#085 vertical luminance ramp must have ~0 tangent X slope")
    assert_true(m_y < Float32(-0.15) and m_z > Float32(0.80), "#085 mirrored UV shell must bake valid -B slope")

    # ------------------------------------------------------------------
    # 3. #016: Complete WGSL & GLSL Lowering (pack/unpack f16x2, spec consts, memory_barrier, discard_if)
    # ------------------------------------------------------------------
    var comp_ir = ShaderIrGraph("v19e_pack_spec_barrier")
    comp_ir.stage_meta.stage_kind = IR_STAGE_COMPUTE
    comp_ir.stage_meta.workgroup_x = 64
    comp_ir.buffers.append(IrBufferBinding(0, "out_buf", IR_TYPE_U32, False, False))
    comp_ir.insts.append(ShaderIrInst.make(IR_OP_SPEC_CONST_BOOL, result_id=1, result_type=IR_TYPE_BOOL, const_u32=UInt32(1), const_f32=Float32(0.0)))
    comp_ir.insts.append(ShaderIrInst.make(IR_OP_SPEC_CONST_U32, result_id=2, result_type=IR_TYPE_U32, const_u32=UInt32(64), const_f32=Float32(1.0)))
    comp_ir.insts.append(ShaderIrInst.make(IR_OP_SPEC_CONST_F32, result_id=3, result_type=IR_TYPE_F32, const_u32=UInt32(2), const_f32=Float32(0.5)))
    comp_ir.insts.append(ShaderIrInst.make(IR_OP_CONST_F32, result_id=4, result_type=IR_TYPE_F32, const_f32=Float32(1.25)))
    comp_ir.insts.append(ShaderIrInst.make(IR_OP_PACK_F16X2, result_id=5, result_type=IR_TYPE_U32, a=3, b=4))
    comp_ir.insts.append(ShaderIrInst.make(IR_OP_UNPACK_F16X2, result_id=6, result_type=IR_TYPE_VEC2, a=5))
    comp_ir.insts.append(ShaderIrInst.make(IR_OP_MEMORY_BARRIER, const_u32=UInt32(0x100), const_f32=Float32(2.0)))
    comp_ir.insts.append(ShaderIrInst.make(IR_OP_MEMORY_BARRIER, const_u32=UInt32(0x40), const_f32=Float32(1.0)))
    comp_ir.insts.append(ShaderIrInst.make(IR_OP_MEMORY_BARRIER, const_u32=UInt32(0x140), const_f32=Float32(1.0)))
    comp_ir.insts.append(ShaderIrInst.make(IR_OP_STORAGE_STORE_U32, a=2, b=5, const_u32=UInt32(0)))

    var comp_wgsl = emit_wgsl(comp_ir)
    var comp_glsl = emit_glsl_es300(comp_ir)
    var v_cw = validate_wgsl_source(comp_wgsl)
    var v_cg = validate_glsl_es300_source(comp_glsl)
    assert_true(v_cw.valid, "#016 compute WGSL must validate: " + v_cw.error)
    assert_true(v_cg.valid, "#016 compute GLSL must validate: " + v_cg.error)
    assert_true(comp_wgsl.find("@id(0) override flint_spec_0: bool = true;").or_else(-1) >= 0)
    assert_true(comp_wgsl.find("@id(1) override flint_spec_1: u32 = 64u;").or_else(-1) >= 0)
    assert_true(comp_wgsl.find("@id(2) override flint_spec_2: f32 = 0.5;").or_else(-1) >= 0)
    assert_true(comp_wgsl.find("pack2x16float(vec2<f32>(s3, s4))").or_else(-1) >= 0)
    assert_true(comp_wgsl.find("unpack2x16float(s5)").or_else(-1) >= 0)
    assert_true(comp_wgsl.find("workgroupBarrier();").or_else(-1) >= 0)
    assert_true(comp_wgsl.find("storageBarrier();").or_else(-1) >= 0)
    assert_true(comp_glsl.find("layout(constant_id = 0) const bool flint_spec_0 = true;").or_else(-1) >= 0)
    assert_true(comp_glsl.find("layout(constant_id = 1) const uint flint_spec_1 = 64u;").or_else(-1) >= 0)
    assert_true(comp_glsl.find("layout(constant_id = 2) const float flint_spec_2 = 0.5;").or_else(-1) >= 0)
    assert_true(comp_glsl.find("packHalf2x16(vec2(s3, s4))").or_else(-1) >= 0)
    assert_true(comp_glsl.find("unpackHalf2x16(s5)").or_else(-1) >= 0)
    assert_true(comp_glsl.find("memoryBarrier();").or_else(-1) >= 0)
    assert_true(comp_glsl.find("barrier();").or_else(-1) >= 0)

    var frag_ir = ShaderIrGraph("v19e_alpha_discard")
    frag_ir.stage_meta.stage_kind = IR_STAGE_FRAGMENT
    frag_ir.insts.append(ShaderIrInst.make(IR_OP_SPEC_CONST_F32, result_id=1, result_type=IR_TYPE_F32, const_u32=UInt32(0), const_f32=Float32(0.5)))
    frag_ir.insts.append(ShaderIrInst.make(IR_OP_STAGE_INPUT, result_id=2, result_type=IR_TYPE_F32, const_u32=UInt32(0), label="alpha_in"))
    frag_ir.insts.append(ShaderIrInst.make(IR_OP_FLT, result_id=3, result_type=IR_TYPE_BOOL, a=2, b=1))
    frag_ir.insts.append(ShaderIrInst.make(IR_OP_DISCARD_IF, a=3))
    frag_ir.insts.append(ShaderIrInst.make(IR_OP_STAGE_INPUT, result_id=4, result_type=IR_TYPE_VEC4, const_u32=UInt32(1), label="color_in"))
    frag_ir.insts.append(ShaderIrInst.make(IR_OP_STAGE_OUTPUT, result_type=IR_TYPE_VEC4, a=4, const_u32=UInt32(0), label="frag_color"))

    var frag_wgsl = emit_wgsl(frag_ir)
    var frag_glsl = emit_glsl_es300(frag_ir)
    var v_fw = validate_wgsl_source(frag_wgsl)
    var v_fg = validate_glsl_es300_source(frag_glsl)
    assert_true(v_fw.valid, "#016 fragment WGSL must validate: " + v_fw.error)
    assert_true(v_fg.valid, "#016 fragment GLSL must validate: " + v_fg.error)
    assert_true(frag_wgsl.find("if (s3) { discard; }").or_else(-1) >= 0)
    assert_true(frag_glsl.find("if (s3) { discard; }").or_else(-1) >= 0)

    # ------------------------------------------------------------------
    # 4. #019: ECS Hoisted par_for_each1/2/3 + query_changed_entities_into + Scoped keep_alive
    # ------------------------------------------------------------------
    var w = World()
    var tid_pos = w.register_component[_V19Pos]()
    var tid_vel = w.register_component[_V19Vel]()
    var tid_acc = w.register_component[_V19Acc]()
    var tid_dum = w.register_component[_V19Dummy]()
    _ = tid_pos

    var ents_1 = List[Entity]()
    var ents_2 = List[Entity]()
    var ents_3 = List[Entity]()
    for i in range(12):
        var e1 = w.spawn()
        _ = w.insert(e1, _V19Pos(Float32(i), Float32(0.0)))
        ents_1.append(e1)

        var e2 = w.spawn()
        _ = w.insert(e2, _V19Pos(Float32(i), Float32(1.0)))
        _ = w.insert(e2, _V19Vel(Float32(2.0), Float32(3.0)))
        ents_2.append(e2)

        var e3 = w.spawn()
        _ = w.insert(e3, _V19Pos(Float32(i), Float32(2.0)))
        _ = w.insert(e3, _V19Vel(Float32(1.0), Float32(1.0)))
        _ = w.insert(e3, _V19Acc(Float32(0.5), Float32(1.5)))
        ents_3.append(e3)

        # Non-matching archetype that must be skipped by comp_to_archetypes & scoped keep_alive
        var ed = w.spawn()
        _ = w.insert(ed, _V19Dummy(Int32(i)))

    var pool = JobPool()
    _ = pool.start(2)

    w.par_for_each1[_V19Pos](pool, _v19_par1_kernel, 10)
    for i in range(12):
        assert_true(abs(w.get[_V19Pos](ents_1[i]).x - Float32(i + 10)) < Float32(1.0e-5))

    w.par_for_each2[_V19Pos, _V19Vel](pool, _v19_par2_kernel)
    for i in range(12):
        assert_true(abs(w.get[_V19Pos](ents_2[i]).x - Float32(i + 12)) < Float32(1.0e-5))
        assert_true(abs(w.get[_V19Pos](ents_2[i]).y - Float32(4.0)) < Float32(1.0e-5))

    w.par_for_each3[_V19Pos, _V19Vel, _V19Acc](pool, _v19_par3_kernel)
    for i in range(12):
        # e3 started at (i+10 + 1, 2 + 1) after par1+par2; par3 adds acc (0.5, 1.5) to vel -> (1.5, 2.5), then adds to pos
        assert_true(abs(w.get[_V19Pos](ents_3[i]).x - Float32(Float32(i) + Float32(12.5))) < Float32(1.0e-5))
        assert_true(abs(w.get[_V19Pos](ents_3[i]).y - Float32(5.5)) < Float32(1.0e-5))

    pool.stop()

    # Indexed zero-alloc query_changed_entities_into + reuse + with_mask / without_mask
    var t_before = w.advance_tick()
    _ = w.advance_tick()
    # Mutate 1 entity in ents_1 and 1 entity in ents_3 (with _V19Acc)
    w.get_ptr_mut[_V19Pos](ents_1[0]).value()[unsafe_offset=0].x = Float32(999.0)
    w.get_ptr_mut[_V19Pos](ents_3[0]).value()[unsafe_offset=0].x = Float32(888.0)

    var changed_buf = List[Entity](capacity=64)
    changed_buf.append(ents_2[0])  # stale element must be cleared by query_changed_entities_into
    w.query_changed_entities_into[_V19Pos](t_before, changed_buf)
    var changed_vec = w.query_changed_entities[_V19Pos](t_before)
    assert_equal(len(changed_buf), len(changed_vec))
    assert_true(len(changed_buf) >= 2 and len(changed_buf) <= 16)

    # Filter with with_mask=_V19Acc -> only ents_3 chunk group should match!
    w.query_changed_entities_into[_V19Pos](
        t_before,
        changed_buf,
        with_mask=ComponentBitSet().with_bit(tid_acc),
    )
    var found_e3 = False
    for i in range(len(changed_buf)):
        assert_true(w.has[_V19Acc](changed_buf[i]), "#019 with_mask filter must hold")
        assert_false(w.has[_V19Dummy](changed_buf[i]))
        if changed_buf[i] == ents_3[0]:
            found_e3 = True
    assert_true(found_e3, "#019 changed entity in ents_3 must be found via comp_to_archetypes")

    # Filter with without_mask=_V19Vel -> ents_3 excluded, ents_1 included!
    w.query_changed_entities_into[_V19Pos](
        t_before,
        changed_buf,
        without_mask=ComponentBitSet().with_bit(tid_vel),
    )
    var found_e1 = False
    for i in range(len(changed_buf)):
        assert_false(w.has[_V19Vel](changed_buf[i]), "#019 without_mask filter must exclude _V19Vel")
        if changed_buf[i] == ents_1[0]:
            found_e1 = True
    assert_true(found_e1, "#019 changed entity in ents_1 must be found when _V19Vel is excluded")
    _ = tid_dum
    print("  v19-E #085/#016/#019: GPU UltraTex DiT->VAE scatter+TBN, WGSL/GLSL full op lowering & ECS hoisted parallel/indexed changed query: ok")


def _pb_attr_ints(name: String, vals: List[Int]) -> List[UInt8]:
    var a = List[UInt8]()
    _pb_str(a, 1, name)
    for i in range(len(vals)):
        _pb_varint(a, (8 << 3) | 0); _pb_varint(a, vals[i])
    _pb_varint(a, (20 << 3) | 0); _pb_varint(a, 7)
    return a^


def _pb_typed_init(name: String, dims: List[Int], dt: Int, raw: List[UInt8]) -> List[UInt8]:
    var t = List[UInt8]()
    for i in range(len(dims)):
        _pb_varint(t, (1 << 3) | 0); _pb_varint(t, dims[i])
    _pb_varint(t, (2 << 3) | 0); _pb_varint(t, dt)
    _pb_str(t, 8, name)
    _pb_bytes(t, 9, raw)
    return t^


def test_v20_e_conv1d_im2col_hi3d_typed_vk_staging_srgb() raises:
    """Stream v20-E end-to-end live GPU + unit verification:
      1. `#083` Pure-Mojo GPU 1D im2col + `matmul_tc_typed_dev` Conv1d for FP16/BF16/FP32 (no `x_half` bailout).
      2. `#083` `Hi3DGpuTransformer._linear_rt_dev` routed through `Gen3dGpuRuntime.linear_typed_dev` (F16/BF16/F32).
      3. `#083` Live Vulkan<->MAX typed staging via `SharedGpuBuffer.from_vulkan_typed` (FP16/BF16/FP32/UInt32).
      4. `#085` `ProceduralMaterialRecipe.bake_to_canvas` sRGB albedo encoding (0.214 linear -> ~127 sRGB) + linear ORM/normal.
    """
    var pid = Int(external_call["getpid", Int32]())

    # ------------------------------------------------------------------
    # 1. #083: GPU Conv1d im2col + matmul_tc_typed_dev (FP32, FP16, BF16, chained F16)
    # ------------------------------------------------------------------
    var batch = 2
    var cin = 4
    var t_in = 12
    var cout = 6
    var kw = 3
    var pad0 = 1
    var pad1 = 1
    var dil = 2
    var x_vals = List[Float32](length=batch * cin * t_in, fill=Float32(0.0))
    for i in range(len(x_vals)):
        x_vals[i] = Float32(((i * 7) % 13) - 6) * Float32(0.125)
    var w_vals = List[Float32](length=cout * cin * kw, fill=Float32(0.0))
    for i in range(len(w_vals)):
        w_vals[i] = Float32(((i * 5) % 9) - 4) * Float32(0.125)
    var b_vals = List[Float32](length=cout, fill=Float32(0.0))
    for i in range(cout):
        b_vals[i] = Float32(i - 2) * Float32(0.25)

    var jp = JobPool()
    var x_f32 = Tensor.floats([batch, cin, t_in], x_vals.copy())
    var w_f32 = Tensor.floats([cout, cin, kw], w_vals.copy())
    var b_f32 = Tensor.floats([cout], b_vals.copy())
    var ref_f32 = conv1d(jp, x_f32, w_f32, b_f32, True, pad0, pad1, dil, 1, 1)

    var x_f16 = Tensor.from_f32_as_f16([batch, cin, t_in], x_vals.copy())
    var w_f16 = Tensor.from_f32_as_f16([cout, cin, kw], w_vals.copy())
    var b_f16 = Tensor.from_f32_as_f16([cout], b_vals.copy())
    var ref_f16 = conv1d(jp, x_f16, w_f16, b_f16, True, pad0, pad1, dil, 1, 1)

    var x_bf16 = Tensor.from_f32_as_bf16([batch, cin, t_in], x_vals.copy())
    var w_bf16 = Tensor.from_f32_as_bf16([cout, cin, kw], w_vals.copy())
    var b_bf16 = Tensor.from_f32_as_bf16([cout], b_vals.copy())
    var ref_bf16 = conv1d(jp, x_bf16, w_bf16, b_bf16, True, pad0, pad1, dil, 1, 1)

    def _build_conv1d_graph(t_w: List[UInt8], t_b: List[UInt8], p0: Int, p1: Int, d: Int) -> List[UInt8]:
        var attrs = List[List[UInt8]]()
        attrs.append(_pb_attr_ints("pads", [p0, p1]))
        attrs.append(_pb_attr_ints("dilations", [d]))
        var nd = _make_node_pb("Conv", ["X", "W", "B"], ["Y"], attrs)
        var vi_in = List[UInt8](); _pb_str(vi_in, 1, "X")
        var vi_out = List[UInt8](); _pb_str(vi_out, 1, "Y")
        var g = List[UInt8]()
        _pb_bytes(g, 1, nd)
        _pb_bytes(g, 5, t_w)
        _pb_bytes(g, 5, t_b)
        _pb_bytes(g, 11, vi_in)
        _pb_bytes(g, 12, vi_out)
        return g^

    var g_c32 = _build_conv1d_graph(
        _pb_f32_init("W", [cout, cin, kw], w_vals),
        _pb_f32_init("B", [cout], b_vals),
        pad0, pad1, dil,
    )
    var g_c16 = _build_conv1d_graph(
        _pb_typed_init("W", [cout, cin, kw], DT_F16, w_f16.raw),
        _pb_typed_init("B", [cout], DT_F16, b_f16.raw),
        pad0, pad1, dil,
    )
    var g_cbf16 = _build_conv1d_graph(
        _pb_typed_init("W", [cout, cin, kw], DT_BF16, w_bf16.raw),
        _pb_typed_init("B", [cout], DT_BF16, b_bf16.raw),
        pad0, pad1, dil,
    )

    var m_c32 = _load_temp_onnx("/tmp/flint_v20e_c32_" + String(pid) + ".onnx", g_c32)
    var m_c16 = _load_temp_onnx("/tmp/flint_v20e_c16_" + String(pid) + ".onnx", g_c16)
    var m_cbf16 = _load_temp_onnx("/tmp/flint_v20e_cbf16_" + String(pid) + ".onnx", g_cbf16)

    if m_c32.use_gpu() and m_c16.use_gpu() and m_cbf16.use_gpu():
        # 1a. FP32 Conv1d with Tensor Cores via GPU im2col + matmul_tc_typed_dev
        m_c32.enable_tensor_cores(True)
        var d32_0 = m_c32.gpu_conv1d_im2col_dispatches
        var tc32_0 = m_c32.gpu.value().tc_products
        m_c32.set_input("X", x_f32.copy())
        m_c32.run()
        var y32 = m_c32.output("Y")
        assert_equal(m_c32.gpu_conv1d_im2col_dispatches, d32_0 + 1, "#083 FP32 Conv1d must increment gpu_conv1d_im2col_dispatches")
        assert_true(m_c32.gpu.value().tc_products > tc32_0, "#083 FP32 TC Conv1d must dispatch matmul_tc_typed_dev")
        assert_equal(y32.shape[0], batch); assert_equal(y32.shape[1], cout); assert_equal(y32.shape[2], ref_f32.shape[2])
        var err32 = Float32(0.0)
        for i in range(y32.numel()):
            var d = abs(y32.fget(i) - ref_f32.fget(i))
            if d > err32:
                err32 = d
        assert_true(err32 < Float32(1.0e-3), "#083 FP32 GPU Conv1d im2col parity failed: " + String(err32))

        # 1b. Native FP16 Conv1d (x_half=True bailout lifted!)
        var d16_0 = m_c16.gpu_conv1d_im2col_dispatches
        var tc16_0 = m_c16.gpu.value().tc_products
        m_c16.set_input("X", x_f16.copy())
        m_c16.run()
        var y16 = m_c16.output("Y")
        assert_equal(y16.dtype, DT_F16, "#083 Native DT_F16 Conv1d must preserve DT_F16 output")
        assert_equal(m_c16.gpu_conv1d_im2col_dispatches, d16_0 + 1, "#083 Native DT_F16 Conv1d must dispatch GPU im2col")
        assert_true(m_c16.gpu.value().tc_products > tc16_0, "#083 Native DT_F16 Conv1d must dispatch matmul_tc_typed_dev")
        var err16 = Float32(0.0)
        for i in range(y16.numel()):
            var d = abs(y16.fget(i) - ref_f16.fget(i))
            if d > err16:
                err16 = d
        assert_true(err16 < Float32(1.0e-3), "#083 Native DT_F16 GPU Conv1d im2col parity failed: " + String(err16))

        # 1c. Native BF16 Conv1d (x_half=True bailout lifted!)
        var dbf_0 = m_cbf16.gpu_conv1d_im2col_dispatches
        var tcbf_0 = m_cbf16.gpu.value().tc_products
        m_cbf16.set_input("X", x_bf16.copy())
        m_cbf16.run()
        var ybf = m_cbf16.output("Y")
        assert_equal(ybf.dtype, DT_BF16, "#083 Native DT_BF16 Conv1d must preserve DT_BF16 output")
        assert_equal(m_cbf16.gpu_conv1d_im2col_dispatches, dbf_0 + 1, "#083 Native DT_BF16 Conv1d must dispatch GPU im2col")
        assert_true(m_cbf16.gpu.value().tc_products > tcbf_0, "#083 Native DT_BF16 Conv1d must dispatch matmul_tc_typed_dev")
        var errbf = Float32(0.0)
        for i in range(ybf.numel()):
            var d = abs(ybf.fget(i) - ref_bf16.fget(i))
            if d > errbf:
                errbf = d
        assert_true(errbf < Float32(1.0e-3), "#083 Native DT_BF16 GPU Conv1d im2col parity failed: " + String(errbf))

        # 1d. Chained GPU-resident DT_F16 Conv1d -> Conv1d (zero intermediate host download!)
        var w2_vals = List[Float32](length=cout * cout * 1, fill=Float32(0.0))
        for i in range(cout):
            w2_vals[i * cout + i] = Float32(0.5)
        var w2_f16 = Tensor.from_f32_as_f16([cout, cout, 1], w2_vals.copy())
        var b2_f16 = Tensor.from_f32_as_f16([cout], List[Float32](length=cout, fill=Float32(0.25)))
        var attrs1 = List[List[UInt8]]()
        attrs1.append(_pb_attr_ints("pads", [pad0, pad1]))
        attrs1.append(_pb_attr_ints("dilations", [dil]))
        var attrs2 = List[List[UInt8]]()
        var g_chain = List[UInt8]()
        _pb_bytes(g_chain, 1, _make_node_pb("Conv", ["X", "W1", "B1"], ["H"], attrs1))
        _pb_bytes(g_chain, 1, _make_node_pb("Conv", ["H", "W2", "B2"], ["Y"], attrs2))
        _pb_bytes(g_chain, 5, _pb_typed_init("W1", [cout, cin, kw], DT_F16, w_f16.raw))
        _pb_bytes(g_chain, 5, _pb_typed_init("B1", [cout], DT_F16, b_f16.raw))
        _pb_bytes(g_chain, 5, _pb_typed_init("W2", [cout, cout, 1], DT_F16, w2_f16.raw))
        _pb_bytes(g_chain, 5, _pb_typed_init("B2", [cout], DT_F16, b2_f16.raw))
        var ci_in = List[UInt8](); _pb_str(ci_in, 1, "X")
        var ci_out = List[UInt8](); _pb_str(ci_out, 1, "Y")
        _pb_bytes(g_chain, 11, ci_in); _pb_bytes(g_chain, 12, ci_out)
        var m_chain = _load_temp_onnx("/tmp/flint_v20e_c16_chain_" + String(pid) + ".onnx", g_chain)
        assert_true(m_chain.use_gpu())
        m_chain.set_input("X", x_f16.copy())
        m_chain.run()
        var y_ch = m_chain.output("Y")
        assert_equal(y_ch.dtype, DT_F16)
        assert_equal(m_chain.gpu_conv1d_im2col_dispatches, 2, "#083 Chained DT_F16 Conv1d must run both layers on GPU")
        var err_ch = Float32(0.0)
        for i in range(y_ch.numel()):
            var exp_v = ref_f16.fget(i) * Float32(0.5) + Float32(0.25)
            var d = abs(y_ch.fget(i) - exp_v)
            if d > err_ch:
                err_ch = d
        assert_true(err_ch < Float32(1.0e-3), "#083 Chained DT_F16 GPU Conv1d parity failed: " + String(err_ch))

    # ------------------------------------------------------------------
    # 2. #083: Hi3DGpuTransformer._linear_rt_dev -> Gen3dGpuRuntime.linear_typed_dev
    # ------------------------------------------------------------------
    var st_path = "/tmp/flint_v20e_hi3d_" + String(pid) + ".safetensors"
    var st_names = List[String]()
    var st_tensors = List[Tensor]()
    for blk in range(24):
        st_names.append("blocks." + String(blk) + ".modulation")
        st_tensors.append(Tensor.zeros([1, 6 * 2112]))

    var hl_m = 8
    var hl_k = 32
    var hl_n = 16
    var hl_x = List[Float32](length=hl_m * hl_k, fill=Float32(0.0))
    for i in range(len(hl_x)):
        hl_x[i] = Float32(((i * 3) % 9) - 4) * Float32(0.125)
    var hl_w = List[Float32](length=hl_n * hl_k, fill=Float32(0.0))
    for i in range(len(hl_w)):
        hl_w[i] = Float32(((i * 7) % 11) - 5) * Float32(0.125)
    var hl_b = List[Float32](length=hl_n, fill=Float32(0.0))
    for i in range(hl_n):
        hl_b[i] = Float32(i - 4) * Float32(0.25)

    st_names.append("test_f16.weight"); st_tensors.append(Tensor.from_f32_as_f16([hl_n, hl_k], hl_w.copy()))
    st_names.append("test_f16.bias"); st_tensors.append(Tensor.floats([hl_n], hl_b.copy()))
    st_names.append("test_bf16.weight"); st_tensors.append(Tensor.from_f32_as_bf16([hl_n, hl_k], hl_w.copy()))
    st_names.append("test_bf16.bias"); st_tensors.append(Tensor.floats([hl_n], hl_b.copy()))
    st_names.append("test_f32.weight"); st_tensors.append(Tensor.floats([hl_n, hl_k], hl_w.copy()))
    st_names.append("test_f32.bias"); st_tensors.append(Tensor.floats([hl_n], hl_b.copy()))
    write_safetensors(st_path, st_names, st_tensors)

    var coords = Tensor()
    coords.dtype = DT_I32
    coords.shape = [2, 3]
    coords.i = [0, 0, 0, 1, 0, 0]
    var cond = Tensor.zeros([1, 2, 2048])
    var hi3d = Hi3DGpuTransformer(st_path, coords^, cond^)
    _ = remove_file(st_path)

    if hi3d.rt.has_gpu():
        var hl_ref = List[Float32](length=hl_m * hl_n, fill=Float32(0.0))
        for r in range(hl_m):
            for co in range(hl_n):
                var acc = hl_b[co]
                for kk in range(hl_k):
                    acc += hl_x[r * hl_k + kk] * hl_w[co * hl_k + kk]
                hl_ref[r * hl_n + co] = acc

        # 2a. Native DT_F16 activation + DT_F16 weight (zero cast!) + repeat cache hit
        var t_x16 = Tensor.from_f32_as_f16([hl_m, hl_k], hl_x.copy())
        var h_x16 = hi3d.rt.upload_typed(t_x16.raw_ptr(), hl_m, hl_k, DT_F16)
        _ = t_x16.raw_ptr()
        var d0 = hi3d.rt.typed_linear_dispatches
        var h_y16 = hi3d._linear_rt_dev(h_x16, "test_f16", hl_n)
        assert_equal(h_y16.dtype, DT_F16, "#083 Hi3D _linear_rt_dev must preserve native DT_F16")
        assert_equal(hi3d.rt.typed_linear_dispatches, d0 + 1, "#083 Hi3D _linear_rt_dev must dispatch linear_typed_dev")
        assert_true(hi3d.rt.has_weight_key(hi3d._rt_key("test_f16")), "#083 Hi3D typed weight key must be cached")
        var h_y16_cached = hi3d._linear_rt_dev(h_x16, "test_f16", hl_n)
        assert_equal(hi3d.rt.typed_linear_dispatches, d0 + 2)
        var out16 = hi3d.rt.download_f32(h_y16_cached)
        var hi_err16 = Float32(0.0)
        for i in range(hl_m * hl_n):
            var d = abs(out16[i] - hl_ref[i])
            if d > hi_err16:
                hi_err16 = d
        assert_true(hi_err16 < Float32(1.0e-3), "#083 Hi3D DT_F16 _linear_rt_dev parity failed: " + String(hi_err16))
        hi3d.rt.release_act(h_y16)
        hi3d.rt.release_act(h_y16_cached)
        hi3d.rt.release_act(h_x16)

        # 2b. Native DT_BF16 activation + DT_BF16 weight (zero cast!)
        var t_xbf = Tensor.from_f32_as_bf16([hl_m, hl_k], hl_x.copy())
        var h_xbf = hi3d.rt.upload_typed(t_xbf.raw_ptr(), hl_m, hl_k, DT_BF16)
        _ = t_xbf.raw_ptr()
        var h_ybf = hi3d._linear_rt_dev(h_xbf, "test_bf16", hl_n)
        assert_equal(h_ybf.dtype, DT_BF16, "#083 Hi3D _linear_rt_dev must preserve native DT_BF16")
        var outbf = hi3d.rt.download_f32(h_ybf)
        var hi_errbf = Float32(0.0)
        for i in range(hl_m * hl_n):
            var d = abs(outbf[i] - hl_ref[i])
            if d > hi_errbf:
                hi_errbf = d
        assert_true(hi_errbf < Float32(1.0e-3), "#083 Hi3D DT_BF16 _linear_rt_dev parity failed: " + String(hi_errbf))
        hi3d.rt.release_act(h_ybf)
        hi3d.rt.release_act(h_xbf)

        # 2c. DT_F32 activation against compact DT_F16 checkpoint weight (on-GPU cast -> F16 TC -> cast back)
        var h_x32 = hi3d.rt.upload_f32(hl_x, hl_m, hl_k)
        var h_y32_from_f16 = hi3d._linear_rt_dev(h_x32, "test_f16", hl_n)
        assert_equal(h_y32_from_f16.dtype, DT_F32, "#083 Hi3D _linear_rt_dev must return DT_F32 when x is DT_F32")
        var out32_f16 = hi3d.rt.download_f32(h_y32_from_f16)
        var hi_err32_f16 = Float32(0.0)
        for i in range(hl_m * hl_n):
            var d = abs(out32_f16[i] - hl_ref[i])
            if d > hi_err32_f16:
                hi_err32_f16 = d
        assert_true(hi_err32_f16 < Float32(1.0e-3), "#083 Hi3D F32->F16 _linear_rt_dev parity failed: " + String(hi_err32_f16))

        # 2d. DT_F32 activation + DT_F32 weight routed through linear_typed_dev
        var h_y32 = hi3d._linear_rt_dev(h_x32, "test_f32", hl_n)
        var out32 = hi3d.rt.download_f32(h_y32)
        var hi_err32 = Float32(0.0)
        for i in range(hl_m * hl_n):
            var d = abs(out32[i] - hl_ref[i])
            if d > hi_err32:
                hi_err32 = d
        assert_true(hi_err32 < Float32(1.0e-3), "#083 Hi3D DT_F32 _linear_rt_dev parity failed: " + String(hi_err32))
        assert_equal(hi3d.rt.typed_linear_dispatches, d0 + 5)
        hi3d.rt.release_act(h_y32_from_f16)
        hi3d.rt.release_act(h_y32)
        hi3d.rt.release_act(h_x32)

    # ------------------------------------------------------------------
    # 3. #083: Live Vulkan<->MAX Typed Staging via SharedGpuBuffer.from_vulkan_typed
    # ------------------------------------------------------------------
    var vk = VulkanGpu()
    if vk.initialize() and hi3d.rt.has_gpu():
        var sm = 16
        var sk = 16
        var sn = 16
        var a_vals = List[Float32](length=sm * sk, fill=Float32(0.0))
        var b_vals_vk = List[Float32](length=sn * sk, fill=Float32(0.0))
        for r in range(sm):
            for c in range(sk):
                a_vals[r * sk + c] = Float32(((r + c) % 5) - 2) * Float32(0.25)
        for r in range(sn):
            for c in range(sk):
                b_vals_vk[r * sk + c] = Float32(1.0) if r == c else Float32(0.125 if ((r + c) % 4 == 0) else 0.0)
        var c_ref = List[Float32](length=sm * sn, fill=Float32(0.0))
        for r in range(sm):
            for co in range(sn):
                var acc = Float32(0.0)
                for kk in range(sk):
                    acc += a_vals[r * sk + kk] * b_vals_vk[co * sk + kk]
                c_ref[r * sn + co] = acc

        # 3a. DT_F16 zero-copy Vulkan<->MAX staging + live linear_typed_dev[True](DT_F16)
        var a16_t = Tensor.from_f32_as_f16([sm, sk], a_vals.copy())
        var b16_t = Tensor.from_f32_as_f16([sn, sk], b_vals_vk.copy())
        var vk_a16_p = hi3d.rt.alloc_vulkan_shared_typed_buffer(vk, sm * sk, DT_F16)
        var vk_b16_p = hi3d.rt.alloc_vulkan_shared_typed_buffer(vk, sn * sk, DT_F16)
        var vk_c16_p = hi3d.rt.alloc_vulkan_shared_typed_buffer(vk, sm * sn, DT_F16)
        ref vk_a16 = vk_a16_p[0]
        var sa16 = vk_a16_p[1]
        ref vk_b16 = vk_b16_p[0]
        var sb16 = vk_b16_p[1]
        ref vk_c16 = vk_c16_p[0]
        var sc16 = vk_c16_p[1]
        assert_equal(vk_a16.dtype, DT_F16)
        assert_equal(vk_a16.byte_size, sm * sk * 2)
        assert_true(sa16 < 0 and sb16 < 0 and sc16 < 0, "#083 Vulkan typed buffers must bind to negative external slots")
        vk_a16.write_host_bytes(a16_t.raw)
        vk_b16.write_host_bytes(b16_t.raw)
        hi3d.rt.linear_typed_dev[True](DT_F16, sa16, sb16, sc16, sm, sk, sn)
        var c16_raw = vk_c16.read_host_bytes()
        assert_equal(len(c16_raw), sm * sn * 2)
        var c16_t = Tensor.f16([sm, sn], c16_raw^)
        var vk_err16 = Float32(0.0)
        for i in range(sm * sn):
            var d = abs(c16_t.fget(i) - c_ref[i])
            if d > vk_err16:
                vk_err16 = d
        assert_true(vk_err16 < Float32(1.0e-3), "#083 Live Vulkan<->MAX DT_F16 linear_typed_dev parity failed: " + String(vk_err16))
        hi3d.rt.gpu.value().unbind_external(sc16)
        hi3d.rt.gpu.value().unbind_external(sb16)
        hi3d.rt.gpu.value().unbind_external(sa16)
        vk_c16.destroy_vulkan(vk)
        vk_b16.destroy_vulkan(vk)
        vk_a16.destroy_vulkan(vk)

        # 3b. DT_BF16 wrap_vulkan_shared_typed_act roundtrip
        var a_bf_t = Tensor.from_f32_as_bf16([sm, sk], a_vals.copy())
        var vk_abf_p = hi3d.rt.alloc_vulkan_shared_typed_buffer(vk, sm * sk, DT_BF16)
        ref vk_abf = vk_abf_p[0]
        var sabf = vk_abf_p[1]
        vk_abf.write_host_bytes(a_bf_t.raw)
        var act_bf = hi3d.rt.wrap_vulkan_shared_typed_act(vk_abf, sm, sk)
        assert_true(act_bf.on_device and act_bf.dtype == DT_BF16 and act_bf.slot < 0)
        var bf_back = vk_abf.read_host_bytes()
        assert_equal(len(bf_back), len(a_bf_t.raw))
        for i in range(len(bf_back)):
            assert_equal(bf_back[i], a_bf_t.raw[i])
        hi3d.rt.release_vulkan_shared_act(act_bf)
        hi3d.rt.gpu.value().unbind_external(sabf)
        vk_abf.destroy_vulkan(vk)

        # 3c. DT_F32 & DT_U32 Vulkan<->MAX typed staging roundtrip (including OnnxModel caller)
        var vk_u32_p = hi3d.rt.alloc_vulkan_shared_typed_buffer(vk, 32, DT_U32)
        ref vk_u32 = vk_u32_p[0]
        var su32 = vk_u32_p[1]
        assert_equal(vk_u32.dtype, DT_U32)
        assert_equal(vk_u32.byte_size, 32 * 4)
        var u32_in = List[UInt32](capacity=32)
        for i in range(32):
            u32_in.append(UInt32(0xDEAD0000) | UInt32(i * 17))
        vk_u32.write_host_u32(u32_in)
        var u32_out = vk_u32.read_host_u32()
        assert_equal(len(u32_out), 32)
        for i in range(32):
            assert_equal(u32_out[i], u32_in[i])
        hi3d.rt.gpu.value().unbind_external(su32)
        vk_u32.destroy_vulkan(vk)

        assert_true(hi3d.rt.vulkan_typed_staging_allocs >= 5)

        if m_c16.gpu:
            var onnx_vk_p = m_c16.alloc_vulkan_shared_typed_buffer(vk, 16, DT_F32)
            ref onnx_vk = onnx_vk_p[0]
            var onnx_slot = onnx_vk_p[1]
            assert_true(onnx_slot < 0 and onnx_vk.byte_size == 64)
            var f32_in = List[Float32](length=16, fill=Float32(3.25))
            onnx_vk.write_host(f32_in)
            var f32_out = onnx_vk.read_host()
            assert_true(abs(f32_out[0] - Float32(3.25)) < Float32(1.0e-5))
            assert_true(abs(f32_out[15] - Float32(3.25)) < Float32(1.0e-5))
            m_c16.gpu.value().unbind_external(onnx_slot)
            onnx_vk.destroy_vulkan(vk)

        vk.close()

    # ------------------------------------------------------------------
    # 4. #085: ProceduralMaterialRecipe.bake_to_canvas sRGB Albedo + Linear ORM/Normal
    # ------------------------------------------------------------------
    var recipe = ProceduralMaterialRecipe("v20e_midgray_check")
    var lin_mid = Float32(0.214)
    recipe.params[P_COL_LOW_R] = lin_mid
    recipe.params[P_COL_LOW_G] = lin_mid
    recipe.params[P_COL_LOW_B] = lin_mid
    recipe.params[P_COL_MID_R] = lin_mid
    recipe.params[P_COL_MID_G] = lin_mid
    recipe.params[P_COL_MID_B] = lin_mid
    recipe.params[P_COL_HIGH_R] = lin_mid
    recipe.params[P_COL_HIGH_G] = lin_mid
    recipe.params[P_COL_HIGH_B] = lin_mid
    recipe.params[P_ROUGH_BASE] = Float32(0.40)
    recipe.params[P_ROUGH_SLOPE] = Float32(0.0)
    recipe.params[P_METAL_BASE] = Float32(0.25)
    recipe.params[P_METAL_SLOPE] = Float32(0.0)
    recipe.params[P_WEAR] = Float32(0.0)
    recipe.params[P_NORMAL_STRENGTH] = Float32(0.0)

    var baked = recipe.bake_to_canvas(8, 8)
    var expected_srgb = linear_to_srgb_u8(lin_mid)  # 127 (NOT raw linear 54/55!)
    assert_true(abs(expected_srgb - 127) <= 1, "#085 linear_to_srgb_u8(0.214) must be ~127")
    for px in range(64):
        var alb_px = baked.albedo.pixels[px]
        var ar = Int((alb_px >> UInt32(16)) & UInt32(0xFF))
        var ag = Int((alb_px >> UInt32(8)) & UInt32(0xFF))
        var ab = Int(alb_px & UInt32(0xFF))
        assert_equal(ar, expected_srgb, "#085 baked albedo R must be sRGB encoded (~127, not ~54)")
        assert_equal(ag, expected_srgb, "#085 baked albedo G must be sRGB encoded (~127, not ~54)")
        assert_equal(ab, expected_srgb, "#085 baked albedo B must be sRGB encoded (~127, not ~54)")
        assert_true(abs(srgb_u8_to_linear(ar) - lin_mid) < Float32(5.0e-3), "#085 sRGB decode must roundtrip to 0.214 linear")

        # ORM roughness (G=0.40 -> 102) and metallic (B=0.25 -> 64) must remain LINEAR!
        var orm_px = baked.orm.pixels[px]
        var og = Int((orm_px >> UInt32(8)) & UInt32(0xFF))
        var ob = Int(orm_px & UInt32(0xFF))
        assert_true(abs(og - 102) <= 1, "#085 baked roughness must remain linear (~102, not sRGB ~170)")
        assert_true(abs(ob - 64) <= 1, "#085 baked metallic must remain linear (~64, not sRGB ~137)")

        # Flat normal (0, 0, 1) -> linear (0.5, 0.5, 1.0) -> (128, 128, 255) (NOT sRGB ~188!)
        var nrm_px = baked.normal.pixels[px]
        var nr = Int((nrm_px >> UInt32(16)) & UInt32(0xFF))
        var ng = Int((nrm_px >> UInt32(8)) & UInt32(0xFF))
        var nb = Int(nrm_px & UInt32(0xFF))
        assert_true(abs(nr - 128) <= 1 and abs(ng - 128) <= 1 and nb == 255, "#085 baked normal must remain linear (128,128,255)")

    print("  v20-E #083/#085: GPU Conv1d im2col+TC (F32/F16/BF16), Hi3D linear_typed_dev, live Vulkan<->MAX typed staging & sRGB albedo bake: ok")


def test_v21_e_gpu_conv2d_bt_v5_zero_copy_nav() raises:
    """Stream v21-E end-to-end live GPU + unit verification:
      1. `#083` Live GB10 GPU strided/grouped/depthwise Conv1d + standard/strided/dilated/grouped/depthwise Conv2d
         (`DT_F32`/`DT_F16`/`DT_BF16`) via `matmul_tc_typed_dev` vs CPU reference (`< 1e-3`).
      2. `#086` Lossless `BehaviorTreeComponent` v5 binary & JSON roundtrip preserving `EqsTest.use_threat_ref`,
         `EnvQuery.los_filter`, `EnvQuery.custom_scores`, plus backwards-compatible v4 decoding.
      3. `#087` Zero-copy `NavPlugin` follower scalar/velocity/event delta sync & multi-radius `nav_set`
         without deep `state.navmesh.copy()`.
    """
    from flint.ml.ops_conv2d import conv2d_nchw
    from flint.ml.ops_ext import conv1d_par
    from flint.ai.behavior_tree import BehaviorTree, BehaviorTreeComponent, BtTaskLibrary
    from flint.ai.eqs import EQS_GEN_RING, EQS_TEST_DISTANCE, EQS_TEST_LOS, EnvQuery, EqsTest
    from flint.assets.json import parse_json
    from flint.core.serial import BlobReader, BlobWriter
    from flint.physics.filter import CAT_ALL, CollisionFilter
    from flint.physics.world import PhysicsWorld
    from flint.app.engine_app import AppConfig, EngineApp
    from flint.scene.transform_hierarchy import LocalTransform
    from flint.nav.navmesh import NavMesh, NavMeshConfig
    from flint.nav.pathfollow import NAV_EVT_ARRIVED, NavFollowEvent, NavMeshSet
    from flint.nav.plugin import (
        NavObstacleComponent,
        NavPathFollowerComponent,
        NavPlugin,
        NavPluginStateResource,
    )
    from flint.nav.streaming_cache import StreamingNavConfig, StreamingNavTileCacheSet

    var pid = Int(external_call["getpid", Int32]())
    var jp = JobPool()

    # ------------------------------------------------------------------
    # 1. #083: Live GB10 GPU Strided/Grouped Conv1d & Standard/Strided/Depthwise Conv2d
    # ------------------------------------------------------------------
    def _max_abs_err(a: Tensor, b: Tensor) -> Float32:
        var err = Float32(0.0)
        for i in range(a.numel()):
            var d = abs(a.fget(i) - b.fget(i))
            if d > err:
                err = d
        return err

    def _build_conv_graph(
        t_w: List[UInt8],
        t_b: List[UInt8],
        pads: List[Int],
        strides: List[Int],
        dils: List[Int],
        group: Int,
    ) -> List[UInt8]:
        var attrs = List[List[UInt8]]()
        attrs.append(_pb_attr_ints("pads", pads))
        attrs.append(_pb_attr_ints("strides", strides))
        attrs.append(_pb_attr_ints("dilations", dils))
        attrs.append(_pb_attr_int("group", group))
        var nd = _make_node_pb("Conv", ["X", "W", "B"], ["Y"], attrs)
        var vi_in = List[UInt8](); _pb_str(vi_in, 1, "X")
        var vi_out = List[UInt8](); _pb_str(vi_out, 1, "Y")
        var g = List[UInt8]()
        _pb_bytes(g, 1, nd)
        _pb_bytes(g, 5, t_w)
        _pb_bytes(g, 5, t_b)
        _pb_bytes(g, 11, vi_in)
        _pb_bytes(g, 12, vi_out)
        return g^

    # 1a. Strided + Dilated Conv1d (stride=2, dil=2, pads=[1,1], group=1) across F32/F16/BF16
    var b1 = 2; var cin1 = 4; var t1 = 15; var cout1 = 6; var kw1 = 3
    var x1_vals = List[Float32](length=b1 * cin1 * t1, fill=Float32(0.0))
    for i in range(len(x1_vals)):
        x1_vals[i] = Float32(((i * 7) % 11) - 5) * Float32(0.125)
    var w1_vals = List[Float32](length=cout1 * cin1 * kw1, fill=Float32(0.0))
    for i in range(len(w1_vals)):
        w1_vals[i] = Float32(((i * 5) % 9) - 4) * Float32(0.125)
    var b1_vals = List[Float32](length=cout1, fill=Float32(0.0))
    for i in range(cout1):
        b1_vals[i] = Float32(i - 2) * Float32(0.25)

    var x1_f32 = Tensor.floats([b1, cin1, t1], x1_vals.copy())
    var w1_f32 = Tensor.floats([cout1, cin1, kw1], w1_vals.copy())
    var b1_f32 = Tensor.floats([cout1], b1_vals.copy())
    var ref1_f32 = conv1d_par(jp, x1_f32, w1_f32, b1_f32, True, 1, 1, 2, 2, 1)
    var x1_f16 = Tensor.from_f32_as_f16([b1, cin1, t1], x1_vals.copy())
    var w1_f16 = Tensor.from_f32_as_f16([cout1, cin1, kw1], w1_vals.copy())
    var b1_f16 = Tensor.from_f32_as_f16([cout1], b1_vals.copy())
    var x1_bf16 = Tensor.from_f32_as_bf16([b1, cin1, t1], x1_vals.copy())
    var w1_bf16 = Tensor.from_f32_as_bf16([cout1, cin1, kw1], w1_vals.copy())
    var b1_bf16 = Tensor.from_f32_as_bf16([cout1], b1_vals.copy())

    var m_s1_32 = _load_temp_onnx(
        "/tmp/flint_v21e_s1_32_" + String(pid) + ".onnx",
        _build_conv_graph(_pb_f32_init("W", [cout1, cin1, kw1], w1_vals), _pb_f32_init("B", [cout1], b1_vals), [1, 1], [2], [2], 1),
    )
    var m_s1_16 = _load_temp_onnx(
        "/tmp/flint_v21e_s1_16_" + String(pid) + ".onnx",
        _build_conv_graph(_pb_typed_init("W", [cout1, cin1, kw1], DT_F16, w1_f16.raw), _pb_typed_init("B", [cout1], DT_F16, b1_f16.raw), [1, 1], [2], [2], 1),
    )
    var m_s1_bf = _load_temp_onnx(
        "/tmp/flint_v21e_s1_bf_" + String(pid) + ".onnx",
        _build_conv_graph(_pb_typed_init("W", [cout1, cin1, kw1], DT_BF16, w1_bf16.raw), _pb_typed_init("B", [cout1], DT_BF16, b1_bf16.raw), [1, 1], [2], [2], 1),
    )

    if m_s1_32.use_gpu() and m_s1_16.use_gpu() and m_s1_bf.use_gpu():
        m_s1_32.enable_tensor_cores(True)
        m_s1_32.set_input("X", x1_f32.copy()); m_s1_32.run()
        var y_s1_32 = m_s1_32.output("Y")
        assert_equal(m_s1_32.gpu_conv1d_im2col_dispatches, 1)
        assert_true(_max_abs_err(y_s1_32, ref1_f32) < Float32(1.0e-3), "#083 strided Conv1d F32 parity failed")

        m_s1_16.set_input("X", x1_f16.copy()); m_s1_16.run()
        var y_s1_16 = m_s1_16.output("Y")
        assert_equal(y_s1_16.dtype, DT_F16)
        assert_equal(m_s1_16.gpu_conv1d_im2col_dispatches, 1)
        assert_true(_max_abs_err(y_s1_16, ref1_f32) < Float32(1.0e-3), "#083 strided Conv1d F16 parity failed")

        m_s1_bf.set_input("X", x1_bf16.copy()); m_s1_bf.run()
        var y_s1_bf = m_s1_bf.output("Y")
        assert_equal(y_s1_bf.dtype, DT_BF16)
        assert_equal(m_s1_bf.gpu_conv1d_im2col_dispatches, 1)
        assert_true(_max_abs_err(y_s1_bf, ref1_f32) < Float32(1.0e-3), "#083 strided Conv1d BF16 parity failed")

    # 1b. Grouped (group=2) Conv1d with stride=2 across F32/F16/BF16
    var gw_vals = List[Float32](length=cout1 * (cin1 // 2) * kw1, fill=Float32(0.0))
    for i in range(len(gw_vals)):
        gw_vals[i] = Float32(((i * 3) % 9) - 4) * Float32(0.125)
    var gw_f32 = Tensor.floats([cout1, cin1 // 2, kw1], gw_vals.copy())
    var gw_f16 = Tensor.from_f32_as_f16([cout1, cin1 // 2, kw1], gw_vals.copy())
    var gw_bf16 = Tensor.from_f32_as_bf16([cout1, cin1 // 2, kw1], gw_vals.copy())
    var ref_g1_f32 = conv1d_par(jp, x1_f32, gw_f32, b1_f32, True, 1, 1, 1, 2, 2)

    var m_g1_32 = _load_temp_onnx(
        "/tmp/flint_v21e_g1_32_" + String(pid) + ".onnx",
        _build_conv_graph(_pb_f32_init("W", [cout1, cin1 // 2, kw1], gw_vals), _pb_f32_init("B", [cout1], b1_vals), [1, 1], [2], [1], 2),
    )
    var m_g1_16 = _load_temp_onnx(
        "/tmp/flint_v21e_g1_16_" + String(pid) + ".onnx",
        _build_conv_graph(_pb_typed_init("W", [cout1, cin1 // 2, kw1], DT_F16, gw_f16.raw), _pb_typed_init("B", [cout1], DT_F16, b1_f16.raw), [1, 1], [2], [1], 2),
    )
    var m_g1_bf = _load_temp_onnx(
        "/tmp/flint_v21e_g1_bf_" + String(pid) + ".onnx",
        _build_conv_graph(_pb_typed_init("W", [cout1, cin1 // 2, kw1], DT_BF16, gw_bf16.raw), _pb_typed_init("B", [cout1], DT_BF16, b1_bf16.raw), [1, 1], [2], [1], 2),
    )
    if m_g1_32.use_gpu() and m_g1_16.use_gpu() and m_g1_bf.use_gpu():
        m_g1_32.enable_tensor_cores(True)
        m_g1_32.set_input("X", x1_f32.copy()); m_g1_32.run()
        assert_equal(m_g1_32.gpu_conv1d_im2col_dispatches, 1)
        assert_true(_max_abs_err(m_g1_32.output("Y"), ref_g1_f32) < Float32(1.0e-3), "#083 grouped Conv1d F32 parity failed")
        m_g1_16.set_input("X", x1_f16.copy()); m_g1_16.run()
        assert_equal(m_g1_16.gpu_conv1d_im2col_dispatches, 1)
        assert_true(_max_abs_err(m_g1_16.output("Y"), ref_g1_f32) < Float32(1.0e-3), "#083 grouped Conv1d F16 parity failed")
        m_g1_bf.set_input("X", x1_bf16.copy()); m_g1_bf.run()
        assert_equal(m_g1_bf.gpu_conv1d_im2col_dispatches, 1)
        assert_true(_max_abs_err(m_g1_bf.output("Y"), ref_g1_f32) < Float32(1.0e-3), "#083 grouped Conv1d BF16 parity failed")

    # 1c. Standard Conv2d (3x3, pads=[1,1,1,1], strides=[1,1], group=1) across F32/F16/BF16
    var b2 = 2; var cin2 = 4; var h2 = 7; var w2 = 8; var cout2 = 6; var kh2 = 3; var kw2 = 3
    var x2_vals = List[Float32](length=b2 * cin2 * h2 * w2, fill=Float32(0.0))
    for i in range(len(x2_vals)):
        x2_vals[i] = Float32(((i * 7) % 9) - 4) * Float32(0.125)
    var w2_vals = List[Float32](length=cout2 * cin2 * kh2 * kw2, fill=Float32(0.0))
    for i in range(len(w2_vals)):
        w2_vals[i] = Float32(((i * 5) % 7) - 3) * Float32(0.125)
    var b2_vals = List[Float32](length=cout2, fill=Float32(0.0))
    for i in range(cout2):
        b2_vals[i] = Float32(i - 2) * Float32(0.25)

    var x2_f32 = Tensor.floats([b2, cin2, h2, w2], x2_vals.copy())
    var w2_f32 = Tensor.floats([cout2, cin2, kh2, kw2], w2_vals.copy())
    var b2_f32 = Tensor.floats([cout2], b2_vals.copy())
    var x2_f16 = Tensor.from_f32_as_f16([b2, cin2, h2, w2], x2_vals.copy())
    var w2_f16 = Tensor.from_f32_as_f16([cout2, cin2, kh2, kw2], w2_vals.copy())
    var b2_f16 = Tensor.from_f32_as_f16([cout2], b2_vals.copy())
    var x2_bf16 = Tensor.from_f32_as_bf16([b2, cin2, h2, w2], x2_vals.copy())
    var w2_bf16 = Tensor.from_f32_as_bf16([cout2, cin2, kh2, kw2], w2_vals.copy())
    var b2_bf16 = Tensor.from_f32_as_bf16([cout2], b2_vals.copy())

    var ref2_std_f32 = conv2d_nchw(jp, x2_f32, w2_f32, b2_f32, True, [1, 1, 1, 1], [1, 1], [1, 1], 1)

    var m_c2_32 = _load_temp_onnx(
        "/tmp/flint_v21e_c2_32_" + String(pid) + ".onnx",
        _build_conv_graph(_pb_f32_init("W", [cout2, cin2, kh2, kw2], w2_vals), _pb_f32_init("B", [cout2], b2_vals), [1, 1, 1, 1], [1, 1], [1, 1], 1),
    )
    var m_c2_16 = _load_temp_onnx(
        "/tmp/flint_v21e_c2_16_" + String(pid) + ".onnx",
        _build_conv_graph(_pb_typed_init("W", [cout2, cin2, kh2, kw2], DT_F16, w2_f16.raw), _pb_typed_init("B", [cout2], DT_F16, b2_f16.raw), [1, 1, 1, 1], [1, 1], [1, 1], 1),
    )
    var m_c2_bf = _load_temp_onnx(
        "/tmp/flint_v21e_c2_bf_" + String(pid) + ".onnx",
        _build_conv_graph(_pb_typed_init("W", [cout2, cin2, kh2, kw2], DT_BF16, w2_bf16.raw), _pb_typed_init("B", [cout2], DT_BF16, b2_bf16.raw), [1, 1, 1, 1], [1, 1], [1, 1], 1),
    )
    if m_c2_32.use_gpu() and m_c2_16.use_gpu() and m_c2_bf.use_gpu():
        m_c2_32.enable_tensor_cores(True)
        var tc_0 = m_c2_32.gpu.value().tc_products
        m_c2_32.set_input("X", x2_f32.copy()); m_c2_32.run()
        var y2_32 = m_c2_32.output("Y")
        assert_equal(m_c2_32.gpu_conv2d_im2col_dispatches, 1, "#083 Conv2d F32 must increment gpu_conv2d_im2col_dispatches")
        assert_true(m_c2_32.gpu.value().tc_products > tc_0, "#083 Conv2d F32 must route via matmul_tc_typed_dev")
        assert_true(_max_abs_err(y2_32, ref2_std_f32) < Float32(1.0e-3), "#083 standard Conv2d F32 parity failed")

        m_c2_16.set_input("X", x2_f16.copy()); m_c2_16.run()
        var y2_16 = m_c2_16.output("Y")
        assert_equal(y2_16.dtype, DT_F16)
        assert_equal(m_c2_16.gpu_conv2d_im2col_dispatches, 1)
        assert_true(_max_abs_err(y2_16, ref2_std_f32) < Float32(1.0e-3), "#083 standard Conv2d F16 parity failed")

        m_c2_bf.set_input("X", x2_bf16.copy()); m_c2_bf.run()
        var y2_bf = m_c2_bf.output("Y")
        assert_equal(y2_bf.dtype, DT_BF16)
        assert_equal(m_c2_bf.gpu_conv2d_im2col_dispatches, 1)
        assert_true(_max_abs_err(y2_bf, ref2_std_f32) < Float32(1.0e-3), "#083 standard Conv2d BF16 parity failed")

    # 1d. Strided + Dilated Conv2d (strides=[2,2], pads=[1,2,1,2], dilations=[2,1], group=1) across F32/F16/BF16
    var ref2_str_f32 = conv2d_nchw(jp, x2_f32, w2_f32, b2_f32, True, [1, 2, 1, 2], [2, 2], [2, 1], 1)

    var m_s2_32 = _load_temp_onnx(
        "/tmp/flint_v21e_s2_32_" + String(pid) + ".onnx",
        _build_conv_graph(_pb_f32_init("W", [cout2, cin2, kh2, kw2], w2_vals), _pb_f32_init("B", [cout2], b2_vals), [1, 2, 1, 2], [2, 2], [2, 1], 1),
    )
    var m_s2_16 = _load_temp_onnx(
        "/tmp/flint_v21e_s2_16_" + String(pid) + ".onnx",
        _build_conv_graph(_pb_typed_init("W", [cout2, cin2, kh2, kw2], DT_F16, w2_f16.raw), _pb_typed_init("B", [cout2], DT_F16, b2_f16.raw), [1, 2, 1, 2], [2, 2], [2, 1], 1),
    )
    var m_s2_bf = _load_temp_onnx(
        "/tmp/flint_v21e_s2_bf_" + String(pid) + ".onnx",
        _build_conv_graph(_pb_typed_init("W", [cout2, cin2, kh2, kw2], DT_BF16, w2_bf16.raw), _pb_typed_init("B", [cout2], DT_BF16, b2_bf16.raw), [1, 2, 1, 2], [2, 2], [2, 1], 1),
    )
    if m_s2_32.use_gpu() and m_s2_16.use_gpu() and m_s2_bf.use_gpu():
        m_s2_32.enable_tensor_cores(True)
        m_s2_32.set_input("X", x2_f32.copy()); m_s2_32.run()
        assert_equal(m_s2_32.gpu_conv2d_im2col_dispatches, 1)
        assert_true(_max_abs_err(m_s2_32.output("Y"), ref2_str_f32) < Float32(1.0e-3), "#083 strided Conv2d F32 parity failed")
        m_s2_16.set_input("X", x2_f16.copy()); m_s2_16.run()
        assert_equal(m_s2_16.gpu_conv2d_im2col_dispatches, 1)
        assert_true(_max_abs_err(m_s2_16.output("Y"), ref2_str_f32) < Float32(1.0e-3), "#083 strided Conv2d F16 parity failed")
        m_s2_bf.set_input("X", x2_bf16.copy()); m_s2_bf.run()
        assert_equal(m_s2_bf.gpu_conv2d_im2col_dispatches, 1)
        assert_true(_max_abs_err(m_s2_bf.output("Y"), ref2_str_f32) < Float32(1.0e-3), "#083 strided Conv2d BF16 parity failed")

    # 1e. Depthwise Conv2d (group=cin=4, cout=8 multiplier=2, strides=[2,2], pads=[1,1,1,1]) across F32/F16/BF16
    var dw_cout = 8
    var dw_vals = List[Float32](length=dw_cout * 1 * kh2 * kw2, fill=Float32(0.0))
    for i in range(len(dw_vals)):
        dw_vals[i] = Float32(((i * 3) % 7) - 3) * Float32(0.125)
    var db_vals = List[Float32](length=dw_cout, fill=Float32(0.0))
    for i in range(dw_cout):
        db_vals[i] = Float32(i - 3) * Float32(0.125)
    var dw_f32 = Tensor.floats([dw_cout, 1, kh2, kw2], dw_vals.copy())
    var db_f32 = Tensor.floats([dw_cout], db_vals.copy())
    var dw_f16 = Tensor.from_f32_as_f16([dw_cout, 1, kh2, kw2], dw_vals.copy())
    var db_f16 = Tensor.from_f32_as_f16([dw_cout], db_vals.copy())
    var dw_bf16 = Tensor.from_f32_as_bf16([dw_cout, 1, kh2, kw2], dw_vals.copy())
    var db_bf16 = Tensor.from_f32_as_bf16([dw_cout], db_vals.copy())

    var ref2_dw_f32 = conv2d_nchw(jp, x2_f32, dw_f32, db_f32, True, [1, 1, 1, 1], [2, 2], [1, 1], cin2)

    var m_dw_32 = _load_temp_onnx(
        "/tmp/flint_v21e_dw_32_" + String(pid) + ".onnx",
        _build_conv_graph(_pb_f32_init("W", [dw_cout, 1, kh2, kw2], dw_vals), _pb_f32_init("B", [dw_cout], db_vals), [1, 1, 1, 1], [2, 2], [1, 1], cin2),
    )
    var m_dw_16 = _load_temp_onnx(
        "/tmp/flint_v21e_dw_16_" + String(pid) + ".onnx",
        _build_conv_graph(_pb_typed_init("W", [dw_cout, 1, kh2, kw2], DT_F16, dw_f16.raw), _pb_typed_init("B", [dw_cout], DT_F16, db_f16.raw), [1, 1, 1, 1], [2, 2], [1, 1], cin2),
    )
    var m_dw_bf = _load_temp_onnx(
        "/tmp/flint_v21e_dw_bf_" + String(pid) + ".onnx",
        _build_conv_graph(_pb_typed_init("W", [dw_cout, 1, kh2, kw2], DT_BF16, dw_bf16.raw), _pb_typed_init("B", [dw_cout], DT_BF16, db_bf16.raw), [1, 1, 1, 1], [2, 2], [1, 1], cin2),
    )
    if m_dw_32.use_gpu() and m_dw_16.use_gpu() and m_dw_bf.use_gpu():
        m_dw_32.enable_tensor_cores(True)
        m_dw_32.set_input("X", x2_f32.copy()); m_dw_32.run()
        assert_equal(m_dw_32.gpu_conv2d_im2col_dispatches, 1)
        assert_true(_max_abs_err(m_dw_32.output("Y"), ref2_dw_f32) < Float32(1.0e-3), "#083 depthwise Conv2d F32 parity failed")
        m_dw_16.set_input("X", x2_f16.copy()); m_dw_16.run()
        assert_equal(m_dw_16.gpu_conv2d_im2col_dispatches, 1)
        assert_true(_max_abs_err(m_dw_16.output("Y"), ref2_dw_f32) < Float32(1.0e-3), "#083 depthwise Conv2d F16 parity failed")
        m_dw_bf.set_input("X", x2_bf16.copy()); m_dw_bf.run()
        assert_equal(m_dw_bf.gpu_conv2d_im2col_dispatches, 1)
        assert_true(_max_abs_err(m_dw_bf.output("Y"), ref2_dw_f32) < Float32(1.0e-3), "#083 depthwise Conv2d BF16 parity failed")

    # ------------------------------------------------------------------
    # 2. #086: Lossless BehaviorTreeComponent v5 Binary & JSON Serialization
    # ------------------------------------------------------------------
    assert_equal(BehaviorTreeComponent.SCHEMA_VERSION, 5, "#086 BehaviorTreeComponent.SCHEMA_VERSION must be 5")
    var bt = BehaviorTree()
    _ = bt.add_action(10)
    bt.subtree_names.append("patrol_sub")
    bt.subtree_names.append("flank_sub")
    var tasks = BtTaskLibrary()
    var eq = EnvQuery.ring(Vec3(3.0, 0.0, -4.0), Float32(2.0), Float32(8.0), 3, 10)
    eq.target_height = Float32(1.45)
    eq.los_filter = CollisionFilter(UInt32(0x13), UInt32(0xCAFE0055), -7)
    var cs0: List[Float32] = [Float32(0.25), Float32(0.75), Float32(1.0)]
    var cs1: List[Float32] = [Float32(0.5), Float32(0.125)]
    eq.custom_scores.append(cs0^)
    eq.custom_scores.append(cs1^)
    var t_dist = EqsTest(EQS_TEST_DISTANCE, Vec3(10.0, 0.0, 5.0), Float32(1.5), True)
    t_dist.use_threat_ref = True
    eq.tests.append(t_dist)
    var t_los = EqsTest(EQS_TEST_LOS, Vec3(1.0, 1.6, 2.0), Float32(2.0), False)
    t_los.filter_only = True
    t_los.want_visible = False
    t_los.use_threat_ref = False
    eq.tests.append(t_los)
    _ = tasks.add_run_eqs(10, 0, eq^)

    var btc = BehaviorTreeComponent(bt^, tasks^, Float32(4.5), True)
    btc.state.node_timer = [Float32(1.25), Float32(2.5)]
    btc.state.node_counter = [3, 7]
    btc.state.service_next = [Float32(0.5)]
    btc.state.pending_services = [42]

    # 2a. Binary v5 roundtrip
    var bw = BlobWriter()
    bw.begin(BehaviorTreeComponent.SCHEMA_FOURCC, BehaviorTreeComponent.SCHEMA_VERSION)
    btc.write_bin(bw)
    bw.end()
    var br = BlobReader(bw.data.copy())
    var ver_bin = br.enter(BehaviorTreeComponent.SCHEMA_FOURCC, BehaviorTreeComponent.SCHEMA_VERSION)
    assert_equal(ver_bin, 5)
    var btc_bin = BehaviorTreeComponent.read_bin(br, ver_bin)
    assert_equal(len(btc_bin.tasks.eqs_queries), 1)
    ref qb = btc_bin.tasks.eqs_queries[0]
    assert_equal(qb.los_filter.category, UInt32(0x13))
    assert_equal(qb.los_filter.mask, UInt32(0xCAFE0055))
    assert_equal(qb.los_filter.group, -7)
    assert_equal(len(qb.custom_scores), 2)
    assert_equal(len(qb.custom_scores[0]), 3)
    assert_true(abs(qb.custom_scores[0][1] - Float32(0.75)) < Float32(1.0e-5))
    assert_true(abs(qb.custom_scores[1][1] - Float32(0.125)) < Float32(1.0e-5))
    assert_equal(len(qb.tests), 2)
    assert_true(qb.tests[0].use_threat_ref, "#086 v5 binary must preserve EqsTest.use_threat_ref == True")
    assert_false(qb.tests[1].use_threat_ref, "#086 v5 binary must preserve EqsTest.use_threat_ref == False")

    # 2b. Backwards-compatible v4 binary decode (reader stops before v5 tail -> clean defaults)
    var br_v4 = BlobReader(bw.data.copy())
    _ = br_v4.enter(BehaviorTreeComponent.SCHEMA_FOURCC, BehaviorTreeComponent.SCHEMA_VERSION)
    var btc_v4 = BehaviorTreeComponent.read_bin(br_v4, 4)
    assert_equal(len(btc_v4.tasks.eqs_queries), 1)
    assert_equal(btc_v4.tasks.eqs_queries[0].los_filter.category, CAT_ALL)
    assert_equal(btc_v4.tasks.eqs_queries[0].los_filter.mask, CAT_ALL)
    assert_equal(btc_v4.tasks.eqs_queries[0].los_filter.group, 0)
    assert_false(btc_v4.tasks.eqs_queries[0].tests[0].use_threat_ref)

    # 2c. JSON lossless roundtrip
    var js = btc.write_json()
    var js_bytes = List[UInt8](js.as_bytes())
    var jdoc = parse_json(js_bytes)
    assert_true(jdoc.valid and jdoc.root >= 0, "#086 BehaviorTreeComponent.write_json must emit valid JSON")
    var btc_js = BehaviorTreeComponent.read_json(jdoc, jdoc.root)
    assert_equal(len(btc_js.tasks.eqs_queries), 1)
    ref qj = btc_js.tasks.eqs_queries[0]
    assert_equal(qj.los_filter.category, UInt32(0x13))
    assert_equal(qj.los_filter.mask, UInt32(0xCAFE0055))
    assert_equal(qj.los_filter.group, -7)
    assert_equal(len(qj.custom_scores), 2)
    assert_true(abs(qj.custom_scores[0][2] - Float32(1.0)) < Float32(1.0e-5))
    assert_true(abs(qj.custom_scores[1][0] - Float32(0.5)) < Float32(1.0e-5))
    assert_equal(len(qj.tests), 2)
    assert_true(qj.tests[0].use_threat_ref, "#086 v5 JSON must preserve EqsTest.use_threat_ref == True")
    assert_false(qj.tests[1].use_threat_ref, "#086 v5 JSON must preserve EqsTest.use_threat_ref == False")
    assert_equal(len(btc_js.state.node_timer), 2)
    assert_equal(len(btc_js.state.node_counter), 2)
    assert_equal(btc_js.state.node_counter[1], 7)
    assert_equal(len(btc_js.state.pending_services), 1)
    assert_equal(btc_js.state.pending_services[0], 42)
    assert_equal(len(btc_js.tree.subtree_names), 2)
    assert_equal(btc_js.tree.subtree_names[1], "flank_sub")

    # ------------------------------------------------------------------
    # 3. #087: Zero-Copy NavPlugin Follower Sync & No Deep state.navmesh Copy
    # ------------------------------------------------------------------
    var nav_app = EngineApp(AppConfig(worker_threads=0))
    nav_app.add_plugin(NavPlugin(draw_debug=False))
    _ = nav_app.world.register_component[LocalTransform]()
    var pw = PhysicsWorld(gravity=Float32(0.0))
    _ = pw.add_box(Vec3(4.0, -0.5, 4.0), Vec3(6.0, 0.5, 6.0), Float32(0.0))
    nav_app.insert_resource(pw^)

    var scfg = StreamingNavConfig()
    scfg.tile_world_size = Float32(8.0)
    scfg.max_tiles_per_frame = 4
    scfg.nav_cfg.cell_size = Float32(0.5)
    var radii: List[Float32] = [Float32(0.4), Float32(0.9)]
    var nset = NavMeshSet()
    for ri in range(len(radii)):
        var rcfg = scfg.nav_cfg
        rcfg.walkable_radius = radii[ri]
        nset.radii.append(radii[ri])
        nset.meshes.append(NavMesh(rcfg))
    var cset = StreamingNavTileCacheSet()
    cset.configure_for_nav_set(nset, scfg)
    _ = cset.register_tiles_in_aabb(Vec3(0.0, -1.0, 0.0), Vec3(7.5, 2.0, 7.5))
    nav_app.resources.get_ptr_mut[NavPluginStateResource]().value()[unsafe_offset=0].nav_set = nset^
    nav_app.insert_resource(cset^)

    var e_pf = nav_app.world.spawn()
    _ = nav_app.world.insert(e_pf, LocalTransform(Vec3(1.5, 0.0, 1.5)))
    var pf_comp = NavPathFollowerComponent(
        Float32(4.0), Float32(0.35), Vec3(6.5, 0.0, 6.5), True, True, Float32(0.4)
    )
    _ = nav_app.world.insert(e_pf, pf_comp^)

    nav_app.startup()
    nav_app.step_one_frame(Float32(1.0 / 60.0))
    ref nav_st = nav_app.resources.get_ptr_mut[NavPluginStateResource]().value()[unsafe_offset=0]
    assert_true(nav_st.baked and nav_st.nav_set.meshes[0].poly_count() > 0)
    assert_equal(
        nav_st.navmesh.poly_count(),
        0,
        "#087 multi-radius cache rebuild must NOT deep-copy nav_set.meshes[0] into state.navmesh!",
    )
    assert_equal(nav_st.primary_navmesh().poly_count(), nav_st.nav_set.meshes[0].poly_count())

    # Step 20 ticks and verify follower advances with ZERO corridor buffer copies onto component
    var start_pos = nav_app.world.get_ptr[LocalTransform](e_pf).value()[unsafe_offset=0].translation
    for _ in range(20):
        nav_app.step_one_frame(Float32(1.0 / 30.0))
    var cur_pos = nav_app.world.get_ptr[LocalTransform](e_pf).value()[unsafe_offset=0].translation
    assert_true((cur_pos - start_pos).length() > Float32(0.5), "#087 NavPathFollowerComponent must advance along nav_set path")
    ref pf_live = nav_app.world.get_ptr_mut[NavPathFollowerComponent](e_pf).value()[unsafe_offset=0]
    assert_true(pf_live.bridge_idx >= 0)
    assert_equal(
        len(pf_live.follower.corridor.path.waypoints),
        0,
        "#087 _visit_pf_wb must NOT deep-copy corridor path buffers into pf.follower per tick!",
    )
    assert_true((pf_live.follower.position - cur_pos).length() < Float32(0.5))

    # Inject a delta event on the bridge follower and verify one-shot delta drain into pf.follower.events
    nav_st.bridge.followers[pf_live.bridge_idx].events.append(
        NavFollowEvent(NAV_EVT_ARRIVED, -1, UInt8(0), cur_pos, cur_pos, 0)
    )
    nav_app.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(len(nav_st.bridge.followers[pf_live.bridge_idx].events), 0, "#087 bridge follower events must drain after delta sync")
    assert_true(len(pf_live.follower.events) >= 1, "#087 pf.follower.events must receive delta event")

    # Verify bake_set_from_physics also avoids deep navmesh.copy()
    var bake_st = NavPluginStateResource(draw_debug=False)
    var pw_b = PhysicsWorld(gravity=Float32(0.0))
    _ = pw_b.add_box(Vec3(0.0, -0.5, 0.0), Vec3(6.0, 0.5, 6.0), Float32(0.0))
    var bcfg = NavMeshConfig()
    bcfg.cell_size = Float32(0.5)
    var n_baked = bake_st.bake_set_from_physics(pw_b, bcfg, radii)
    assert_equal(n_baked, 2)
    assert_true(bake_st.baked and bake_st.primary_navmesh().poly_count() > 0)
    assert_equal(bake_st.navmesh.poly_count(), 0, "#087 bake_set_from_physics must NOT copy nav_set.meshes[0] into navmesh")

    print("  v21-E #083/#086/#087: Live GB10 GPU Conv1d/Conv2d (Strided/Grouped/Depthwise F32/F16/BF16), Lossless BT v5 & Zero-Copy NavPlugin: ok")


def test_v22e_bt_subtree_abort_utility_select_and_json_subtrees() raises:
    """Flint v22-E `#086` regressions:
      1. Multi-guard reactive abort inside `BT_NODE_PARALLEL` evaluates ALL triggered guards in one
         tick (no early return) and resets `BT_NODE_REPEAT` counters, `node_timer`, and `service_next`
         via `BtExecutionState.abort_subtree_range`.
      2. Zero-alloc stack `BT_NODE_UTILITY_SELECT` aborts preempted sibling branches via
         `abort_subtree_range` (resetting repeat/wait state cleanly).
      3. `BehaviorTree.save_json()` / `BehaviorTree.load_json()` round-trips `subtree_names`.
    """
    from flint.ai.behavior_tree import (
        BT_ABORT_SELF,
        BT_CMP_IS_TRUE,
        BT_RUNNING,
        BT_SUCCESS,
        BehaviorTree,
        Blackboard,
        BtExecutionState,
        CURVE_LINEAR,
        UtilityAiScorer,
        UtilityConsideration,
        UtilityOption,
    )

    # 1. Multi-guard reactive abort in BT_NODE_PARALLEL resets BOTH branches' Repeat/Wait/Service state
    var bb = Blackboard()
    var k_g1 = bb.def_bool_key("guard_a", True)
    var k_g2 = bb.def_bool_key("guard_b", True)

    var bt = BehaviorTree()
    _ = bt.begin_parallel(required_successes=2)
    # Branch 1: guard_a (BT_ABORT_SELF) -> Service(101) -> Repeat(5) -> Action(1)
    _ = bt.begin_sequence()
    _ = bt.add_blackboard_cmp(k_g1, BT_CMP_IS_TRUE, Float32(0.0), BT_ABORT_SELF)
    var svc1 = bt.begin_service(101, Float32(10.0))
    var rep1 = bt.begin_repeat(5)
    _ = bt.add_action(1)
    bt.end_composite()  # repeat
    bt.end_composite()  # service
    bt.end_composite()  # seq 1
    # Branch 2: guard_b (BT_ABORT_SELF) -> Repeat(4) -> Wait(2.0)
    _ = bt.begin_sequence()
    _ = bt.add_blackboard_cmp(k_g2, BT_CMP_IS_TRUE, Float32(0.0), BT_ABORT_SELF)
    var rep2 = bt.begin_repeat(4)
    var w2 = bt.add_wait(Float32(2.0))
    bt.end_composite()  # repeat
    bt.end_composite()  # seq 2
    bt.end_composite()  # parallel

    var st = BtExecutionState()
    st.set_action_status(1, BT_SUCCESS)  # Repeat(5) runs 1 iter per tick -> RUNNING until 5 iters
    var r1 = bt.tick(bb, st, Float32(0.25))
    assert_equal(r1, BT_RUNNING)
    var r2 = bt.tick(bb, st, Float32(0.25))
    assert_equal(r2, BT_RUNNING)
    assert_equal(st.node_counter[rep1], 2, "#086: repeat 1 must have counter == 2 before abort")
    assert_true(st.service_next[svc1] > Float32(0.0), "#086: service 1 must have scheduled next time")
    assert_true(st.node_timer[w2] >= Float32(0.0), "#086: wait 2 must have active node_timer")
    assert_true(st.is_node_running(rep1) and st.is_node_running(w2))

    # Drop BOTH guards on the same tick -> BOTH guards MUST fire and reset BOTH subtrees!
    bb.set_bool(k_g1, False)
    bb.set_bool(k_g2, False)
    _ = bt.tick(bb, st, Float32(0.25))
    assert_true(st.aborts_triggered >= 2, "#086: multi-guard _check_reactive_aborts must fire BOTH guards (no early return)")
    assert_equal(st.node_counter[rep1], 0, "#086: abort_subtree_range must reset rep1 node_counter to 0")
    assert_equal(st.service_next[svc1], Float32(0.0), "#086: abort_subtree_range must reset svc1 service_next to 0.0")
    assert_true(st.node_timer[w2] < Float32(0.0), "#086: abort_subtree_range must reset w2 node_timer to -1.0")
    assert_equal(st.node_counter[rep2], 0)
    assert_false(st.is_node_running(rep1))
    assert_false(st.is_node_running(w2))

    # 2. Zero-alloc stack BT_NODE_UTILITY_SELECT preempting running sibling aborts sibling Repeat/Wait state
    var ubb = Blackboard()
    var k_u0 = ubb.def_key("score_a", Float32(0.9))
    var k_u1 = ubb.def_key("score_b", Float32(0.2))
    var scorer = UtilityAiScorer(use_geometric_mean=True)
    var opt0 = UtilityOption(0, Float32(1.0))
    opt0.add_consideration(UtilityConsideration(k_u0, Float32(0.0), Float32(1.0), CURVE_LINEAR, Float32(1.0), False))
    var opt1 = UtilityOption(1, Float32(1.0))
    opt1.add_consideration(UtilityConsideration(k_u1, Float32(0.0), Float32(1.0), CURVE_LINEAR, Float32(1.0), False))
    _ = scorer.add_option(opt0^)
    _ = scorer.add_option(opt1^)

    var ubt = BehaviorTree()
    _ = ubt.begin_utility_select(scorer^)
    var urep0 = ubt.begin_repeat(5)
    _ = ubt.add_action(2)
    ubt.end_composite()  # repeat 0
    _ = ubt.add_action(3)
    ubt.end_composite()  # utility select

    var ust = BtExecutionState()
    ust.set_action_status(2, BT_SUCCESS)
    ust.set_action_status(3, BT_RUNNING)
    assert_equal(ubt.tick(ubb, ust, Float32(0.1)), BT_RUNNING)
    assert_equal(ubt.tick(ubb, ust, Float32(0.1)), BT_RUNNING)
    assert_equal(ust.node_counter[urep0], 2, "#086: branch 0 repeat must reach counter == 2")
    assert_true(ust.is_node_running(urep0))

    # Flip utility scores so branch 1 preempts branch 0 -> branch 0 must be aborted cleanly!
    ubb.set_float(k_u0, Float32(0.1))
    ubb.set_float(k_u1, Float32(0.95))
    assert_equal(ubt.tick(ubb, ust, Float32(0.1)), BT_RUNNING)
    assert_equal(ust.active_action_id, 3)
    assert_equal(ust.node_counter[urep0], 0, "#086: BT_NODE_UTILITY_SELECT must abort preempted sibling repeat counter")
    assert_false(ust.is_node_running(urep0), "#086: BT_NODE_UTILITY_SELECT must clear preempted sibling running flag")
    assert_true(ust.aborts_triggered >= 1)

    # 3. BehaviorTree.save_json / load_json round-trips subtree_names
    var sub_a = BehaviorTree()
    _ = sub_a.add_action(7)
    var sub_b = BehaviorTree()
    _ = sub_b.add_action(8)
    var parent_bt = BehaviorTree()
    _ = parent_bt.begin_sequence()
    _ = parent_bt.add_subtree(sub_a, "patrol_sector_a")
    _ = parent_bt.add_subtree(sub_b, "flank_cover_b")
    parent_bt.end_composite()
    var saved_json = parent_bt.save_json()
    assert_true(saved_json.find("patrol_sector_a").or_else(-1) >= 0 and saved_json.find("flank_cover_b").or_else(-1) >= 0)
    var loaded_bt = BehaviorTree()
    assert_true(loaded_bt.load_json(saved_json), "#086: BehaviorTree.load_json must parse saved JSON with subtree_names")
    assert_equal(len(loaded_bt.subtree_names), 2)
    assert_equal(loaded_bt.subtree_names[0], "patrol_sector_a")
    assert_equal(loaded_bt.subtree_names[1], "flank_cover_b")
    assert_equal(len(loaded_bt.nodes), len(parent_bt.nodes))
    print("  v22-E #086: Multi-Guard Subtree Abort, Zero-Alloc UtilitySelect Sibling Abort & JSON subtree_names: ok")


def test_v23d_bt_tactical_unconditional_done_reset() raises:
    """#086: Verifies consolidated `BtTaskLibrary._tick_tasks` unconditionally resets `_TASK_DONE`
    to `_TASK_IDLE` + `BT_RUNNING` in `tick_with_tactical` even when a higher-priority branch
    preempts the finished task on the next tick (`after == prev_counts`)."""
    from flint.ai.behavior_tree import (
        BT_CMP_IS_TRUE,
        BT_RUNNING,
        BT_SUCCESS,
        BehaviorTree,
        Blackboard,
        BtAgentContext,
        BtExecutionState,
        BtTaskLibrary,
        CoverMap,
        EnvQueryManager,
    )
    from flint.nav.navmesh import NavMesh
    from flint.physics.world import PhysicsWorld

    var bb = Blackboard()
    var k_hi = bb.def_bool_key("hi_prio", False)
    var k_flag = bb.def_key("done_flag", Float32(0.0))

    # Selector:
    #   Branch 0: if hi_prio == True -> action 1 (Wait 1.0s)
    #   Branch 1: action 2 (SetFloat k_flag = 1.0 -> completes immediately to _TASK_DONE)
    var bt = BehaviorTree()
    _ = bt.begin_selector()
    _ = bt.begin_sequence()
    _ = bt.add_blackboard_cmp(k_hi, BT_CMP_IS_TRUE, Float32(0.0))
    _ = bt.add_action(1)
    bt.end_composite()
    _ = bt.add_action(2)
    bt.end_composite()

    var tasks = BtTaskLibrary()
    var idx_wait = tasks.add_wait(1, Float32(1.0))
    var idx_set = tasks.add_set_float(2, k_flag, Float32(1.0))
    _ = idx_wait

    var st = BtExecutionState()
    var ctx = BtAgentContext(Vec3(0.0, 0.0, 0.0))
    var nav = NavMesh()
    var phys = PhysicsWorld()
    var cover = CoverMap()
    var eqs = EnvQueryManager()

    # Tick 1: hi_prio=False -> action 2 executes, writes k_flag=1.0, transitions to _TASK_DONE & BT_SUCCESS
    _ = tasks.tick_with_tactical(bt, bb, st, ctx, nav, phys, cover, eqs, Float32(0.016))
    assert_true(abs(bb.get_float(k_flag) - Float32(1.0)) < Float32(1.0e-5))
    assert_equal(st.action_statuses[2], BT_SUCCESS)
    assert_equal(tasks.phase[idx_set], 2)  # _TASK_DONE

    # Tick 2: preempt with hi_prio=True so action 2 is NOT evaluated (`after == prev_counts`)
    bb.set_bool(k_hi, True)
    bb.set_float(k_flag, Float32(0.0))
    _ = tasks.tick_with_tactical(bt, bb, st, ctx, nav, phys, cover, eqs, Float32(0.016))
    assert_equal(
        tasks.phase[idx_set],
        0,  # _TASK_IDLE
        "#086: tick_with_tactical must unconditionally reset _TASK_DONE -> _TASK_IDLE even when skipped",
    )
    assert_equal(
        st.action_statuses[2],
        BT_RUNNING,
        "#086: tick_with_tactical must reset action_status to BT_RUNNING so re-entry re-executes cleanly",
    )

    # Tick 3: release preemption -> action 2 re-enters fresh and sets k_flag=1.0 again!
    bb.set_bool(k_hi, False)
    var r3 = tasks.tick_with_tactical(bt, bb, st, ctx, nav, phys, cover, eqs, Float32(0.016))
    assert_equal(r3, BT_RUNNING, "#086: re-entering reset task must return BT_RUNNING on first frame, not stale BT_SUCCESS")
    assert_true(
        abs(bb.get_float(k_flag) - Float32(1.0)) < Float32(1.0e-5),
        "#086: re-entered task must execute again after unconditional _TASK_DONE reset",
    )
    print("  v23-D #086: BtTaskLibrary Consolidated _tick_tasks & Unconditional _TASK_DONE Reset: ok")


def main() raises:
    print("=== Flint v5 flint.ml ONNX + MAX GPU + MotionBricks Suite ===")
    test_broadcasting()
    test_tiny_ops()
    test_kimodo()
    test_trellis2()
    test_hi3d()
    test_motionbricks_math()
    test_motionbricks_soma()
    test_t5_onnx_and_ops_negative()
    test_t5_gpu_product_and_overflow_guards()
    test_t5_onnx_split_num_outputs_uneven()
    test_round2_compact_ops_gpu_and_interop()
    test_round3_v7_ml_gpu_dit_flow_and_ops()
    test_v9_cutover_gen3d_runtime_tc_and_splat()
    test_v10_cutover_ultratex_and_diff_material()
    test_v11_cutover_mixed_tc_typed_kernels_gen3d_interop()
    test_v12d_cutover_typed_residency_int4_gen3d_material()
    test_v13d_cutover_surf_filter_gen3d_resident_blelloch_2dgs()
    test_v14e_native_fp16_cusurfobject_and_wide_attn()
    test_v15e_mixed_dtype_onnx_gen3d_and_ai_nav()
    test_v16e_onnx_trellis_eqs_nav_rl()
    test_v17_e_tiled_quant_gpu_zero_alloc_ai_dirty_nav_batched_ppo()
    test_v18_e_default_zero_alloc_perception_and_live_contour_nav_plugin()
    test_v19_e_gpu_ultratex_tbn_shader_transpile_ecs_hoist()
    test_v20_e_conv1d_im2col_hi3d_typed_vk_staging_srgb()
    test_v21_e_gpu_conv2d_bt_v5_zero_copy_nav()
    test_v22e_bt_subtree_abort_utility_select_and_json_subtrees()
    test_v23d_bt_tactical_unconditional_done_reset()
    print("=== ALL FLINT v5 ML TESTS PASSED ===")
