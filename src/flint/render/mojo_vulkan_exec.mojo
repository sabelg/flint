"""Real Vulkan hardware SPIR-V module validation & compute parity runner (Pure Mojo 1.3).

Loads a real headless Vulkan device via `flint.platform.vulkan` (hardware NVIDIA/AMD/Intel ICD
with automatic Mesa Lavapipe fallback on Linux), validates emitted SPIR-V binaries directly
through `vkCreateShaderModule` and `vkCreateComputePipelines`, and dispatches real compute
workgroups with host-visible Uniform/Storage `VkBuffer`s to verify numerical GPU parity.
"""
from std.ffi import external_call
from std.math import log10
from std.sys.info import CompilationTarget
from flint.platform.amdgpu import GpuBuffer
from flint.platform.os import env_value
from flint.platform.vulkan import (
    ACCESS_COLOR_ATTACHMENT_WRITE,
    ACCESS_HOST_READ,
    ACCESS_SHADER_WRITE,
    ACCESS_TRANSFER_READ,
    ACCESS_TRANSFER_WRITE,
    BIND_POINT_COMPUTE,
    BIND_POINT_GRAPHICS,
    CULL_MODE_NONE,
    FORMAT_R8G8B8A8_UNORM,
    FRONT_FACE_CCW,
    IMAGE_USAGE_COLOR_ATTACHMENT,
    IMAGE_USAGE_TRANSFER_SRC,
    LAYOUT_COLOR_ATTACHMENT,
    LAYOUT_TRANSFER_SRC,
    LAYOUT_UNDEFINED,
    LOAD_OP_CLEAR,
    LOAD_OP_DONT_CARE,
    PIPELINE_COLOR_ATTACHMENT_OUTPUT,
    PIPELINE_COMPUTE,
    PIPELINE_HOST,
    PIPELINE_TRANSFER,
    SAMPLE_COUNT_1,
    STAGE_COMPUTE_SHADER,
    STAGE_FRAGMENT_SHADER,
    STAGE_VERTEX_SHADER,
    STORE_OP_DONT_CARE,
    STORE_OP_STORE,
    SUCCESS,
    TOPOLOGY_TRIANGLE_LIST,
    TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
    TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
    TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
    TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
    TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
    TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
    TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
    TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
    TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
    TYPE_SHADER_MODULE_CREATE_INFO,
    TYPE_WRITE_DESCRIPTOR_SET,
    WHOLE_SIZE,
    VulkanGpu,
    call1,
    call3,
    call4,
    call5,
    call6,
    call8,
    get32,
    get64,
    get_float,
    put32,
    put64,
    put_float,
)

# Vulkan classic render pass & framebuffer constants
comptime _VK_TYPE_FRAMEBUFFER_CREATE_INFO: UInt32 = 37
comptime _VK_TYPE_RENDER_PASS_CREATE_INFO: UInt32 = 38
comptime _VK_TYPE_RENDER_PASS_BEGIN_INFO: UInt32 = 43
comptime _VK_SUBPASS_EXTERNAL: UInt32 = 0xFFFFFFFF
comptime _VK_SUBPASS_CONTENTS_INLINE: Int = 0

# Vulkan descriptor & buffer usage constants
comptime _VK_DESCRIPTOR_TYPE_SAMPLER: UInt32 = 0
comptime _VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: UInt32 = 1
comptime _VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: UInt32 = 2
comptime _VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: UInt32 = 3
comptime _VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: UInt32 = 6
comptime _VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: UInt32 = 7
comptime _VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT: UInt32 = 0x10

# SPIR-V binary reflection constants
comptime _SPV_MAGIC: UInt32 = 0x07230203
comptime _SPV_OP_ENTRY_POINT: UInt32 = 15
comptime _SPV_OP_TYPE_IMAGE: UInt32 = 25
comptime _SPV_OP_TYPE_SAMPLER: UInt32 = 26
comptime _SPV_OP_TYPE_SAMPLED_IMAGE: UInt32 = 27
comptime _SPV_OP_TYPE_ARRAY: UInt32 = 28
comptime _SPV_OP_TYPE_RUNTIME_ARRAY: UInt32 = 29
comptime _SPV_OP_TYPE_STRUCT: UInt32 = 30
comptime _SPV_OP_TYPE_POINTER: UInt32 = 32
comptime _SPV_OP_VARIABLE: UInt32 = 59
comptime _SPV_OP_DECORATE: UInt32 = 71

comptime _SPV_DEC_BLOCK: UInt32 = 2
comptime _SPV_DEC_BUFFER_BLOCK: UInt32 = 3
comptime _SPV_DEC_BINDING: UInt32 = 33
comptime _SPV_DEC_DESCRIPTOR_SET: UInt32 = 34

comptime _SPV_SC_UNIFORM_CONSTANT: UInt32 = 0
comptime _SPV_SC_UNIFORM: UInt32 = 2
comptime _SPV_SC_PUSH_CONSTANT: UInt32 = 9
comptime _SPV_SC_STORAGE_BUFFER: UInt32 = 12

comptime _SPV_MODEL_VERTEX: UInt32 = 0
comptime _SPV_MODEL_FRAGMENT: UInt32 = 4
comptime _SPV_MODEL_GL_COMPUTE: UInt32 = 5


@fieldwise_init
struct VulkanSpvExecReport(Copyable, Movable):
    """Result of validating and/or executing a SPIR-V binary on a real Vulkan driver."""

    var vulkan_available: Bool
    var device_name: String
    var module_created: Bool
    var pipeline_created: Bool
    var dispatched: Bool
    var elements_checked: Int
    var max_abs_err: Float64
    var parity_ok: Bool
    var error: String

    def __init__(out self):
        self.vulkan_available = False
        self.device_name = String("")
        self.module_created = False
        self.pipeline_created = False
        self.dispatched = False
        self.elements_checked = 0
        self.max_abs_err = 0.0
        self.parity_ok = False
        self.error = String("")


@fieldwise_init
struct VulkanGraphicsExecReport(Copyable, Movable):
    """Result of executing a real offscreen Vulkan Graphics render pass + RGBA8 pixel readback."""

    var vulkan_available: Bool
    var device_name: String
    var pipeline_created: Bool
    var rendered: Bool
    var width: Int
    var height: Int
    var non_zero_pixels: Int
    var center_r: Float64
    var center_g: Float64
    var center_b: Float64
    var corner_r: Float64
    var corner_g: Float64
    var corner_b: Float64
    var pixels_rgba: List[UInt8]
    var parity_ok: Bool
    var error: String

    def __init__(out self):
        self.vulkan_available = False
        self.device_name = String("")
        self.pipeline_created = False
        self.rendered = False
        self.width = 0
        self.height = 0
        self.non_zero_pixels = 0
        self.center_r = 0.0
        self.center_g = 0.0
        self.center_b = 0.0
        self.corner_r = 0.0
        self.corner_g = 0.0
        self.corner_b = 0.0
        self.pixels_rgba = List[UInt8]()
        self.parity_ok = False
        self.error = String("")


@fieldwise_init
struct _SpvDescriptorBinding(Copyable, Movable):
    var desc_set: Int
    var binding: Int
    var vk_type: UInt32


struct _SpvModuleInfo(Copyable, Movable):
    var entry_models: List[UInt32]
    var entry_names: List[String]
    var bindings: List[_SpvDescriptorBinding]
    var has_push_constant: Bool

    def __init__(out self):
        self.entry_models = List[UInt32]()
        self.entry_names = List[String]()
        self.bindings = List[_SpvDescriptorBinding]()
        self.has_push_constant = False


def _decode_spv_string(words: List[UInt32], start_pos: Int, end_pos: Int) -> String:
    var out = List[UInt8]()
    var pos = start_pos
    while pos < end_pos:
        var w = words[pos]
        var b0 = UInt8(w & 0xFF)
        if b0 == 0:
            break
        out.append(b0)
        var b1 = UInt8((w >> 8) & 0xFF)
        if b1 == 0:
            break
        out.append(b1)
        var b2 = UInt8((w >> 16) & 0xFF)
        if b2 == 0:
            break
        out.append(b2)
        var b3 = UInt8((w >> 24) & 0xFF)
        if b3 == 0:
            break
        out.append(b3)
        pos += 1
    if len(out) == 0:
        return String("")
    return String(unsafe_from_utf8=out)


def _find_u32_idx(xs: List[UInt32], key: UInt32) -> Int:
    for i in range(len(xs)):
        if xs[i] == key:
            return i
    return -1


def _stage_to_spv_model(stage: String) -> Int:
    if stage == "vertex":
        return Int(_SPV_MODEL_VERTEX)
    if stage == "fragment":
        return Int(_SPV_MODEL_FRAGMENT)
    if stage == "compute":
        return Int(_SPV_MODEL_GL_COMPUTE)
    return -1


def _inspect_spirv_module(words: List[UInt32]) -> _SpvModuleInfo:
    """Reflects entry points and descriptor bindings directly from a SPIR-V word stream."""
    var info = _SpvModuleInfo()
    var n = len(words)
    if n < 5 or words[0] != _SPV_MAGIC:
        return info^

    var ptr_ids = List[UInt32]()
    var ptr_scs = List[UInt32]()
    var ptr_pointees = List[UInt32]()

    var arr_ids = List[UInt32]()
    var arr_elems = List[UInt32]()

    var img_ids = List[UInt32]()
    var img_sampled = List[UInt32]()
    var sampler_ids = List[UInt32]()
    var sampled_img_ids = List[UInt32]()
    var buffer_block_ids = List[UInt32]()

    var var_ids = List[UInt32]()
    var var_ptr_types = List[UInt32]()
    var var_scs = List[UInt32]()

    var dec_set_vars = List[UInt32]()
    var dec_set_vals = List[Int]()
    var dec_bind_vars = List[UInt32]()
    var dec_bind_vals = List[Int]()

    var pos = 5
    while pos < n:
        var hdr = words[pos]
        var wc = Int(hdr >> 16)
        var op = hdr & 0xFFFF
        if wc < 1 or pos + wc > n:
            break
        if op == _SPV_OP_ENTRY_POINT and wc >= 4:
            info.entry_models.append(words[pos + 1])
            info.entry_names.append(_decode_spv_string(words, pos + 3, pos + wc))
        elif op == _SPV_OP_TYPE_IMAGE and wc >= 8:
            img_ids.append(words[pos + 1])
            img_sampled.append(words[pos + 7])
        elif op == _SPV_OP_TYPE_SAMPLER and wc >= 2:
            sampler_ids.append(words[pos + 1])
        elif op == _SPV_OP_TYPE_SAMPLED_IMAGE and wc >= 3:
            sampled_img_ids.append(words[pos + 1])
        elif (op == _SPV_OP_TYPE_ARRAY or op == _SPV_OP_TYPE_RUNTIME_ARRAY) and wc >= 3:
            arr_ids.append(words[pos + 1])
            arr_elems.append(words[pos + 2])
        elif op == _SPV_OP_TYPE_POINTER and wc >= 4:
            ptr_ids.append(words[pos + 1])
            ptr_scs.append(words[pos + 2])
            ptr_pointees.append(words[pos + 3])
        elif op == _SPV_OP_VARIABLE and wc >= 4:
            var sc = words[pos + 3]
            if sc == _SPV_SC_PUSH_CONSTANT:
                info.has_push_constant = True
            elif sc == _SPV_SC_UNIFORM or sc == _SPV_SC_STORAGE_BUFFER or sc == _SPV_SC_UNIFORM_CONSTANT:
                var_ptr_types.append(words[pos + 1])
                var_ids.append(words[pos + 2])
                var_scs.append(sc)
        elif op == _SPV_OP_DECORATE and wc >= 3:
            var target = words[pos + 1]
            var dec = words[pos + 2]
            if dec == _SPV_DEC_BUFFER_BLOCK:
                buffer_block_ids.append(target)
            elif dec == _SPV_DEC_DESCRIPTOR_SET and wc >= 4:
                dec_set_vars.append(target)
                dec_set_vals.append(Int(words[pos + 3]))
            elif dec == _SPV_DEC_BINDING and wc >= 4:
                dec_bind_vars.append(target)
                dec_bind_vals.append(Int(words[pos + 3]))
        pos += wc

    for i in range(len(var_ids)):
        var vid = var_ids[i]
        var b_idx = _find_u32_idx(dec_bind_vars, vid)
        if b_idx < 0:
            continue
        var s_idx = _find_u32_idx(dec_set_vars, vid)
        var dset = dec_set_vals[s_idx] if s_idx >= 0 else 0
        var bind = dec_bind_vals[b_idx]
        var sc = var_scs[i]
        var p_idx = _find_u32_idx(ptr_ids, var_ptr_types[i])
        var pointee = ptr_pointees[p_idx] if p_idx >= 0 else UInt32(0)
        # Unwrap descriptor arrays if present
        var a_idx = _find_u32_idx(arr_ids, pointee)
        if a_idx >= 0:
            pointee = arr_elems[a_idx]

        var vk_ty = _VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
        if sc == _SPV_SC_STORAGE_BUFFER:
            vk_ty = _VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
        elif sc == _SPV_SC_UNIFORM:
            if _find_u32_idx(buffer_block_ids, pointee) >= 0:
                vk_ty = _VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
            else:
                vk_ty = _VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
        elif sc == _SPV_SC_UNIFORM_CONSTANT:
            if _find_u32_idx(sampled_img_ids, pointee) >= 0:
                vk_ty = _VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
            elif _find_u32_idx(sampler_ids, pointee) >= 0:
                vk_ty = _VK_DESCRIPTOR_TYPE_SAMPLER
            else:
                var im_idx = _find_u32_idx(img_ids, pointee)
                if im_idx >= 0 and img_sampled[im_idx] == 2:
                    vk_ty = _VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                else:
                    vk_ty = _VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE

        info.bindings.append(_SpvDescriptorBinding(dset, bind, vk_ty))

    # Insertion-sort bindings by (desc_set, binding)
    for i in range(1, len(info.bindings)):
        var key = info.bindings[i].copy()
        var j = i - 1
        while j >= 0 and (
            info.bindings[j].desc_set > key.desc_set
            or (info.bindings[j].desc_set == key.desc_set and info.bindings[j].binding > key.binding)
        ):
            info.bindings[j + 1] = info.bindings[j].copy()
            j -= 1
        info.bindings[j + 1] = key^

    return info^


def _resolve_entry_name(info: _SpvModuleInfo, stage: String, requested: String) -> String:
    var want_model = _stage_to_spv_model(stage)
    # 1. Exact match on both model and requested name
    for i in range(len(info.entry_names)):
        if info.entry_names[i] == requested and (want_model < 0 or Int(info.entry_models[i]) == want_model):
            return requested
    # 2. First entry point matching the requested stage model (e.g. "main" emitted by AaaSpirvModule)
    if want_model >= 0:
        for i in range(len(info.entry_names)):
            if Int(info.entry_models[i]) == want_model and info.entry_names[i].byte_length() > 0:
                return info.entry_names[i]
    # 3. Any entry point in module
    if len(info.entry_names) > 0 and info.entry_names[0].byte_length() > 0:
        return info.entry_names[0]
    return requested if requested.byte_length() > 0 else String("main")


def _set_env_var(name: String, value: String):
    comptime if CompilationTarget.is_linux() or CompilationTarget.is_macos():
        var k = name
        var v = value
        _ = external_call["setenv", Int32](k.as_c_string_span(), v.as_c_string_span(), Int32(1))
        _ = k.byte_length()
        _ = v.byte_length()


def _unset_env_var(name: String):
    comptime if CompilationTarget.is_linux() or CompilationTarget.is_macos():
        var k = name
        _ = external_call["unsetenv", Int32](k.as_c_string_span())
        _ = k.byte_length()


def _init_headless_vulkan(mut vk: VulkanGpu) -> Bool:
    """Initializes a real headless Vulkan device, falling back to Mesa Lavapipe on Linux if needed."""
    if vk.initialize(validate=False, need_discrete=False):
        return True

    comptime if CompilationTarget.is_linux():
        # Fallback 1: ask the system Vulkan loader to pick Mesa Lavapipe (CPU ICD)
        var prev_lvp = env_value("FLINT_VULKAN_LLVMPIPE")
        _set_env_var("FLINT_VULKAN_LLVMPIPE", "1")
        var ok_lvp = vk.initialize(validate=False, need_discrete=False)
        if prev_lvp.byte_length() > 0:
            _set_env_var("FLINT_VULKAN_LLVMPIPE", prev_lvp)
        else:
            _unset_env_var("FLINT_VULKAN_LLVMPIPE")
        if ok_lvp:
            return True

        # Fallback 2: directly open Mesa Lavapipe ICD library if libvulkan.so.1 failed
        var prev_lib = env_value("FLINT_VULKAN_LIBRARY")
        var lvp_candidates = List[String]()
        lvp_candidates.append(String("libvulkan_lvp.so"))
        lvp_candidates.append(String("/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so"))
        lvp_candidates.append(String("/usr/lib/aarch64-linux-gnu/libvulkan_lvp.so"))
        lvp_candidates.append(String("/usr/lib64/libvulkan_lvp.so"))
        var ok_direct = False
        for i in range(len(lvp_candidates)):
            _set_env_var("FLINT_VULKAN_LIBRARY", lvp_candidates[i])
            if vk.initialize(validate=False, need_discrete=False):
                ok_direct = True
                break
        if prev_lib.byte_length() > 0:
            _set_env_var("FLINT_VULKAN_LIBRARY", prev_lib)
        else:
            _unset_env_var("FLINT_VULKAN_LIBRARY")
        if ok_direct:
            return True

    return False


def _create_shader_module_raw(mut vk: VulkanGpu, words: List[UInt32]) -> Tuple[Int, Int32]:
    vk.rewind()
    var info = vk.scratch(40)
    put32(info, TYPE_SHADER_MODULE_CREATE_INFO)
    put64(info + 24, len(words) * 4)
    put64(info + 32, Int(words.unsafe_ptr()))
    var slot = vk.scratch(8)
    var rc = call4(vk.device_call("vkCreateShaderModule"), vk.device, info, 0, slot)
    _ = len(words)
    var mod = get64(slot) if rc == SUCCESS else 0
    return (mod, rc)


def _create_layouts_for_bindings(
    mut vk: VulkanGpu,
    bindings: List[_SpvDescriptorBinding],
    has_push_constant: Bool,
    stage_flags: UInt32,
) -> Tuple[List[Int], Int, Int32]:
    """Creates matching `VkDescriptorSetLayout`s (one per set `0..max_set`) and `VkPipelineLayout`."""
    var dsls = List[Int]()
    var max_set = -1
    for i in range(len(bindings)):
        if bindings[i].desc_set > max_set:
            max_set = bindings[i].desc_set

    var fn_create_dsl = vk.device_call("vkCreateDescriptorSetLayout")
    var fn_destroy_dsl = vk.device_call("vkDestroyDescriptorSetLayout")
    var fn_create_pl = vk.device_call("vkCreatePipelineLayout")

    for s in range(max_set + 1):
        var count = 0
        for i in range(len(bindings)):
            if bindings[i].desc_set == s:
                count += 1
        vk.rewind()
        var table = vk.scratch(max(1, count) * 24)
        var k = 0
        for i in range(len(bindings)):
            if bindings[i].desc_set == s:
                var e = table + k * 24
                put32(e, UInt32(bindings[i].binding))
                put32(e + 4, bindings[i].vk_type)
                put32(e + 8, 1)
                put32(e + 12, stage_flags)
                k += 1
        var dsl_info = vk.scratch(32)
        put32(dsl_info, TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO)
        put32(dsl_info + 20, UInt32(count))
        put64(dsl_info + 24, table if count > 0 else 0)
        var slot = vk.scratch(8)
        var rc = call4(fn_create_dsl, vk.device, dsl_info, 0, slot)
        if rc != SUCCESS:
            for d in dsls:
                _ = call3(fn_destroy_dsl, vk.device, d, 0)
            return (List[Int](), 0, rc)
        dsls.append(get64(slot))

    vk.rewind()
    var n_sets = len(dsls)
    var sets_arr = vk.scratch(max(1, n_sets) * 8)
    for i in range(n_sets):
        put64(sets_arr + i * 8, dsls[i])
    var push_range = vk.scratch(12)
    if has_push_constant:
        put32(push_range, stage_flags)
        put32(push_range + 4, 0)
        put32(push_range + 8, 128)
    var pl_info = vk.scratch(48)
    put32(pl_info, TYPE_PIPELINE_LAYOUT_CREATE_INFO)
    put32(pl_info + 20, UInt32(n_sets))
    put64(pl_info + 24, sets_arr if n_sets > 0 else 0)
    put32(pl_info + 32, UInt32(1) if has_push_constant else UInt32(0))
    put64(pl_info + 40, push_range if has_push_constant else 0)
    var slot = vk.scratch(8)
    var rc_pl = call4(fn_create_pl, vk.device, pl_info, 0, slot)
    if rc_pl != SUCCESS:
        for d in dsls:
            _ = call3(fn_destroy_dsl, vk.device, d, 0)
        return (List[Int](), 0, rc_pl)
    return (dsls^, get64(slot), SUCCESS)


def _create_compute_layouts_for_bindings(
    mut vk: VulkanGpu,
    bindings: List[_SpvDescriptorBinding],
    has_push_constant: Bool,
) -> Tuple[List[Int], Int, Int32]:
    return _create_layouts_for_bindings(vk, bindings, has_push_constant, STAGE_COMPUTE_SHADER)


def _create_render_pass_rgba8(mut vk: VulkanGpu) -> Tuple[Int, Int32]:
    """Creates a single-color-attachment `VK_FORMAT_R8G8B8A8_UNORM` offscreen `VkRenderPass`."""
    vk.rewind()
    var att = vk.scratch(36)
    put32(att + 0, 0)
    put32(att + 4, FORMAT_R8G8B8A8_UNORM)
    put32(att + 8, SAMPLE_COUNT_1)
    put32(att + 12, LOAD_OP_CLEAR)
    put32(att + 16, STORE_OP_STORE)
    put32(att + 20, LOAD_OP_DONT_CARE)
    put32(att + 24, STORE_OP_DONT_CARE)
    put32(att + 28, LAYOUT_UNDEFINED)
    put32(att + 32, LAYOUT_TRANSFER_SRC)

    var att_ref = vk.scratch(8)
    put32(att_ref + 0, 0)
    put32(att_ref + 4, LAYOUT_COLOR_ATTACHMENT)

    var subpass = vk.scratch(72)
    put32(subpass + 4, UInt32(BIND_POINT_GRAPHICS))
    put32(subpass + 24, 1)
    put64(subpass + 32, att_ref)

    var deps = vk.scratch(56)
    # EXTERNAL -> subpass 0
    put32(deps + 0, _VK_SUBPASS_EXTERNAL)
    put32(deps + 4, 0)
    put32(deps + 8, UInt32(PIPELINE_COLOR_ATTACHMENT_OUTPUT))
    put32(deps + 12, UInt32(PIPELINE_COLOR_ATTACHMENT_OUTPUT))
    put32(deps + 16, 0)
    put32(deps + 20, ACCESS_COLOR_ATTACHMENT_WRITE)
    put32(deps + 24, 0)
    # subpass 0 -> EXTERNAL (transfer read)
    put32(deps + 28 + 0, 0)
    put32(deps + 28 + 4, _VK_SUBPASS_EXTERNAL)
    put32(deps + 28 + 8, UInt32(PIPELINE_COLOR_ATTACHMENT_OUTPUT))
    put32(deps + 28 + 12, UInt32(PIPELINE_TRANSFER))
    put32(deps + 28 + 16, ACCESS_COLOR_ATTACHMENT_WRITE)
    put32(deps + 28 + 20, ACCESS_TRANSFER_READ)
    put32(deps + 28 + 24, 0)

    var rp_info = vk.scratch(64)
    put32(rp_info + 0, _VK_TYPE_RENDER_PASS_CREATE_INFO)
    put32(rp_info + 20, 1)
    put64(rp_info + 24, att)
    put32(rp_info + 32, 1)
    put64(rp_info + 40, subpass)
    put32(rp_info + 48, 2)
    put64(rp_info + 56, deps)

    var slot = vk.scratch(8)
    var rc = call4(vk.device_call("vkCreateRenderPass"), vk.device, rp_info, 0, slot)
    var rp = get64(slot) if rc == SUCCESS else 0
    return (rp, rc)


def _create_framebuffer_2d(
    mut vk: VulkanGpu, render_pass: Int, image_view: Int, width: Int, height: Int
) -> Tuple[Int, Int32]:
    """Creates a 2D single-attachment `VkFramebuffer` for offscreen rendering."""
    vk.rewind()
    var att_ptr = vk.scratch(8)
    put64(att_ptr, image_view)
    var fb_info = vk.scratch(64)
    put32(fb_info + 0, _VK_TYPE_FRAMEBUFFER_CREATE_INFO)
    put64(fb_info + 24, render_pass)
    put32(fb_info + 32, 1)
    put64(fb_info + 40, att_ptr)
    put32(fb_info + 48, UInt32(width))
    put32(fb_info + 52, UInt32(height))
    put32(fb_info + 56, 1)
    var slot = vk.scratch(8)
    var rc = call4(vk.device_call("vkCreateFramebuffer"), vk.device, fb_info, 0, slot)
    var fb = get64(slot) if rc == SUCCESS else 0
    return (fb, rc)


def _create_graphics_pipeline_raw(
    mut vk: VulkanGpu,
    vert_module: Int,
    vert_entry: String,
    frag_module: Int,
    frag_entry: String,
    pipeline_layout: Int,
    render_pass: Int,
    width: Int,
    height: Int,
) -> Tuple[Int, Int32]:
    """Creates a vertex-less fullscreen-triangle `VkGraphicsPipeline` bound to `render_pass`."""
    vk.rewind()
    var v_name = vk.text(vert_entry)
    var f_name = vk.text(frag_entry)

    var stages = vk.scratch(96)
    put32(stages + 0, TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
    put32(stages + 20, STAGE_VERTEX_SHADER)
    put64(stages + 24, vert_module)
    put64(stages + 32, v_name)
    put32(stages + 48 + 0, TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
    put32(stages + 48 + 20, STAGE_FRAGMENT_SHADER)
    put64(stages + 48 + 24, frag_module)
    put64(stages + 48 + 32, f_name)

    var vi = vk.scratch(48)
    put32(vi + 0, TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO)

    var ia = vk.scratch(32)
    put32(ia + 0, TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO)
    put32(ia + 20, TOPOLOGY_TRIANGLE_LIST)

    var viewport = vk.scratch(24)
    put_float(viewport + 0, Float32(0.0))
    put_float(viewport + 4, Float32(0.0))
    put_float(viewport + 8, Float32(width))
    put_float(viewport + 12, Float32(height))
    put_float(viewport + 16, Float32(0.0))
    put_float(viewport + 20, Float32(1.0))

    var scissor = vk.scratch(16)
    put32(scissor + 0, 0)
    put32(scissor + 4, 0)
    put32(scissor + 8, UInt32(width))
    put32(scissor + 12, UInt32(height))

    var vp = vk.scratch(48)
    put32(vp + 0, TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO)
    put32(vp + 20, 1)
    put64(vp + 24, viewport)
    put32(vp + 32, 1)
    put64(vp + 40, scissor)

    var rs = vk.scratch(64)
    put32(rs + 0, TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO)
    put32(rs + 28, 0)  # VK_POLYGON_MODE_FILL
    put32(rs + 32, CULL_MODE_NONE)
    put32(rs + 36, FRONT_FACE_CCW)
    put_float(rs + 56, Float32(1.0))

    var ms = vk.scratch(48)
    put32(ms + 0, TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO)
    put32(ms + 20, SAMPLE_COUNT_1)

    var cb_att = vk.scratch(32)
    put32(cb_att + 0, 0)  # blendEnable = VK_FALSE
    put32(cb_att + 28, 0xF)  # RGBA write mask

    var cb = vk.scratch(56)
    put32(cb + 0, TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO)
    put32(cb + 28, 1)
    put64(cb + 32, cb_att)

    var gp = vk.scratch(144)
    put32(gp + 0, TYPE_GRAPHICS_PIPELINE_CREATE_INFO)
    put32(gp + 20, 2)  # stageCount
    put64(gp + 24, stages)
    put64(gp + 32, vi)
    put64(gp + 40, ia)
    put64(gp + 48, 0)  # pTessellationState
    put64(gp + 56, vp)
    put64(gp + 64, rs)
    put64(gp + 72, ms)
    put64(gp + 80, 0)  # pDepthStencilState
    put64(gp + 88, cb)
    put64(gp + 96, 0)  # pDynamicState
    put64(gp + 104, pipeline_layout)
    put64(gp + 112, render_pass)
    put32(gp + 120, 0)  # subpass
    put64(gp + 128, 0)  # basePipelineHandle
    put32(gp + 136, 0xFFFFFFFF)  # basePipelineIndex = -1

    var slot = vk.scratch(8)
    var rc = call6(vk.device_call("vkCreateGraphicsPipelines"), vk.device, vk.pipeline_cache, 1, gp, 0, slot)
    var pipe = get64(slot) if rc == SUCCESS else 0
    return (pipe, rc)


def _create_compute_pipeline_raw(
    mut vk: VulkanGpu, module: Int, pipeline_layout: Int, entry_name: String
) -> Tuple[Int, Int32]:
    vk.rewind()
    var info = vk.scratch(96)
    put32(info, TYPE_COMPUTE_PIPELINE_CREATE_INFO)
    put32(info + 24, TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
    put32(info + 44, STAGE_COMPUTE_SHADER)
    put64(info + 48, module)
    put64(info + 56, vk.text(entry_name))
    put64(info + 72, pipeline_layout)
    put32(info + 88, 0xFFFFFFFF)
    var slot = vk.scratch(8)
    var rc = call6(vk.device_call("vkCreateComputePipelines"), vk.device, vk.pipeline_cache, 1, info, 0, slot)
    var pipe = get64(slot) if rc == SUCCESS else 0
    return (pipe, rc)


def _zero_buffer_memory(cpu_addr: Int, byte_count: Int):
    if cpu_addr == 0 or byte_count <= 0:
        return
    var n_words = byte_count // 4
    for i in range(n_words):
        put32(cpu_addr + i * 4, 0)


def _write_f32_to_buffer(cpu_addr: Int, data: List[Float32]):
    if cpu_addr == 0:
        return
    for i in range(len(data)):
        put_float(cpu_addr + i * 4, data[i])


def verify_spirv_module_on_vulkan(
    words: List[UInt32], stage: String = "compute", entry_name: String = "cs_main"
) -> VulkanSpvExecReport:
    """Validates a SPIR-V binary via real `vkCreateShaderModule` (and `vkCreateComputePipelines` for compute)."""
    var rep = VulkanSpvExecReport()
    if len(words) < 5 or words[0] != _SPV_MAGIC:
        rep.error = String("invalid SPIR-V header or empty module")
        return rep^

    var vk = VulkanGpu()
    if not _init_headless_vulkan(vk):
        rep.error = String("Vulkan unavailable: ") + vk.error
        vk.close()
        return rep^

    rep.vulkan_available = True
    rep.device_name = vk.device_name

    var mod_res = _create_shader_module_raw(vk, words)
    var module = mod_res[0]
    var rc_mod = mod_res[1]
    if rc_mod != SUCCESS or module == 0:
        rep.error = String("vkCreateShaderModule failed with VkResult=") + String(rc_mod)
        vk.close()
        return rep^
    rep.module_created = True

    if stage == "compute":
        var spv_info = _inspect_spirv_module(words)
        var resolved_entry = _resolve_entry_name(spv_info, stage, entry_name)
        var lay_res = _create_compute_layouts_for_bindings(vk, spv_info.bindings, spv_info.has_push_constant)
        var dsls = lay_res[0].copy()
        var pl = lay_res[1]
        var rc_lay = lay_res[2]
        if rc_lay != SUCCESS or pl == 0:
            rep.error = String("descriptor/pipeline layout creation failed with VkResult=") + String(rc_lay)
            _ = call3(vk.device_call("vkDestroyShaderModule"), vk.device, module, 0)
            vk.close()
            return rep^

        var pipe_res = _create_compute_pipeline_raw(vk, module, pl, resolved_entry)
        var pipeline = pipe_res[0]
        var rc_pipe = pipe_res[1]
        if rc_pipe == SUCCESS and pipeline != 0:
            rep.pipeline_created = True
            rep.parity_ok = True
            _ = call3(vk.device_call("vkDestroyPipeline"), vk.device, pipeline, 0)
        else:
            rep.error = (
                String("vkCreateComputePipelines(entry=")
                + resolved_entry
                + ") failed with VkResult="
                + String(rc_pipe)
            )
            rep.parity_ok = False

        _ = call3(vk.device_call("vkDestroyPipelineLayout"), vk.device, pl, 0)
        var fn_destroy_dsl = vk.device_call("vkDestroyDescriptorSetLayout")
        for d in dsls:
            _ = call3(fn_destroy_dsl, vk.device, d, 0)
    else:
        rep.parity_ok = True

    _ = call3(vk.device_call("vkDestroyShaderModule"), vk.device, module, 0)
    vk.close()
    return rep^


def run_vulkan_compute_spv_and_verify(
    words: List[UInt32],
    input_data: List[Float32],
    expected_out: List[Float32],
    entry_name: String = "cs_main",
    uniform_words: List[Float32] = List[Float32](),
    workgroups_x: Int = 1,
) -> VulkanSpvExecReport:
    """Executes a compute SPIR-V binary on real Vulkan hardware/Lavapipe and verifies Float32 output parity."""
    var rep = VulkanSpvExecReport()
    if len(words) < 5 or words[0] != _SPV_MAGIC:
        rep.error = String("invalid SPIR-V header or empty module")
        return rep^

    var vk = VulkanGpu()
    if not _init_headless_vulkan(vk):
        rep.error = String("Vulkan unavailable: ") + vk.error
        vk.close()
        return rep^

    rep.vulkan_available = True
    rep.device_name = vk.device_name

    if not vk.allocate_command_buffers(1):
        rep.error = String("vkAllocateCommandBuffers failed: ") + vk.error
        vk.close()
        return rep^

    var mod_res = _create_shader_module_raw(vk, words)
    var module = mod_res[0]
    var rc_mod = mod_res[1]
    if rc_mod != SUCCESS or module == 0:
        rep.error = String("vkCreateShaderModule failed with VkResult=") + String(rc_mod)
        vk.close()
        return rep^
    rep.module_created = True

    var spv_info = _inspect_spirv_module(words)
    var resolved_entry = _resolve_entry_name(spv_info, "compute", entry_name)

    # Build binding list: use reflected set-0 bindings if present, else construct standard compute layout
    var bindings = List[_SpvDescriptorBinding]()
    for i in range(len(spv_info.bindings)):
        if spv_info.bindings[i].desc_set == 0:
            bindings.append(spv_info.bindings[i].copy())
    if len(bindings) == 0:
        if len(uniform_words) > 0:
            bindings.append(_SpvDescriptorBinding(0, 0, _VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER))
            bindings.append(_SpvDescriptorBinding(0, 1, _VK_DESCRIPTOR_TYPE_STORAGE_BUFFER))
            if len(expected_out) > 0 and len(input_data) > 0:
                bindings.append(_SpvDescriptorBinding(0, 2, _VK_DESCRIPTOR_TYPE_STORAGE_BUFFER))
        else:
            bindings.append(_SpvDescriptorBinding(0, 0, _VK_DESCRIPTOR_TYPE_STORAGE_BUFFER))
            if len(expected_out) > 0 and len(input_data) > 0:
                bindings.append(_SpvDescriptorBinding(0, 1, _VK_DESCRIPTOR_TYPE_STORAGE_BUFFER))

    var lay_res = _create_compute_layouts_for_bindings(vk, bindings, spv_info.has_push_constant)
    var dsls = lay_res[0].copy()
    var pl = lay_res[1]
    var rc_lay = lay_res[2]
    if rc_lay != SUCCESS or pl == 0:
        rep.error = String("descriptor/pipeline layout creation failed with VkResult=") + String(rc_lay)
        _ = call3(vk.device_call("vkDestroyShaderModule"), vk.device, module, 0)
        vk.close()
        return rep^

    var pipe_res = _create_compute_pipeline_raw(vk, module, pl, resolved_entry)
    var pipeline = pipe_res[0]
    var rc_pipe = pipe_res[1]
    if rc_pipe != SUCCESS or pipeline == 0:
        rep.error = (
            String("vkCreateComputePipelines(entry=")
            + resolved_entry
            + ") failed with VkResult="
            + String(rc_pipe)
        )
        _ = call3(vk.device_call("vkDestroyPipelineLayout"), vk.device, pl, 0)
        for d in dsls:
            _ = call3(vk.device_call("vkDestroyDescriptorSetLayout"), vk.device, d, 0)
        _ = call3(vk.device_call("vkDestroyShaderModule"), vk.device, module, 0)
        vk.close()
        return rep^
    rep.pipeline_created = True

    # Identify Uniform vs Storage bindings and allocate host-visible coherent VkBuffers
    var n_ubo = 0
    var n_ssbo = 0
    var ssbo_slot_indices = List[Int]()
    for i in range(len(bindings)):
        if bindings[i].vk_type == _VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            n_ubo += 1
        elif bindings[i].vk_type == _VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            n_ssbo += 1
            ssbo_slot_indices.append(i)

    var out_buf_index = -1
    var in_buf_index = -1
    if len(ssbo_slot_indices) == 1:
        in_buf_index = ssbo_slot_indices[0]
        out_buf_index = ssbo_slot_indices[0]
    elif len(ssbo_slot_indices) >= 2:
        in_buf_index = ssbo_slot_indices[0]
        out_buf_index = ssbo_slot_indices[len(ssbo_slot_indices) - 1]

    var buffers = List[GpuBuffer]()
    var alloc_ok = True
    var ubo_min_bytes = max(4096, len(uniform_words) * 4)
    var in_min_bytes = max(4096, max(len(input_data), len(expected_out)) * 4)
    var out_min_bytes = max(4096, len(expected_out) * 4)

    for i in range(len(bindings)):
        var bty = bindings[i].vk_type
        var req_bytes = 4096
        if bty == _VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            req_bytes = ubo_min_bytes
        elif i == in_buf_index and i == out_buf_index:
            req_bytes = in_min_bytes
        elif i == in_buf_index:
            req_bytes = max(4096, len(input_data) * 4)
        elif i == out_buf_index:
            req_bytes = out_min_bytes

        var buf = vk.create_buffer_bda(
            req_bytes,
            extra_usage=_VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            host_visible=True,
            cpu_reads=True,
        )
        if buf.vk_buffer == 0 or buf.cpu_address == 0:
            alloc_ok = False
            rep.error = String("failed to allocate host-visible VkBuffer for binding ") + String(bindings[i].binding)
            buffers.append(buf^)
            break

        _zero_buffer_memory(buf.cpu_address, buf.size)
        if bty == _VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER and len(uniform_words) > 0:
            _write_f32_to_buffer(buf.cpu_address, uniform_words)
        elif i == in_buf_index and len(input_data) > 0:
            _write_f32_to_buffer(buf.cpu_address, input_data)
        buffers.append(buf^)

    var desc_pool = 0
    var desc_set = 0
    if alloc_ok and len(dsls) > 0 and len(bindings) > 0:
        vk.rewind()
        var pool_types = (1 if n_ubo > 0 else 0) + (1 if n_ssbo > 0 else 0)
        var sizes = vk.scratch(max(1, pool_types) * 8)
        var p_off = 0
        if n_ubo > 0:
            put32(sizes + p_off, _VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
            put32(sizes + p_off + 4, UInt32(n_ubo))
            p_off += 8
        if n_ssbo > 0:
            put32(sizes + p_off, _VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            put32(sizes + p_off + 4, UInt32(n_ssbo))
            p_off += 8
        var pool_info = vk.scratch(40)
        put32(pool_info, TYPE_DESCRIPTOR_POOL_CREATE_INFO)
        put32(pool_info + 20, 1)
        put32(pool_info + 24, UInt32(max(1, pool_types)))
        put64(pool_info + 32, sizes)
        var slot = vk.scratch(8)
        var rc_pool = call4(vk.device_call("vkCreateDescriptorPool"), vk.device, pool_info, 0, slot)
        if rc_pool != SUCCESS:
            alloc_ok = False
            rep.error = String("vkCreateDescriptorPool failed with VkResult=") + String(rc_pool)
        else:
            desc_pool = get64(slot)
            var set_layouts = vk.scratch(8)
            put64(set_layouts, dsls[0])
            var alloc_info = vk.scratch(40)
            put32(alloc_info, TYPE_DESCRIPTOR_SET_ALLOCATE_INFO)
            put64(alloc_info + 16, desc_pool)
            put32(alloc_info + 24, 1)
            put64(alloc_info + 32, set_layouts)
            var rc_alloc = call3(vk.device_call("vkAllocateDescriptorSets"), vk.device, alloc_info, slot)
            if rc_alloc != SUCCESS:
                alloc_ok = False
                rep.error = String("vkAllocateDescriptorSets failed with VkResult=") + String(rc_alloc)
            else:
                desc_set = get64(slot)

    # Bind buffers to descriptor set via vkUpdateDescriptorSets
    if alloc_ok and desc_set != 0:
        for i in range(len(bindings)):
            vk.rewind()
            var buf_info = vk.scratch(24)
            put64(buf_info, buffers[i].vk_buffer)
            put64(buf_info + 8, 0)
            var desc_range = (
                min(buffers[i].size, 65536)
                if bindings[i].vk_type == _VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                else WHOLE_SIZE
            )
            put64(buf_info + 16, desc_range)
            var write = vk.scratch(64)
            put32(write, TYPE_WRITE_DESCRIPTOR_SET)
            put64(write + 16, desc_set)
            put32(write + 24, UInt32(bindings[i].binding))
            put32(write + 32, 1)
            put32(write + 36, bindings[i].vk_type)
            put64(write + 48, buf_info)
            _ = call5(vk.fn_update_descriptors, vk.device, 1, write, 0, 0)

    # Record vkCmdBindPipeline + vkCmdBindDescriptorSets + vkCmdDispatch + host read barrier
    if alloc_ok:
        var wg_x = workgroups_x if workgroups_x > 0 else 1
        if not vk.begin_commands(0):
            rep.error = String("vkBeginCommandBuffer failed: ") + vk.error
        else:
            var cb = vk.command_buffers[0]
            _ = call3(vk.fn_bind_pipeline, cb, BIND_POINT_COMPUTE, pipeline)
            if desc_set != 0:
                vk.rewind()
                var sets_ptr = vk.scratch(8)
                put64(sets_ptr, desc_set)
                _ = call8(vk.fn_bind_descriptor_sets, cb, BIND_POINT_COMPUTE, pl, 0, 1, sets_ptr, 0, 0)
            _ = call4(vk.fn_dispatch, cb, wg_x, 1, 1)
            vk.barrier(0, PIPELINE_COMPUTE, ACCESS_SHADER_WRITE, PIPELINE_HOST, ACCESS_HOST_READ)

            var fence = vk.submit(0)
            if fence == 0:
                rep.error = String("vkQueueSubmit failed: ") + vk.error
            else:
                var wait_ok = vk.wait(fence)
                var rc_qidle = call1(vk.device_call("vkQueueWaitIdle"), vk.queue)
                if not wait_ok or rc_qidle != SUCCESS:
                    rep.error = String("vkQueueWaitIdle failed with VkResult=") + String(rc_qidle)
                else:
                    rep.dispatched = True
                    var n_check = len(expected_out)
                    rep.elements_checked = n_check
                    if n_check == 0:
                        rep.max_abs_err = 0.0
                        rep.parity_ok = True
                    elif out_buf_index < 0 or out_buf_index >= len(buffers):
                        rep.error = String("no output storage buffer available for readback")
                        rep.parity_ok = False
                    else:
                        var out_addr = buffers[out_buf_index].cpu_address
                        var max_err: Float64 = 0.0
                        var saw_nan = False
                        for i in range(n_check):
                            var got = Float64(get_float(out_addr + i * 4))
                            var exp_v = Float64(expected_out[i])
                            if got != got:
                                saw_nan = True
                                max_err = 1e30
                                break
                            var diff = got - exp_v
                            if diff < 0.0:
                                diff = -diff
                            if diff > max_err:
                                max_err = diff
                        rep.max_abs_err = max_err
                        rep.parity_ok = (not saw_nan) and (max_err < 1e-4)

    # Clean teardown in strict Vulkan destruction order
    vk.wait_idle()
    _ = call3(vk.device_call("vkDestroyPipeline"), vk.device, pipeline, 0)
    _ = call3(vk.device_call("vkDestroyShaderModule"), vk.device, module, 0)
    if desc_pool != 0:
        _ = call3(vk.device_call("vkDestroyDescriptorPool"), vk.device, desc_pool, 0)
    _ = call3(vk.device_call("vkDestroyPipelineLayout"), vk.device, pl, 0)
    var fn_destroy_dsl = vk.device_call("vkDestroyDescriptorSetLayout")
    for d in dsls:
        _ = call3(fn_destroy_dsl, vk.device, d, 0)
    for i in range(len(buffers)):
        vk.destroy_buffer(buffers[i])
    buffers.clear()
    vk.close()
    return rep^


def _has_binding_in_list(xs: List[_SpvDescriptorBinding], desc_set: Int, binding: Int) -> Bool:
    for i in range(len(xs)):
        if xs[i].desc_set == desc_set and xs[i].binding == binding:
            return True
    return False


def run_vulkan_graphics_spv_and_verify(
    vert_words: List[UInt32],
    frag_words: List[UInt32],
    uniform_words: List[Float32],
    width: Int = 64,
    height: Int = 64,
) -> VulkanGraphicsExecReport:
    """Executes vertex + fragment SPIR-V into a real offscreen `R8G8B8A8_UNORM` framebuffer and reads back RGBA8 pixels."""
    var rep = VulkanGraphicsExecReport()
    var w = width if width > 0 else 64
    var h = height if height > 0 else 64
    rep.width = w
    rep.height = h

    if len(vert_words) < 5 or vert_words[0] != _SPV_MAGIC:
        rep.error = String("invalid vertex SPIR-V header or empty module")
        return rep^
    if len(frag_words) < 5 or frag_words[0] != _SPV_MAGIC:
        rep.error = String("invalid fragment SPIR-V header or empty module")
        return rep^

    var vk = VulkanGpu()
    if not _init_headless_vulkan(vk):
        rep.error = String("Vulkan unavailable: ") + vk.error
        vk.close()
        return rep^

    rep.vulkan_available = True
    rep.device_name = vk.device_name

    if not vk.allocate_command_buffers(1):
        rep.error = String("vkAllocateCommandBuffers failed: ") + vk.error
        vk.close()
        return rep^

    var v_mod_res = _create_shader_module_raw(vk, vert_words)
    var vert_mod = v_mod_res[0]
    var rc_vm = v_mod_res[1]
    if rc_vm != SUCCESS or vert_mod == 0:
        rep.error = String("vkCreateShaderModule(vert) failed with VkResult=") + String(rc_vm)
        vk.close()
        return rep^

    var f_mod_res = _create_shader_module_raw(vk, frag_words)
    var frag_mod = f_mod_res[0]
    var rc_fm = f_mod_res[1]
    if rc_fm != SUCCESS or frag_mod == 0:
        rep.error = String("vkCreateShaderModule(frag) failed with VkResult=") + String(rc_fm)
        _ = call3(vk.device_call("vkDestroyShaderModule"), vk.device, vert_mod, 0)
        vk.close()
        return rep^

    var v_info = _inspect_spirv_module(vert_words)
    var f_info = _inspect_spirv_module(frag_words)
    var vert_entry = _resolve_entry_name(v_info, "vertex", "vs_main")
    var frag_entry = _resolve_entry_name(f_info, "fragment", "fs_main")

    # Collect set-0 bindings across vertex & fragment stages, always guaranteeing set 0 binding 0 UBO
    var bindings = List[_SpvDescriptorBinding]()
    bindings.append(_SpvDescriptorBinding(0, 0, _VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER))
    for i in range(len(v_info.bindings)):
        var b = v_info.bindings[i].copy()
        if b.desc_set == 0 and not _has_binding_in_list(bindings, 0, b.binding):
            bindings.append(b^)
    for i in range(len(f_info.bindings)):
        var b = f_info.bindings[i].copy()
        if b.desc_set == 0 and not _has_binding_in_list(bindings, 0, b.binding):
            bindings.append(b^)

    var color_img = vk.create_image_2d(
        w,
        h,
        FORMAT_R8G8B8A8_UNORM,
        IMAGE_USAGE_COLOR_ATTACHMENT | IMAGE_USAGE_TRANSFER_SRC,
    )
    var render_pass = 0
    var framebuffer = 0
    var dsls = List[Int]()
    var pl = 0
    var pipeline = 0
    var desc_pool = 0
    var desc_set = 0
    var buffers = List[GpuBuffer]()
    var staging_buf = GpuBuffer()
    var ok = True

    if color_img.image == 0 or color_img.view == 0:
        ok = False
        rep.error = String("failed to allocate offscreen RGBA8 VkImage/VkImageView: ") + vk.error

    if ok:
        var rp_res = _create_render_pass_rgba8(vk)
        render_pass = rp_res[0]
        if rp_res[1] != SUCCESS or render_pass == 0:
            ok = False
            rep.error = String("vkCreateRenderPass failed with VkResult=") + String(rp_res[1])

    if ok:
        var fb_res = _create_framebuffer_2d(vk, render_pass, color_img.view, w, h)
        framebuffer = fb_res[0]
        if fb_res[1] != SUCCESS or framebuffer == 0:
            ok = False
            rep.error = String("vkCreateFramebuffer failed with VkResult=") + String(fb_res[1])

    if ok:
        var stage_flags = STAGE_VERTEX_SHADER | STAGE_FRAGMENT_SHADER
        var has_push = v_info.has_push_constant or f_info.has_push_constant
        var lay_res = _create_layouts_for_bindings(vk, bindings, has_push, stage_flags)
        dsls = lay_res[0].copy()
        pl = lay_res[1]
        if lay_res[2] != SUCCESS or pl == 0:
            ok = False
            rep.error = String("graphics descriptor/pipeline layout failed with VkResult=") + String(lay_res[2])

    if ok:
        var pipe_res = _create_graphics_pipeline_raw(
            vk, vert_mod, vert_entry, frag_mod, frag_entry, pl, render_pass, w, h
        )
        pipeline = pipe_res[0]
        if pipe_res[1] != SUCCESS or pipeline == 0:
            ok = False
            rep.error = (
                String("vkCreateGraphicsPipelines(vs=")
                + vert_entry
                + ", fs="
                + frag_entry
                + ") failed with VkResult="
                + String(pipe_res[1])
            )
        else:
            rep.pipeline_created = True

    # Allocate host-visible uniform/storage buffers + pixel readback staging buffer
    var n_ubo = 0
    var n_ssbo = 0
    if ok:
        var ubo_min_bytes = max(4096, len(uniform_words) * 4)
        for i in range(len(bindings)):
            var bty = bindings[i].vk_type
            if bty == _VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
                n_ubo += 1
            elif bty == _VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
                n_ssbo += 1
            var req_bytes = ubo_min_bytes if bty == _VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER else 4096
            var buf = vk.create_buffer_bda(
                req_bytes,
                extra_usage=_VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                host_visible=True,
                cpu_reads=True,
            )
            if buf.vk_buffer == 0 or buf.cpu_address == 0:
                ok = False
                rep.error = String("failed to allocate graphics VkBuffer for binding ") + String(bindings[i].binding)
                buffers.append(buf^)
                break
            _zero_buffer_memory(buf.cpu_address, buf.size)
            if bty == _VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER and bindings[i].binding == 0 and len(uniform_words) > 0:
                _write_f32_to_buffer(buf.cpu_address, uniform_words)
            buffers.append(buf^)

    var pixel_bytes = w * h * 4
    if ok:
        staging_buf = vk.create_buffer_bda(
            max(4096, pixel_bytes),
            extra_usage=0,
            host_visible=True,
            cpu_reads=True,
        )
        if staging_buf.vk_buffer == 0 or staging_buf.cpu_address == 0:
            ok = False
            rep.error = String("failed to allocate RGBA8 readback staging VkBuffer")
        else:
            _zero_buffer_memory(staging_buf.cpu_address, staging_buf.size)

    # Create descriptor pool, allocate set 0, and update buffer descriptors
    if ok and len(dsls) > 0 and len(bindings) > 0:
        vk.rewind()
        var pool_types = (1 if n_ubo > 0 else 0) + (1 if n_ssbo > 0 else 0)
        var sizes = vk.scratch(max(1, pool_types) * 8)
        var p_off = 0
        if n_ubo > 0:
            put32(sizes + p_off, _VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
            put32(sizes + p_off + 4, UInt32(n_ubo))
            p_off += 8
        if n_ssbo > 0:
            put32(sizes + p_off, _VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            put32(sizes + p_off + 4, UInt32(n_ssbo))
            p_off += 8
        var pool_info = vk.scratch(40)
        put32(pool_info, TYPE_DESCRIPTOR_POOL_CREATE_INFO)
        put32(pool_info + 20, 1)
        put32(pool_info + 24, UInt32(max(1, pool_types)))
        put64(pool_info + 32, sizes)
        var slot = vk.scratch(8)
        var rc_pool = call4(vk.device_call("vkCreateDescriptorPool"), vk.device, pool_info, 0, slot)
        if rc_pool != SUCCESS:
            ok = False
            rep.error = String("vkCreateDescriptorPool(gfx) failed with VkResult=") + String(rc_pool)
        else:
            desc_pool = get64(slot)
            var set_layouts = vk.scratch(8)
            put64(set_layouts, dsls[0])
            var alloc_info = vk.scratch(40)
            put32(alloc_info, TYPE_DESCRIPTOR_SET_ALLOCATE_INFO)
            put64(alloc_info + 16, desc_pool)
            put32(alloc_info + 24, 1)
            put64(alloc_info + 32, set_layouts)
            var rc_alloc = call3(vk.device_call("vkAllocateDescriptorSets"), vk.device, alloc_info, slot)
            if rc_alloc != SUCCESS:
                ok = False
                rep.error = String("vkAllocateDescriptorSets(gfx) failed with VkResult=") + String(rc_alloc)
            else:
                desc_set = get64(slot)

    if ok and desc_set != 0:
        for i in range(len(bindings)):
            vk.rewind()
            var buf_info = vk.scratch(24)
            put64(buf_info, buffers[i].vk_buffer)
            put64(buf_info + 8, 0)
            var desc_range = (
                min(buffers[i].size, 65536)
                if bindings[i].vk_type == _VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                else WHOLE_SIZE
            )
            put64(buf_info + 16, desc_range)
            var write = vk.scratch(64)
            put32(write, TYPE_WRITE_DESCRIPTOR_SET)
            put64(write + 16, desc_set)
            put32(write + 24, UInt32(bindings[i].binding))
            put32(write + 32, 1)
            put32(write + 36, bindings[i].vk_type)
            put64(write + 48, buf_info)
            _ = call5(vk.fn_update_descriptors, vk.device, 1, write, 0, 0)

    # Record render pass -> bind graphics pipeline & descriptors -> vkCmdDraw(3, 1, 0, 0) -> copy to staging
    if ok:
        if not vk.begin_commands(0):
            rep.error = String("vkBeginCommandBuffer(gfx) failed: ") + vk.error
        else:
            var cb = vk.command_buffers[0]
            vk.rewind()
            var clear_val = vk.scratch(16)
            var rp_begin = vk.scratch(64)
            put32(rp_begin + 0, _VK_TYPE_RENDER_PASS_BEGIN_INFO)
            put64(rp_begin + 16, render_pass)
            put64(rp_begin + 24, framebuffer)
            put32(rp_begin + 32, 0)
            put32(rp_begin + 36, 0)
            put32(rp_begin + 40, UInt32(w))
            put32(rp_begin + 44, UInt32(h))
            put32(rp_begin + 48, 1)
            put64(rp_begin + 56, clear_val)
            _ = call3(vk.device_call("vkCmdBeginRenderPass"), cb, rp_begin, _VK_SUBPASS_CONTENTS_INLINE)
            _ = call3(vk.fn_bind_pipeline, cb, BIND_POINT_GRAPHICS, pipeline)
            if desc_set != 0:
                vk.rewind()
                var sets_ptr = vk.scratch(8)
                put64(sets_ptr, desc_set)
                _ = call8(vk.fn_bind_descriptor_sets, cb, BIND_POINT_GRAPHICS, pl, 0, 1, sets_ptr, 0, 0)
            var fn_draw = vk.fn_cmd_draw if vk.fn_cmd_draw != 0 else vk.device_call("vkCmdDraw")
            _ = call5(fn_draw, cb, 3, 1, 0, 0)
            _ = call1(vk.device_call("vkCmdEndRenderPass"), cb)
            vk.copy_image_to_buffer(0, color_img, staging_buf, w, h, 0)
            vk.barrier(0, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE, PIPELINE_HOST, ACCESS_HOST_READ)

            var fence = vk.submit(0)
            if fence == 0:
                rep.error = String("vkQueueSubmit(gfx) failed: ") + vk.error
            else:
                var wait_ok = vk.wait(fence)
                var rc_qidle = call1(vk.device_call("vkQueueWaitIdle"), vk.queue)
                if not wait_ok or rc_qidle != SUCCESS:
                    rep.error = String("vkQueueWaitIdle(gfx) failed with VkResult=") + String(rc_qidle)
                else:
                    rep.rendered = True
                    var total_px = w * h
                    rep.pixels_rgba.reserve(pixel_bytes)
                    var non_zero = 0
                    var addr = staging_buf.cpu_address
                    for px in range(total_px):
                        var word = get32(addr + px * 4)
                        var r = UInt8(word & 0xFF)
                        var g = UInt8((word >> 8) & 0xFF)
                        var b = UInt8((word >> 16) & 0xFF)
                        var a = UInt8((word >> 24) & 0xFF)
                        rep.pixels_rgba.append(r)
                        rep.pixels_rgba.append(g)
                        rep.pixels_rgba.append(b)
                        rep.pixels_rgba.append(a)
                        if r != 0 or g != 0 or b != 0:
                            non_zero += 1
                    rep.non_zero_pixels = non_zero

                    var cx = w // 2
                    var cy = h // 2
                    var c_off = (cy * w + cx) * 4
                    rep.center_r = Float64(rep.pixels_rgba[c_off]) / 255.0
                    rep.center_g = Float64(rep.pixels_rgba[c_off + 1]) / 255.0
                    rep.center_b = Float64(rep.pixels_rgba[c_off + 2]) / 255.0

                    rep.corner_r = Float64(rep.pixels_rgba[0]) / 255.0
                    rep.corner_g = Float64(rep.pixels_rgba[1]) / 255.0
                    rep.corner_b = Float64(rep.pixels_rgba[2]) / 255.0

                    var dr = rep.center_r - rep.corner_r
                    if dr < 0.0:
                        dr = -dr
                    var dg = rep.center_g - rep.corner_g
                    if dg < 0.0:
                        dg = -dg
                    var db = rep.center_b - rep.corner_b
                    if db < 0.0:
                        db = -db
                    var shaded_distinct = (dr + dg + db) > 0.01
                    if non_zero > 0 and shaded_distinct:
                        rep.parity_ok = True
                    else:
                        rep.parity_ok = False
                        rep.error = String("offscreen render produced blank or flat image (center == corner)")

    # Clean teardown in strict reverse Vulkan destruction order
    vk.wait_idle()
    if pipeline != 0:
        _ = call3(vk.device_call("vkDestroyPipeline"), vk.device, pipeline, 0)
    if framebuffer != 0:
        _ = call3(vk.device_call("vkDestroyFramebuffer"), vk.device, framebuffer, 0)
    if render_pass != 0:
        _ = call3(vk.device_call("vkDestroyRenderPass"), vk.device, render_pass, 0)
    _ = call3(vk.device_call("vkDestroyShaderModule"), vk.device, frag_mod, 0)
    _ = call3(vk.device_call("vkDestroyShaderModule"), vk.device, vert_mod, 0)
    if desc_pool != 0:
        _ = call3(vk.device_call("vkDestroyDescriptorPool"), vk.device, desc_pool, 0)
    if pl != 0:
        _ = call3(vk.device_call("vkDestroyPipelineLayout"), vk.device, pl, 0)
    var fn_destroy_dsl = vk.device_call("vkDestroyDescriptorSetLayout")
    for d in dsls:
        _ = call3(fn_destroy_dsl, vk.device, d, 0)
    vk.destroy_image(color_img)
    if staging_buf.vk_buffer != 0:
        vk.destroy_buffer(staging_buf)
    for i in range(len(buffers)):
        vk.destroy_buffer(buffers[i])
    buffers.clear()
    vk.close()
    return rep^


def compute_rgba_psnr_mae(a: List[UInt8], b: List[UInt8]) -> Tuple[Float64, Float64]:
    """Computes exact `(psnr_db, mae_255)` between two RGBA8 buffers, returning `(99.9, 0.0)` when bit-exact."""
    var n = len(a)
    if n == 0 or n != len(b):
        return (0.0, 255.0)
    var sum_abs: Float64 = 0.0
    var sum_sq: Float64 = 0.0
    for i in range(n):
        var diff = Float64(Int(a[i]) - Int(b[i]))
        sum_abs += diff if diff >= 0.0 else -diff
        sum_sq += diff * diff
    var mae = sum_abs / Float64(n)
    var mse = sum_sq / Float64(n)
    if mse <= 0.0:
        return (99.9, 0.0)
    var psnr = 10.0 * log10((255.0 * 255.0) / mse)
    return (psnr, mae)


def _json_bool(v: Bool) -> String:
    return String("true") if v else String("false")


def _json_escape(s: String) -> String:
    var out = String("")
    var n = s.byte_length()
    for i in range(n):
        var ch = s[byte=i]
        if ch == '"':
            out += '\\"'
        elif ch == "\\":
            out += "\\\\"
        elif ch == "\n":
            out += "\\n"
        elif ch == "\r":
            out += "\\r"
        elif ch == "\t":
            out += "\\t"
        else:
            out += ch
    return out^


def format_vulkan_exec_json(r: VulkanSpvExecReport) -> String:
    """Returns a clean JSON fragment describing real Vulkan SPIR-V validation & execution results."""
    return (
        String('"vk_available": ')
        + _json_bool(r.vulkan_available)
        + ', "vk_device": "'
        + _json_escape(r.device_name)
        + '", "vk_module_ok": '
        + _json_bool(r.module_created)
        + ', "vk_pipeline_ok": '
        + _json_bool(r.pipeline_created)
        + ', "vk_dispatched": '
        + _json_bool(r.dispatched)
        + ', "vk_max_err": '
        + String(r.max_abs_err)
        + ', "vk_parity_ok": '
        + _json_bool(r.parity_ok)
    )


def format_vulkan_gfx_json(r: VulkanGraphicsExecReport) -> String:
    """Returns a clean JSON fragment describing real Vulkan Graphics offscreen framebuffer execution."""
    return (
        String('"vk_gfx_device": "')
        + _json_escape(r.device_name)
        + '", "vk_gfx_pipeline_ok": '
        + _json_bool(r.pipeline_created)
        + ', "vk_gfx_rendered": '
        + _json_bool(r.rendered)
        + ', "vk_gfx_nonzero_px": '
        + String(r.non_zero_pixels)
        + ', "vk_gfx_parity_ok": '
        + _json_bool(r.parity_ok)
    )
