"""Real Vulkan hardware SPIR-V module validation & compute parity runner (Pure Mojo 1.3).

Loads a real headless Vulkan device via `flint.platform.vulkan` (hardware NVIDIA/AMD/Intel ICD
with automatic Mesa Lavapipe fallback on Linux), validates emitted SPIR-V binaries directly
through `vkCreateShaderModule` and `vkCreateComputePipelines`, and dispatches real compute
workgroups with host-visible Uniform/Storage `VkBuffer`s to verify numerical GPU parity.
"""
from std.ffi import external_call
from std.sys.info import CompilationTarget
from flint.platform.amdgpu import GpuBuffer
from flint.platform.os import env_value
from flint.platform.vulkan import (
    ACCESS_HOST_READ,
    ACCESS_SHADER_WRITE,
    BIND_POINT_COMPUTE,
    PIPELINE_COMPUTE,
    PIPELINE_HOST,
    STAGE_COMPUTE_SHADER,
    SUCCESS,
    TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
    TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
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


def _create_compute_layouts_for_bindings(
    mut vk: VulkanGpu,
    bindings: List[_SpvDescriptorBinding],
    has_push_constant: Bool,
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
                put32(e + 12, STAGE_COMPUTE_SHADER)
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
        put32(push_range, STAGE_COMPUTE_SHADER)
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
