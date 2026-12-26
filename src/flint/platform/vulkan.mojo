"""Vulkan through the system loader, opened with dlopen at run time.

No SDK and no headers: entry points come from vkGetInstanceProcAddr and structs
are laid out by hand from the registry's definitions, the same way amdgpu.mojo
treats the kernel. Struct memory comes from a bump arena that lives as long as
this object, because Mojo frees a List after its last named use, and a pointer
inside a struct does not count as one.

The backend is compute only. Host-visible storage buffers play the part of
amdgpu's mapped buffers, so the CPU fills them the same way, and a timeline
semaphore plays the part of the kernel's fence: a submission returns a number
to wait for, and 0 means none.

On x86-64 Linux every Vulkan argument travels as a 64-bit register or stack
slot, so one family of call helpers taking Int fits all of them.
"""
from std.collections import Dict
from std.ffi import external_call
from std.memory import bitcast
from std.sys.defines import is_defined
from std.sys.info import CompilationTarget, size_of
from flint.core.offset_allocator import OffsetAllocator, OffsetAllocation, OA_UNUSED
from flint.platform.dynlib import dl_open, dl_sym, dl_close
from flint.platform.amdgpu import GpuBuffer, ReleaseVkBufferFn, _GpuBufferControl, _buf_ctrl_ptr
from flint.platform.os import (
    TARGET_OS_IOS,
    TARGET_OS_MACOS,
    current_target_os,
    env_flag,
    env_value,
    read_bytes,
    write_bytes,
)
from flint.platform.vk_robust import (
    DEVICE_FAULT_ADDRESS_INFO_BYTES,
    DEVICE_FAULT_COUNTS_BYTES,
    DEVICE_FAULT_FEATURES_BYTES,
    DEVICE_FAULT_INFO_BYTES,
    DEVICE_FAULT_VENDOR_INFO_BYTES,
    MEMORY_BUDGET_PROPERTIES_BYTES,
    MEMORY_PROPERTIES_2_BYTES,
    TYPE_DEVICE_FAULT_COUNTS_EXT,
    TYPE_DEVICE_FAULT_INFO_EXT,
    TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT,
    TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES,
    TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
    VK_ERROR_DEVICE_LOST,
    VK_ERROR_OUT_OF_DEVICE_MEMORY,
    VK_HEAP_DEVICE_LOCAL,
    VK_SURFACE_DRM,
    VK_SURFACE_WAYLAND,
    VK_SURFACE_XCB,
    VkDeviceFaultReport,
    VkHeapBudget,
    VkRobustState,
)

comptime Call1 = def(Int) thin abi("C") -> Int32
comptime Call2 = def(Int, Int) thin abi("C") -> Int32
comptime Call3 = def(Int, Int, Int) thin abi("C") -> Int32
comptime Call4 = def(Int, Int, Int, Int) thin abi("C") -> Int32
comptime Call5 = def(Int, Int, Int, Int, Int) thin abi("C") -> Int32
comptime Call6 = def(Int, Int, Int, Int, Int, Int) thin abi("C") -> Int32
comptime Call7 = def(Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int32
comptime Call8 = def(Int, Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int32
comptime Call9 = def(Int, Int, Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int32
comptime Call10 = def(Int, Int, Int, Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int32
comptime Lookup = def(Int, Int) thin abi("C") -> Int
comptime DebugCallback = def(UInt32, UInt32, Int, Int) thin abi("C") -> UInt32

comptime ARENA_BYTES: Int = 512 * 1024
comptime VK_SUBALLOC_UNIT_BYTES: Int = 4096
comptime VK_SUBALLOC_BLOCK_BYTES: Int = 16 * 1024 * 1024
comptime VK_SUBALLOC_FALLBACK_BLOCK_BYTES: Int = 4 * 1024 * 1024
comptime VK_SUBALLOC_DEDICATED_THRESHOLD: Int = 16 * 1024 * 1024
comptime API_VERSION_1_2: UInt32 = (1 << 22) | (2 << 12)
comptime API_VERSION_1_3: UInt32 = (1 << 22) | (3 << 12)
comptime SUCCESS: Int32 = 0
comptime TIMEOUT: Int32 = 2
comptime WAIT_TIMEOUT_NS: Int = 2000000000
comptime WHOLE_SIZE: Int = -1
comptime VALIDATION_LAYER = "VK_LAYER_KHRONOS_validation"


def default_vulkan_loader_name() -> String:
    """Returns the canonical Vulkan ICD loader library name for the active `CompilationTarget`."""
    comptime if CompilationTarget.is_macos():
        return "libMoltenVK.dylib"
    elif CompilationTarget.is_linux():
        return "libvulkan.so.1"
    else:
        return "vulkan-1.dll"


def vulkan_loader_candidates() -> List[String]:
    """Ordered Vulkan loader dynamic library search list for the active `CompilationTarget`."""
    comptime if CompilationTarget.is_macos():
        return [
            String("libMoltenVK.dylib"),
            String("libvulkan.1.dylib"),
            String("libvulkan.dylib"),
            String("/opt/homebrew/lib/libMoltenVK.dylib"),
            String("/usr/local/lib/libvulkan.1.dylib"),
        ]
    elif CompilationTarget.is_linux():
        return [String("libvulkan.so.1"), String("libvulkan.so")]
    else:
        return [String("vulkan-1.dll")]

comptime TYPE_APPLICATION_INFO: UInt32 = 0
comptime TYPE_INSTANCE_CREATE_INFO: UInt32 = 1
comptime TYPE_DEVICE_QUEUE_CREATE_INFO: UInt32 = 2
comptime TYPE_DEVICE_CREATE_INFO: UInt32 = 3
comptime TYPE_SUBMIT_INFO: UInt32 = 4
comptime TYPE_MEMORY_ALLOCATE_INFO: UInt32 = 5
comptime TYPE_SEMAPHORE_CREATE_INFO: UInt32 = 9
comptime TYPE_QUERY_POOL_CREATE_INFO: UInt32 = 11
comptime TYPE_BUFFER_CREATE_INFO: UInt32 = 12
comptime TYPE_SHADER_MODULE_CREATE_INFO: UInt32 = 16
comptime TYPE_PIPELINE_CACHE_CREATE_INFO: UInt32 = 17
comptime TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: UInt32 = 18
comptime TYPE_COMPUTE_PIPELINE_CREATE_INFO: UInt32 = 29
comptime TYPE_PIPELINE_LAYOUT_CREATE_INFO: UInt32 = 30
comptime TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: UInt32 = 32
comptime TYPE_DESCRIPTOR_POOL_CREATE_INFO: UInt32 = 33
comptime TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: UInt32 = 34
comptime TYPE_WRITE_DESCRIPTOR_SET: UInt32 = 35
comptime TYPE_COMMAND_POOL_CREATE_INFO: UInt32 = 39
comptime TYPE_COMMAND_BUFFER_ALLOCATE_INFO: UInt32 = 40
comptime TYPE_COMMAND_BUFFER_INHERITANCE_INFO: UInt32 = 41
comptime TYPE_COMMAND_BUFFER_BEGIN_INFO: UInt32 = 42
comptime VK_COMMAND_BUFFER_LEVEL_PRIMARY: UInt32 = 0
comptime VK_COMMAND_BUFFER_LEVEL_SECONDARY: UInt32 = 1
comptime VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: UInt32 = 0x00000001
comptime VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT: UInt32 = 0x00000002
comptime VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT: UInt32 = 0x00000004
comptime VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR: UInt32 = 0x00000001
comptime VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME: String = "VK_KHR_portability_enumeration"
comptime VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME: String = "VK_KHR_portability_subset"
comptime VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME: String = "VK_KHR_dynamic_rendering"
comptime VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME: String = "VK_KHR_synchronization2"
comptime TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: UInt32 = 49
comptime TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR: UInt32 = 1000044003
comptime TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR: UInt32 = 1000314002
comptime TYPE_PHYSICAL_DEVICE_PORTABILITY_SUBSET_FEATURES_KHR: UInt32 = 1000163000
comptime PORTABILITY_SUBSET_FEATURES_BYTES: Int = 80
comptime TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO: UInt32 = 1000044001
comptime COMMAND_BUFFER_INHERITANCE_RENDERING_INFO_BYTES: Int = 56
comptime VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT: UInt32 = 0x00000001
comptime VK_RENDERING_SUSPENDING_BIT: UInt32 = 0x00000002
comptime VK_RENDERING_RESUMING_BIT: UInt32 = 0x00000004
comptime _IS_APPLE: Bool = (
    CompilationTarget.is_macos()
    or is_defined["TARGET_OS_IPHONE"]()
    or is_defined["FLINT_TARGET_IOS"]()
    or is_defined["__APPLE__"]()
)


def moltenvk_instance_create_flags(
    offered_extensions: List[String], force_macos: Bool = False, force_apple: Bool = False
) -> Tuple[UInt32, Bool]:
    """Returns `(VkInstanceCreateFlags, enable_portability_enum_ext)` for MoltenVK on macOS/iOS."""
    var target_os = current_target_os()
    var is_apple = _IS_APPLE or force_macos or force_apple or target_os == TARGET_OS_MACOS or target_os == TARGET_OS_IOS
    if is_apple and (VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME in offered_extensions):
        return (VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR, True)
    return (UInt32(0), False)


def moltenvk_should_enable_portability_subset(
    offered_device_extensions: List[String], force_macos: Bool = False, force_apple: Bool = False
) -> Bool:
    """Returns True when `VK_KHR_portability_subset` is offered and should be enabled on the logical device."""
    var target_os = current_target_os()
    var is_apple = _IS_APPLE or force_macos or force_apple or target_os == TARGET_OS_MACOS or target_os == TARGET_OS_IOS
    if is_apple and (VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME in offered_device_extensions):
        return True
    return VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME in offered_device_extensions


def moltenvk_plan_device_extensions(
    api_version: UInt32,
    offered_device_extensions: List[String],
    force_apple: Bool = False,
) -> List[String]:
    """Plans MoltenVK / Vulkan 1.2 device extensions (`VK_KHR_portability_subset` + KHR dynamic rendering/sync2)."""
    var planned = List[String]()
    if moltenvk_should_enable_portability_subset(offered_device_extensions, force_apple=force_apple):
        planned.append(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME)
    if api_version < API_VERSION_1_3:
        if VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME in offered_device_extensions:
            planned.append(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME)
        if VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME in offered_device_extensions:
            planned.append(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME)
    return planned^


struct CommandBufferInheritanceRenderingInfo(Copyable, ImplicitlyCopyable, Movable):
    """Spec-exact `VkCommandBufferInheritanceRenderingInfo` (`sType = 1000044001`, 56 bytes) for Vulkan 1.3
    dynamic-rendering secondary command buffers chained onto `CommandBufferInheritanceInfo.p_next`."""
    var s_type: UInt32
    var _pad0: UInt32
    var p_next: Int
    var flags: UInt32
    var view_mask: UInt32
    var color_attachment_count: UInt32
    var _pad1: UInt32
    var p_color_attachment_formats: Int
    var depth_attachment_format: UInt32
    var stencil_attachment_format: UInt32
    var rasterization_samples: UInt32
    var _pad2: UInt32

    def __init__(
        out self,
        flags: UInt32 = 0,
        view_mask: UInt32 = 0,
        color_attachment_count: UInt32 = 0,
        p_color_attachment_formats: Int = 0,
        depth_attachment_format: UInt32 = 0,
        stencil_attachment_format: UInt32 = 0,
        rasterization_samples: UInt32 = 1,
        p_next: Int = 0,
    ):
        self.s_type = TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO
        self._pad0 = 0
        self.p_next = p_next
        self.flags = flags
        self.view_mask = view_mask
        self.color_attachment_count = color_attachment_count
        self._pad1 = 0
        self.p_color_attachment_formats = p_color_attachment_formats
        self.depth_attachment_format = depth_attachment_format
        self.stencil_attachment_format = stencil_attachment_format
        self.rasterization_samples = rasterization_samples
        self._pad2 = 0


struct CommandBufferInheritanceInfo(Copyable, ImplicitlyCopyable, Movable):
    """Typed `VkCommandBufferInheritanceInfo` payload for `VK_COMMAND_BUFFER_LEVEL_SECONDARY` recording."""
    var p_next: Int
    var render_pass: Int
    var subpass: UInt32
    var framebuffer: Int
    var occlusion_query_enable: UInt32
    var query_flags: UInt32
    var pipeline_statistics: UInt32

    def __init__(
        out self,
        render_pass: Int = 0,
        subpass: UInt32 = 0,
        framebuffer: Int = 0,
        occlusion_query_enable: UInt32 = 0,
        query_flags: UInt32 = 0,
        pipeline_statistics: UInt32 = 0,
        p_next: Int = 0,
    ):
        self.p_next = p_next
        self.render_pass = render_pass
        self.subpass = subpass
        self.framebuffer = framebuffer
        self.occlusion_query_enable = occlusion_query_enable
        self.query_flags = query_flags
        self.pipeline_statistics = pipeline_statistics
comptime TYPE_MEMORY_BARRIER: UInt32 = 46
comptime TYPE_BUFFER_MEMORY_BARRIER: UInt32 = 44
comptime TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO: UInt32 = 1000128004
comptime TYPE_TIMELINE_SEMAPHORE_FEATURES: UInt32 = 1000207000
comptime TYPE_SEMAPHORE_TYPE_CREATE_INFO: UInt32 = 1000207002
comptime TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO: UInt32 = 1000207003
comptime TYPE_SEMAPHORE_WAIT_INFO: UInt32 = 1000207004
comptime TYPE_SEMAPHORE_SIGNAL_INFO: UInt32 = 1000207005
comptime TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO: UInt32 = 1000072000
comptime TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO: UInt32 = 1000072001
comptime TYPE_EXPORT_MEMORY_ALLOCATE_INFO: UInt32 = 1000072002
comptime TYPE_MEMORY_GET_FD_INFO: UInt32 = 1000074002
comptime TYPE_EXPORT_SEMAPHORE_CREATE_INFO: UInt32 = 1000077000
comptime TYPE_SEMAPHORE_GET_FD_INFO: UInt32 = 1000079001
comptime TYPE_MEMORY_DEDICATED_ALLOCATE_INFO: UInt32 = 1000127001
comptime TYPE_PHYSICAL_DEVICE_PROPERTIES_2: UInt32 = 1000059001
comptime TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO: UInt32 = 1000071002
comptime TYPE_EXTERNAL_BUFFER_PROPERTIES: UInt32 = 1000071003
comptime TYPE_PHYSICAL_DEVICE_ID_PROPERTIES: UInt32 = 1000071004
comptime TYPE_CALIBRATED_TIMESTAMP_INFO: UInt32 = 1000184000

comptime DEVICE_TYPE_INTEGRATED: UInt32 = 1
comptime DEVICE_TYPE_DISCRETE: UInt32 = 2
comptime DEVICE_TYPE_VIRTUAL: UInt32 = 3
comptime DEVICE_TYPE_CPU: UInt32 = 4
comptime QUEUE_GRAPHICS: UInt32 = 1
comptime QUEUE_COMPUTE: UInt32 = 2
comptime QUEUE_TRANSFER: UInt32 = 4
comptime MEMORY_DEVICE_LOCAL: UInt32 = 1
comptime MEMORY_HOST_VISIBLE: UInt32 = 2
comptime MEMORY_HOST_COHERENT: UInt32 = 4
comptime MEMORY_HOST_CACHED: UInt32 = 8
comptime MEMORY_LAZILY_ALLOCATED: UInt32 = 0x10
comptime BUFFER_USAGE: UInt32 = 0x123  # storage, transfer source and destination, indirect arguments (2.7)
comptime DESCRIPTOR_STORAGE_BUFFER: UInt32 = 7
comptime STAGE_COMPUTE_SHADER: UInt32 = 0x20
comptime BIND_POINT_COMPUTE: Int = 1
comptime PIPELINE_TOP: Int = 0x1
comptime PIPELINE_COMPUTE: Int = 0x800
comptime PIPELINE_TRANSFER: Int = 0x1000
comptime PIPELINE_BOTTOM: Int = 0x2000
comptime PIPELINE_HOST: Int = 0x4000
comptime PIPELINE_DRAW_INDIRECT: Int = 0x2
comptime ACCESS_SHADER_READ: UInt32 = 0x20
comptime ACCESS_SHADER_WRITE: UInt32 = 0x40
comptime ACCESS_TRANSFER_READ: UInt32 = 0x800
comptime ACCESS_HOST_READ: UInt32 = 0x2000
comptime ACCESS_HOST_WRITE: UInt32 = 0x4000
comptime ACCESS_INDIRECT_READ: UInt32 = 0x1
comptime COMMAND_POOL_RESET_BUFFER: UInt32 = 2
comptime COMMAND_ONE_TIME: UInt32 = 1
comptime QUERY_TIMESTAMP: UInt32 = 2
comptime QUERY_RESULT_64: Int = 1
comptime TIME_DOMAIN_DEVICE: UInt32 = 0
comptime SEMAPHORE_TIMELINE: UInt32 = 1
comptime HANDLE_OPAQUE_FD: UInt32 = 0x1
comptime HANDLE_DMA_BUF: UInt32 = 0x200
comptime SEMAPHORE_HANDLE_OPAQUE_FD: UInt32 = 0x1
comptime EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT: UInt32 = 0x1
comptime EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT: UInt32 = 0x2
comptime SEVERITY_WARNING: UInt32 = 0x100
comptime SEVERITY_ERROR: UInt32 = 0x1000
comptime MESSAGE_ALL: UInt32 = 0x7

comptime LIMITS_OFFSET: Int = 296
comptime LIMIT_MAX_STORAGE_RANGE: Int = LIMITS_OFFSET + 28
comptime LIMIT_MAX_PUSH: Int = LIMITS_OFFSET + 32
comptime LIMIT_BUFFER_IMAGE_GRANULARITY: Int = LIMITS_OFFSET + 48
comptime LIMIT_TIMESTAMP_COMPUTE: Int = LIMITS_OFFSET + 420
comptime LIMIT_TIMESTAMP_PERIOD: Int = LIMITS_OFFSET + 424
comptime DEVICE_PROPERTIES_BYTES: Int = 824
comptime MAX_REPORTED_MESSAGES: Int = 12

comptime TYPE_XCB_SURFACE_CREATE_INFO: UInt32 = 1000005000
comptime TYPE_WAYLAND_SURFACE_CREATE_INFO: UInt32 = 1000006000
comptime TYPE_WIN32_SURFACE_CREATE_INFO: UInt32 = 1000009000
comptime TYPE_METAL_SURFACE_CREATE_INFO: UInt32 = 1000217000
comptime TYPE_DISPLAY_SURFACE_CREATE_INFO: UInt32 = 1000002001
comptime DISPLAY_ALPHA_OPAQUE: UInt32 = 1
comptime DISPLAY_ALPHA_GLOBAL: UInt32 = 2
comptime SURFACE_TRANSFORM_IDENTITY: UInt32 = 1
comptime DISPLAY_MODE_PROPERTIES_BYTES: Int = 24  # VkDisplayModePropertiesKHR
comptime DISPLAY_PLANE_PROPERTIES_BYTES: Int = 16  # VkDisplayPlanePropertiesKHR
comptime TYPE_SWAPCHAIN_CREATE_INFO: UInt32 = 1000001000
comptime TYPE_PRESENT_INFO: UInt32 = 1000001001
comptime TYPE_PRESENT_TIMES_INFO_GOOGLE: UInt32 = 1000092000
comptime TYPE_IMAGE_MEMORY_BARRIER: UInt32 = 45
comptime PRESENT_IMMEDIATE: UInt32 = 0
comptime PRESENT_MAILBOX: UInt32 = 1
comptime PRESENT_FIFO: UInt32 = 2
comptime PRESENT_FIFO_RELAXED: UInt32 = 3
comptime FORMAT_R8_UNORM: UInt32 = 9
comptime FORMAT_B8G8R8A8_UNORM: UInt32 = 44
comptime FORMAT_B8G8R8A8_SRGB: UInt32 = 50
comptime FORMAT_A2B10G10R10_UNORM_PACK32: UInt32 = 64
comptime COLOR_SPACE_SRGB_NONLINEAR: UInt32 = 0
comptime COLOR_SPACE_HDR10_ST2084: UInt32 = 1000104008
comptime COLOR_SPACE_EXTENDED_SRGB_LINEAR: UInt32 = 1000104002
comptime IMAGE_USAGE_TRANSFER_TARGET: UInt32 = 2
comptime COMPOSITE_OPAQUE: UInt32 = 1
comptime LAYOUT_UNDEFINED: UInt32 = 0
comptime LAYOUT_TRANSFER_TARGET: UInt32 = 7
comptime LAYOUT_PRESENT: UInt32 = 1000001002
comptime ASPECT_COLOR: UInt32 = 1
comptime ACCESS_TRANSFER_WRITE: UInt32 = 0x1000
comptime ERROR_OUT_OF_DATE: Int32 = -1000001004
comptime SUBOPTIMAL: Int32 = 1000001003
comptime NOT_READY: Int32 = 1
comptime NO_IMAGE: Int = -1
# Long enough to pace to a 30 Hz display, short enough that a hidden window runs on.
comptime ACQUIRE_TIMEOUT_NS: Int = 34000000

comptime GLOBAL_LOAD_LAZY: Int32 = 1
comptime GLOBAL_LOAD_LOCAL: Int32 = 0

# ============================================================================
# Vulkan 1.3 AAA Graphics, Bindless BC7/BC5/BC6H, Sync2 & Ray-Query Constants
# ============================================================================
comptime TYPE_IMAGE_CREATE_INFO: UInt32 = 14
comptime TYPE_IMAGE_VIEW_CREATE_INFO: UInt32 = 15
comptime TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO: UInt32 = 19
comptime TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO: UInt32 = 20
comptime TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO: UInt32 = 22
comptime TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO: UInt32 = 23
comptime TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO: UInt32 = 24
comptime TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO: UInt32 = 25
comptime TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO: UInt32 = 26
comptime TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO: UInt32 = 27
comptime TYPE_GRAPHICS_PIPELINE_CREATE_INFO: UInt32 = 28
comptime TYPE_SAMPLER_CREATE_INFO: UInt32 = 31
comptime TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: UInt32 = 51
comptime TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: UInt32 = 53
comptime TYPE_PHYSICAL_DEVICE_FEATURES_2: UInt32 = 1000059000
comptime TYPE_MEMORY_ALLOCATE_FLAGS_INFO: UInt32 = 1000060000
comptime TYPE_RENDERING_INFO: UInt32 = 1000044000
comptime TYPE_RENDERING_ATTACHMENT_INFO: UInt32 = 1000044001
comptime TYPE_PIPELINE_RENDERING_CREATE_INFO: UInt32 = 1000044002
comptime TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO: UInt32 = 1000161000
comptime TYPE_BUFFER_DEVICE_ADDRESS_INFO: UInt32 = 1000244001
comptime TYPE_MEMORY_BARRIER_2: UInt32 = 1000314000
comptime TYPE_BUFFER_MEMORY_BARRIER_2: UInt32 = 1000314001
comptime TYPE_IMAGE_MEMORY_BARRIER_2: UInt32 = 1000314002
comptime TYPE_DEPENDENCY_INFO: UInt32 = 1000314003
comptime TYPE_SUBMIT_INFO_2: UInt32 = 1000314004
comptime TYPE_SEMAPHORE_SUBMIT_INFO: UInt32 = 1000314005
comptime TYPE_COMMAND_BUFFER_SUBMIT_INFO: UInt32 = 1000314006
comptime TYPE_HDR_METADATA_EXT: UInt32 = 1000105000
comptime VK_QUEUE_FAMILY_IGNORED: UInt32 = 0xFFFFFFFF
comptime PIPELINE_STAGE_2_NONE: Int = 0
comptime PIPELINE_STAGE_2_COPY: Int = 0x100000000
comptime PIPELINE_STAGE_2_RESOLVE: Int = 0x200000000
comptime PIPELINE_STAGE_2_BLIT: Int = 0x400000000
comptime PIPELINE_STAGE_2_CLEAR: Int = 0x800000000
comptime FORMAT_FEATURE_STORAGE_IMAGE_BIT: UInt32 = 0x2
comptime FORMAT_FEATURE_COLOR_ATTACHMENT_BIT: UInt32 = 0x80
comptime FORMAT_FEATURE_BLIT_DST_BIT: UInt32 = 0x800
comptime PIPELINE_ALL_COMMANDS: Int = 0x10000
comptime ACCESS_MEMORY_READ: UInt32 = 0x8000
comptime ACCESS_MEMORY_WRITE: UInt32 = 0x10000

comptime TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR: UInt32 = 1000150000
comptime TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR: UInt32 = 1000150002
comptime TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR: UInt32 = 1000150004
comptime TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR: UInt32 = 1000150005
comptime TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR: UInt32 = 1000150006
comptime TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR: UInt32 = 1000150007
comptime TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR: UInt32 = 1000150013
comptime TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR: UInt32 = 1000150017
comptime TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR: UInt32 = 1000150020
comptime TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR: UInt32 = 1000348013

comptime FORMAT_R8G8B8A8_UNORM: UInt32 = 37
comptime FORMAT_R8G8B8A8_SRGB: UInt32 = 43
comptime FORMAT_R16G16_SFLOAT: UInt32 = 83
comptime FORMAT_R16G16B16A16_SFLOAT: UInt32 = 97
comptime FORMAT_R32_UINT: UInt32 = 98


@always_inline
def swapchain_format_bytes_per_pixel(format: UInt32) -> Int:
    """Returns exact texel byte stride for Vulkan swapchain formats (`8` for `R16G16B16A16_SFLOAT`, `4` for 32-bit SDR/HDR10)."""
    if format == FORMAT_R16G16B16A16_SFLOAT:
        return 8
    return 4
comptime FORMAT_R32_SFLOAT: UInt32 = 100
comptime FORMAT_R32G32_UINT: UInt32 = 101
comptime FORMAT_R32G32B32_SFLOAT: UInt32 = 106
comptime FORMAT_R32G32B32A32_UINT: UInt32 = 107
comptime FORMAT_B10G11R11_UFLOAT_PACK32: UInt32 = 122
comptime FORMAT_D32_SFLOAT: UInt32 = 126
comptime FORMAT_BC5_UNORM: UInt32 = 141
comptime FORMAT_BC6H_UFLOAT: UInt32 = 143
comptime FORMAT_BC7_UNORM: UInt32 = 145
comptime FORMAT_BC7_SRGB: UInt32 = 146
comptime FORMAT_ETC2_R8G8B8A8_UNORM: UInt32 = 151
comptime FORMAT_ETC2_R8G8B8A8_SRGB: UInt32 = 152
comptime FORMAT_ASTC_4x4_UNORM: UInt32 = 157
comptime FORMAT_ASTC_4x4_SRGB: UInt32 = 158

comptime IMAGE_USAGE_TRANSFER_SRC: UInt32 = 1
comptime IMAGE_USAGE_SAMPLED: UInt32 = 4
comptime IMAGE_USAGE_STORAGE: UInt32 = 8
comptime IMAGE_USAGE_COLOR_ATTACHMENT: UInt32 = 16
comptime IMAGE_USAGE_DEPTH_ATTACHMENT: UInt32 = 32
comptime IMAGE_USAGE_TRANSIENT_ATTACHMENT: UInt32 = 0x40
comptime IMAGE_CREATE_CUBE_COMPATIBLE: UInt32 = 16
comptime IMAGE_VIEW_TYPE_2D: UInt32 = 1
comptime IMAGE_VIEW_TYPE_CUBE: UInt32 = 3
comptime ASPECT_DEPTH: UInt32 = 2

comptime LAYOUT_GENERAL: UInt32 = 1
comptime LAYOUT_COLOR_ATTACHMENT: UInt32 = 2
comptime LAYOUT_DEPTH_ATTACHMENT: UInt32 = 3
comptime LAYOUT_SHADER_READ_ONLY: UInt32 = 5
comptime LAYOUT_TRANSFER_SRC: UInt32 = 6

comptime STAGE_VERTEX_SHADER: UInt32 = 0x1
comptime STAGE_FRAGMENT_SHADER: UInt32 = 0x10
comptime STAGE_ALL_GRAPHICS: UInt32 = 0x1F
comptime STAGE_ALL_SHADERS: UInt32 = 0x31
comptime BIND_POINT_GRAPHICS: Int = 0

comptime PIPELINE_COLOR_ATTACHMENT_OUTPUT: Int = 0x400
comptime PIPELINE_EARLY_FRAGMENT_TESTS: Int = 0x100
comptime PIPELINE_LATE_FRAGMENT_TESTS: Int = 0x200
comptime PIPELINE_FRAGMENT_SHADER: Int = 0x80
comptime PIPELINE_VERTEX_SHADER: Int = 0x8
comptime PIPELINE_AS_BUILD_KHR: Int = 0x2000000

comptime ACCESS_COLOR_ATTACHMENT_WRITE: UInt32 = 0x100
comptime ACCESS_DEPTH_ATTACHMENT_READ: UInt32 = 0x200
comptime ACCESS_DEPTH_ATTACHMENT_WRITE: UInt32 = 0x400
comptime ACCESS_AS_READ_KHR: UInt32 = 0x200000
comptime ACCESS_AS_WRITE_KHR: UInt32 = 0x400000

comptime DESCRIPTOR_COMBINED_IMAGE_SAMPLER: UInt32 = 1
comptime DESCRIPTOR_STORAGE_IMAGE: UInt32 = 3
comptime DESCRIPTOR_ACCELERATION_STRUCTURE_KHR: UInt32 = 1000150000
comptime DESCRIPTOR_BINDING_UPDATE_AFTER_BIND: UInt32 = 1
comptime DESCRIPTOR_BINDING_PARTIALLY_BOUND: UInt32 = 4
comptime DESCRIPTOR_LAYOUT_UPDATE_AFTER_BIND_POOL: UInt32 = 2
comptime DESCRIPTOR_POOL_UPDATE_AFTER_BIND: UInt32 = 2

comptime COMPARE_LESS_OR_EQUAL: UInt32 = 3
comptime COMPARE_GREATER_OR_EQUAL: UInt32 = 6
comptime COMPARE_ALWAYS: UInt32 = 7
comptime LOAD_OP_LOAD: UInt32 = 0
comptime LOAD_OP_CLEAR: UInt32 = 1
comptime LOAD_OP_DONT_CARE: UInt32 = 2
comptime STORE_OP_STORE: UInt32 = 0
comptime STORE_OP_DONT_CARE: UInt32 = 1
comptime TOPOLOGY_TRIANGLE_LIST: UInt32 = 3
comptime CULL_MODE_NONE: UInt32 = 0
comptime CULL_MODE_FRONT: UInt32 = 1
comptime CULL_MODE_BACK: UInt32 = 2
comptime FRONT_FACE_CCW: UInt32 = 0
comptime FRONT_FACE_CW: UInt32 = 1
comptime SAMPLE_COUNT_1: UInt32 = 1
comptime FILTER_NEAREST: UInt32 = 0
comptime FILTER_LINEAR: UInt32 = 1
comptime SAMPLER_MIPMAP_LINEAR: UInt32 = 1
comptime ADDRESS_MODE_REPEAT: UInt32 = 0
comptime ADDRESS_MODE_CLAMP_TO_EDGE: UInt32 = 2
comptime DYNAMIC_STATE_VIEWPORT: UInt32 = 0
comptime DYNAMIC_STATE_SCISSOR: UInt32 = 1

comptime MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: UInt32 = 2
comptime BUFFER_USAGE_INDEX: UInt32 = 64
comptime BUFFER_USAGE_VERTEX: UInt32 = 128
comptime BUFFER_USAGE_DEVICE_ADDRESS: UInt32 = 131072
comptime BUFFER_USAGE_AS_BUILD_INPUT_KHR: UInt32 = 524288
comptime BUFFER_USAGE_AS_STORAGE_KHR: UInt32 = 1048576

comptime AS_TYPE_TOP_LEVEL_KHR: UInt32 = 0
comptime AS_TYPE_BOTTOM_LEVEL_KHR: UInt32 = 1
comptime GEOMETRY_TYPE_TRIANGLES_KHR: UInt32 = 0
comptime GEOMETRY_TYPE_INSTANCES_KHR: UInt32 = 2
comptime GEOMETRY_OPAQUE_BIT_KHR: UInt32 = 1
comptime BUILD_AS_ALLOW_UPDATE_KHR: UInt32 = 1
comptime BUILD_AS_ALLOW_COMPACTION_KHR: UInt32 = 2
comptime BUILD_AS_PREFER_FAST_TRACE_KHR: UInt32 = 4
comptime BUILD_AS_PREFER_FAST_BUILD_KHR: UInt32 = 8
comptime BUILD_AS_MODE_BUILD_KHR: UInt32 = 0
comptime BUILD_AS_MODE_UPDATE_KHR: UInt32 = 1
comptime BUILD_AS_TYPE_DEVICE_KHR: Int = 1
comptime COPY_AS_MODE_CLONE_KHR: UInt32 = 0
comptime COPY_AS_MODE_COMPACT_KHR: UInt32 = 1
comptime QUERY_TYPE_AS_COMPACTED_SIZE_KHR: UInt32 = 1000150000
comptime TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR: UInt32 = 1000150010
comptime INDEX_TYPE_UINT16: UInt32 = 0
comptime INDEX_TYPE_UINT32: UInt32 = 1


def put_float(address: Int, value: Float32):
    Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=address)[unsafe_offset=0] = value


@fieldwise_init
struct VkSpecConstant(Copyable, ImplicitlyCopyable, Movable):
    """Single 32-bit SPIR-V `OpSpecConstant` override (`SpecId` -> `UInt32` / `VkBool32` / bitcast `Float32`)."""
    var constant_id: UInt32
    var value: UInt32

    @staticmethod
    def from_bool(constant_id: UInt32, value: Bool) -> Self:
        return Self(constant_id, UInt32(1) if value else UInt32(0))

    @staticmethod
    def from_u32(constant_id: UInt32, value: UInt32) -> Self:
        return Self(constant_id, value)

    @staticmethod
    def from_f32(constant_id: UInt32, value: Float32) -> Self:
        return Self(constant_id, bitcast[DType.uint32](value))


@fieldwise_init
struct VkMemReq(Copyable, ImplicitlyCopyable, Movable):
    var size: Int
    var alignment: Int
    var memory_type_bits: UInt32

    def __init__(out self):
        self.size = 0
        self.alignment = 0
        self.memory_type_bits = 0


struct VulkanMemBlock(Movable):
    """64 MiB `VkDeviceMemory` slab sub-allocated via `OffsetAllocator` (keyed by memoryTypeIndex, BDA, and tiling)."""
    var memory: Int
    var memory_type_index: Int
    var size_bytes: Int
    var mapped_ptr: Int
    var bda: Bool
    var is_optimal_image: Bool
    var unit_bytes: Int
    var allocator: OffsetAllocator
    var live_allocs: Int
    var device: Int
    var fn_free_memory: Int
    var ctrl_ptr: Int

    def __init__(
        out self,
        memory: Int,
        memory_type_index: Int,
        size_bytes: Int,
        mapped_ptr: Int,
        bda: Bool,
        device: Int = 0,
        fn_free_memory: Int = 0,
        ctrl_ptr: Int = 0,
        is_optimal_image: Bool = False,
        unit_bytes: Int = VK_SUBALLOC_UNIT_BYTES,
    ):
        var eff_unit = unit_bytes if unit_bytes > 0 else VK_SUBALLOC_UNIT_BYTES
        self.memory = memory
        self.memory_type_index = memory_type_index
        self.size_bytes = size_bytes
        self.mapped_ptr = mapped_ptr
        self.bda = bda
        self.is_optimal_image = is_optimal_image
        self.unit_bytes = eff_unit
        self.allocator = OffsetAllocator(UInt32(max(1, size_bytes // eff_unit)), 8192)
        self.live_allocs = 0
        self.device = device
        self.fn_free_memory = fn_free_memory
        self.ctrl_ptr = ctrl_ptr
        if self.ctrl_ptr != 0:
            _vk_ctrl_ptr(self.ctrl_ptr)[unsafe_offset=0].ref_count += 1

    def __moveinit__(out self, deinit existing: Self):
        self.memory = existing.memory
        self.memory_type_index = existing.memory_type_index
        self.size_bytes = existing.size_bytes
        self.mapped_ptr = existing.mapped_ptr
        self.bda = existing.bda
        self.is_optimal_image = existing.is_optimal_image
        self.unit_bytes = existing.unit_bytes
        self.allocator = existing.allocator^
        self.live_allocs = existing.live_allocs
        self.device = existing.device
        self.fn_free_memory = existing.fn_free_memory
        self.ctrl_ptr = existing.ctrl_ptr
        existing.memory = 0
        existing.mapped_ptr = 0
        existing.size_bytes = 0
        existing.live_allocs = 0
        existing.device = 0
        existing.fn_free_memory = 0
        existing.ctrl_ptr = 0

    def __deinit__(deinit self):
        if self.ctrl_ptr != 0:
            _vk_ctrl_release_mem_block(self.ctrl_ptr, self.memory)


@always_inline
def _vk_block_ptr(addr: Int) -> Pointer[VulkanMemBlock, MutAnyOrigin]:
    return Pointer[VulkanMemBlock, MutAnyOrigin](unsafe_from_address=addr)


struct _VkDeviceControlBlock:
    var ref_count: Int
    var device_alive: Bool
    var device: Int
    var fn_destroy_buffer: Int
    var fn_free_memory: Int
    var fn_destroy_image: Int
    var fn_destroy_image_view: Int
    var fn_destroy_accel: Int
    var mem_blocks: List[Int]

    def __init__(out self, device: Int):
        self.ref_count = 1
        self.device_alive = True
        self.device = device
        self.fn_destroy_buffer = 0
        self.fn_free_memory = 0
        self.fn_destroy_image = 0
        self.fn_destroy_image_view = 0
        self.fn_destroy_accel = 0
        self.mem_blocks = List[Int]()


@always_inline
def _vk_ctrl_ptr(addr: Int) -> Pointer[_VkDeviceControlBlock, MutAnyOrigin]:
    return Pointer[_VkDeviceControlBlock, MutAnyOrigin](unsafe_from_address=addr)


def _vk_ctrl_destroy_mem_blocks(mut ctrl: _VkDeviceControlBlock):
    for addr in ctrl.mem_blocks:
        if addr != 0:
            var p = _vk_block_ptr(addr)
            var blk = __get_address_as_owned_value(p._mlir_value)
            if blk.memory != 0 and ctrl.device != 0 and ctrl.fn_free_memory != 0:
                _ = call3(ctrl.fn_free_memory, ctrl.device, blk.memory, 0)
            blk.memory = 0
            blk.device = 0
            if blk.ctrl_ptr != 0:
                blk.ctrl_ptr = 0
                ctrl.ref_count -= 1
            _ = blk^
            external_call["free", NoneType](addr)
    ctrl.mem_blocks.clear()


def _vk_ctrl_subfree(mut ctrl: _VkDeviceControlBlock, vk_memory: Int, block_idx: Int, byte_offset: Int, oa_meta: UInt32):
    if block_idx == -2:
        return
    if block_idx >= 0 and block_idx < len(ctrl.mem_blocks):
        var addr = ctrl.mem_blocks[block_idx]
        if addr != 0:
            var blk_mt = 0
            var blk_bda = False
            var blk_opt = False
            var is_empty = False
            ref blk = _vk_block_ptr(addr)[unsafe_offset=0]
            var unit = blk.unit_bytes if blk.unit_bytes > 0 else VK_SUBALLOC_UNIT_BYTES
            blk.allocator.free(OffsetAllocation(UInt32(byte_offset // unit), oa_meta))
            if blk.live_allocs > 0:
                blk.live_allocs -= 1
            if blk.live_allocs == 0:
                blk_mt = blk.memory_type_index
                blk_bda = blk.bda
                blk_opt = blk.is_optimal_image
                is_empty = True
            if is_empty:
                # Retain at most 1 warm empty slab per `(memory_type_index, bda, is_optimal_image)` bucket;
                # release any additional empty slabs immediately so VRAM eviction returns driver memory.
                var has_other_warm = False
                for other_idx in range(len(ctrl.mem_blocks)):
                    if other_idx == block_idx:
                        continue
                    var other_addr = ctrl.mem_blocks[other_idx]
                    if other_addr == 0:
                        continue
                    ref other = _vk_block_ptr(other_addr)[unsafe_offset=0]
                    if (
                        other.live_allocs == 0
                        and other.memory_type_index == blk_mt
                        and other.bda == blk_bda
                        and other.is_optimal_image == blk_opt
                    ):
                        has_other_warm = True
                        break
                if has_other_warm:
                    ctrl.mem_blocks[block_idx] = 0
                    var p = _vk_block_ptr(addr)
                    var owned_blk = __get_address_as_owned_value(p._mlir_value)
                    if owned_blk.memory != 0 and ctrl.device != 0 and ctrl.fn_free_memory != 0:
                        _ = call3(ctrl.fn_free_memory, ctrl.device, owned_blk.memory, 0)
                    owned_blk.memory = 0
                    owned_blk.device = 0
                    if owned_blk.ctrl_ptr != 0:
                        owned_blk.ctrl_ptr = 0
                        ctrl.ref_count -= 1
                    _ = owned_blk^
                    external_call["free", NoneType](addr)
        return
    if vk_memory != 0 and ctrl.device != 0 and ctrl.fn_free_memory != 0:
        _ = call3(ctrl.fn_free_memory, ctrl.device, vk_memory, 0)


def _vk_ctrl_free_block(ctrl_addr: Int):
    if ctrl_addr == 0:
        return
    var p = _vk_ctrl_ptr(ctrl_addr)
    var ctrl = __get_address_as_owned_value(p._mlir_value)
    _vk_ctrl_destroy_mem_blocks(ctrl)
    _ = ctrl^
    external_call["free", NoneType](ctrl_addr)


def _vk_ctrl_release_buffer(
    ctrl_addr: Int,
    vk_buffer: Int,
    vk_memory: Int,
    mem_offset: Int,
    block_idx: Int,
    oa_meta: UInt32,
    already_destroyed: Bool,
) abi("C") -> Int32:
    if ctrl_addr == 0:
        return 0
    ref ctrl = _vk_ctrl_ptr(ctrl_addr)[unsafe_offset=0]
    if not already_destroyed and ctrl.device_alive and ctrl.device != 0:
        if vk_buffer != 0 and ctrl.fn_destroy_buffer != 0:
            _ = call3(ctrl.fn_destroy_buffer, ctrl.device, vk_buffer, 0)
        _vk_ctrl_subfree(ctrl, vk_memory, block_idx, mem_offset, oa_meta)
    ctrl.ref_count -= 1
    if ctrl.ref_count <= 0:
        _vk_ctrl_free_block(ctrl_addr)
    return 0


def _vk_ctrl_release_image(
    ctrl_addr: Int,
    image: Int,
    view: Int,
    memory: Int,
    mem_offset: Int,
    block_idx: Int,
    oa_meta: UInt32,
):
    if ctrl_addr == 0:
        return
    ref ctrl = _vk_ctrl_ptr(ctrl_addr)[unsafe_offset=0]
    if ctrl.device_alive and ctrl.device != 0:
        if view != 0 and ctrl.fn_destroy_image_view != 0:
            _ = call3(ctrl.fn_destroy_image_view, ctrl.device, view, 0)
        if image != 0 and ctrl.fn_destroy_image != 0:
            _ = call3(ctrl.fn_destroy_image, ctrl.device, image, 0)
        if memory != 0:
            _vk_ctrl_subfree(ctrl, memory, block_idx, mem_offset, oa_meta)
    ctrl.ref_count -= 1
    if ctrl.ref_count <= 0:
        _vk_ctrl_free_block(ctrl_addr)


def _vk_ctrl_release_accel(ctrl_addr: Int, handle: Int):
    if ctrl_addr == 0:
        return
    ref ctrl = _vk_ctrl_ptr(ctrl_addr)[unsafe_offset=0]
    if ctrl.device_alive and ctrl.device != 0:
        if handle != 0 and ctrl.fn_destroy_accel != 0:
            _ = call3(ctrl.fn_destroy_accel, ctrl.device, handle, 0)
    ctrl.ref_count -= 1
    if ctrl.ref_count <= 0:
        _vk_ctrl_free_block(ctrl_addr)


def _vk_ctrl_release_mem_block(ctrl_addr: Int, memory: Int):
    if ctrl_addr == 0:
        return
    ref ctrl = _vk_ctrl_ptr(ctrl_addr)[unsafe_offset=0]
    if ctrl.device_alive and ctrl.device != 0:
        if memory != 0 and ctrl.fn_free_memory != 0:
            _ = call3(ctrl.fn_free_memory, ctrl.device, memory, 0)
    ctrl.ref_count -= 1
    if ctrl.ref_count <= 0:
        _vk_ctrl_free_block(ctrl_addr)


struct VulkanImage(Movable):
    var image: Int
    var view: Int
    var memory: Int
    var memory_offset: Int
    var suballoc_block: Int
    var suballoc_meta: UInt32
    var format: UInt32
    var width: Int
    var height: Int
    var mip_levels: Int
    var layers: Int
    var layout: UInt32
    var memory_bytes: Int
    var ctrl_ptr: Int

    def __init__(out self):
        self.image = 0
        self.view = 0
        self.memory = 0
        self.memory_offset = 0
        self.suballoc_block = -1
        self.suballoc_meta = OA_UNUSED
        self.format = 0
        self.width = 0
        self.height = 0
        self.mip_levels = 1
        self.layers = 1
        self.layout = LAYOUT_UNDEFINED
        self.memory_bytes = 0
        self.ctrl_ptr = 0

    def __moveinit__(out self, deinit existing: Self):
        self.image = existing.image
        self.view = existing.view
        self.memory = existing.memory
        self.memory_offset = existing.memory_offset
        self.suballoc_block = existing.suballoc_block
        self.suballoc_meta = existing.suballoc_meta
        self.format = existing.format
        self.width = existing.width
        self.height = existing.height
        self.mip_levels = existing.mip_levels
        self.layers = existing.layers
        self.layout = existing.layout
        self.memory_bytes = existing.memory_bytes
        self.ctrl_ptr = existing.ctrl_ptr
        existing.image = 0
        existing.view = 0
        existing.memory = 0
        existing.memory_offset = 0
        existing.suballoc_block = -1
        existing.suballoc_meta = OA_UNUSED
        existing.memory_bytes = 0
        existing.ctrl_ptr = 0

    def __deinit__(deinit self):
        if self.ctrl_ptr != 0:
            _vk_ctrl_release_image(
                self.ctrl_ptr,
                self.image,
                self.view,
                self.memory,
                self.memory_offset,
                self.suballoc_block,
                self.suballoc_meta,
            )


struct VulkanAccelStruct(Movable):
    var handle: Int
    var buffer: GpuBuffer
    var device_address: UInt64
    var ctrl_ptr: Int

    def __init__(out self):
        self.handle = 0
        self.buffer = GpuBuffer()
        self.device_address = 0
        self.ctrl_ptr = 0

    def __moveinit__(out self, deinit existing: Self):
        self.handle = existing.handle
        self.device_address = existing.device_address
        self.ctrl_ptr = existing.ctrl_ptr
        existing.handle = 0
        existing.device_address = 0
        existing.ctrl_ptr = 0
        self.buffer = existing.buffer^

    def __deinit__(deinit self):
        if self.ctrl_ptr != 0:
            _vk_ctrl_release_accel(self.ctrl_ptr, self.handle)


struct SwapchainHandle(Movable):
    var surface: Int
    var swapchain: Int
    var vk_swapchain: Int
    var width: Int
    var height: Int
    var format: UInt32
    var color_space: UInt32
    var present_mode: UInt32
    var image_count: Int
    var is_hdr: Bool

    def __init__(out self):
        self.surface = 0
        self.swapchain = 0
        self.vk_swapchain = 0
        self.width = 0
        self.height = 0
        self.format = FORMAT_B8G8R8A8_UNORM
        self.color_space = COLOR_SPACE_SRGB_NONLINEAR
        self.present_mode = PRESENT_FIFO
        self.image_count = 0
        self.is_hdr = False

    def __moveinit__(out self, deinit existing: Self):
        self.surface = existing.surface
        self.swapchain = existing.swapchain
        self.vk_swapchain = existing.vk_swapchain
        self.width = existing.width
        self.height = existing.height
        self.format = existing.format
        self.color_space = existing.color_space
        self.present_mode = existing.present_mode
        self.image_count = existing.image_count
        self.is_hdr = existing.is_hdr
        existing.surface = 0
        existing.swapchain = 0
        existing.vk_swapchain = 0
        existing.width = 0
        existing.height = 0
        existing.image_count = 0
        existing.is_hdr = False

    def __deinit__(deinit self):
        pass

    def __init__(
        out self,
        surface: Int,
        swapchain: Int,
        width: Int,
        height: Int,
        format: UInt32,
        color_space: UInt32,
        present_mode: UInt32,
        image_count: Int,
        is_hdr: Bool,
    ):
        self.surface = surface
        self.swapchain = swapchain
        self.vk_swapchain = swapchain
        self.width = width
        self.height = height
        self.format = format
        self.color_space = color_space
        self.present_mode = present_mode
        self.image_count = image_count
        self.is_hdr = is_hdr

    def active(self) -> Bool:
        return self.swapchain != 0


def put32(address: Int, value: UInt32):
    Pointer[UInt32, origin=MutAnyOrigin](unsafe_from_address=address)[unsafe_offset=0] = value


def put64(address: Int, value: Int):
    Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=address)[unsafe_offset=0] = value


def get32(address: Int) -> UInt32:
    return Pointer[UInt32, origin=MutAnyOrigin](unsafe_from_address=address)[unsafe_offset=0]


def get64(address: Int) -> Int:
    return Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=address)[unsafe_offset=0]


def get_float(address: Int) -> Float32:
    return Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=address)[unsafe_offset=0]


def call1(f: Int, a: Int) -> Int32:
    var slot = f
    return Pointer(to=slot).unsafe_bitcast[Call1]()[unsafe_offset=0](a)


def call2(f: Int, a: Int, b: Int) -> Int32:
    var slot = f
    return Pointer(to=slot).unsafe_bitcast[Call2]()[unsafe_offset=0](a, b)


def call3(f: Int, a: Int, b: Int, c: Int) -> Int32:
    var slot = f
    return Pointer(to=slot).unsafe_bitcast[Call3]()[unsafe_offset=0](a, b, c)


def call4(f: Int, a: Int, b: Int, c: Int, d: Int) -> Int32:
    var slot = f
    return Pointer(to=slot).unsafe_bitcast[Call4]()[unsafe_offset=0](a, b, c, d)


def call5(f: Int, a: Int, b: Int, c: Int, d: Int, e: Int) -> Int32:
    var slot = f
    return Pointer(to=slot).unsafe_bitcast[Call5]()[unsafe_offset=0](a, b, c, d, e)


def call6(f: Int, a: Int, b: Int, c: Int, d: Int, e: Int, g: Int) -> Int32:
    var slot = f
    return Pointer(to=slot).unsafe_bitcast[Call6]()[unsafe_offset=0](a, b, c, d, e, g)


def call7(f: Int, a: Int, b: Int, c: Int, d: Int, e: Int, g: Int, h: Int) -> Int32:
    var slot = f
    return Pointer(to=slot).unsafe_bitcast[Call7]()[unsafe_offset=0](a, b, c, d, e, g, h)


def call8(f: Int, a: Int, b: Int, c: Int, d: Int, e: Int, g: Int, h: Int, i: Int) -> Int32:
    var slot = f
    return Pointer(to=slot).unsafe_bitcast[Call8]()[unsafe_offset=0](a, b, c, d, e, g, h, i)


def call9(f: Int, a: Int, b: Int, c: Int, d: Int, e: Int, g: Int, h: Int, i: Int, j: Int) -> Int32:
    var slot = f
    return Pointer(to=slot).unsafe_bitcast[Call9]()[unsafe_offset=0](a, b, c, d, e, g, h, i, j)


def call10(f: Int, a: Int, b: Int, c: Int, d: Int, e: Int, g: Int, h: Int, i: Int, j: Int, k: Int) -> Int32:
    var slot = f
    return Pointer(to=slot).unsafe_bitcast[Call10]()[unsafe_offset=0](a, b, c, d, e, g, h, i, j, k)


def lookup(f: Int, a: Int, b: Int) -> Int:
    var slot = f
    return Pointer(to=slot).unsafe_bitcast[Lookup]()[unsafe_offset=0](a, b)


def choose_display_mode(widths: List[Int], heights: List[Int], refresh_mhz: List[Int], want_width: Int, want_height: Int, want_mhz: Int) -> Int:
    """The Vulkan display mode for a KMS mode: same size, closest refresh. Without
    a size match, the largest. -1 when there are none."""
    var best = -1
    for index in range(len(widths)):
        if widths[index] != want_width or heights[index] != want_height:
            continue
        if best < 0 or abs(refresh_mhz[index] - want_mhz) < abs(refresh_mhz[best] - want_mhz):
            best = index
    if best >= 0:
        return best
    for index in range(len(widths)):
        if best < 0 or widths[index] * heights[index] > widths[best] * heights[best]:
            best = index
    return best


def c_string(address: Int) -> String:
    if address == 0:
        return ""
    var bytes = List[UInt8]()
    var pointer = Pointer[UInt8, origin=MutAnyOrigin](unsafe_from_address=address)
    var index = 0
    while pointer[unsafe_offset=index] != 0:
        bytes.append(pointer[unsafe_offset=index])
        index += 1
    return String(unsafe_from_utf8=bytes)


def on_debug_message(severity: UInt32, types: UInt32, data: Int, user: Int) abi("C") -> UInt32:
    """The validation layers report here. Word 0 of `user` counts the errors, word 1
    the warnings, and tests fail on either."""
    var counter = user + (0 if (severity & SEVERITY_ERROR) != 0 else 8)
    put64(counter, get64(counter) + 1)
    if get64(user) + get64(user + 8) <= MAX_REPORTED_MESSAGES:
        print("VULKAN_VALIDATION " + c_string(get64(data + 40)))
    return 0  # never abort the call that was being checked


@fieldwise_init
struct VkHdrMasteringMetadata(Copyable, ImplicitlyCopyable, Movable):
    """CTA-861.3 / SMPTE ST 2086 mastering display & content light metadata for `VK_EXT_hdr_metadata`."""
    var red_x: Float32
    var red_y: Float32
    var green_x: Float32
    var green_y: Float32
    var blue_x: Float32
    var blue_y: Float32
    var white_x: Float32
    var white_y: Float32
    var max_luminance: Float32
    var min_luminance: Float32
    var max_cll: Float32
    var max_fall: Float32

    @staticmethod
    def bt2020_hdr10(
        peak_nits: Float32 = 1000.0,
        min_nits: Float32 = 0.0005,
        max_cll: Float32 = 1000.0,
        max_fall: Float32 = 400.0,
    ) -> Self:
        """Standard Rec.2020 / D65 HDR10 mastering primaries."""
        return Self(
            Float32(0.708), Float32(0.292),
            Float32(0.170), Float32(0.797),
            Float32(0.131), Float32(0.046),
            Float32(0.3127), Float32(0.3290),
            peak_nits, min_nits, max_cll, max_fall,
        )

    @staticmethod
    def rec709_scrgb(
        peak_nits: Float32 = 1000.0,
        min_nits: Float32 = 0.0005,
        max_cll: Float32 = 1000.0,
        max_fall: Float32 = 250.0,
    ) -> Self:
        """Rec.709 / D65 primaries for extended linear scRGB displays."""
        return Self(
            Float32(0.640), Float32(0.330),
            Float32(0.300), Float32(0.600),
            Float32(0.150), Float32(0.060),
            Float32(0.3127), Float32(0.3290),
            peak_nits, min_nits, max_cll, max_fall,
        )


@fieldwise_init
struct VkMemoryBarrier2Desc(Copyable, ImplicitlyCopyable, Movable):
    var src_stage: Int
    var src_access: Int
    var dst_stage: Int
    var dst_access: Int


@fieldwise_init
struct VkBufferBarrier2Desc(Copyable, ImplicitlyCopyable, Movable):
    var buffer: Int
    var offset: Int
    var size: Int
    var src_stage: Int
    var src_access: Int
    var dst_stage: Int
    var dst_access: Int
    var src_queue_family: UInt32
    var dst_queue_family: UInt32


@fieldwise_init
struct VkImageBarrier2Desc(Copyable, ImplicitlyCopyable, Movable):
    var image: Int
    var old_layout: UInt32
    var new_layout: UInt32
    var src_stage: Int
    var src_access: Int
    var dst_stage: Int
    var dst_access: Int
    var aspect: UInt32
    var base_mip: UInt32
    var mip_count: UInt32
    var base_layer: UInt32
    var layer_count: UInt32
    var src_queue_family: UInt32
    var dst_queue_family: UInt32


@fieldwise_init
struct VkSubmit2SemaphoreDesc(Copyable, ImplicitlyCopyable, Movable):
    """Vulkan 1.3 `VkSemaphoreSubmitInfo` descriptor with 64-bit `VkPipelineStageFlags2`."""
    var semaphore: Int
    var value: UInt64
    var stage_mask: Int
    var device_index: UInt32


struct VkBarrierBatch(Copyable, Movable):
    """Coalesces multiple memory, buffer, and image barriers into a single `VkDependencyInfo`."""
    var memory_barriers: List[VkMemoryBarrier2Desc]
    var buffer_barriers: List[VkBufferBarrier2Desc]
    var image_barriers: List[VkImageBarrier2Desc]
    var dependency_flags: UInt32

    def __init__(out self):
        self.memory_barriers = List[VkMemoryBarrier2Desc]()
        self.buffer_barriers = List[VkBufferBarrier2Desc]()
        self.image_barriers = List[VkImageBarrier2Desc]()
        self.dependency_flags = 0

    def clear(mut self):
        self.memory_barriers.clear()
        self.buffer_barriers.clear()
        self.image_barriers.clear()
        self.dependency_flags = 0

    def total_count(self) -> Int:
        return len(self.memory_barriers) + len(self.buffer_barriers) + len(self.image_barriers)

    def add_memory(mut self, src_stage: Int, src_access: Int, dst_stage: Int, dst_access: Int):
        if len(self.memory_barriers) > 0:
            self.memory_barriers[0].src_stage |= src_stage
            self.memory_barriers[0].src_access |= src_access
            self.memory_barriers[0].dst_stage |= dst_stage
            self.memory_barriers[0].dst_access |= dst_access
            return
        self.memory_barriers.append(VkMemoryBarrier2Desc(src_stage, src_access, dst_stage, dst_access))

    def add_buffer(
        mut self,
        buffer: Int,
        offset: Int,
        size: Int,
        src_stage: Int,
        src_access: Int,
        dst_stage: Int,
        dst_access: Int,
        src_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
    ):
        var sq = src_queue_family
        var dq = dst_queue_family
        if sq == dq:
            sq = VK_QUEUE_FAMILY_IGNORED
            dq = VK_QUEUE_FAMILY_IGNORED
        for i in range(len(self.buffer_barriers)):
            if (
                self.buffer_barriers[i].buffer == buffer
                and self.buffer_barriers[i].offset == offset
                and self.buffer_barriers[i].size == size
                and self.buffer_barriers[i].src_queue_family == sq
                and self.buffer_barriers[i].dst_queue_family == dq
            ):
                self.buffer_barriers[i].src_stage |= src_stage
                self.buffer_barriers[i].src_access |= src_access
                self.buffer_barriers[i].dst_stage |= dst_stage
                self.buffer_barriers[i].dst_access |= dst_access
                return
        self.buffer_barriers.append(
            VkBufferBarrier2Desc(buffer, offset, size, src_stage, src_access, dst_stage, dst_access, sq, dq)
        )

    def has_image_layout_conflict(self, image: Int) -> Bool:
        if image == 0:
            return False
        for i in range(len(self.image_barriers)):
            if self.image_barriers[i].image == image:
                return True
        return False

    def add_image(
        mut self,
        image: Int,
        old_layout: UInt32,
        new_layout: UInt32,
        src_stage: Int,
        src_access: Int,
        dst_stage: Int,
        dst_access: Int,
        aspect: UInt32 = ASPECT_COLOR,
        base_mip: UInt32 = 0,
        mip_count: UInt32 = 1,
        base_layer: UInt32 = 0,
        layer_count: UInt32 = 1,
        src_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
    ):
        var sq = src_queue_family
        var dq = dst_queue_family
        if sq == dq:
            sq = VK_QUEUE_FAMILY_IGNORED
            dq = VK_QUEUE_FAMILY_IGNORED
        for i in range(len(self.image_barriers)):
            if (
                self.image_barriers[i].image == image
                and self.image_barriers[i].old_layout == old_layout
                and self.image_barriers[i].new_layout == new_layout
                and self.image_barriers[i].aspect == aspect
                and self.image_barriers[i].base_mip == base_mip
                and self.image_barriers[i].mip_count == mip_count
                and self.image_barriers[i].base_layer == base_layer
                and self.image_barriers[i].layer_count == layer_count
                and self.image_barriers[i].src_queue_family == sq
                and self.image_barriers[i].dst_queue_family == dq
            ):
                self.image_barriers[i].src_stage |= src_stage
                self.image_barriers[i].src_access |= src_access
                self.image_barriers[i].dst_stage |= dst_stage
                self.image_barriers[i].dst_access |= dst_access
                return
        self.image_barriers.append(
            VkImageBarrier2Desc(
                image,
                old_layout,
                new_layout,
                src_stage,
                src_access,
                dst_stage,
                dst_access,
                aspect,
                base_mip,
                mip_count,
                base_layer,
                layer_count,
                sq,
                dq,
            )
        )

    def has_queue_ownership_transfer(self) -> Bool:
        for i in range(len(self.buffer_barriers)):
            if (
                self.buffer_barriers[i].src_queue_family != VK_QUEUE_FAMILY_IGNORED
                and self.buffer_barriers[i].dst_queue_family != VK_QUEUE_FAMILY_IGNORED
                and self.buffer_barriers[i].src_queue_family != self.buffer_barriers[i].dst_queue_family
            ):
                return True
        for i in range(len(self.image_barriers)):
            if (
                self.image_barriers[i].src_queue_family != VK_QUEUE_FAMILY_IGNORED
                and self.image_barriers[i].dst_queue_family != VK_QUEUE_FAMILY_IGNORED
                and self.image_barriers[i].src_queue_family != self.image_barriers[i].dst_queue_family
            ):
                return True
        return False


def _pack_barrier_batch_to_arena(
    batch: VkBarrierBatch, arena_base: Int, mut arena_used: Int, arena_cap: Int
) -> Int:
    """Packs `batch` into a single contiguous `VkDependencyInfo` inside `[arena_base..arena_base+arena_cap)`.
    Returns pointer to `VkDependencyInfo`, or `0` if batch is empty or arena is insufficient."""
    var n_mem = len(batch.memory_barriers)
    var n_buf = len(batch.buffer_barriers)
    var n_img = len(batch.image_barriers)
    if n_mem == 0 and n_buf == 0 and n_img == 0:
        return 0
    var need = 64 + n_mem * 48 + n_buf * 80 + n_img * 96 + 64
    if arena_base == 0 or arena_used + need > arena_cap:
        return 0
    var cur = (arena_used + 7) & ~7
    var dep_ptr = arena_base + cur
    cur += 64
    var mem_ptr = 0
    if n_mem > 0:
        mem_ptr = arena_base + cur
        cur += n_mem * 48
    var buf_ptr = 0
    if n_buf > 0:
        buf_ptr = arena_base + cur
        cur += n_buf * 80
    var img_ptr = 0
    if n_img > 0:
        img_ptr = arena_base + cur
        cur += n_img * 96
    arena_used = cur

    _ = external_call["memset", Int](dep_ptr, Int32(0), cur - (dep_ptr - arena_base))
    for i in range(n_mem):
        ref m = batch.memory_barriers[i]
        var p = mem_ptr + i * 48
        put32(p, TYPE_MEMORY_BARRIER_2)
        put64(p + 16, m.src_stage)
        put64(p + 24, m.src_access)
        put64(p + 32, m.dst_stage)
        put64(p + 40, m.dst_access)
    for i in range(n_buf):
        ref b = batch.buffer_barriers[i]
        var p = buf_ptr + i * 80
        var sz = b.size if b.size > 0 else WHOLE_SIZE
        put32(p, TYPE_BUFFER_MEMORY_BARRIER_2)
        put64(p + 16, b.src_stage)
        put64(p + 24, b.src_access)
        put64(p + 32, b.dst_stage)
        put64(p + 40, b.dst_access)
        put32(p + 48, b.src_queue_family)
        put32(p + 52, b.dst_queue_family)
        put64(p + 56, b.buffer)
        put64(p + 64, b.offset)
        put64(p + 72, sz)
    for i in range(n_img):
        ref im = batch.image_barriers[i]
        var p = img_ptr + i * 96
        put32(p, TYPE_IMAGE_MEMORY_BARRIER_2)
        put64(p + 16, im.src_stage)
        put64(p + 24, im.src_access)
        put64(p + 32, im.dst_stage)
        put64(p + 40, im.dst_access)
        put32(p + 48, im.old_layout)
        put32(p + 52, im.new_layout)
        put32(p + 56, im.src_queue_family)
        put32(p + 60, im.dst_queue_family)
        put64(p + 64, im.image)
        put32(p + 72, im.aspect)
        put32(p + 76, im.base_mip)
        put32(p + 80, im.mip_count)
        put32(p + 84, im.base_layer)
        put32(p + 88, im.layer_count)

    put32(dep_ptr, TYPE_DEPENDENCY_INFO)
    put32(dep_ptr + 16, batch.dependency_flags)
    put32(dep_ptr + 20, UInt32(n_mem))
    put64(dep_ptr + 24, mem_ptr)
    put32(dep_ptr + 32, UInt32(n_buf))
    put64(dep_ptr + 40, buf_ptr)
    put32(dep_ptr + 48, UInt32(n_img))
    put64(dep_ptr + 56, img_ptr)
    return dep_ptr


struct CommandRecorder(Movable):
    """Per-thread Vulkan command recorder with an isolated bump scratch arena & Sync2 barrier batcher.

    Completely decoupled from `VulkanGpu`'s shared `arena`, enabling parallel command-buffer
    recording across `JobPool` worker threads without data races or shared-arena rewinds.
    """
    var cmd_buffer: Int
    var queue_family: UInt32
    var has_sync2: Bool
    var is_secondary: Bool
    var arena: Int
    var arena_capacity: Int
    var arena_used: Int
    var fn_begin_commands: Int
    var fn_end_commands: Int
    var fn_reset_commands: Int
    var fn_cmd_execute_commands: Int
    var fn_bind_pipeline: Int
    var fn_bind_descriptor_sets: Int
    var fn_push_constants: Int
    var fn_dispatch: Int
    var fn_dispatch_indirect: Int
    var fn_pipeline_barrier: Int
    var fn_pipeline_barrier2: Int
    var fn_copy_buffer: Int
    var fn_cmd_fill_buffer: Int
    var fn_cmd_draw: Int
    var fn_cmd_draw_indexed: Int
    var fn_cmd_bind_index_buffer: Int
    var fn_cmd_bind_vertex_buffers: Int
    var fn_cmd_set_viewport: Int
    var fn_cmd_set_scissor: Int
    var fn_reset_command_pool: Int
    var fn_begin_rendering: Int
    var fn_end_rendering: Int
    var fn_draw_indirect: Int
    var fn_draw_indexed_indirect: Int
    var fn_draw_indexed_indirect_count: Int
    var fn_draw_indirect_count: Int
    var fn_write_timestamp: Int
    var fn_copy_buffer_to_image: Int
    var query_pool: Int
    var overflow_slabs: List[Int]
    var overflow_allocs: Int
    var batch: VkBarrierBatch
    var recorded_commands: Int
    var barrier_batches_flushed: Int
    var total_barriers_flushed: Int

    def __init__(
        out self,
        cmd_buffer: Int = 0,
        queue_family: UInt32 = 0,
        has_sync2: Bool = True,
        arena_bytes: Int = 65536,
    ):
        self.cmd_buffer = cmd_buffer
        self.queue_family = queue_family
        self.has_sync2 = has_sync2
        self.is_secondary = False
        self.arena_capacity = max(4096, arena_bytes)
        self.arena = external_call["calloc", Int](Int(1), self.arena_capacity)
        self.arena_used = 0
        self.fn_begin_commands = 0
        self.fn_end_commands = 0
        self.fn_reset_commands = 0
        self.fn_cmd_execute_commands = 0
        self.fn_bind_pipeline = 0
        self.fn_bind_descriptor_sets = 0
        self.fn_push_constants = 0
        self.fn_dispatch = 0
        self.fn_dispatch_indirect = 0
        self.fn_pipeline_barrier = 0
        self.fn_pipeline_barrier2 = 0
        self.fn_copy_buffer = 0
        self.fn_cmd_fill_buffer = 0
        self.fn_cmd_draw = 0
        self.fn_cmd_draw_indexed = 0
        self.fn_cmd_bind_index_buffer = 0
        self.fn_cmd_bind_vertex_buffers = 0
        self.fn_cmd_set_viewport = 0
        self.fn_cmd_set_scissor = 0
        self.fn_reset_command_pool = 0
        self.fn_begin_rendering = 0
        self.fn_end_rendering = 0
        self.fn_draw_indirect = 0
        self.fn_draw_indexed_indirect = 0
        self.fn_draw_indexed_indirect_count = 0
        self.fn_draw_indirect_count = 0
        self.fn_write_timestamp = 0
        self.fn_copy_buffer_to_image = 0
        self.query_pool = 0
        self.overflow_slabs = List[Int]()
        self.overflow_allocs = 0
        self.batch = VkBarrierBatch()
        self.recorded_commands = 0
        self.barrier_batches_flushed = 0
        self.total_barriers_flushed = 0

    def __moveinit__(out self, deinit existing: Self):
        self.cmd_buffer = existing.cmd_buffer
        self.queue_family = existing.queue_family
        self.has_sync2 = existing.has_sync2
        self.is_secondary = existing.is_secondary
        self.arena = existing.arena
        self.arena_capacity = existing.arena_capacity
        self.arena_used = existing.arena_used
        self.fn_begin_commands = existing.fn_begin_commands
        self.fn_end_commands = existing.fn_end_commands
        self.fn_reset_commands = existing.fn_reset_commands
        self.fn_cmd_execute_commands = existing.fn_cmd_execute_commands
        self.fn_bind_pipeline = existing.fn_bind_pipeline
        self.fn_bind_descriptor_sets = existing.fn_bind_descriptor_sets
        self.fn_push_constants = existing.fn_push_constants
        self.fn_dispatch = existing.fn_dispatch
        self.fn_dispatch_indirect = existing.fn_dispatch_indirect
        self.fn_pipeline_barrier = existing.fn_pipeline_barrier
        self.fn_pipeline_barrier2 = existing.fn_pipeline_barrier2
        self.fn_copy_buffer = existing.fn_copy_buffer
        self.fn_cmd_fill_buffer = existing.fn_cmd_fill_buffer
        self.fn_cmd_draw = existing.fn_cmd_draw
        self.fn_cmd_draw_indexed = existing.fn_cmd_draw_indexed
        self.fn_cmd_bind_index_buffer = existing.fn_cmd_bind_index_buffer
        self.fn_cmd_bind_vertex_buffers = existing.fn_cmd_bind_vertex_buffers
        self.fn_cmd_set_viewport = existing.fn_cmd_set_viewport
        self.fn_cmd_set_scissor = existing.fn_cmd_set_scissor
        self.fn_reset_command_pool = existing.fn_reset_command_pool
        self.fn_begin_rendering = existing.fn_begin_rendering
        self.fn_end_rendering = existing.fn_end_rendering
        self.fn_draw_indirect = existing.fn_draw_indirect
        self.fn_draw_indexed_indirect = existing.fn_draw_indexed_indirect
        self.fn_draw_indexed_indirect_count = existing.fn_draw_indexed_indirect_count
        self.fn_draw_indirect_count = existing.fn_draw_indirect_count
        self.fn_write_timestamp = existing.fn_write_timestamp
        self.fn_copy_buffer_to_image = existing.fn_copy_buffer_to_image
        self.query_pool = existing.query_pool
        self.overflow_slabs = existing.overflow_slabs^
        self.overflow_allocs = existing.overflow_allocs
        self.batch = existing.batch^
        self.recorded_commands = existing.recorded_commands
        self.barrier_batches_flushed = existing.barrier_batches_flushed
        self.total_barriers_flushed = existing.total_barriers_flushed
        existing.arena = 0
        existing.arena_capacity = 0
        existing.arena_used = 0
        existing.cmd_buffer = 0

    def _free_overflow_slabs(mut self):
        for i in range(len(self.overflow_slabs)):
            var p = self.overflow_slabs[i]
            if p != 0:
                external_call["free", NoneType](p)
        self.overflow_slabs.clear()

    def rebind(mut self, cmd_buffer: Int, queue_family: UInt32 = 0):
        """Reuses this pooled `CommandRecorder`'s scratch arena on another command buffer (zero calloc/free)."""
        self.cmd_buffer = cmd_buffer
        self.queue_family = queue_family
        self.arena_used = 0
        self._free_overflow_slabs()
        self.batch.clear()

    def __deinit__(deinit self):
        for i in range(len(self.overflow_slabs)):
            var p = self.overflow_slabs[i]
            if p != 0:
                external_call["free", NoneType](p)
        if self.arena != 0:
            external_call["free", NoneType](self.arena)

    def rewind(mut self):
        self.arena_used = 0
        if len(self.overflow_slabs) > 0:
            self._free_overflow_slabs()

    def scratch(mut self, bytes: Int) -> Int:
        var req = max(1, bytes)
        var aligned = (self.arena_used + 7) & ~7
        if self.arena != 0 and aligned + req <= self.arena_capacity:
            var ptr = self.arena + aligned
            _ = external_call["memset", Int](ptr, Int32(0), req)
            self.arena_used = aligned + req
            return ptr
        # Overflow-slab fallback: guarantees large batched barrier/descriptor arrays never fail silently (#001)
        var slab = external_call["calloc", Int](Int(1), max(4096, (req + 15) & ~15))
        if slab != 0:
            self.overflow_slabs.append(slab)
            self.overflow_allocs += 1
        return slab

    def begin(mut self, one_time: Bool = True) -> Bool:
        self.rewind()
        self.batch.clear()
        self.recorded_commands = 0
        if self.cmd_buffer == 0 or self.fn_begin_commands == 0:
            return True
        if self.fn_reset_commands != 0:
            _ = call2(self.fn_reset_commands, self.cmd_buffer, 0)
        var info = self.scratch(32)
        if info == 0:
            return False
        put32(info, TYPE_COMMAND_BUFFER_BEGIN_INFO)
        put32(info + 16, COMMAND_ONE_TIME if one_time else UInt32(0))
        return call2(self.fn_begin_commands, self.cmd_buffer, info) == SUCCESS

    def begin_secondary(
        mut self,
        inheritance: CommandBufferInheritanceInfo = CommandBufferInheritanceInfo(),
        flags: UInt32 = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    ) -> Bool:
        """Begins recording a `VK_COMMAND_BUFFER_LEVEL_SECONDARY` command buffer using this recorder's isolated arena."""
        self.rewind()
        self.batch.clear()
        self.recorded_commands = 0
        self.is_secondary = True
        if self.cmd_buffer == 0 or self.fn_begin_commands == 0:
            return True
        if self.fn_reset_commands != 0:
            _ = call2(self.fn_reset_commands, self.cmd_buffer, 0)
        var inh = self.scratch(56)
        var info = self.scratch(32)
        if inh == 0 or info == 0:
            return False
        put32(inh, TYPE_COMMAND_BUFFER_INHERITANCE_INFO)
        put64(inh + 8, inheritance.p_next)
        put64(inh + 16, inheritance.render_pass)
        put32(inh + 24, inheritance.subpass)
        put64(inh + 32, inheritance.framebuffer)
        put32(inh + 40, inheritance.occlusion_query_enable)
        put32(inh + 44, inheritance.query_flags)
        put32(inh + 48, inheritance.pipeline_statistics)
        put32(info, TYPE_COMMAND_BUFFER_BEGIN_INFO)
        put32(info + 16, flags)
        put64(info + 24, inh)
        return call2(self.fn_begin_commands, self.cmd_buffer, info) == SUCCESS

    def cmd_execute_commands(mut self, secondary_cbs: List[Int]) -> Bool:
        """Executes recorded secondary command buffers inside this primary command buffer via `vkCmdExecuteCommands`."""
        var n = len(secondary_cbs)
        if n <= 0:
            return True
        if self.cmd_buffer == 0 or self.fn_cmd_execute_commands == 0:
            return False
        var arr = self.scratch(n * 8)
        if arr == 0:
            return False
        for i in range(n):
            put64(arr + i * 8, secondary_cbs[i])
        _ = call3(self.fn_cmd_execute_commands, self.cmd_buffer, n, arr)
        self.recorded_commands += 1
        return True

    def end(mut self) -> Bool:
        if self.batch.total_count() > 0:
            _ = self.flush_barriers()
        if self.cmd_buffer == 0 or self.fn_end_commands == 0:
            return True
        return call1(self.fn_end_commands, self.cmd_buffer) == SUCCESS

    def begin_barrier_batch(mut self):
        self.batch.clear()

    def add_memory_barrier2(mut self, src_stage: Int, src_access: Int, dst_stage: Int, dst_access: Int):
        self.batch.add_memory(src_stage, src_access, dst_stage, dst_access)

    def add_buffer_barrier2(
        mut self,
        buffer: Int,
        offset: Int,
        size: Int,
        src_stage: Int,
        src_access: Int,
        dst_stage: Int,
        dst_access: Int,
        src_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
    ):
        self.batch.add_buffer(
            buffer, offset, size, src_stage, src_access, dst_stage, dst_access, src_queue_family, dst_queue_family
        )

    def add_image_barrier2(
        mut self,
        image: Int,
        old_layout: UInt32,
        new_layout: UInt32,
        src_stage: Int,
        src_access: Int,
        dst_stage: Int,
        dst_access: Int,
        aspect: UInt32 = ASPECT_COLOR,
        base_mip: UInt32 = 0,
        mip_count: UInt32 = 1,
        base_layer: UInt32 = 0,
        layer_count: UInt32 = 1,
        src_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
    ):
        self.batch.add_image(
            image,
            old_layout,
            new_layout,
            src_stage,
            src_access,
            dst_stage,
            dst_access,
            aspect,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            src_queue_family,
            dst_queue_family,
        )

    def cmd_pipeline_barrier2_batch(mut self, batch: VkBarrierBatch) -> Int:
        """Emits all barriers in `batch` via a single `VkDependencyInfo` / `vkCmdPipelineBarrier2` call
        (falling back cleanly to legacy `vkCmdPipelineBarrier` on Vulkan 1.2 non-`sync2` devices)."""
        var total = batch.total_count()
        if total == 0:
            return 0
        self.rewind()
        if self.cmd_buffer != 0:
            if self.has_sync2 and self.fn_pipeline_barrier2 != 0:
                var dep_ptr = _pack_barrier_batch_to_arena(batch, self.arena, self.arena_used, self.arena_capacity)
                if dep_ptr == 0:
                    return 0
                _ = call2(self.fn_pipeline_barrier2, self.cmd_buffer, dep_ptr)
            elif self.fn_pipeline_barrier != 0:
                # Vulkan 1.2 non-Sync2 fallback through this recorder's isolated arena
                var src_st = 0
                var dst_st = 0
                var nm = len(batch.memory_barriers)
                var nb = len(batch.buffer_barriers)
                var ni = len(batch.image_barriers)
                var mem_ptr = self.scratch(nm * 24) if nm > 0 else 0
                for i in range(nm):
                    ref b = batch.memory_barriers[i]
                    src_st |= b.src_stage & 0x7FFFFFFF
                    dst_st |= b.dst_stage & 0x7FFFFFFF
                    var p = mem_ptr + i * 24
                    put32(p + 0, TYPE_MEMORY_BARRIER)
                    put32(p + 16, UInt32(b.src_access & 0x7FFFFFFF))
                    put32(p + 20, UInt32(b.dst_access & 0x7FFFFFFF))
                var buf_ptr = self.scratch(nb * 56) if nb > 0 else 0
                for i in range(nb):
                    ref b = batch.buffer_barriers[i]
                    src_st |= b.src_stage & 0x7FFFFFFF
                    dst_st |= b.dst_stage & 0x7FFFFFFF
                    var p = buf_ptr + i * 56
                    put32(p + 0, TYPE_BUFFER_MEMORY_BARRIER)
                    put32(p + 16, UInt32(b.src_access & 0x7FFFFFFF))
                    put32(p + 20, UInt32(b.dst_access & 0x7FFFFFFF))
                    put32(p + 24, b.src_queue_family)
                    put32(p + 28, b.dst_queue_family)
                    put64(p + 32, b.buffer)
                    put64(p + 40, b.offset)
                    put64(p + 48, b.size)
                var img_ptr = self.scratch(ni * 72) if ni > 0 else 0
                for i in range(ni):
                    ref b = batch.image_barriers[i]
                    src_st |= b.src_stage & 0x7FFFFFFF
                    dst_st |= b.dst_stage & 0x7FFFFFFF
                    var p = img_ptr + i * 72
                    put32(p + 0, TYPE_IMAGE_MEMORY_BARRIER)
                    put32(p + 16, UInt32(b.src_access & 0x7FFFFFFF))
                    put32(p + 20, UInt32(b.dst_access & 0x7FFFFFFF))
                    put32(p + 24, b.old_layout)
                    put32(p + 28, b.new_layout)
                    put32(p + 32, b.src_queue_family)
                    put32(p + 36, b.dst_queue_family)
                    put64(p + 40, b.image)
                    put32(p + 48, b.aspect)
                    put32(p + 52, b.base_mip)
                    put32(p + 56, b.mip_count)
                    put32(p + 60, b.base_layer)
                    put32(p + 64, b.layer_count)
                if src_st == 0:
                    src_st = PIPELINE_TOP
                if dst_st == 0:
                    dst_st = PIPELINE_BOTTOM
                _ = call10(
                    self.fn_pipeline_barrier,
                    self.cmd_buffer,
                    src_st,
                    dst_st,
                    0,
                    nm,
                    mem_ptr,
                    nb,
                    buf_ptr,
                    ni,
                    img_ptr,
                )
        self.barrier_batches_flushed += 1
        self.total_barriers_flushed += total
        self.recorded_commands += 1
        return total

    def memory_barrier2(mut self, src_stage: Int, src_access: Int, dst_stage: Int, dst_access: Int):
        """Queues and immediately flushes a single Sync2 memory barrier through this recorder's arena."""
        self.add_memory_barrier2(src_stage, src_access, dst_stage, dst_access)
        _ = self.flush_barriers()

    def write_breadcrumb(mut self, breadcrumb_buf: GpuBuffer, pass_index: Int, marker_value: UInt32):
        """Thread-safe GPU breadcrumb write directly into `breadcrumb_buf` without mutating `VulkanGpu`."""
        if breadcrumb_buf.vk_buffer == 0:
            return
        self.fill_buffer(breadcrumb_buf, 0, 4, marker_value)
        var hist_slot = 1 + (max(0, pass_index) & 62)
        self.fill_buffer(breadcrumb_buf, hist_slot * 4, 4, marker_value)

    def flush_barriers(mut self) -> Int:
        var b = self.batch.copy()
        self.batch.clear()
        return self.cmd_pipeline_barrier2_batch(b)

    def dispatch(
        mut self,
        pipeline: Int,
        layout: Int,
        desc_set: Int,
        groups_x: Int,
        groups_y: Int = 1,
        groups_z: Int = 1,
    ):
        if self.batch.total_count() > 0:
            _ = self.flush_barriers()
        if self.cmd_buffer != 0:
            if self.fn_bind_pipeline != 0 and pipeline != 0:
                _ = call3(self.fn_bind_pipeline, self.cmd_buffer, BIND_POINT_COMPUTE, pipeline)
            if self.fn_bind_descriptor_sets != 0 and layout != 0 and desc_set != 0:
                self.rewind()
                var ds_ptr = self.scratch(8)
                put64(ds_ptr, desc_set)
                _ = call8(self.fn_bind_descriptor_sets, self.cmd_buffer, BIND_POINT_COMPUTE, layout, 0, 1, ds_ptr, 0, 0)
            if self.fn_dispatch != 0:
                _ = call4(self.fn_dispatch, self.cmd_buffer, max(1, groups_x), max(1, groups_y), max(1, groups_z))
        self.recorded_commands += 1

    def copy_buffer(
        mut self,
        src: GpuBuffer,
        src_offset: Int,
        dst: GpuBuffer,
        dst_offset: Int,
        byte_count: Int,
    ):
        """Records `vkCmdCopyBuffer` through this recorder's isolated scratch arena."""
        if byte_count <= 0:
            return
        if self.batch.total_count() > 0:
            _ = self.flush_barriers()
        if self.cmd_buffer != 0 and self.fn_copy_buffer != 0 and src.vk_buffer != 0 and dst.vk_buffer != 0:
            self.rewind()
            var region = self.scratch(24)
            put64(region, src_offset)
            put64(region + 8, dst_offset)
            put64(region + 16, byte_count)
            _ = call5(self.fn_copy_buffer, self.cmd_buffer, src.vk_buffer, dst.vk_buffer, 1, region)
        self.recorded_commands += 1

    def push_constants(
        mut self,
        layout: Int,
        stage_flags: UInt32,
        offset: Int,
        words: List[UInt32],
    ):
        """Records `vkCmdPushConstants` through this recorder's isolated scratch arena."""
        var n_bytes = len(words) * 4
        if n_bytes <= 0:
            return
        if self.cmd_buffer != 0 and self.fn_push_constants != 0 and layout != 0:
            self.rewind()
            var buf = self.scratch(n_bytes)
            for i in range(len(words)):
                put32(buf + i * 4, words[i])
            _ = call6(self.fn_push_constants, self.cmd_buffer, layout, Int(stage_flags), offset, n_bytes, buf)
        self.recorded_commands += 1

    def begin_rendering(
        mut self,
        rx: Int,
        ry: Int,
        rw: Int,
        rh: Int,
        has_color: Bool,
        color_view: Int,
        clear_color: Bool,
        clear_u0: UInt32,
        clear_u1: UInt32,
        has_depth: Bool,
        depth_view: Int,
        clear_depth: Bool,
        depth_clear_val: Float32 = 0.0,
        clear_u2: UInt32 = 0,
        clear_u3: UInt32 = 0,
        flags: UInt32 = 0,
        color_store: Bool = True,
        depth_store: Bool = True,
        color_load_dont_care: Bool = False,
    ):
        """Records `vkCmdBeginRendering` through this recorder's isolated scratch arena."""
        if self.batch.total_count() > 0:
            _ = self.flush_barriers()
        if self.cmd_buffer != 0 and self.fn_begin_rendering != 0:
            self.rewind()
            var color_att = self.scratch(72)
            if has_color:
                put32(color_att, TYPE_RENDERING_ATTACHMENT_INFO)
                put64(color_att + 16, color_view)
                put32(color_att + 24, LAYOUT_COLOR_ATTACHMENT)
                put32(
                    color_att + 44,
                    LOAD_OP_CLEAR if clear_color else (LOAD_OP_DONT_CARE if color_load_dont_care else LOAD_OP_LOAD),
                )
                put32(color_att + 48, STORE_OP_STORE if color_store else STORE_OP_DONT_CARE)
                put32(color_att + 52, clear_u0)
                put32(color_att + 56, clear_u1)
                put32(color_att + 60, clear_u2)
                put32(color_att + 64, clear_u3)
            var depth_att = self.scratch(72)
            if has_depth:
                put32(depth_att, TYPE_RENDERING_ATTACHMENT_INFO)
                put64(depth_att + 16, depth_view)
                put32(depth_att + 24, LAYOUT_DEPTH_ATTACHMENT)
                put32(depth_att + 44, LOAD_OP_CLEAR if clear_depth else LOAD_OP_LOAD)
                put32(depth_att + 48, STORE_OP_STORE if depth_store else STORE_OP_DONT_CARE)
                put_float(depth_att + 52, depth_clear_val)
            var r_info = self.scratch(72)
            put32(r_info, TYPE_RENDERING_INFO)
            put32(r_info + 16, flags)
            put32(r_info + 20, UInt32(rx))
            put32(r_info + 24, UInt32(ry))
            put32(r_info + 28, UInt32(rw))
            put32(r_info + 32, UInt32(rh))
            put32(r_info + 36, 1)
            put32(r_info + 44, UInt32(1) if has_color else UInt32(0))
            put64(r_info + 48, color_att if has_color else 0)
            put64(r_info + 56, depth_att if has_depth else 0)
            _ = call2(self.fn_begin_rendering, self.cmd_buffer, r_info)
        self.recorded_commands += 1

    def end_rendering(mut self):
        """Records `vkCmdEndRendering`."""
        if self.cmd_buffer != 0 and self.fn_end_rendering != 0:
            _ = call1(self.fn_end_rendering, self.cmd_buffer)
        self.recorded_commands += 1

    def draw_indirect(
        mut self,
        indirect_buf: GpuBuffer,
        offset: Int,
        draw_count: Int,
        stride: Int = 16,
    ):
        """Records `vkCmdDrawIndirect`."""
        if draw_count <= 0:
            return
        if self.cmd_buffer != 0 and self.fn_draw_indirect != 0 and indirect_buf.vk_buffer != 0:
            _ = call5(
                self.fn_draw_indirect,
                self.cmd_buffer,
                indirect_buf.vk_buffer,
                offset,
                draw_count,
                stride,
            )
        self.recorded_commands += 1

    def draw_indexed_indirect(
        mut self,
        indirect_buf: GpuBuffer,
        offset: Int,
        draw_count: Int,
        stride: Int = 20,
    ):
        """Records `vkCmdDrawIndexedIndirect`."""
        if draw_count <= 0:
            return
        if self.cmd_buffer != 0 and self.fn_draw_indexed_indirect != 0 and indirect_buf.vk_buffer != 0:
            _ = call5(
                self.fn_draw_indexed_indirect,
                self.cmd_buffer,
                indirect_buf.vk_buffer,
                offset,
                draw_count,
                stride,
            )
        self.recorded_commands += 1

    def draw_indexed_indirect_count(
        mut self,
        indirect_buf: GpuBuffer,
        offset: Int,
        count_buf: GpuBuffer,
        count_offset: Int,
        max_draw_count: Int,
        stride: Int = 20,
    ):
        """Records `vkCmdDrawIndexedIndirectCount` (falling back to `vkCmdDrawIndexedIndirect` when unavailable)."""
        if max_draw_count <= 0:
            return
        if self.cmd_buffer != 0 and indirect_buf.vk_buffer != 0:
            if self.fn_draw_indexed_indirect_count != 0 and count_buf.vk_buffer != 0:
                _ = call7(
                    self.fn_draw_indexed_indirect_count,
                    self.cmd_buffer,
                    indirect_buf.vk_buffer,
                    offset,
                    count_buf.vk_buffer,
                    count_offset,
                    max_draw_count,
                    stride,
                )
            elif self.fn_draw_indexed_indirect != 0:
                _ = call5(
                    self.fn_draw_indexed_indirect,
                    self.cmd_buffer,
                    indirect_buf.vk_buffer,
                    offset,
                    max_draw_count,
                    stride,
                )
        self.recorded_commands += 1

    def draw_indirect_count(
        mut self,
        indirect_buf: GpuBuffer,
        offset: Int,
        count_buf: GpuBuffer,
        count_offset: Int,
        max_draw_count: Int,
        stride: Int = 16,
    ):
        """Records `vkCmdDrawIndirectCount` (falling back to `vkCmdDrawIndirect` when unavailable)."""
        if max_draw_count <= 0:
            return
        if self.cmd_buffer != 0 and indirect_buf.vk_buffer != 0:
            if self.fn_draw_indirect_count != 0 and count_buf.vk_buffer != 0:
                _ = call7(
                    self.fn_draw_indirect_count,
                    self.cmd_buffer,
                    indirect_buf.vk_buffer,
                    offset,
                    count_buf.vk_buffer,
                    count_offset,
                    max_draw_count,
                    stride,
                )
            elif self.fn_draw_indirect != 0:
                _ = call5(
                    self.fn_draw_indirect,
                    self.cmd_buffer,
                    indirect_buf.vk_buffer,
                    offset,
                    max_draw_count,
                    stride,
                )
        self.recorded_commands += 1

    def bind_graphics_pipeline(
        mut self,
        pipeline: Int,
        pipeline_layout: Int,
        descriptor_set: Int,
        push: List[UInt32] = List[UInt32](),
    ):
        """Records graphics `vkCmdBindPipeline` + `vkCmdBindDescriptorSets` + optional `vkCmdPushConstants`."""
        if self.batch.total_count() > 0:
            _ = self.flush_barriers()
        if self.cmd_buffer != 0 and self.fn_bind_pipeline != 0 and pipeline != 0:
            self.rewind()
            var sets = self.scratch(8)
            put64(sets, descriptor_set)
            var all_stages = Int(STAGE_VERTEX_SHADER | STAGE_FRAGMENT_SHADER | STAGE_COMPUTE_SHADER)
            _ = call3(self.fn_bind_pipeline, self.cmd_buffer, BIND_POINT_GRAPHICS, pipeline)
            if self.fn_bind_descriptor_sets != 0 and pipeline_layout != 0 and descriptor_set != 0:
                _ = call8(self.fn_bind_descriptor_sets, self.cmd_buffer, BIND_POINT_GRAPHICS, pipeline_layout, 0, 1, sets, 0, 0)
            if len(push) > 0 and self.fn_push_constants != 0 and pipeline_layout != 0:
                var pbuf = self.scratch(len(push) * 4)
                for i in range(len(push)):
                    put32(pbuf + i * 4, push[i])
                _ = call6(self.fn_push_constants, self.cmd_buffer, pipeline_layout, all_stages, 0, len(push) * 4, pbuf)
        self.recorded_commands += 1

    def bind_vertex_buffer(
        mut self,
        buffer: GpuBuffer,
        offset: Int = 0,
        binding: Int = 0,
    ):
        """Records `vkCmdBindVertexBuffers` through this recorder's isolated scratch arena."""
        if self.cmd_buffer != 0 and self.fn_cmd_bind_vertex_buffers != 0 and buffer.vk_buffer != 0:
            self.rewind()
            var bufs = self.scratch(8)
            var offs = self.scratch(8)
            put64(bufs, buffer.vk_buffer)
            put64(offs, offset)
            _ = call5(self.fn_cmd_bind_vertex_buffers, self.cmd_buffer, binding, 1, bufs, offs)
        self.recorded_commands += 1

    def bind_index_buffer(
        mut self,
        buffer: GpuBuffer,
        offset: Int = 0,
        index_type: UInt32 = INDEX_TYPE_UINT32,
    ):
        """Records `vkCmdBindIndexBuffer`."""
        if self.cmd_buffer != 0 and self.fn_cmd_bind_index_buffer != 0 and buffer.vk_buffer != 0:
            _ = call4(self.fn_cmd_bind_index_buffer, self.cmd_buffer, buffer.vk_buffer, offset, Int(index_type))
        self.recorded_commands += 1

    def set_viewport_and_scissor(
        mut self,
        x: Int,
        y: Int,
        w: Int,
        h: Int,
        flip_y: Bool = True,
    ):
        """Records `vkCmdSetViewport` and `vkCmdSetScissor` through this recorder's isolated scratch arena."""
        if self.cmd_buffer != 0:
            self.rewind()
            if self.fn_cmd_set_viewport != 0:
                var vp = self.scratch(24)
                put_float(vp + 0, Float32(x))
                put_float(vp + 4, Float32(y + h) if flip_y else Float32(y))
                put_float(vp + 8, Float32(w))
                put_float(vp + 12, Float32(-h) if flip_y else Float32(h))
                put_float(vp + 16, Float32(0.0))
                put_float(vp + 20, Float32(1.0))
                _ = call4(self.fn_cmd_set_viewport, self.cmd_buffer, 0, 1, vp)
            if self.fn_cmd_set_scissor != 0:
                var sc = self.scratch(16)
                put32(sc + 0, UInt32(x))
                put32(sc + 4, UInt32(y))
                put32(sc + 8, UInt32(w))
                put32(sc + 12, UInt32(h))
                _ = call4(self.fn_cmd_set_scissor, self.cmd_buffer, 0, 1, sc)
        self.recorded_commands += 1

    def draw(
        mut self,
        vertex_count: Int,
        instance_count: Int = 1,
        first_vertex: Int = 0,
        first_instance: Int = 0,
    ):
        """Records `vkCmdDraw`."""
        if vertex_count <= 0 or instance_count <= 0:
            return
        if self.cmd_buffer != 0 and self.fn_cmd_draw != 0:
            _ = call5(self.fn_cmd_draw, self.cmd_buffer, vertex_count, instance_count, first_vertex, first_instance)
        self.recorded_commands += 1

    def draw_indexed(
        mut self,
        index_count: Int,
        instance_count: Int = 1,
        first_index: Int = 0,
        vertex_offset: Int = 0,
        first_instance: Int = 0,
    ):
        """Records `vkCmdDrawIndexed`."""
        if index_count <= 0 or instance_count <= 0:
            return
        if self.cmd_buffer != 0 and self.fn_cmd_draw_indexed != 0:
            _ = call6(
                self.fn_cmd_draw_indexed,
                self.cmd_buffer,
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            )
        self.recorded_commands += 1

    def dispatch_indirect(
        mut self,
        pipeline: Int,
        layout: Int,
        desc_set: Int,
        indirect_buf: GpuBuffer,
        offset: Int = 0,
    ):
        """Records `vkCmdDispatchIndirect` through this recorder's isolated scratch arena."""
        if self.batch.total_count() > 0:
            _ = self.flush_barriers()
        if self.cmd_buffer != 0 and indirect_buf.vk_buffer != 0:
            if self.fn_bind_pipeline != 0 and pipeline != 0:
                _ = call3(self.fn_bind_pipeline, self.cmd_buffer, BIND_POINT_COMPUTE, pipeline)
            if self.fn_bind_descriptor_sets != 0 and layout != 0 and desc_set != 0:
                self.rewind()
                var ds_ptr = self.scratch(8)
                put64(ds_ptr, desc_set)
                _ = call8(self.fn_bind_descriptor_sets, self.cmd_buffer, BIND_POINT_COMPUTE, layout, 0, 1, ds_ptr, 0, 0)
            if self.fn_dispatch_indirect != 0:
                _ = call3(self.fn_dispatch_indirect, self.cmd_buffer, indirect_buf.vk_buffer, offset)
        self.recorded_commands += 1

    def dispatch_aaa(
        mut self,
        pipeline: Int,
        layout: Int,
        desc_set: Int,
        push: List[UInt32],
        groups_x: Int,
        groups_y: Int = 1,
        groups_z: Int = 1,
    ):
        """Records compute bind + push constants + `vkCmdDispatch` through this recorder's isolated scratch arena."""
        if self.batch.total_count() > 0:
            _ = self.flush_barriers()
        if self.cmd_buffer != 0:
            if self.fn_bind_pipeline != 0 and pipeline != 0:
                _ = call3(self.fn_bind_pipeline, self.cmd_buffer, BIND_POINT_COMPUTE, pipeline)
            if self.fn_bind_descriptor_sets != 0 and layout != 0 and desc_set != 0:
                self.rewind()
                var ds_ptr = self.scratch(8)
                put64(ds_ptr, desc_set)
                _ = call8(self.fn_bind_descriptor_sets, self.cmd_buffer, BIND_POINT_COMPUTE, layout, 0, 1, ds_ptr, 0, 0)
            if len(push) > 0 and self.fn_push_constants != 0 and layout != 0:
                var all_stages = Int(STAGE_VERTEX_SHADER | STAGE_FRAGMENT_SHADER | STAGE_COMPUTE_SHADER)
                self.rewind()
                var pbuf = self.scratch(len(push) * 4)
                for i in range(len(push)):
                    put32(pbuf + i * 4, push[i])
                _ = call6(self.fn_push_constants, self.cmd_buffer, layout, all_stages, 0, len(push) * 4, pbuf)
            if self.fn_dispatch != 0:
                _ = call4(self.fn_dispatch, self.cmd_buffer, max(1, groups_x), max(1, groups_y), max(1, groups_z))
        self.recorded_commands += 1

    def fill_buffer(
        mut self,
        dst: GpuBuffer,
        dst_offset: Int,
        byte_count: Int,
        data: UInt32 = 0,
    ):
        """Records `vkCmdFillBuffer` (flushing pending Sync2 barriers first)."""
        if byte_count <= 0:
            return
        if self.batch.total_count() > 0:
            _ = self.flush_barriers()
        if self.cmd_buffer != 0 and self.fn_cmd_fill_buffer != 0 and dst.vk_buffer != 0:
            _ = call5(self.fn_cmd_fill_buffer, self.cmd_buffer, dst.vk_buffer, dst_offset, byte_count, Int(data))
        self.recorded_commands += 1

    def write_timestamp(mut self, query: Int, stage: Int = PIPELINE_TOP, query_pool: Int = 0):
        """Records `vkCmdWriteTimestamp` into `query_pool` (defaulting to this recorder's `query_pool`, #001)."""
        var qp = query_pool if query_pool != 0 else self.query_pool
        if self.cmd_buffer != 0 and self.fn_write_timestamp != 0 and qp != 0 and query >= 0:
            _ = call4(self.fn_write_timestamp, self.cmd_buffer, stage, qp, query)
        self.recorded_commands += 1

    def transition_image(
        mut self,
        mut img: VulkanImage,
        new_layout: UInt32,
        src_stage: Int,
        src_access: Int,
        dst_stage: Int,
        dst_access: Int,
        aspect: UInt32 = 0,
    ):
        """Transitions `img` to `new_layout` through this recorder's isolated Sync2 barrier batcher (#001)."""
        if img.image == 0:
            return
        var default_aspect = ASPECT_DEPTH if img.format == FORMAT_D32_SFLOAT else ASPECT_COLOR
        var eff_aspect = aspect if aspect != UInt32(0) else default_aspect
        self.add_image_barrier2(
            img.image,
            img.layout,
            new_layout,
            src_stage,
            src_access,
            dst_stage,
            dst_access,
            eff_aspect,
            0,
            UInt32(max(1, img.mip_levels)),
            0,
            UInt32(max(1, img.layers)),
        )
        _ = self.flush_barriers()
        img.layout = new_layout

    def copy_to_image(
        mut self,
        src: GpuBuffer,
        buf_offset: Int,
        dst_img: VulkanImage,
        width: Int,
        height: Int,
        mip_level: Int = 0,
        base_layer: Int = 0,
        layer_count: Int = 1,
        dst_layout: UInt32 = LAYOUT_TRANSFER_TARGET,
    ):
        """Records `vkCmdCopyBufferToImage` through this recorder's isolated scratch arena (#001)."""
        if self.batch.total_count() > 0:
            _ = self.flush_barriers()
        if (
            self.cmd_buffer != 0
            and self.fn_copy_buffer_to_image != 0
            and src.vk_buffer != 0
            and dst_img.image != 0
            and width > 0
            and height > 0
        ):
            self.rewind()
            var region = self.scratch(56)
            put64(region, buf_offset)
            var dst_aspect = ASPECT_DEPTH if dst_img.format == FORMAT_D32_SFLOAT else ASPECT_COLOR
            put32(region + 16, dst_aspect)
            put32(region + 20, UInt32(mip_level))
            put32(region + 24, UInt32(base_layer))
            put32(region + 28, UInt32(max(1, layer_count)))
            put32(region + 44, UInt32(width))
            put32(region + 48, UInt32(height))
            put32(region + 52, 1)
            _ = call6(
                self.fn_copy_buffer_to_image,
                self.cmd_buffer,
                src.vk_buffer,
                dst_img.image,
                Int(dst_layout),
                1,
                region,
            )
        self.recorded_commands += 1

    def bind_descriptor_set(
        mut self,
        bind_point: Int,
        pipeline_layout: Int,
        descriptor_set: Int,
        first_set: Int = 0,
    ):
        """Records `vkCmdBindDescriptorSets` through this recorder's isolated scratch arena (#001)."""
        if self.cmd_buffer != 0 and self.fn_bind_descriptor_sets != 0 and pipeline_layout != 0 and descriptor_set != 0:
            self.rewind()
            var ds_ptr = self.scratch(8)
            put64(ds_ptr, descriptor_set)
            _ = call8(self.fn_bind_descriptor_sets, self.cmd_buffer, bind_point, pipeline_layout, first_set, 1, ds_ptr, 0, 0)
        self.recorded_commands += 1

    def bind_compute_pipeline(
        mut self,
        pipeline: Int,
        pipeline_layout: Int,
        descriptor_set: Int,
        push: List[UInt32] = List[UInt32](),
    ):
        """Records compute `vkCmdBindPipeline` + `vkCmdBindDescriptorSets` + optional `vkCmdPushConstants` (#001)."""
        if self.batch.total_count() > 0:
            _ = self.flush_barriers()
        if self.cmd_buffer != 0 and self.fn_bind_pipeline != 0 and pipeline != 0:
            self.rewind()
            _ = call3(self.fn_bind_pipeline, self.cmd_buffer, BIND_POINT_COMPUTE, pipeline)
            if self.fn_bind_descriptor_sets != 0 and pipeline_layout != 0 and descriptor_set != 0:
                var sets = self.scratch(8)
                put64(sets, descriptor_set)
                _ = call8(self.fn_bind_descriptor_sets, self.cmd_buffer, BIND_POINT_COMPUTE, pipeline_layout, 0, 1, sets, 0, 0)
            if len(push) > 0 and self.fn_push_constants != 0 and pipeline_layout != 0:
                var all_stages = Int(STAGE_VERTEX_SHADER | STAGE_FRAGMENT_SHADER | STAGE_COMPUTE_SHADER)
                var pbuf = self.scratch(len(push) * 4)
                for i in range(len(push)):
                    put32(pbuf + i * 4, push[i])
                _ = call6(self.fn_push_constants, self.cmd_buffer, pipeline_layout, all_stages, 0, len(push) * 4, pbuf)
        self.recorded_commands += 1

    def bind_and_draw(
        mut self,
        pipeline: Int,
        pipeline_layout: Int,
        descriptor_set: Int,
        vertex_count: Int,
        instance_count: Int = 1,
        first_vertex: Int = 0,
        first_instance: Int = 0,
        push: List[UInt32] = List[UInt32](),
    ):
        """Binds graphics pipeline/descriptor/push constants and records `vkCmdDraw` (#001)."""
        self.bind_graphics_pipeline(pipeline, pipeline_layout, descriptor_set, push)
        self.draw(vertex_count, instance_count, first_vertex, first_instance)

    def bind_and_draw_indexed(
        mut self,
        pipeline: Int,
        pipeline_layout: Int,
        descriptor_set: Int,
        index_buffer: GpuBuffer,
        index_count: Int,
        instance_count: Int = 1,
        first_index: Int = 0,
        vertex_offset: Int = 0,
        first_instance: Int = 0,
        push: List[UInt32] = List[UInt32](),
        index_offset: Int = 0,
        index_type: UInt32 = INDEX_TYPE_UINT32,
    ):
        """Binds graphics pipeline/descriptor/push constants + index buffer and records `vkCmdDrawIndexed` (#001)."""
        self.bind_graphics_pipeline(pipeline, pipeline_layout, descriptor_set, push)
        self.bind_index_buffer(index_buffer, index_offset, index_type)
        self.draw_indexed(index_count, instance_count, first_index, vertex_offset, first_instance)


def sota_e_spirv_hash(code: List[UInt32]) -> UInt64:
    """64-bit hash of a SPIR-V word stream (splitmix-style mix per word)."""
    var h = UInt64(0x9E3779B97F4A7C15) ^ UInt64(len(code))
    for i in range(len(code)):
        h ^= UInt64(code[i])
        h *= 0xBF58476D1CE4E5B9
        h ^= h >> 31
    return h


comptime SOTA_E_PSO_TOKEN: Int = 0x5E50 << 48
comptime SOTA_E_PSO_TOKEN_MASK: Int = 0xFFFF << 48


def detect_uma_from_types_and_heaps(
    type_flags: List[UInt32], type_heaps: List[UInt32], heap_flags: List[UInt32]
) -> Bool:
    """Returns `True` iff every `DEVICE_LOCAL` heap has a `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` memory type
    (true on NVIDIA GB10 unified memory & Apple Silicon UMA)."""
    var required = MEMORY_DEVICE_LOCAL | MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT
    var n_heaps = len(heap_flags)
    var n_types = min(len(type_flags), len(type_heaps))
    var device_local_heaps = 0
    for h in range(n_heaps):
        if (heap_flags[h] & MEMORY_DEVICE_LOCAL) == 0:
            continue
        device_local_heaps += 1
        var has_unified_type = False
        for t in range(n_types):
            if Int(type_heaps[t]) == h and (type_flags[t] & required) == required:
                has_unified_type = True
                break
        if not has_unified_type:
            return False
    return device_local_heaps > 0


def detect_uma_from_memory_properties(mem_props: Int) -> Bool:
    """Reads `VkPhysicalDeviceMemoryProperties` and detects UMA zero-copy memory architecture."""
    if mem_props == 0:
        return False
    var type_count = min(32, max(0, Int(get32(mem_props))))
    var heap_count = min(16, max(0, Int(get32(mem_props + 260))))
    if type_count == 0 or heap_count == 0:
        return False
    var t_flags = List[UInt32](capacity=type_count)
    var t_heaps = List[UInt32](capacity=type_count)
    for i in range(type_count):
        t_flags.append(get32(mem_props + 4 + i * 8))
        t_heaps.append(get32(mem_props + 8 + i * 8))
    var h_flags = List[UInt32](capacity=heap_count)
    for h in range(heap_count):
        h_flags.append(get32(mem_props + 264 + h * 16 + 8))
    return detect_uma_from_types_and_heaps(t_flags, t_heaps, h_flags)


struct VulkanGpu(Movable):
    var library: Int
    var instance: Int
    var physical: Int
    var device: Int
    var queue: Int
    var family: UInt32
    var messenger: Int
    var messages: Int  # two counters shared with the debug callback
    var arena: Int
    var arena_used: Int
    var device_name: String
    var device_type: UInt32
    var memory_properties: Int
    var timestamp_period: Float64
    var timestamps: Bool
    var max_buffer: Int
    var buffer_image_granularity: Int
    var has_external_memory_fd: Bool
    var has_external_semaphore_fd: Bool
    var has_dma_buf: Bool
    var has_calibration: Bool
    var has_swapchain: Bool
    var has_display_timing: Bool
    var capture_display_timing: Bool
    var has_wayland_surface: Bool
    var has_xcb_surface: Bool
    var has_xlib_surface: Bool
    var has_win32_surface: Bool
    var has_metal_surface: Bool
    var has_android_surface: Bool
    var has_swapchain_colorspace: Bool
    var has_display_surface: Bool  # VK_KHR_display + VK_EXT_acquire_drm_display: present with no compositor
    var display: Int  # the VkDisplayKHR taken from a KMS connector, released with the swapchain
    var api_version: UInt32
    var has_vulkan_13: Bool
    var has_dynamic_rendering: Bool
    var has_descriptor_indexing: Bool
    var has_sync2: Bool
    var has_bda: Bool
    var has_draw_indirect_count: Bool
    var has_clip_distance: Bool
    var has_draw_indirect_first_instance: Bool
    var has_storage_read_without_format: Bool
    var has_storage_write_without_format: Bool
    var has_storage_image_uab: Bool
    var has_ray_query: Bool
    var has_hdr_metadata: Bool
    var has_device_fault: Bool
    var has_portability_enumeration: Bool
    var has_portability_subset: Bool
    var has_etc2: Bool
    var has_astc: Bool
    var has_bc: Bool
    var has_float16: Bool
    var has_int16: Bool
    var has_16bit_storage: Bool
    var has_subgroup_size_control: Bool
    var has_compute_full_subgroups: Bool
    var is_uma: Bool
    var timeline: Int
    # The side queue, for work beside the frames (GPU meshing): a compute-only
    # family if the driver has one, else a second queue of the main family, else
    # the main queue itself. Its own timeline counts its own fences.
    var side_family: UInt32
    var side_index: Int  # queue index in side_family
    var side_queue: Int
    var side_timeline: Int
    var side_next: UInt64
    var side_pool: Int
    # Dedicated DMA transfer queue (`VK_QUEUE_TRANSFER_BIT` without graphics/compute) for async uploads.
    var transfer_family: UInt32
    var transfer_index: Int
    var transfer_queue: Int
    var transfer_timeline: Int
    var pending_transfer_wait_value: UInt64
    var transfer_next: UInt64
    var transfer_pool: Int
    var next_signal: UInt64
    var command_pool: Int
    var command_buffers: List[Int]
    var query_pool: Int
    var descriptor_layout: Int
    var pipeline_layout: Int
    var pipeline_cache: Int
    var pso_cache_dirty: Bool
    var initial_pso_cache_bytes: Int
    var sota_e_spirv_hashes: List[UInt64]
    var sota_e_batch_on: Bool
    var sota_e_batch_layouts: List[Int]
    var sota_e_batch_code: List[List[UInt32]]
    var sota_e_batch_handles: List[Int]
    var sota_perf_compute_compile_s: Float64
    var descriptor_pool: Int
    var side_pools: List[Int]  # descriptor pools of passes outside the frame (GPU meshing)
    var layout_bindings: Int
    var pipelines: List[Int]
    var surface: Int
    var swapchain: Int
    var swapchain_width: Int
    var swapchain_height: Int
    var swapchain_format: UInt32
    var swapchain_color_space: UInt32
    var swapchain_present_mode: UInt32
    var swapchain_usage_flags: UInt32
    var swapchain_has_storage: Bool
    var swapchain_has_color_attachment: Bool
    var swapchain_out_of_date: Bool
    var is_hdr: Bool
    var images: List[Int]
    var image_views: List[Int]
    var swapchain_image_layouts: List[UInt32]
    var acquire_semaphores: List[Int]
    var finished_semaphores: List[Int]
    var presented: Int
    var skipped: Int
    var error: String
    # Instance and device entry points.
    var proc_instance: Int
    var proc_device: Int
    var fn_create_buffer: Int
    var fn_destroy_buffer: Int
    var fn_get_buffer_requirements: Int
    var fn_allocate_memory: Int
    var fn_free_memory: Int
    var fn_bind_buffer_memory: Int
    var fn_map_memory: Int
    var fn_get_memory_fd: Int
    var fn_get_semaphore_fd: Int
    var fn_signal_semaphore: Int
    var fn_begin_commands: Int
    var fn_end_commands: Int
    var fn_reset_commands: Int
    var fn_cmd_execute_commands: Int
    var fn_bind_pipeline: Int
    var fn_bind_descriptor_sets: Int
    var fn_push_constants: Int
    var fn_dispatch: Int
    var fn_dispatch_indirect: Int
    var fn_copy_buffer: Int
    var fn_cmd_fill_buffer: Int
    var fn_cmd_draw: Int
    var fn_cmd_draw_indexed: Int
    var fn_cmd_bind_index_buffer: Int
    var fn_cmd_bind_vertex_buffers: Int
    var fn_cmd_set_viewport: Int
    var fn_cmd_set_scissor: Int
    var fn_reset_command_pool: Int
    var fn_begin_rendering: Int
    var fn_end_rendering: Int
    var fn_draw_indirect: Int
    var fn_draw_indexed_indirect: Int
    var fn_draw_indexed_indirect_count: Int
    var fn_draw_indirect_count: Int
    var fn_pipeline_barrier: Int
    var fn_write_timestamp: Int
    var fn_copy_buffer_to_image: Int
    var fn_reset_query_pool: Int
    var fn_get_query_results: Int
    var fn_queue_submit: Int
    var fn_queue_submit2: Int
    var fn_pipeline_barrier2: Int
    var fn_set_hdr_metadata: Int
    var fn_get_device_fault_info: Int
    var fn_wait_semaphores: Int
    var fn_update_descriptors: Int
    var fn_calibrate: Int
    var sync2_submits_count: Int
    var batched_barriers_flushed: Int
    var hdr_metadata: VkHdrMasteringMetadata
    var barrier_batch: VkBarrierBatch
    var worker_cmd_pools: List[Int]
    var worker_cmd_buffers: List[Int]
    var worker_secondary_cmd_buffers: List[Int]
    var recorder_pool: List[CommandRecorder]
    var secondary_recorder_pool: List[CommandRecorder]
    # Per-device cache of `vkGetDeviceProcAddr` results (filled lazily by `device_call`; reset when the device closes).
    var device_call_cache: Dict[String, Int]
    var device_call_cache_device: Int
    var overflow_slabs: List[Int]
    var aliased_heaps: List[Int]
    var ctrl_ptr: Int
    var robust: VkRobustState  # device-lost latch, OOM counters, VRAM budget, fault hook (vk_robust.mojo)
    var breadcrumb_buf: GpuBuffer  # 256-byte host-visible GPU pass-marker buffer (`vkCmdFillBuffer`)
    var last_gpu_breadcrumb_word: UInt32
    var gpu_breadcrumbs_recorded: Int

    def __init__(out self):
        self.robust = VkRobustState()
        self.breadcrumb_buf = GpuBuffer()
        self.last_gpu_breadcrumb_word = 0
        self.gpu_breadcrumbs_recorded = 0
        self.device_call_cache = Dict[String, Int]()
        self.device_call_cache_device = 0
        self.overflow_slabs = List[Int]()
        self.aliased_heaps = List[Int]()
        self.ctrl_ptr = 0
        self.library = 0
        self.instance = 0
        self.physical = 0
        self.device = 0
        self.queue = 0
        self.family = 0
        self.messenger = 0
        self.messages = 0
        self.arena = 0
        self.arena_used = 0
        self.device_name = ""
        self.device_type = 0
        self.memory_properties = 0
        self.timestamp_period = 0
        self.timestamps = False
        self.max_buffer = 0
        self.buffer_image_granularity = 1
        self.has_external_memory_fd = False
        self.has_external_semaphore_fd = False
        self.has_dma_buf = False
        self.has_calibration = False
        self.has_swapchain = False
        self.has_display_timing = False
        self.capture_display_timing = False
        self.has_display_surface = False
        self.display = 0
        self.has_wayland_surface = False
        self.has_xcb_surface = False
        self.has_xlib_surface = False
        self.has_win32_surface = False
        self.has_metal_surface = False
        self.has_android_surface = False
        self.has_swapchain_colorspace = False
        self.api_version = API_VERSION_1_2
        self.has_vulkan_13 = False
        self.has_dynamic_rendering = False
        self.has_descriptor_indexing = False
        self.has_sync2 = False
        self.has_bda = False
        self.has_draw_indirect_count = False
        self.has_clip_distance = False
        self.has_draw_indirect_first_instance = False
        self.has_storage_read_without_format = False
        self.has_storage_write_without_format = False
        self.has_storage_image_uab = False
        self.has_ray_query = False
        self.has_hdr_metadata = False
        self.has_device_fault = False
        self.has_portability_enumeration = False
        self.has_portability_subset = False
        self.has_etc2 = False
        self.has_astc = False
        self.has_bc = False
        self.has_float16 = False
        self.has_int16 = False
        self.has_16bit_storage = False
        self.has_subgroup_size_control = False
        self.has_compute_full_subgroups = False
        self.is_uma = False
        self.timeline = 0
        self.side_family = 0
        self.side_index = -1
        self.side_queue = 0
        self.side_timeline = 0
        self.side_next = 1
        self.side_pool = 0
        self.transfer_family = 0
        self.transfer_index = -1
        self.transfer_queue = 0
        self.transfer_timeline = 0
        self.pending_transfer_wait_value = 0
        self.transfer_next = 1
        self.transfer_pool = 0
        self.next_signal = 1
        self.command_pool = 0
        self.command_buffers = List[Int]()
        self.query_pool = 0
        self.descriptor_layout = 0
        self.pipeline_layout = 0
        self.pipeline_cache = 0
        self.pso_cache_dirty = False
        self.sota_e_spirv_hashes = List[UInt64]()
        self.sota_e_batch_on = False
        self.sota_e_batch_layouts = List[Int]()
        self.sota_e_batch_code = List[List[UInt32]]()
        self.sota_e_batch_handles = List[Int]()
        self.sota_perf_compute_compile_s = 0.0
        self.initial_pso_cache_bytes = 0
        self.descriptor_pool = 0
        self.side_pools = List[Int]()
        self.layout_bindings = 0
        self.pipelines = List[Int]()
        self.surface = 0
        self.swapchain = 0
        self.swapchain_width = 0
        self.swapchain_height = 0
        self.swapchain_format = FORMAT_B8G8R8A8_UNORM
        self.swapchain_color_space = COLOR_SPACE_SRGB_NONLINEAR
        self.swapchain_present_mode = PRESENT_FIFO
        self.swapchain_usage_flags = 0
        self.swapchain_has_storage = False
        self.swapchain_has_color_attachment = False
        self.swapchain_out_of_date = False
        self.is_hdr = False
        self.images = List[Int]()
        self.image_views = List[Int]()
        self.swapchain_image_layouts = List[UInt32]()
        self.acquire_semaphores = List[Int]()
        self.finished_semaphores = List[Int]()
        self.presented = 0
        self.skipped = 0
        self.error = ""
        self.proc_instance = 0
        self.proc_device = 0
        self.fn_create_buffer = 0
        self.fn_destroy_buffer = 0
        self.fn_get_buffer_requirements = 0
        self.fn_allocate_memory = 0
        self.fn_free_memory = 0
        self.fn_bind_buffer_memory = 0
        self.fn_map_memory = 0
        self.fn_get_memory_fd = 0
        self.fn_get_semaphore_fd = 0
        self.fn_signal_semaphore = 0
        self.fn_begin_commands = 0
        self.fn_end_commands = 0
        self.fn_reset_commands = 0
        self.fn_cmd_execute_commands = 0
        self.fn_bind_pipeline = 0
        self.fn_bind_descriptor_sets = 0
        self.fn_push_constants = 0
        self.fn_dispatch = 0
        self.fn_dispatch_indirect = 0
        self.fn_copy_buffer = 0
        self.fn_cmd_fill_buffer = 0
        self.fn_cmd_draw = 0
        self.fn_cmd_draw_indexed = 0
        self.fn_cmd_bind_index_buffer = 0
        self.fn_cmd_bind_vertex_buffers = 0
        self.fn_cmd_set_viewport = 0
        self.fn_cmd_set_scissor = 0
        self.fn_reset_command_pool = 0
        self.fn_begin_rendering = 0
        self.fn_end_rendering = 0
        self.fn_draw_indirect = 0
        self.fn_draw_indexed_indirect = 0
        self.fn_draw_indexed_indirect_count = 0
        self.fn_draw_indirect_count = 0
        self.fn_pipeline_barrier = 0
        self.fn_write_timestamp = 0
        self.fn_copy_buffer_to_image = 0
        self.fn_reset_query_pool = 0
        self.fn_get_query_results = 0
        self.fn_queue_submit = 0
        self.fn_queue_submit2 = 0
        self.fn_pipeline_barrier2 = 0
        self.fn_set_hdr_metadata = 0
        self.fn_get_device_fault_info = 0
        self.fn_wait_semaphores = 0
        self.fn_update_descriptors = 0
        self.fn_calibrate = 0
        self.sync2_submits_count = 0
        self.batched_barriers_flushed = 0
        self.hdr_metadata = VkHdrMasteringMetadata.bt2020_hdr10()
        self.barrier_batch = VkBarrierBatch()
        self.worker_cmd_pools = List[Int]()
        self.worker_cmd_buffers = List[Int]()
        self.worker_secondary_cmd_buffers = List[Int]()
        self.recorder_pool = List[CommandRecorder]()
        self.secondary_recorder_pool = List[CommandRecorder]()

    def __moveinit__(out self, deinit existing: Self):
        self.library = existing.library
        self.instance = existing.instance
        self.physical = existing.physical
        self.device = existing.device
        self.queue = existing.queue
        self.family = existing.family
        self.messenger = existing.messenger
        self.messages = existing.messages
        self.arena = existing.arena
        self.arena_used = existing.arena_used
        self.device_type = existing.device_type
        self.memory_properties = existing.memory_properties
        self.timestamp_period = existing.timestamp_period
        self.timestamps = existing.timestamps
        self.max_buffer = existing.max_buffer
        self.buffer_image_granularity = existing.buffer_image_granularity
        self.has_external_memory_fd = existing.has_external_memory_fd
        self.has_external_semaphore_fd = existing.has_external_semaphore_fd
        self.has_dma_buf = existing.has_dma_buf
        self.has_calibration = existing.has_calibration
        self.has_swapchain = existing.has_swapchain
        self.has_display_timing = existing.has_display_timing
        self.capture_display_timing = existing.capture_display_timing
        self.has_wayland_surface = existing.has_wayland_surface
        self.has_xcb_surface = existing.has_xcb_surface
        self.has_xlib_surface = existing.has_xlib_surface
        self.has_win32_surface = existing.has_win32_surface
        self.has_metal_surface = existing.has_metal_surface
        self.has_android_surface = existing.has_android_surface
        self.has_swapchain_colorspace = existing.has_swapchain_colorspace
        self.has_display_surface = existing.has_display_surface
        self.display = existing.display
        self.api_version = existing.api_version
        self.has_vulkan_13 = existing.has_vulkan_13
        self.has_dynamic_rendering = existing.has_dynamic_rendering
        self.has_descriptor_indexing = existing.has_descriptor_indexing
        self.has_sync2 = existing.has_sync2
        self.has_bda = existing.has_bda
        self.has_draw_indirect_count = existing.has_draw_indirect_count
        self.has_clip_distance = existing.has_clip_distance
        self.has_draw_indirect_first_instance = existing.has_draw_indirect_first_instance
        self.has_storage_read_without_format = existing.has_storage_read_without_format
        self.has_storage_write_without_format = existing.has_storage_write_without_format
        self.has_storage_image_uab = existing.has_storage_image_uab
        self.has_ray_query = existing.has_ray_query
        self.has_hdr_metadata = existing.has_hdr_metadata
        self.has_device_fault = existing.has_device_fault
        self.has_portability_enumeration = existing.has_portability_enumeration
        self.has_portability_subset = existing.has_portability_subset
        self.has_etc2 = existing.has_etc2
        self.has_astc = existing.has_astc
        self.has_bc = existing.has_bc
        self.has_float16 = existing.has_float16
        self.has_int16 = existing.has_int16
        self.has_16bit_storage = existing.has_16bit_storage
        self.has_subgroup_size_control = existing.has_subgroup_size_control
        self.has_compute_full_subgroups = existing.has_compute_full_subgroups
        self.is_uma = existing.is_uma
        self.timeline = existing.timeline
        self.side_family = existing.side_family
        self.side_index = existing.side_index
        self.side_queue = existing.side_queue
        self.side_timeline = existing.side_timeline
        self.side_next = existing.side_next
        self.side_pool = existing.side_pool
        self.transfer_family = existing.transfer_family
        self.transfer_index = existing.transfer_index
        self.transfer_queue = existing.transfer_queue
        self.transfer_timeline = existing.transfer_timeline
        self.pending_transfer_wait_value = existing.pending_transfer_wait_value
        self.transfer_next = existing.transfer_next
        self.transfer_pool = existing.transfer_pool
        self.next_signal = existing.next_signal
        self.command_pool = existing.command_pool
        self.query_pool = existing.query_pool
        self.descriptor_layout = existing.descriptor_layout
        self.pipeline_layout = existing.pipeline_layout
        self.pipeline_cache = existing.pipeline_cache
        self.pso_cache_dirty = existing.pso_cache_dirty
        self.initial_pso_cache_bytes = existing.initial_pso_cache_bytes
        self.descriptor_pool = existing.descriptor_pool
        self.layout_bindings = existing.layout_bindings
        self.surface = existing.surface
        self.swapchain = existing.swapchain
        self.swapchain_width = existing.swapchain_width
        self.swapchain_height = existing.swapchain_height
        self.swapchain_format = existing.swapchain_format
        self.swapchain_color_space = existing.swapchain_color_space
        self.swapchain_present_mode = existing.swapchain_present_mode
        self.swapchain_usage_flags = existing.swapchain_usage_flags
        self.swapchain_has_storage = existing.swapchain_has_storage
        self.swapchain_has_color_attachment = existing.swapchain_has_color_attachment
        self.swapchain_out_of_date = existing.swapchain_out_of_date
        self.is_hdr = existing.is_hdr
        self.presented = existing.presented
        self.skipped = existing.skipped
        self.proc_instance = existing.proc_instance
        self.proc_device = existing.proc_device
        self.fn_create_buffer = existing.fn_create_buffer
        self.fn_destroy_buffer = existing.fn_destroy_buffer
        self.fn_get_buffer_requirements = existing.fn_get_buffer_requirements
        self.fn_allocate_memory = existing.fn_allocate_memory
        self.fn_free_memory = existing.fn_free_memory
        self.fn_bind_buffer_memory = existing.fn_bind_buffer_memory
        self.fn_map_memory = existing.fn_map_memory
        self.fn_get_memory_fd = existing.fn_get_memory_fd
        self.fn_get_semaphore_fd = existing.fn_get_semaphore_fd
        self.fn_signal_semaphore = existing.fn_signal_semaphore
        self.fn_begin_commands = existing.fn_begin_commands
        self.fn_end_commands = existing.fn_end_commands
        self.fn_reset_commands = existing.fn_reset_commands
        self.fn_cmd_execute_commands = existing.fn_cmd_execute_commands
        self.fn_bind_pipeline = existing.fn_bind_pipeline
        self.fn_bind_descriptor_sets = existing.fn_bind_descriptor_sets
        self.fn_push_constants = existing.fn_push_constants
        self.fn_dispatch = existing.fn_dispatch
        self.fn_dispatch_indirect = existing.fn_dispatch_indirect
        self.fn_copy_buffer = existing.fn_copy_buffer
        self.fn_cmd_fill_buffer = existing.fn_cmd_fill_buffer
        self.fn_cmd_draw = existing.fn_cmd_draw
        self.fn_cmd_draw_indexed = existing.fn_cmd_draw_indexed
        self.fn_cmd_bind_index_buffer = existing.fn_cmd_bind_index_buffer
        self.fn_cmd_bind_vertex_buffers = existing.fn_cmd_bind_vertex_buffers
        self.fn_cmd_set_viewport = existing.fn_cmd_set_viewport
        self.fn_cmd_set_scissor = existing.fn_cmd_set_scissor
        self.fn_reset_command_pool = existing.fn_reset_command_pool
        self.fn_begin_rendering = existing.fn_begin_rendering
        self.fn_end_rendering = existing.fn_end_rendering
        self.fn_draw_indirect = existing.fn_draw_indirect
        self.fn_draw_indexed_indirect = existing.fn_draw_indexed_indirect
        self.fn_draw_indexed_indirect_count = existing.fn_draw_indexed_indirect_count
        self.fn_draw_indirect_count = existing.fn_draw_indirect_count
        self.fn_pipeline_barrier = existing.fn_pipeline_barrier
        self.fn_write_timestamp = existing.fn_write_timestamp
        self.fn_copy_buffer_to_image = existing.fn_copy_buffer_to_image
        self.fn_reset_query_pool = existing.fn_reset_query_pool
        self.fn_get_query_results = existing.fn_get_query_results
        self.fn_queue_submit = existing.fn_queue_submit
        self.fn_queue_submit2 = existing.fn_queue_submit2
        self.fn_pipeline_barrier2 = existing.fn_pipeline_barrier2
        self.fn_set_hdr_metadata = existing.fn_set_hdr_metadata
        self.fn_get_device_fault_info = existing.fn_get_device_fault_info
        self.fn_wait_semaphores = existing.fn_wait_semaphores
        self.fn_update_descriptors = existing.fn_update_descriptors
        self.fn_calibrate = existing.fn_calibrate
        self.sync2_submits_count = existing.sync2_submits_count
        self.batched_barriers_flushed = existing.batched_barriers_flushed
        self.hdr_metadata = existing.hdr_metadata
        self.barrier_batch = existing.barrier_batch^
        self.worker_cmd_pools = existing.worker_cmd_pools^
        self.worker_cmd_buffers = existing.worker_cmd_buffers^
        self.worker_secondary_cmd_buffers = existing.worker_secondary_cmd_buffers^
        self.recorder_pool = existing.recorder_pool^
        self.secondary_recorder_pool = existing.secondary_recorder_pool^
        self.device_call_cache_device = existing.device_call_cache_device
        self.ctrl_ptr = existing.ctrl_ptr

        existing.library = 0
        existing.instance = 0
        existing.physical = 0
        existing.device = 0
        existing.queue = 0
        existing.messenger = 0
        existing.messages = 0
        existing.arena = 0
        existing.arena_used = 0
        existing.memory_properties = 0
        existing.display = 0
        existing.timeline = 0
        existing.side_queue = 0
        existing.side_timeline = 0
        existing.side_pool = 0
        existing.transfer_queue = 0
        existing.transfer_timeline = 0
        existing.transfer_pool = 0
        existing.command_pool = 0
        existing.query_pool = 0
        existing.descriptor_layout = 0
        existing.pipeline_layout = 0
        existing.pipeline_cache = 0
        existing.pso_cache_dirty = False
        existing.initial_pso_cache_bytes = 0
        existing.descriptor_pool = 0
        existing.surface = 0
        existing.swapchain = 0
        existing.proc_instance = 0
        existing.proc_device = 0
        existing.device_call_cache_device = 0
        existing.ctrl_ptr = 0

        self.device_name = existing.device_name^
        self.command_buffers = existing.command_buffers^
        self.side_pools = existing.side_pools^
        self.pipelines = existing.pipelines^
        self.images = existing.images^
        self.image_views = existing.image_views^
        self.swapchain_image_layouts = existing.swapchain_image_layouts^
        self.acquire_semaphores = existing.acquire_semaphores^
        self.finished_semaphores = existing.finished_semaphores^
        self.error = existing.error^
        self.device_call_cache = existing.device_call_cache^
        self.overflow_slabs = existing.overflow_slabs^
        self.aliased_heaps = existing.aliased_heaps^
        self.robust = existing.robust^
        self.breadcrumb_buf = existing.breadcrumb_buf^
        self.last_gpu_breadcrumb_word = existing.last_gpu_breadcrumb_word
        self.gpu_breadcrumbs_recorded = existing.gpu_breadcrumbs_recorded
        existing.last_gpu_breadcrumb_word = 0
        existing.gpu_breadcrumbs_recorded = 0

    def __deinit__(deinit self):
        self.close()

    def fail(mut self, message: String) -> Bool:
        self.error = message
        return False

    def check(mut self, result: Int32, what: String) -> Bool:
        if result != SUCCESS:
            var was_lost = self.robust.device_lost
            var is_lost = self.robust.note_result(result, what)
            if is_lost and not was_lost:
                _ = self.query_device_fault_info()
            return self.fail(what + " returned " + String(result))
        return True

    def write_gpu_breadcrumb(
        mut self,
        pass_index: Int,
        pass_name: String,
        marker_value: UInt32,
        stage_bits: Int = 0,
        cmd_slot: Int = -1,
    ):
        """Records a GPU execution pass breadcrumb both in CPU history and via GPU `vkCmdFillBuffer`
        into a host-visible 256-byte marker buffer for post-TDR crash diagnostics."""
        self.robust.record_breadcrumb(pass_index, pass_name, marker_value, stage_bits)
        self.gpu_breadcrumbs_recorded += 1
        if cmd_slot >= 0 and cmd_slot < len(self.command_buffers) and self.device != 0:
            if self.breadcrumb_buf.vk_buffer == 0:
                self.breadcrumb_buf = self.create_buffer(256, local=False)
                if self.breadcrumb_buf.cpu_address != 0:
                    _ = external_call["memset", Int](self.breadcrumb_buf.cpu_address, Int32(0), 256)
            if self.breadcrumb_buf.vk_buffer != 0:
                # Word 0 stores the latest executed pass marker; word (1 + (pass_index & 62)) stores per-pass history.
                var vk_buf = self.breadcrumb_buf.vk_buffer
                var fn_fill = self.fn_cmd_fill_buffer if self.fn_cmd_fill_buffer != 0 else self.device_call("vkCmdFillBuffer")
                var cmd = self.command_buffers[cmd_slot]
                if fn_fill != 0 and cmd != 0:
                    _ = call5(fn_fill, cmd, vk_buf, 0, 4, Int(marker_value))
                    var hist_slot = 1 + (max(0, pass_index) & 62)
                    _ = call5(fn_fill, cmd, vk_buf, hist_slot * 4, 4, Int(marker_value))

    def write_gpu_breadcrumb_rec(
        mut self,
        mut rec: CommandRecorder,
        pass_index: Int,
        pass_name: String,
        marker_value: UInt32,
        stage_bits: Int = 0,
    ):
        """Records a GPU execution pass breadcrumb into `rec` (`CommandRecorder`) + CPU history
        via `rec.fill_buffer` into the host-visible 256-byte marker buffer for post-TDR diagnostics."""
        self.robust.record_breadcrumb(pass_index, pass_name, marker_value, stage_bits)
        self.gpu_breadcrumbs_recorded += 1
        if self.device != 0:
            if self.breadcrumb_buf.vk_buffer == 0:
                self.breadcrumb_buf = self.create_buffer(256, local=False)
                if self.breadcrumb_buf.cpu_address != 0:
                    _ = external_call["memset", Int](self.breadcrumb_buf.cpu_address, Int32(0), 256)
            if self.breadcrumb_buf.vk_buffer != 0:
                if rec.fn_cmd_fill_buffer == 0 and self.fn_cmd_fill_buffer != 0:
                    rec.fn_cmd_fill_buffer = self.fn_cmd_fill_buffer
                rec.fill_buffer(self.breadcrumb_buf, 0, 4, marker_value)
                var hist_slot = 1 + (max(0, pass_index) & 62)
                rec.fill_buffer(self.breadcrumb_buf, hist_slot * 4, 4, marker_value)

    def read_last_gpu_breadcrumb(mut self) -> UInt32:
        """Reads back the latest GPU-written pass marker from the host-visible breadcrumb buffer."""
        if self.breadcrumb_buf.cpu_address != 0:
            self.last_gpu_breadcrumb_word = get32(self.breadcrumb_buf.cpu_address)
        return self.last_gpu_breadcrumb_word

    def query_device_fault_info(mut self) -> VkDeviceFaultReport:
        """Extracts `VK_EXT_device_fault` crash diagnostics (if supported) plus GPU-written & CPU pass breadcrumbs."""
        var gpu_marker = self.read_last_gpu_breadcrumb()
        if self.device != 0 and self.has_device_fault and self.fn_get_device_fault_info != 0:
            var saved = self.mark()
            var counts = self.scratch(DEVICE_FAULT_COUNTS_BYTES)
            put32(counts, TYPE_DEVICE_FAULT_COUNTS_EXT)
            var rc1 = call3(self.fn_get_device_fault_info, self.device, counts, 0)
            if rc1 == SUCCESS or rc1 == 5:  # VK_INCOMPLETE == 5
                var n_addr = min(64, Int(get32(counts + 16)))
                var n_ven = min(64, Int(get32(counts + 20)))
                var bin_sz = UInt64(get64(counts + 24))
                var addr_buf = self.scratch(max(1, n_addr) * DEVICE_FAULT_ADDRESS_INFO_BYTES) if n_addr > 0 else 0
                var ven_buf = self.scratch(max(1, n_ven) * DEVICE_FAULT_VENDOR_INFO_BYTES) if n_ven > 0 else 0
                var info = self.scratch(DEVICE_FAULT_INFO_BYTES)
                put32(info, TYPE_DEVICE_FAULT_INFO_EXT)
                put64(info + 272, addr_buf)
                put64(info + 280, ven_buf)
                put64(info + 288, 0)
                put32(counts + 16, UInt32(n_addr))
                put32(counts + 20, UInt32(n_ven))
                put64(counts + 24, 0)
                var rc2 = call3(self.fn_get_device_fault_info, self.device, counts, info)
                if rc2 == SUCCESS or rc2 == 5:
                    var got_addr = min(n_addr, Int(get32(counts + 16)))
                    var got_ven = min(n_ven, Int(get32(counts + 20)))
                    var rep = self.robust.parse_device_fault_buffers(
                        info + 16, got_addr, addr_buf, got_ven, ven_buf, bin_sz
                    )
                    if gpu_marker != 0:
                        rep.description += " [gpu_marker=" + String(Int(gpu_marker)) + "]"
                    self.reset_to(saved)
                    return rep^
            self.reset_to(saved)
        var reason = self.robust.device_lost_reason
        if gpu_marker != 0:
            reason += " [gpu_marker=" + String(Int(gpu_marker)) + "]"
        return self.robust.snapshot_breadcrumbs_into_fault(reason)

    def set_hdr_metadata(mut self, meta: VkHdrMasteringMetadata) -> Bool:
        """Applies CTA-861.3 mastering display & MaxCLL/MaxFALL metadata via `VK_EXT_hdr_metadata`."""
        self.hdr_metadata = meta
        if self.device == 0 or self.swapchain == 0 or not self.has_hdr_metadata or self.fn_set_hdr_metadata == 0:
            return False
        var saved = self.mark()
        var sw_ptr = self.scratch(8)
        put64(sw_ptr, self.swapchain)
        var md = self.scratch(64)
        put32(md, TYPE_HDR_METADATA_EXT)
        put32(md + 16, bitcast[DType.uint32](meta.red_x))
        put32(md + 20, bitcast[DType.uint32](meta.red_y))
        put32(md + 24, bitcast[DType.uint32](meta.green_x))
        put32(md + 28, bitcast[DType.uint32](meta.green_y))
        put32(md + 32, bitcast[DType.uint32](meta.blue_x))
        put32(md + 36, bitcast[DType.uint32](meta.blue_y))
        put32(md + 40, bitcast[DType.uint32](meta.white_x))
        put32(md + 44, bitcast[DType.uint32](meta.white_y))
        put32(md + 48, bitcast[DType.uint32](meta.max_luminance))
        put32(md + 52, bitcast[DType.uint32](meta.min_luminance))
        put32(md + 56, bitcast[DType.uint32](meta.max_cll))
        put32(md + 60, bitcast[DType.uint32](meta.max_fall))
        _ = call4(self.fn_set_hdr_metadata, self.device, 1, sw_ptr, md)
        self.reset_to(saved)
        return True

    def make_command_recorder_raw(
        self, cmd_buffer: Int, queue_family: UInt32 = 0, arena_bytes: Int = 65536
    ) -> CommandRecorder:
        """Creates an isolated per-thread `CommandRecorder` bound to `cmd_buffer` with its own scratch arena."""
        var rec = CommandRecorder(cmd_buffer, queue_family, self.has_sync2, arena_bytes)
        rec.fn_begin_commands = self.fn_begin_commands
        rec.fn_end_commands = self.fn_end_commands
        rec.fn_reset_commands = self.fn_reset_commands
        rec.fn_cmd_execute_commands = self.fn_cmd_execute_commands
        rec.fn_bind_pipeline = self.fn_bind_pipeline
        rec.fn_bind_descriptor_sets = self.fn_bind_descriptor_sets
        rec.fn_push_constants = self.fn_push_constants
        rec.fn_dispatch = self.fn_dispatch
        rec.fn_dispatch_indirect = self.fn_dispatch_indirect
        rec.fn_pipeline_barrier = self.fn_pipeline_barrier
        rec.fn_pipeline_barrier2 = self.fn_pipeline_barrier2
        rec.fn_copy_buffer = self.fn_copy_buffer
        rec.fn_cmd_fill_buffer = self.fn_cmd_fill_buffer
        rec.fn_cmd_draw = self.fn_cmd_draw
        rec.fn_cmd_draw_indexed = self.fn_cmd_draw_indexed
        rec.fn_cmd_bind_index_buffer = self.fn_cmd_bind_index_buffer
        rec.fn_cmd_bind_vertex_buffers = self.fn_cmd_bind_vertex_buffers
        rec.fn_cmd_set_viewport = self.fn_cmd_set_viewport
        rec.fn_cmd_set_scissor = self.fn_cmd_set_scissor
        rec.fn_reset_command_pool = self.fn_reset_command_pool
        rec.fn_begin_rendering = self.fn_begin_rendering
        rec.fn_end_rendering = self.fn_end_rendering
        rec.fn_draw_indirect = self.fn_draw_indirect
        rec.fn_draw_indexed_indirect = self.fn_draw_indexed_indirect
        rec.fn_draw_indexed_indirect_count = self.fn_draw_indexed_indirect_count
        rec.fn_draw_indirect_count = self.fn_draw_indirect_count
        rec.fn_write_timestamp = self.fn_write_timestamp
        rec.fn_copy_buffer_to_image = self.fn_copy_buffer_to_image
        rec.query_pool = self.query_pool
        return rec^

    def make_command_recorder(self, frame: Int, arena_bytes: Int = 65536) -> CommandRecorder:
        var cb = self.command_buffers[frame] if (frame >= 0 and frame < len(self.command_buffers)) else 0
        return self.make_command_recorder_raw(cb, self.family, arena_bytes)

    def ensure_worker_command_pools(mut self, worker_count: Int, arena_bytes: Int = 65536) -> Bool:
        """Allocates persistent per-worker `VkCommandPool`s + reusable `CommandRecorder`s once
        (zero per-pass `calloc`/`free` and zero per-frame pool creation)."""
        var target = max(1, worker_count)
        while len(self.recorder_pool) < target:
            var idx = len(self.recorder_pool)
            var cb = 0
            var sec_cb = 0
            if self.device != 0:
                self.rewind()
                var pinfo = self.scratch(24)
                put32(pinfo, TYPE_COMMAND_POOL_CREATE_INFO)
                put32(pinfo + 16, UInt32(2))  # VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
                put32(pinfo + 20, self.family)
                var pslot = self.scratch(8)
                if call4(self.device_call("vkCreateCommandPool"), self.device, pinfo, 0, pslot) == SUCCESS:
                    var pool = get64(pslot)
                    self.worker_cmd_pools.append(pool)
                    var ainfo = self.scratch(32)
                    put32(ainfo, TYPE_COMMAND_BUFFER_ALLOCATE_INFO)
                    put64(ainfo + 16, pool)
                    put32(ainfo + 24, VK_COMMAND_BUFFER_LEVEL_PRIMARY)
                    put32(ainfo + 28, 1)
                    var cslot = self.scratch(8)
                    if call3(self.device_call("vkAllocateCommandBuffers"), self.device, ainfo, cslot) == SUCCESS:
                        cb = get64(cslot)
                    self.worker_cmd_buffers.append(cb)
                    put32(ainfo + 24, VK_COMMAND_BUFFER_LEVEL_SECONDARY)
                    put64(cslot, 0)
                    if call3(self.device_call("vkAllocateCommandBuffers"), self.device, ainfo, cslot) == SUCCESS:
                        sec_cb = get64(cslot)
                    self.worker_secondary_cmd_buffers.append(sec_cb)
                else:
                    self.worker_cmd_pools.append(0)
                    self.worker_cmd_buffers.append(0)
                    self.worker_secondary_cmd_buffers.append(0)
            else:
                self.worker_cmd_pools.append(0)
                self.worker_cmd_buffers.append(0)
                self.worker_secondary_cmd_buffers.append(0)
            var rec = self.make_command_recorder_raw(cb, self.family, arena_bytes)
            self.recorder_pool.append(rec^)
            var sec_rec = self.make_command_recorder_raw(sec_cb, self.family, arena_bytes)
            sec_rec.is_secondary = True
            self.secondary_recorder_pool.append(sec_rec^)
            _ = idx
        return len(self.recorder_pool) >= target

    def reset_worker_command_pools(mut self):
        """Resets all persistent per-worker `VkCommandPool`s and rewinds their `CommandRecorder`s."""
        if self.device != 0:
            var fn_reset_pool = (
                self.fn_reset_command_pool if self.fn_reset_command_pool != 0 else self.device_call("vkResetCommandPool")
            )
            if fn_reset_pool != 0:
                for i in range(len(self.worker_cmd_pools)):
                    if self.worker_cmd_pools[i] != 0:
                        _ = call3(fn_reset_pool, self.device, self.worker_cmd_pools[i], 0)
        for i in range(len(self.recorder_pool)):
            self.recorder_pool[i].rewind()
            self.recorder_pool[i].batch.clear()
        for i in range(len(self.secondary_recorder_pool)):
            self.secondary_recorder_pool[i].rewind()
            self.secondary_recorder_pool[i].batch.clear()

    def reset_worker_command_pool_slot(mut self, slot: Int):
        """Resets a single per-frame worker `VkCommandPool` slot safely without disturbing other in-flight frames."""
        if slot < 0:
            return
        if self.device != 0 and slot < len(self.worker_cmd_pools) and self.worker_cmd_pools[slot] != 0:
            var fn_reset_pool = (
                self.fn_reset_command_pool if self.fn_reset_command_pool != 0 else self.device_call("vkResetCommandPool")
            )
            if fn_reset_pool != 0:
                _ = call3(fn_reset_pool, self.device, self.worker_cmd_pools[slot], 0)
        if slot < len(self.recorder_pool):
            self.recorder_pool[slot].rewind()
            self.recorder_pool[slot].batch.clear()
        if slot < len(self.secondary_recorder_pool):
            self.secondary_recorder_pool[slot].rewind()
            self.secondary_recorder_pool[slot].batch.clear()

    def end_commands(mut self, slot: Int) -> Bool:
        """Ends recording on `command_buffers[slot]` so it can be batched into `submit_cmd_buffers2_timeline`."""
        if self.device == 0 or slot < 0 or slot >= len(self.command_buffers):
            return False
        self._auto_flush_barriers(slot)
        var cb = self.command_buffers[slot]
        if cb == 0 or self.fn_end_commands == 0:
            return False
        return self.check(call1(self.fn_end_commands, cb), "vkEndCommandBuffer")

    def begin_worker_command_buffer(mut self, worker_slot: Int) -> Int:
        """Begins recording on `worker_cmd_buffers[worker_slot]` and returns its `VkCommandBuffer` handle (0 on error)."""
        if self.device == 0 or worker_slot < 0:
            return 0
        if worker_slot >= len(self.worker_cmd_buffers):
            if not self.ensure_worker_command_pools(worker_slot + 1):
                return 0
        var cb = self.worker_cmd_buffers[worker_slot]
        if cb == 0 or self.fn_begin_commands == 0:
            return 0
        self.rewind()
        var info = self.scratch(32)
        put32(info, TYPE_COMMAND_BUFFER_BEGIN_INFO)
        put32(info + 16, UInt32(1))  # VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
        if not self.check(call2(self.fn_begin_commands, cb, info), "vkBeginCommandBuffer(worker)"):
            return 0
        return cb

    def end_and_submit_worker_cmd_buffer2(
        mut self,
        worker_slot: Int,
        waits: List[VkSubmit2SemaphoreDesc],
        signals: List[VkSubmit2SemaphoreDesc],
        use_side_queue: Bool = False,
    ) -> Bool:
        """Ends `worker_cmd_buffers[worker_slot]` and submits it via Sync2 `submit_cmd_buffer2`."""
        if self.device == 0 or worker_slot < 0 or worker_slot >= len(self.worker_cmd_buffers):
            return False
        var cb = self.worker_cmd_buffers[worker_slot]
        if cb == 0 or self.fn_end_commands == 0:
            return False
        if not self.check(call1(self.fn_end_commands, cb), "vkEndCommandBuffer(worker)"):
            return False
        return self.submit_cmd_buffer2(cb, waits, signals, use_side_queue=use_side_queue)

    def pooled_worker_recorder(mut self, worker_slot: Int) -> Pointer[CommandRecorder, MutAnyOrigin]:
        """Returns a reusable pooled `CommandRecorder` bound to `worker_cmd_buffers[worker_slot]`
        with its own isolated scratch arena & per-worker `VkCommandPool` (for lock-free `JobPool` recording)."""
        var slot = max(0, worker_slot)
        var need = slot + 1
        if len(self.recorder_pool) < need or len(self.worker_cmd_buffers) < need:
            _ = self.ensure_worker_command_pools(need)
        var cb = self.worker_cmd_buffers[slot] if slot < len(self.worker_cmd_buffers) else 0
        self.recorder_pool[slot].rebind(cb, self.family)
        self.recorder_pool[slot].has_sync2 = self.has_sync2
        self.recorder_pool[slot].fn_begin_commands = self.fn_begin_commands
        self.recorder_pool[slot].fn_end_commands = self.fn_end_commands
        self.recorder_pool[slot].fn_reset_commands = self.fn_reset_commands
        self.recorder_pool[slot].fn_cmd_execute_commands = self.fn_cmd_execute_commands
        self.recorder_pool[slot].fn_bind_pipeline = self.fn_bind_pipeline
        self.recorder_pool[slot].fn_bind_descriptor_sets = self.fn_bind_descriptor_sets
        self.recorder_pool[slot].fn_push_constants = self.fn_push_constants
        self.recorder_pool[slot].fn_dispatch = self.fn_dispatch
        self.recorder_pool[slot].fn_dispatch_indirect = self.fn_dispatch_indirect
        self.recorder_pool[slot].fn_pipeline_barrier = self.fn_pipeline_barrier
        self.recorder_pool[slot].fn_pipeline_barrier2 = self.fn_pipeline_barrier2
        self.recorder_pool[slot].fn_copy_buffer = self.fn_copy_buffer
        self.recorder_pool[slot].fn_cmd_fill_buffer = self.fn_cmd_fill_buffer
        self.recorder_pool[slot].fn_cmd_draw = self.fn_cmd_draw
        self.recorder_pool[slot].fn_cmd_draw_indexed = self.fn_cmd_draw_indexed
        self.recorder_pool[slot].fn_cmd_bind_index_buffer = self.fn_cmd_bind_index_buffer
        self.recorder_pool[slot].fn_cmd_bind_vertex_buffers = self.fn_cmd_bind_vertex_buffers
        self.recorder_pool[slot].fn_cmd_set_viewport = self.fn_cmd_set_viewport
        self.recorder_pool[slot].fn_cmd_set_scissor = self.fn_cmd_set_scissor
        self.recorder_pool[slot].fn_reset_command_pool = self.fn_reset_command_pool
        self.recorder_pool[slot].fn_begin_rendering = self.fn_begin_rendering
        self.recorder_pool[slot].fn_end_rendering = self.fn_end_rendering
        self.recorder_pool[slot].fn_draw_indirect = self.fn_draw_indirect
        self.recorder_pool[slot].fn_draw_indexed_indirect = self.fn_draw_indexed_indirect
        self.recorder_pool[slot].fn_draw_indexed_indirect_count = self.fn_draw_indexed_indirect_count
        self.recorder_pool[slot].fn_draw_indirect_count = self.fn_draw_indirect_count
        self.recorder_pool[slot].fn_write_timestamp = self.fn_write_timestamp
        self.recorder_pool[slot].fn_copy_buffer_to_image = self.fn_copy_buffer_to_image
        self.recorder_pool[slot].query_pool = self.query_pool
        return Pointer[CommandRecorder, MutAnyOrigin](
            unsafe_from_address=Int(self.recorder_pool.unsafe_ptr().unsafe_offset(slot))
        )

    def pooled_secondary_worker_recorder(mut self, worker_slot: Int) -> Pointer[CommandRecorder, MutAnyOrigin]:
        """Returns a reusable pooled `CommandRecorder` bound to `worker_secondary_cmd_buffers[worker_slot]`
        (`VK_COMMAND_BUFFER_LEVEL_SECONDARY`) with its own isolated scratch arena & per-worker `VkCommandPool`."""
        var slot = max(0, worker_slot)
        var need = slot + 1
        if len(self.secondary_recorder_pool) < need or len(self.worker_secondary_cmd_buffers) < need:
            _ = self.ensure_worker_command_pools(need)
        var cb = self.worker_secondary_cmd_buffers[slot] if slot < len(self.worker_secondary_cmd_buffers) else 0
        self.secondary_recorder_pool[slot].rebind(cb, self.family)
        self.secondary_recorder_pool[slot].is_secondary = True
        self.secondary_recorder_pool[slot].has_sync2 = self.has_sync2
        self.secondary_recorder_pool[slot].fn_begin_commands = self.fn_begin_commands
        self.secondary_recorder_pool[slot].fn_end_commands = self.fn_end_commands
        self.secondary_recorder_pool[slot].fn_reset_commands = self.fn_reset_commands
        self.secondary_recorder_pool[slot].fn_cmd_execute_commands = self.fn_cmd_execute_commands
        self.secondary_recorder_pool[slot].fn_bind_pipeline = self.fn_bind_pipeline
        self.secondary_recorder_pool[slot].fn_bind_descriptor_sets = self.fn_bind_descriptor_sets
        self.secondary_recorder_pool[slot].fn_push_constants = self.fn_push_constants
        self.secondary_recorder_pool[slot].fn_dispatch = self.fn_dispatch
        self.secondary_recorder_pool[slot].fn_dispatch_indirect = self.fn_dispatch_indirect
        self.secondary_recorder_pool[slot].fn_pipeline_barrier = self.fn_pipeline_barrier
        self.secondary_recorder_pool[slot].fn_pipeline_barrier2 = self.fn_pipeline_barrier2
        self.secondary_recorder_pool[slot].fn_copy_buffer = self.fn_copy_buffer
        self.secondary_recorder_pool[slot].fn_cmd_fill_buffer = self.fn_cmd_fill_buffer
        self.secondary_recorder_pool[slot].fn_cmd_draw = self.fn_cmd_draw
        self.secondary_recorder_pool[slot].fn_cmd_draw_indexed = self.fn_cmd_draw_indexed
        self.secondary_recorder_pool[slot].fn_cmd_bind_index_buffer = self.fn_cmd_bind_index_buffer
        self.secondary_recorder_pool[slot].fn_cmd_bind_vertex_buffers = self.fn_cmd_bind_vertex_buffers
        self.secondary_recorder_pool[slot].fn_cmd_set_viewport = self.fn_cmd_set_viewport
        self.secondary_recorder_pool[slot].fn_cmd_set_scissor = self.fn_cmd_set_scissor
        self.secondary_recorder_pool[slot].fn_reset_command_pool = self.fn_reset_command_pool
        self.secondary_recorder_pool[slot].fn_begin_rendering = self.fn_begin_rendering
        self.secondary_recorder_pool[slot].fn_end_rendering = self.fn_end_rendering
        self.secondary_recorder_pool[slot].fn_draw_indirect = self.fn_draw_indirect
        self.secondary_recorder_pool[slot].fn_draw_indexed_indirect = self.fn_draw_indexed_indirect
        self.secondary_recorder_pool[slot].fn_draw_indexed_indirect_count = self.fn_draw_indexed_indirect_count
        self.secondary_recorder_pool[slot].fn_draw_indirect_count = self.fn_draw_indirect_count
        self.secondary_recorder_pool[slot].fn_write_timestamp = self.fn_write_timestamp
        self.secondary_recorder_pool[slot].fn_copy_buffer_to_image = self.fn_copy_buffer_to_image
        self.secondary_recorder_pool[slot].query_pool = self.query_pool
        return Pointer[CommandRecorder, MutAnyOrigin](
            unsafe_from_address=Int(self.secondary_recorder_pool.unsafe_ptr().unsafe_offset(slot))
        )

    def allocate_secondary_command_buffer(mut self, pool: Int = 0) -> Int:
        """Allocates a `VK_COMMAND_BUFFER_LEVEL_SECONDARY` command buffer from `pool` (default `self.command_pool`)."""
        var target_pool = pool if pool != 0 else self.command_pool
        if self.device == 0 or target_pool == 0:
            return 0
        var saved = self.mark()
        var info = self.scratch(32)
        put32(info, TYPE_COMMAND_BUFFER_ALLOCATE_INFO)
        put64(info + 16, target_pool)
        put32(info + 24, VK_COMMAND_BUFFER_LEVEL_SECONDARY)
        put32(info + 28, UInt32(1))
        var slot = self.scratch(8)
        var ok = self.check(
            call3(self.device_call("vkAllocateCommandBuffers"), self.device, info, slot),
            "vkAllocateCommandBuffers(secondary)",
        )
        var cb = get64(slot) if ok else 0
        self.reset_to(saved)
        return cb

    def begin_secondary_command_buffer(
        mut self,
        cmd_buffer: Int,
        inheritance: CommandBufferInheritanceInfo = CommandBufferInheritanceInfo(),
        flags: UInt32 = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    ) -> Bool:
        """Begins recording a `VK_COMMAND_BUFFER_LEVEL_SECONDARY` command buffer with `VkCommandBufferInheritanceInfo`."""
        if self.device == 0 or cmd_buffer == 0 or self.fn_begin_commands == 0:
            return False
        if self.fn_reset_commands != 0:
            _ = call2(self.fn_reset_commands, cmd_buffer, 0)
        var saved = self.mark()
        var inh = self.scratch(56)
        put32(inh, TYPE_COMMAND_BUFFER_INHERITANCE_INFO)
        put64(inh + 8, inheritance.p_next)
        put64(inh + 16, inheritance.render_pass)
        put32(inh + 24, inheritance.subpass)
        put64(inh + 32, inheritance.framebuffer)
        put32(inh + 40, inheritance.occlusion_query_enable)
        put32(inh + 44, inheritance.query_flags)
        put32(inh + 48, inheritance.pipeline_statistics)
        var info = self.scratch(32)
        put32(info, TYPE_COMMAND_BUFFER_BEGIN_INFO)
        put32(info + 16, flags)
        put64(info + 24, inh)
        var ok = self.check(call2(self.fn_begin_commands, cmd_buffer, info), "vkBeginCommandBuffer(secondary)")
        self.reset_to(saved)
        return ok

    def end_secondary_command_buffer(mut self, cmd_buffer: Int) -> Bool:
        """Ends recording a `VK_COMMAND_BUFFER_LEVEL_SECONDARY` command buffer."""
        if self.device == 0 or cmd_buffer == 0 or self.fn_end_commands == 0:
            return False
        return self.check(call1(self.fn_end_commands, cmd_buffer), "vkEndCommandBuffer(secondary)")

    def cmd_execute_commands_raw(mut self, primary_cb: Int, secondary_cbs: List[Int]) -> Bool:
        """Records `vkCmdExecuteCommands` into raw `primary_cb` handle."""
        var n = len(secondary_cbs)
        if n <= 0:
            return True
        if self.device == 0 or primary_cb == 0:
            return False
        var fn_exec = (
            self.fn_cmd_execute_commands
            if self.fn_cmd_execute_commands != 0
            else self.device_call("vkCmdExecuteCommands")
        )
        if fn_exec == 0:
            return False
        var saved = self.mark()
        var arr = self.scratch(n * 8)
        for i in range(n):
            put64(arr + i * 8, secondary_cbs[i])
        _ = call3(fn_exec, primary_cb, n, arr)
        self.reset_to(saved)
        return True

    def cmd_execute_commands(mut self, primary_slot: Int, secondary_cbs: List[Int]) -> Bool:
        """Records `vkCmdExecuteCommands` into `self.command_buffers[primary_slot]`."""
        if primary_slot < 0 or primary_slot >= len(self.command_buffers):
            return False
        return self.cmd_execute_commands_raw(self.command_buffers[primary_slot], secondary_cbs)

    def pooled_recorder_for_frame(mut self, frame: Int, worker_slot: Int = 0) -> Pointer[CommandRecorder, MutAnyOrigin]:
        """Returns a reusable pooled `CommandRecorder` rebound to `self.command_buffers[frame]` (zero calloc/free!)."""
        var need = max(1, worker_slot + 1)
        if len(self.recorder_pool) < need:
            _ = self.ensure_worker_command_pools(need)
        var cb = self.command_buffers[frame] if (frame >= 0 and frame < len(self.command_buffers)) else 0
        self.recorder_pool[worker_slot].rebind(cb, self.family)
        self.recorder_pool[worker_slot].has_sync2 = self.has_sync2
        self.recorder_pool[worker_slot].fn_begin_commands = self.fn_begin_commands
        self.recorder_pool[worker_slot].fn_end_commands = self.fn_end_commands
        self.recorder_pool[worker_slot].fn_reset_commands = self.fn_reset_commands
        self.recorder_pool[worker_slot].fn_cmd_execute_commands = self.fn_cmd_execute_commands
        self.recorder_pool[worker_slot].fn_bind_pipeline = self.fn_bind_pipeline
        self.recorder_pool[worker_slot].fn_bind_descriptor_sets = self.fn_bind_descriptor_sets
        self.recorder_pool[worker_slot].fn_push_constants = self.fn_push_constants
        self.recorder_pool[worker_slot].fn_dispatch = self.fn_dispatch
        self.recorder_pool[worker_slot].fn_dispatch_indirect = self.fn_dispatch_indirect
        self.recorder_pool[worker_slot].fn_pipeline_barrier = self.fn_pipeline_barrier
        self.recorder_pool[worker_slot].fn_pipeline_barrier2 = self.fn_pipeline_barrier2
        self.recorder_pool[worker_slot].fn_copy_buffer = self.fn_copy_buffer
        self.recorder_pool[worker_slot].fn_cmd_fill_buffer = self.fn_cmd_fill_buffer
        self.recorder_pool[worker_slot].fn_cmd_draw = self.fn_cmd_draw
        self.recorder_pool[worker_slot].fn_cmd_draw_indexed = self.fn_cmd_draw_indexed
        self.recorder_pool[worker_slot].fn_cmd_bind_index_buffer = self.fn_cmd_bind_index_buffer
        self.recorder_pool[worker_slot].fn_cmd_bind_vertex_buffers = self.fn_cmd_bind_vertex_buffers
        self.recorder_pool[worker_slot].fn_cmd_set_viewport = self.fn_cmd_set_viewport
        self.recorder_pool[worker_slot].fn_cmd_set_scissor = self.fn_cmd_set_scissor
        self.recorder_pool[worker_slot].fn_reset_command_pool = self.fn_reset_command_pool
        self.recorder_pool[worker_slot].fn_begin_rendering = self.fn_begin_rendering
        self.recorder_pool[worker_slot].fn_end_rendering = self.fn_end_rendering
        self.recorder_pool[worker_slot].fn_draw_indirect = self.fn_draw_indirect
        self.recorder_pool[worker_slot].fn_draw_indexed_indirect = self.fn_draw_indexed_indirect
        self.recorder_pool[worker_slot].fn_draw_indexed_indirect_count = self.fn_draw_indexed_indirect_count
        self.recorder_pool[worker_slot].fn_draw_indirect_count = self.fn_draw_indirect_count
        self.recorder_pool[worker_slot].fn_write_timestamp = self.fn_write_timestamp
        self.recorder_pool[worker_slot].fn_copy_buffer_to_image = self.fn_copy_buffer_to_image
        self.recorder_pool[worker_slot].query_pool = self.query_pool
        return Pointer[CommandRecorder, MutAnyOrigin](
            unsafe_from_address=Int(self.recorder_pool.unsafe_ptr().unsafe_offset(worker_slot))
        )

    # Robustness: device loss, out-of-memory and VRAM budgets (state in `vk_robust.mojo`).

    def is_device_lost(self) -> Bool:
        return self.robust.device_lost

    def mark_device_lost(mut self, reason: String):
        """Latches the device-lost state (used by the fault hook and by callers that saw the error elsewhere)."""
        _ = self.robust.note_result(VK_ERROR_DEVICE_LOST, reason)
        self.error = reason + " returned " + String(VK_ERROR_DEVICE_LOST)

    def _submit_blocked(mut self) -> Bool:
        """True when a submit must not reach the queue: the device is lost, or the fault hook says so now."""
        if self.robust.device_lost:
            self.error = "the Vulkan device is lost; submit refused"
            return True
        if self.robust.fault.tick_submit():
            self.mark_device_lost("vkQueueSubmit (injected fault)")
            return True
        return False

    def begin_soft_allocations(mut self):
        """Allocations until `end_soft_allocations` are optional (streamed mips, caches): they are refused
        once a device-local heap passes `robust.soft_budget_percent` of its budget."""
        self.robust.soft_depth += 1

    def end_soft_allocations(mut self):
        self.robust.soft_depth = max(0, self.robust.soft_depth - 1)

    def memory_type_heap(self, type_index: Int) -> Int:
        if type_index < 0 or self.memory_properties == 0:
            return -1
        return Int(get32(self.memory_properties + 4 + type_index * 8 + 4))

    def _slab_bytes_on_heap(self, heap: Int) -> Int:
        if self.ctrl_ptr == 0:
            return 0
        var total = 0
        ref blocks = _vk_ctrl_ptr(self.ctrl_ptr)[unsafe_offset=0].mem_blocks
        for addr in blocks:
            if addr != 0:
                ref blk = _vk_block_ptr(addr)[unsafe_offset=0]
                if self.memory_type_heap(blk.memory_type_index) == heap:
                    total += blk.size_bytes
        return total

    def query_memory_budgets(mut self) -> List[VkHeapBudget]:
        """Used and budget bytes per memory heap. With VK_EXT_memory_budget these are the driver's
        numbers (all processes' pressure included); without it the budget is 80% of the heap and the
        usage counts this device's sub-allocator slabs only. Never rewinds the scratch arena, so it is
        safe to call in the middle of an allocation."""
        var out = List[VkHeapBudget]()
        if self.memory_properties == 0:
            return out^
        var heap_count = min(16, Int(get32(self.memory_properties + 260)))
        var budgets = List[Int](length=heap_count, fill=0)
        var usages = List[Int](length=heap_count, fill=0)
        var from_driver = False
        if self.robust.has_memory_budget and self.physical != 0 and self.instance != 0:
            var saved = self.mark()
            var get2 = self.instance_call("vkGetPhysicalDeviceMemoryProperties2")
            if get2 != 0:
                var props = self.scratch(MEMORY_PROPERTIES_2_BYTES)
                var bud = self.scratch(MEMORY_BUDGET_PROPERTIES_BYTES)
                put32(props, TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2)
                put64(props + 8, bud)
                put32(bud, TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES)
                _ = call2(get2, self.physical, props)
                for h in range(heap_count):
                    budgets[h] = get64(bud + 16 + h * 8)
                    usages[h] = get64(bud + 16 + 128 + h * 8)
                from_driver = True
            self.reset_to(saved)
        for h in range(heap_count):
            var b = VkHeapBudget()
            b.heap_index = h
            b.size = get64(self.memory_properties + 264 + h * 16)
            b.device_local = (get32(self.memory_properties + 264 + h * 16 + 8) & VK_HEAP_DEVICE_LOCAL) != 0
            if from_driver and budgets[h] > 0:
                b.from_driver = True
                b.budget = budgets[h]
                b.usage = usages[h]
            else:
                b.budget = b.size // 10 * 8
                b.usage = self._slab_bytes_on_heap(h)
            if self.robust.fault.budget_override_bytes > 0 and b.device_local:
                b.budget = self.robust.fault.budget_override_bytes
            out.append(b)
        return out^

    def device_local_headroom(mut self) -> Int:
        """Bytes left before the largest device-local heap reaches its budget (-1 if unknown)."""
        var best = -1
        var best_size = -1
        var heaps = self.query_memory_budgets()
        for h in heaps:
            if h.device_local and h.size > best_size:
                best_size = h.size
                best = h.headroom()
        return best

    def _soft_allocation_refused(mut self, size: Int, type_index: Int) -> Bool:
        if not self.robust.soft_allocations_active() or not self._is_memory_type_device_local(type_index):
            return False
        var heap = self.memory_type_heap(type_index)
        var heaps = self.query_memory_budgets()
        if heap < 0 or heap >= len(heaps):
            return False
        var limit = heaps[heap].budget // 100 * self.robust.soft_budget_percent
        if heaps[heap].usage + size > limit:
            self.robust.budget_refusals += 1
            return True
        return False

    def timeline_value(mut self) -> UInt64:
        """The main timeline's completed value (non-blocking; 0 if unknown)."""
        if self.device == 0 or self.timeline == 0 or self.robust.device_lost:
            return 0
        var saved = self.mark()
        var get_value = self.device_call("vkGetSemaphoreCounterValue")
        if get_value == 0:
            self.reset_to(saved)
            return 0
        var slot = self.scratch(8)
        var result = call3(get_value, self.device, self.timeline, slot)
        var val = UInt64(get64(slot))
        self.reset_to(saved)
        if result != SUCCESS:
            _ = self.robust.note_result(result, "vkGetSemaphoreCounterValue")
            return 0
        return val

    def allocate_extra_command_buffers(mut self, count: Int) -> Int:
        """More primary command buffers on the main queue's pool, appended to `command_buffers`;
        the index of the first, -1 on failure (async uploads record into these)."""
        var first = len(self.command_buffers)
        if not self.allocate_command_buffers(count):
            return -1
        return first

    def reattach_recorded_surface(mut self, width: Int, height: Int) -> Bool:
        """Attaches the window the previous device presented to (see `robust.surface_kind`) and makes a
        swapchain with the same preferences. False when nothing was recorded or the attach failed."""
        var kind = self.robust.surface_kind
        var w = width if width > 0 else self.robust.surf_width
        var h = height if height > 0 else self.robust.surf_height
        var ok = False
        if kind == VK_SURFACE_WAYLAND:
            ok = self.create_surface(self.robust.surf_a, self.robust.surf_b, 2)
        elif kind == VK_SURFACE_XCB:
            ok = self.create_xcb_surface(self.robust.surf_a, self.robust.surf_b, 2)
        elif kind == VK_SURFACE_DRM:
            ok = self.create_drm_display_surface(
                self.robust.surf_a, self.robust.surf_b, w, h, self.robust.surf_refresh_mhz, 2, self.robust.surf_exact
            )
        if not ok:
            return False
        return self.create_swapchain(
            max(1, w),
            max(1, h),
            prefer_mailbox=self.robust.prefer_mailbox,
            prefer_hdr10=self.robust.prefer_hdr10,
            prefer_immediate=self.robust.prefer_immediate,
        )

    # Struct memory.

    def scratch(mut self, size: Int) -> Int:
        """Zeroed bytes, good until the next `rewind`."""
        var rounded = (max(1, size) + 15) & ~15
        if self.arena == 0 or self.arena_used + rounded > ARENA_BYTES:
            var slab = external_call["calloc", Int](Int(1), rounded)
            self.overflow_slabs.append(slab)
            return slab
        var address = self.arena + self.arena_used
        self.arena_used += rounded
        _ = external_call["memset", Int](address, Int32(0), rounded)
        return address

    def mark(self) -> Tuple[Int, Int]:
        """Captures the current scratch arena & overflow watermark for a scoped `reset_to()`."""
        return (self.arena_used, len(self.overflow_slabs))

    def reset_to(mut self, saved: Tuple[Int, Int]):
        """Rewinds scratch allocations back to a prior `mark()` without clobbering outer scratch memory."""
        self.arena_used = max(0, min(saved[0], self.arena_used))
        var target_overflow = max(0, min(saved[1], len(self.overflow_slabs)))
        while len(self.overflow_slabs) > target_overflow:
            var slab = self.overflow_slabs.pop()
            if slab != 0:
                external_call["free", NoneType](slab)

    def rewind(mut self):
        self.arena_used = 0
        if len(self.overflow_slabs) > 0:
            for slab in self.overflow_slabs:
                if slab != 0:
                    external_call["free", NoneType](slab)
            self.overflow_slabs.clear()

    def text(mut self, value: String) -> Int:
        var address = self.scratch(value.byte_length() + 1)
        _ = external_call["memcpy", Int](address, Int(value.unsafe_ptr()), value.byte_length())
        return address

    def name_list(mut self, names: List[String]) -> Int:
        var array = self.scratch(max(len(names), 1) * 8)
        for index in range(len(names)):
            put64(array + index * 8, self.text(names[index]))
        return array

    def instance_call(mut self, name: String) -> Int:
        var address = lookup(self.proc_instance, self.instance, self.text(name))
        return address

    def device_call(mut self, name: String) -> Int:
        """`vkGetDeviceProcAddr`, memoised per device: the hot recording helpers (barriers, rendering, draws,
        copies, AS builds) call this for every command, and a loader lookup costs a scratch memset + string copy."""
        if self.device_call_cache_device != self.device:
            self.device_call_cache.clear()
            self.device_call_cache_device = self.device
        var cached = self.device_call_cache.get(name)
        if cached:
            return cached.value()
        var address = lookup(self.proc_device, self.device, self.text(name))
        if address == 0:
            self.error = "the driver has no " + name
        elif self.device != 0:
            self.device_call_cache[name] = address
        return address

    # Bring-up.

    def _free_host_scratch(mut self):
        self.rewind()
        if self.arena != 0:
            external_call["free", NoneType](self.arena)
            self.arena = 0
            self.arena_used = 0
        if self.messages != 0:
            external_call["free", NoneType](self.messages)
            self.messages = 0
        if self.memory_properties != 0:
            external_call["free", NoneType](self.memory_properties)
            self.memory_properties = 0

    def _fail_init(mut self) -> Bool:
        var saved_err = self.error
        self.close()
        self.error = saved_err
        return False

    def initialize(mut self, validate: Bool = False, need_discrete: Bool = False) -> Bool:
        """Open the loader and the best GPU. False leaves `error` and nothing to close."""
        self._free_host_scratch()
        self.arena = external_call["malloc", Int](ARENA_BYTES)
        self.messages = external_call["calloc", Int](Int(2), Int(8))
        self.memory_properties = external_call["malloc", Int](520)
        var env_lib = env_value("FLINT_VULKAN_LIBRARY")
        var candidates = vulkan_loader_candidates()
        self.library = 0
        if env_lib.byte_length() > 0:
            self.library = dl_open(env_lib, GLOBAL_LOAD_LAZY | GLOBAL_LOAD_LOCAL)
        for ci in range(len(candidates)):
            if self.library != 0:
                break
            self.library = dl_open(candidates[ci], GLOBAL_LOAD_LAZY | GLOBAL_LOAD_LOCAL)
        if self.library == 0:
            _ = self.fail("no Vulkan loader on this system")
            return self._fail_init()
        var symbol = "vkGetInstanceProcAddr"
        self.proc_instance = dl_sym(self.library, symbol)
        if self.proc_instance == 0:
            _ = self.fail("the loader has no vkGetInstanceProcAddr")
            return self._fail_init()
        if not self.create_instance(validate):
            return self._fail_init()
        if not self.choose_device(need_discrete):
            return self._fail_init()
        if not self.create_device():
            return self._fail_init()
        if not (self.load_device_calls() and self.create_queue_objects()):
            return self._fail_init()
        return True

    def layer_available(mut self, wanted: String) -> Bool:
        self.rewind()
        var enumerate_layers = self.instance_call("vkEnumerateInstanceLayerProperties")
        var count_slot = self.scratch(8)
        if enumerate_layers == 0 or call2(enumerate_layers, count_slot, 0) != SUCCESS:
            return False
        var count = Int(get32(count_slot))
        var layers = external_call["malloc", Int](count * 520 + 8)
        put32(count_slot, UInt32(count))
        var found = False
        if call2(enumerate_layers, count_slot, layers) == SUCCESS:
            for index in range(count):
                if c_string(layers + index * 520) == wanted:
                    found = True
        external_call["free", NoneType](layers)
        return found

    def instance_extensions(mut self) -> List[String]:
        self.rewind()
        var enumerate_extensions = self.instance_call("vkEnumerateInstanceExtensionProperties")
        return self.read_extensions(call_instance=True, function=enumerate_extensions)

    def device_extensions(mut self) -> List[String]:
        self.rewind()
        var enumerate_extensions = self.instance_call("vkEnumerateDeviceExtensionProperties")
        return self.read_extensions(call_instance=False, function=enumerate_extensions)

    def read_extensions(mut self, call_instance: Bool, function: Int) -> List[String]:
        var names = List[String]()
        if function == 0:
            return names^
        var count_slot = self.scratch(8)
        var result: Int32
        if call_instance:
            result = call3(function, 0, count_slot, 0)
        else:
            result = call4(function, self.physical, 0, count_slot, 0)
        if result != SUCCESS:
            return names^
        var count = Int(get32(count_slot))
        var table = external_call["malloc", Int](count * 260 + 8)
        if call_instance:
            result = call3(function, 0, count_slot, table)
        else:
            result = call4(function, self.physical, 0, count_slot, table)
        if result == SUCCESS:
            for index in range(count):
                names.append(c_string(table + index * 260))
        external_call["free", NoneType](table)
        return names^

    def create_instance(mut self, validate: Bool) -> Bool:
        var offered = self.instance_extensions()
        var extensions = List[String]()
        for wanted in [
            "VK_KHR_surface",
            "VK_KHR_wayland_surface",
            "VK_KHR_xcb_surface",
            "VK_KHR_xlib_surface",
            "VK_KHR_win32_surface",
            "VK_EXT_metal_surface",
            "VK_KHR_android_surface",
            "VK_EXT_swapchain_colorspace",
        ]:
            if String(wanted) in offered:
                extensions.append(String(wanted))
        var has_surf = False
        var has_wl = False
        var has_xcb = False
        var has_xlib = False
        var has_win32 = False
        var has_metal = False
        var has_android = False
        var has_cs = False
        for ext in extensions:
            if ext == "VK_KHR_surface":
                has_surf = True
            elif ext == "VK_KHR_wayland_surface":
                has_wl = True
            elif ext == "VK_KHR_xcb_surface":
                has_xcb = True
            elif ext == "VK_KHR_xlib_surface":
                has_xlib = True
            elif ext == "VK_KHR_win32_surface":
                has_win32 = True
            elif ext == "VK_EXT_metal_surface":
                has_metal = True
            elif ext == "VK_KHR_android_surface":
                has_android = True
            elif ext == "VK_EXT_swapchain_colorspace":
                has_cs = True
        self.has_wayland_surface = has_surf and has_wl
        self.has_xcb_surface = has_surf and has_xcb
        self.has_xlib_surface = has_surf and has_xlib
        self.has_win32_surface = has_surf and has_win32
        self.has_metal_surface = has_surf and has_metal
        self.has_android_surface = has_surf and has_android
        self.has_swapchain_colorspace = has_surf and has_cs
        # Presenting straight to a KMS connector (platform/kms.mojo, GPU mode): all three or none.
        if has_surf and "VK_KHR_display" in offered and "VK_EXT_direct_mode_display" in offered and "VK_EXT_acquire_drm_display" in offered:
            extensions.append("VK_KHR_display")
            extensions.append("VK_EXT_direct_mode_display")
            extensions.append("VK_EXT_acquire_drm_display")
            self.has_display_surface = True
        # MoltenVK / Apple portability enumeration (`VK_KHR_portability_enumeration` + `VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR`)
        var port_res = moltenvk_instance_create_flags(offered)
        var instance_create_flags: UInt32 = port_res[0]
        if port_res[1]:
            extensions.append(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)
            self.has_portability_enumeration = True
        var layers = List[String]()
        var checked = validate or env_flag("FLINT_VULKAN_VALIDATION") or env_flag("FLINT_VK_VALIDATE")
        if checked:
            if not self.layer_available(VALIDATION_LAYER):
                return self.fail("the validation layers are not installed: sudo apt install vulkan-validationlayers")
            layers.append(VALIDATION_LAYER)
            extensions.append("VK_EXT_debug_utils")
        self.rewind()
        var application = self.scratch(48)
        put32(application, TYPE_APPLICATION_INFO)
        put64(application + 16, self.text("FlintEngine"))
        put64(application + 32, self.text("FlintEngine"))
        put32(application + 44, API_VERSION_1_3)
        var info = self.scratch(64)
        put32(info, TYPE_INSTANCE_CREATE_INFO)
        put32(info + 16, instance_create_flags)
        put64(info + 24, application)
        put32(info + 32, UInt32(len(layers)))
        put64(info + 40, self.name_list(layers))
        put32(info + 48, UInt32(len(extensions)))
        put64(info + 56, self.name_list(extensions))
        var messenger_info = self.scratch(48)
        if checked:
            # Chained here too, so instance creation itself is checked.
            var callback: DebugCallback = on_debug_message
            put32(messenger_info, TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO)
            put32(messenger_info + 20, SEVERITY_WARNING | SEVERITY_ERROR)
            put32(messenger_info + 24, MESSAGE_ALL)
            put64(messenger_info + 32, Pointer(to=callback).unsafe_bitcast[Int]()[unsafe_offset=0])
            put64(messenger_info + 40, self.messages)
            put64(info + 8, messenger_info)
        var slot = self.scratch(8)
        var create = self.instance_call("vkCreateInstance")
        var result = call3(create, info, 0, slot)
        if result != SUCCESS:
            return self.fail("vkCreateInstance returned " + String(result))
        self.instance = get64(slot)
        self.proc_device = self.instance_call("vkGetDeviceProcAddr")
        if checked:
            var create_messenger = self.instance_call("vkCreateDebugUtilsMessengerEXT")
            if not self.check(call4(create_messenger, self.instance, messenger_info, 0, slot), "vkCreateDebugUtilsMessengerEXT"):
                return False
            self.messenger = get64(slot)
        return True

    def choose_device(mut self, need_discrete: Bool) -> Bool:
        """The discrete GPU if there is one: the monitor's GPU has a desktop to keep alive."""
        self.rewind()
        var enumerate_devices = self.instance_call("vkEnumeratePhysicalDevices")
        var get_properties = self.instance_call("vkGetPhysicalDeviceProperties")
        var count_slot = self.scratch(8)
        if not self.check(call3(enumerate_devices, self.instance, count_slot, 0), "vkEnumeratePhysicalDevices"):
            return False
        var count = Int(get32(count_slot))
        if count == 0:
            return self.fail("Vulkan sees no GPU")
        var devices = self.scratch(count * 8)
        if not self.check(call3(enumerate_devices, self.instance, count_slot, devices), "vkEnumeratePhysicalDevices"):
            return False
        var force_cpu = env_flag("FLINT_VULKAN_LLVMPIPE")
        var properties = self.scratch(DEVICE_PROPERTIES_BYTES)
        var best_rank = 0
        for index in range(count):
            _ = call2(get_properties, get64(devices + index * 8), properties)
            var api = get32(properties)
            var kind = get32(properties + 16)
            var rank = (
                4
                if kind == DEVICE_TYPE_DISCRETE
                else (3 if kind == DEVICE_TYPE_VIRTUAL else (2 if kind == DEVICE_TYPE_INTEGRATED else 1))
            )
            if force_cpu and kind == 4:
                rank = 10
            if api < API_VERSION_1_2:
                rank = 0
            if rank > best_rank:
                best_rank = rank
                self.physical = get64(devices + index * 8)
                self.api_version = api
                self.device_type = kind
                self.device_name = c_string(properties + 20)
                self.timestamps = get32(properties + LIMIT_TIMESTAMP_COMPUTE) != 0
                self.timestamp_period = Float64(get_float(properties + LIMIT_TIMESTAMP_PERIOD))
                self.max_buffer = Int(get32(properties + LIMIT_MAX_STORAGE_RANGE))
                var gran = get64(properties + LIMIT_BUFFER_IMAGE_GRANULARITY)
                self.buffer_image_granularity = gran if gran > 0 else 1
        if best_rank == 0:
            return self.fail("no Vulkan 1.2 GPU")
        if need_discrete and self.device_type != DEVICE_TYPE_DISCRETE:
            return self.fail("this run may only use a discrete GPU, and Vulkan found " + self.device_name)
        var get_memory = self.instance_call("vkGetPhysicalDeviceMemoryProperties")
        _ = call2(get_memory, self.physical, self.memory_properties)
        self.is_uma = detect_uma_from_memory_properties(self.memory_properties)
        return self.choose_family()

    def choose_family(mut self) -> Bool:
        self.rewind()
        var get_families = self.instance_call("vkGetPhysicalDeviceQueueFamilyProperties")
        var count_slot = self.scratch(8)
        _ = call3(get_families, self.physical, count_slot, 0)
        var count = Int(get32(count_slot))
        var families = self.scratch(count * 24)
        _ = call3(get_families, self.physical, count_slot, families)
        var found = False
        for index in range(count):
            # The universal queue: every driver can present from it.
            var flags = get32(families + index * 24)
            if (flags & (QUEUE_GRAPHICS | QUEUE_COMPUTE)) == (QUEUE_GRAPHICS | QUEUE_COMPUTE):
                self.family = UInt32(index)
                if get32(families + index * 24 + 8) == 0:
                    self.timestamps = False
                found = True
                break
        if not found:
            return self.fail(self.device_name + " has no compute queue")
        # The side queue: async compute where the driver offers it.
        self.side_family = self.family
        self.side_index = -1
        for index in range(count):
            var flags = get32(families + index * 24)
            if (flags & QUEUE_COMPUTE) != 0 and (flags & QUEUE_GRAPHICS) == 0 and get32(families + index * 24 + 4) > 0:
                self.side_family = UInt32(index)
                self.side_index = 0
                break
        if self.side_index < 0 and get32(families + Int(self.family) * 24 + 4) >= 2:
            self.side_index = 1
        # Dedicated DMA transfer queue (`VK_QUEUE_TRANSFER_BIT` without graphics/compute) for async uploads.
        self.transfer_family = self.family
        self.transfer_index = -1
        for index in range(count):
            var flags = get32(families + index * 24)
            if (
                (flags & QUEUE_TRANSFER) != 0
                and (flags & (QUEUE_GRAPHICS | QUEUE_COMPUTE)) == 0
                and get32(families + index * 24 + 4) > 0
            ):
                self.transfer_family = UInt32(index)
                self.transfer_index = 0
                break
        return True

    def create_device(mut self) -> Bool:
        var offered = self.device_extensions()
        var extensions = List[String]()
        var mv_exts = moltenvk_plan_device_extensions(self.api_version, offered)
        var want_khr_dyn_render = False
        var want_khr_sync2 = False
        for mei in range(len(mv_exts)):
            var ext_n = mv_exts[mei]
            extensions.append(ext_n)
            if ext_n == VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME:
                self.has_portability_subset = True
            elif ext_n == VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME:
                want_khr_dyn_render = True
            elif ext_n == VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME:
                want_khr_sync2 = True
        if "VK_KHR_external_memory_fd" in offered:
            extensions.append("VK_KHR_external_memory_fd")
            self.has_external_memory_fd = True
            if "VK_EXT_external_memory_dma_buf" in offered:
                extensions.append("VK_EXT_external_memory_dma_buf")
                self.has_dma_buf = True
        if "VK_KHR_external_semaphore_fd" in offered:
            extensions.append("VK_KHR_external_semaphore_fd")
            self.has_external_semaphore_fd = True
        var calibration = "vkGetCalibratedTimestampsKHR"
        if "VK_KHR_calibrated_timestamps" in offered:
            extensions.append("VK_KHR_calibrated_timestamps")
            self.has_calibration = True
        elif "VK_EXT_calibrated_timestamps" in offered:
            extensions.append("VK_EXT_calibrated_timestamps")
            calibration = "vkGetCalibratedTimestampsEXT"
            self.has_calibration = True
        if "VK_KHR_swapchain" in offered:
            extensions.append("VK_KHR_swapchain")
            self.has_swapchain = True
            if "VK_GOOGLE_display_timing" in offered:
                extensions.append("VK_GOOGLE_display_timing")
                self.has_display_timing = True
        if "VK_EXT_memory_budget" in offered:
            extensions.append("VK_EXT_memory_budget")
            self.robust.has_memory_budget = True
        if "VK_EXT_hdr_metadata" in offered:
            extensions.append("VK_EXT_hdr_metadata")
            self.has_hdr_metadata = True
        var want_device_fault = env_flag("FLINT_VK_DEVICE_FAULT") and "VK_EXT_device_fault" in offered
        if want_device_fault:
            extensions.append("VK_EXT_device_fault")
            self.has_device_fault = True
            self.robust.has_device_fault = True
        var want_rt = (
            self.device_type != DEVICE_TYPE_CPU
            and "VK_KHR_acceleration_structure" in offered
            and "VK_KHR_ray_query" in offered
            and "VK_KHR_deferred_host_operations" in offered
        )
        if want_rt:
            extensions.append("VK_KHR_deferred_host_operations")
            extensions.append("VK_KHR_acceleration_structure")
            extensions.append("VK_KHR_ray_query")
        self.rewind()
        var priority = self.scratch(8)
        put32(priority, 0x3F800000)  # 1.0
        put32(priority + 4, 0x3F800000)
        var separate_side = self.side_index >= 0 and self.side_family != self.family
        var separate_transfer = (
            self.transfer_index >= 0
            and self.transfer_family != self.family
            and (not separate_side or self.transfer_family != self.side_family)
        )
        var queue_info = self.scratch(120)
        put32(queue_info, TYPE_DEVICE_QUEUE_CREATE_INFO)
        put32(queue_info + 20, self.family)
        put32(queue_info + 24, UInt32(2) if (self.side_index == 1 and not separate_side) else UInt32(1))
        put64(queue_info + 32, priority)
        var q_info_count = 1
        if separate_side:
            var off = q_info_count * 40
            put32(queue_info + off, TYPE_DEVICE_QUEUE_CREATE_INFO)
            put32(queue_info + off + 20, self.side_family)
            put32(queue_info + off + 24, 1)
            put64(queue_info + off + 32, priority)
            q_info_count += 1
        if separate_transfer:
            var off = q_info_count * 40
            put32(queue_info + off, TYPE_DEVICE_QUEUE_CREATE_INFO)
            put32(queue_info + off + 20, self.transfer_family)
            put32(queue_info + off + 24, 1)
            put64(queue_info + off + 32, priority)
            q_info_count += 1

        var pnext_head: Int
        if self.api_version >= API_VERSION_1_3:
            self.has_vulkan_13 = True
            # Query exact supported Vulkan 1.0 + 1.1 + 1.2 + 1.3 + PortabilitySubset + RayQuery features first
            var q_feat2 = self.scratch(240)
            var q_vk11 = self.scratch(64)
            var q_vk12 = self.scratch(208)
            var q_vk13 = self.scratch(80)
            var q_as = self.scratch(40)
            var q_rq = self.scratch(24)
            var q_port = self.scratch(PORTABILITY_SUBSET_FEATURES_BYTES)
            put32(q_feat2, TYPE_PHYSICAL_DEVICE_FEATURES_2)
            put64(q_feat2 + 8, q_vk11)
            put32(q_vk11, TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES)
            put64(q_vk11 + 8, q_vk12)
            put32(q_vk12, TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
            put64(q_vk12 + 8, q_vk13)
            put32(q_vk13, TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES)
            var q_tail = q_vk13
            if self.has_portability_subset:
                put32(q_port, TYPE_PHYSICAL_DEVICE_PORTABILITY_SUBSET_FEATURES_KHR)
                put64(q_tail + 8, q_port)
                q_tail = q_port
            if want_rt:
                put32(q_as, TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR)
                put64(q_tail + 8, q_as)
                put64(q_as + 8, q_rq)
                put32(q_rq, TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR)
            var get_feat2 = self.instance_call("vkGetPhysicalDeviceFeatures2")
            if get_feat2 != 0:
                _ = call2(get_feat2, self.physical, q_feat2)

            # Build clean enabled-features chain containing only the exact AAA features supported
            var feat2 = self.scratch(240)
            var vk11 = self.scratch(64)
            var vk12 = self.scratch(208)
            var vk13 = self.scratch(80)
            put32(feat2, TYPE_PHYSICAL_DEVICE_FEATURES_2)
            put64(feat2 + 8, vk11)
            put32(vk11, TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES)
            put64(vk11 + 8, vk12)
            put32(vk12, TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
            put64(vk12 + 8, vk13)
            put32(vk13, TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES)

            # Core 1.0 features: geometryShader (16+16), multiDrawIndirect (16+36), drawIndirectFirstInstance (16+40),
            # samplerAnisotropy (16+76), textureCompressionETC2/ASTC_LDR/BC (16+80/84/88), fragmentStoresAndAtomics (16+104),
            # shaderStorageImageExtendedFormats (16+116), Read/WriteWithoutFormat (16+124/128), shaderClipDistance (16+148), shaderInt16 (16+164)
            put32(feat2 + 16 + 16, get32(q_feat2 + 16 + 16))   # geometryShader (for gl_PrimitiveID in fragment shaders)
            put32(feat2 + 16 + 36, get32(q_feat2 + 16 + 36))
            put32(feat2 + 16 + 40, get32(q_feat2 + 16 + 40))   # drawIndirectFirstInstance
            put32(feat2 + 16 + 76, get32(q_feat2 + 16 + 76))
            put32(feat2 + 16 + 80, get32(q_feat2 + 16 + 80))   # textureCompressionETC2
            put32(feat2 + 16 + 84, get32(q_feat2 + 16 + 84))   # textureCompressionASTC_LDR
            put32(feat2 + 16 + 88, get32(q_feat2 + 16 + 88))   # textureCompressionBC
            put32(feat2 + 16 + 104, get32(q_feat2 + 16 + 104))
            put32(feat2 + 16 + 116, get32(q_feat2 + 16 + 116))  # shaderStorageImageExtendedFormats
            put32(feat2 + 16 + 124, get32(q_feat2 + 16 + 124))  # shaderStorageImageReadWithoutFormat
            put32(feat2 + 16 + 128, get32(q_feat2 + 16 + 128))  # shaderStorageImageWriteWithoutFormat
            put32(feat2 + 16 + 148, get32(q_feat2 + 16 + 148))  # shaderClipDistance
            put32(feat2 + 16 + 164, get32(q_feat2 + 16 + 164))  # shaderInt16
            self.has_draw_indirect_first_instance = get32(q_feat2 + 16 + 40) != 0
            self.has_etc2 = get32(q_feat2 + 16 + 80) != 0
            self.has_astc = get32(q_feat2 + 16 + 84) != 0
            self.has_bc = get32(q_feat2 + 16 + 88) != 0
            self.has_storage_read_without_format = get32(q_feat2 + 16 + 124) != 0
            self.has_storage_write_without_format = get32(q_feat2 + 16 + 128) != 0
            self.has_clip_distance = get32(q_feat2 + 16 + 148) != 0
            self.has_int16 = get32(q_feat2 + 16 + 164) != 0

            # Vulkan 1.1 features
            put32(vk11 + 16, get32(q_vk11 + 16))   # storageBuffer16BitAccess
            self.has_16bit_storage = get32(vk11 + 16) != 0

            # Vulkan 1.2 features
            put32(vk12 + 20, get32(q_vk12 + 20))   # drawIndirectCount
            put32(vk12 + 44, get32(q_vk12 + 44))   # shaderFloat16
            put32(vk12 + 52, get32(q_vk12 + 52))   # descriptorIndexing
            put32(vk12 + 72, get32(q_vk12 + 72))   # shaderSampledImageArrayNonUniformIndexing
            put32(vk12 + 100, get32(q_vk12 + 100)) # descriptorBindingSampledImageUpdateAfterBind
            put32(vk12 + 104, get32(q_vk12 + 104)) # descriptorBindingStorageImageUpdateAfterBind
            put32(vk12 + 108, get32(q_vk12 + 108)) # descriptorBindingStorageBufferUpdateAfterBind
            put32(vk12 + 124, get32(q_vk12 + 124)) # descriptorBindingPartiallyBound
            put32(vk12 + 132, get32(q_vk12 + 132)) # runtimeDescriptorArray
            put32(vk12 + 140, get32(q_vk12 + 140)) # scalarBlockLayout
            put32(vk12 + 164, 1)                   # timelineSemaphore
            put32(vk12 + 168, get32(q_vk12 + 168)) # bufferDeviceAddress

            self.has_draw_indirect_count = get32(vk12 + 20) != 0
            self.has_float16 = get32(vk12 + 44) != 0
            self.has_descriptor_indexing = get32(vk12 + 52) != 0 and get32(vk12 + 72) != 0
            self.has_storage_image_uab = get32(vk12 + 104) != 0
            self.has_bda = get32(vk12 + 168) != 0

            # Vulkan 1.3 features
            put32(vk13 + 44, get32(q_vk13 + 44))   # subgroupSizeControl
            put32(vk13 + 48, get32(q_vk13 + 48))   # computeFullSubgroups
            put32(vk13 + 52, get32(q_vk13 + 52))   # synchronization2
            put32(vk13 + 64, get32(q_vk13 + 64))   # dynamicRendering
            put32(vk13 + 72, get32(q_vk13 + 72))   # maintenance4
            self.has_subgroup_size_control = get32(vk13 + 44) != 0
            self.has_compute_full_subgroups = get32(vk13 + 48) != 0
            self.has_sync2 = get32(vk13 + 52) != 0
            self.has_dynamic_rendering = get32(vk13 + 64) != 0

            var e_tail = vk13
            if self.has_portability_subset:
                var port_f = self.scratch(PORTABILITY_SUBSET_FEATURES_BYTES)
                put32(port_f, TYPE_PHYSICAL_DEVICE_PORTABILITY_SUBSET_FEATURES_KHR)
                for pfi in range(15):
                    put32(port_f + 16 + pfi * 4, get32(q_port + 16 + pfi * 4))
                put64(e_tail + 8, port_f)
                e_tail = port_f
            if want_rt and get32(q_as + 16) != 0 and get32(q_rq + 16) != 0 and self.has_bda:
                var as_f = self.scratch(40)
                var rq_f = self.scratch(24)
                put32(as_f, TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR)
                put32(as_f + 16, 1)
                put64(as_f + 8, rq_f)
                put32(rq_f, TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR)
                put32(rq_f + 16, 1)
                put64(e_tail + 8, as_f)
                e_tail = rq_f
                self.has_ray_query = True
            if want_device_fault:
                var df_f = self.scratch(DEVICE_FAULT_FEATURES_BYTES)
                put32(df_f, TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT)
                put32(df_f + 16, 1)
                put64(e_tail + 8, df_f)
            pnext_head = feat2
        else:
            # Vulkan 1.2 path (e.g., MoltenVK on macOS/iOS): query & enable core 1.0 + 1.1 + 1.2 + KHR dynamic rendering / sync2 + portability subset!
            var q_feat2 = self.scratch(240)
            var q_vk11 = self.scratch(64)
            var q_vk12 = self.scratch(208)
            var q_dyn_r = self.scratch(24)
            var q_sync2 = self.scratch(24)
            var q_port = self.scratch(PORTABILITY_SUBSET_FEATURES_BYTES)
            var q_as = self.scratch(40)
            var q_rq = self.scratch(24)
            put32(q_feat2, TYPE_PHYSICAL_DEVICE_FEATURES_2)
            put64(q_feat2 + 8, q_vk11)
            put32(q_vk11, TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES)
            put64(q_vk11 + 8, q_vk12)
            put32(q_vk12, TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
            var q_tail = q_vk12
            if want_khr_dyn_render:
                put32(q_dyn_r, TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR)
                put64(q_tail + 8, q_dyn_r)
                q_tail = q_dyn_r
            if want_khr_sync2:
                put32(q_sync2, TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR)
                put64(q_tail + 8, q_sync2)
                q_tail = q_sync2
            if self.has_portability_subset:
                put32(q_port, TYPE_PHYSICAL_DEVICE_PORTABILITY_SUBSET_FEATURES_KHR)
                put64(q_tail + 8, q_port)
                q_tail = q_port
            if want_rt:
                put32(q_as, TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR)
                put64(q_tail + 8, q_as)
                put64(q_as + 8, q_rq)
                put32(q_rq, TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR)

            var get_feat2 = self.instance_call("vkGetPhysicalDeviceFeatures2")
            if get_feat2 == 0:
                get_feat2 = self.instance_call("vkGetPhysicalDeviceFeatures2KHR")
            var queried_ok = False
            if get_feat2 != 0:
                _ = call2(get_feat2, self.physical, q_feat2)
                queried_ok = True

            var feat2 = self.scratch(240)
            var vk11 = self.scratch(64)
            var vk12 = self.scratch(208)
            put32(feat2, TYPE_PHYSICAL_DEVICE_FEATURES_2)
            put64(feat2 + 8, vk11)
            put32(vk11, TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES)
            put64(vk11 + 8, vk12)
            put32(vk12, TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)

            if queried_ok:
                # Core 1.0 features (incl. compression, shaderInt16, fragmentStoresAndAtomics)
                put32(feat2 + 16 + 16, get32(q_feat2 + 16 + 16))   # geometryShader
                put32(feat2 + 16 + 36, get32(q_feat2 + 16 + 36))   # multiDrawIndirect
                put32(feat2 + 16 + 40, get32(q_feat2 + 16 + 40))   # drawIndirectFirstInstance
                put32(feat2 + 16 + 76, get32(q_feat2 + 16 + 76))   # samplerAnisotropy
                put32(feat2 + 16 + 80, get32(q_feat2 + 16 + 80))   # textureCompressionETC2
                put32(feat2 + 16 + 84, get32(q_feat2 + 16 + 84))   # textureCompressionASTC_LDR
                put32(feat2 + 16 + 88, get32(q_feat2 + 16 + 88))   # textureCompressionBC
                put32(feat2 + 16 + 104, get32(q_feat2 + 16 + 104)) # fragmentStoresAndAtomics
                put32(feat2 + 16 + 116, get32(q_feat2 + 16 + 116)) # shaderStorageImageExtendedFormats
                put32(feat2 + 16 + 124, get32(q_feat2 + 16 + 124)) # shaderStorageImageReadWithoutFormat
                put32(feat2 + 16 + 128, get32(q_feat2 + 16 + 128)) # shaderStorageImageWriteWithoutFormat
                put32(feat2 + 16 + 148, get32(q_feat2 + 16 + 148)) # shaderClipDistance
                put32(feat2 + 16 + 164, get32(q_feat2 + 16 + 164)) # shaderInt16
                self.has_draw_indirect_first_instance = get32(q_feat2 + 16 + 40) != 0
                self.has_etc2 = get32(q_feat2 + 16 + 80) != 0
                self.has_astc = get32(q_feat2 + 16 + 84) != 0
                self.has_bc = get32(q_feat2 + 16 + 88) != 0
                self.has_storage_read_without_format = get32(q_feat2 + 16 + 124) != 0
                self.has_storage_write_without_format = get32(q_feat2 + 16 + 128) != 0
                self.has_clip_distance = get32(q_feat2 + 16 + 148) != 0
                self.has_int16 = get32(q_feat2 + 16 + 164) != 0

                # Vulkan 1.1 features
                put32(vk11 + 16, get32(q_vk11 + 16))   # storageBuffer16BitAccess
                self.has_16bit_storage = get32(vk11 + 16) != 0

                # Vulkan 1.2 features: descriptorIndexing, scalarBlockLayout, timelineSemaphore, bufferDeviceAddress, shaderFloat16
                put32(vk12 + 20, get32(q_vk12 + 20))   # drawIndirectCount
                put32(vk12 + 44, get32(q_vk12 + 44))   # shaderFloat16
                put32(vk12 + 52, get32(q_vk12 + 52))   # descriptorIndexing
                put32(vk12 + 72, get32(q_vk12 + 72))   # shaderSampledImageArrayNonUniformIndexing
                put32(vk12 + 100, get32(q_vk12 + 100)) # descriptorBindingSampledImageUpdateAfterBind
                put32(vk12 + 104, get32(q_vk12 + 104)) # descriptorBindingStorageImageUpdateAfterBind
                put32(vk12 + 108, get32(q_vk12 + 108)) # descriptorBindingStorageBufferUpdateAfterBind
                put32(vk12 + 124, get32(q_vk12 + 124)) # descriptorBindingPartiallyBound
                put32(vk12 + 132, get32(q_vk12 + 132)) # runtimeDescriptorArray
                put32(vk12 + 140, get32(q_vk12 + 140)) # scalarBlockLayout
                put32(vk12 + 164, 1)                   # timelineSemaphore
                put32(vk12 + 168, get32(q_vk12 + 168)) # bufferDeviceAddress

                self.has_draw_indirect_count = get32(vk12 + 20) != 0
                self.has_float16 = get32(vk12 + 44) != 0
                self.has_descriptor_indexing = get32(vk12 + 52) != 0 and get32(vk12 + 72) != 0
                self.has_storage_image_uab = get32(vk12 + 104) != 0
                self.has_bda = get32(vk12 + 168) != 0
            else:
                # Defensive fallback if loader lacks vkGetPhysicalDeviceFeatures2
                put32(feat2 + 16 + 104, 1) # fragmentStoresAndAtomics
                put32(vk12 + 52, 1)        # descriptorIndexing
                put32(vk12 + 72, 1)        # shaderSampledImageArrayNonUniformIndexing
                put32(vk12 + 100, 1)       # descriptorBindingSampledImageUpdateAfterBind
                put32(vk12 + 124, 1)       # descriptorBindingPartiallyBound
                put32(vk12 + 132, 1)       # runtimeDescriptorArray
                put32(vk12 + 140, 1)       # scalarBlockLayout
                put32(vk12 + 164, 1)       # timelineSemaphore
                put32(vk12 + 168, 1)       # bufferDeviceAddress
                self.has_descriptor_indexing = True
                self.has_bda = True

            var e_tail = vk12
            if want_khr_dyn_render and (not queried_ok or get32(q_dyn_r + 16) != 0):
                var dyn_r = self.scratch(24)
                put32(dyn_r, TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR)
                put32(dyn_r + 16, 1)
                put64(e_tail + 8, dyn_r)
                e_tail = dyn_r
                self.has_dynamic_rendering = True
            if want_khr_sync2 and (not queried_ok or get32(q_sync2 + 16) != 0):
                var sync2_f = self.scratch(24)
                put32(sync2_f, TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR)
                put32(sync2_f + 16, 1)
                put64(e_tail + 8, sync2_f)
                e_tail = sync2_f
                self.has_sync2 = True
            if self.has_portability_subset:
                var port_f = self.scratch(PORTABILITY_SUBSET_FEATURES_BYTES)
                put32(port_f, TYPE_PHYSICAL_DEVICE_PORTABILITY_SUBSET_FEATURES_KHR)
                if queried_ok:
                    for pfi in range(15):
                        put32(port_f + 16 + pfi * 4, get32(q_port + 16 + pfi * 4))
                put64(e_tail + 8, port_f)
                e_tail = port_f
            if want_rt and queried_ok and get32(q_as + 16) != 0 and get32(q_rq + 16) != 0 and self.has_bda:
                var as_f = self.scratch(40)
                var rq_f = self.scratch(24)
                put32(as_f, TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR)
                put32(as_f + 16, 1)
                put64(as_f + 8, rq_f)
                put32(rq_f, TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR)
                put32(rq_f + 16, 1)
                put64(e_tail + 8, as_f)
                e_tail = rq_f
                self.has_ray_query = True
            if want_device_fault:
                var df_f = self.scratch(DEVICE_FAULT_FEATURES_BYTES)
                put32(df_f, TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT)
                put32(df_f + 16, 1)
                put64(e_tail + 8, df_f)
            pnext_head = feat2

        var info = self.scratch(72)
        put32(info, TYPE_DEVICE_CREATE_INFO)
        put64(info + 8, pnext_head)
        put32(info + 20, UInt32(q_info_count))
        put64(info + 24, queue_info)
        put32(info + 48, UInt32(len(extensions)))
        put64(info + 56, self.name_list(extensions))
        var slot = self.scratch(8)
        var create = self.instance_call("vkCreateDevice")
        if not self.check(call4(create, self.physical, info, 0, slot), "vkCreateDevice"):
            return False
        self.device = get64(slot)
        var c_raw = external_call["calloc", Int](Int(1), max(128, size_of[_VkDeviceControlBlock]()))
        var c_p = _vk_ctrl_ptr(c_raw)
        __get_address_as_uninit_lvalue(c_p._mlir_value) = _VkDeviceControlBlock(self.device)
        self.ctrl_ptr = c_raw
        var get_queue = self.device_call("vkGetDeviceQueue")
        _ = call4(get_queue, self.device, Int(self.family), 0, slot)
        self.queue = get64(slot)
        self.side_queue = self.queue
        if self.side_index >= 0:
            _ = call4(get_queue, self.device, Int(self.side_family), self.side_index, slot)
            self.side_queue = get64(slot)
        self.transfer_queue = self.queue
        if separate_transfer:
            _ = call4(get_queue, self.device, Int(self.transfer_family), self.transfer_index, slot)
            self.transfer_queue = get64(slot)
        else:
            self.transfer_index = -1
        if self.has_calibration:
            self.fn_calibrate = self.device_call(calibration)
        return True

    def load_device_calls(mut self) -> Bool:
        self.rewind()
        self.fn_create_buffer = self.device_call("vkCreateBuffer")
        self.fn_destroy_buffer = self.device_call("vkDestroyBuffer")
        self.fn_get_buffer_requirements = self.device_call("vkGetBufferMemoryRequirements")
        self.fn_allocate_memory = self.device_call("vkAllocateMemory")
        self.fn_free_memory = self.device_call("vkFreeMemory")
        self.fn_bind_buffer_memory = self.device_call("vkBindBufferMemory")
        self.fn_map_memory = self.device_call("vkMapMemory")
        self.fn_begin_commands = self.device_call("vkBeginCommandBuffer")
        self.fn_end_commands = self.device_call("vkEndCommandBuffer")
        self.fn_reset_commands = self.device_call("vkResetCommandBuffer")
        self.fn_cmd_execute_commands = self.device_call("vkCmdExecuteCommands")
        self.fn_bind_pipeline = self.device_call("vkCmdBindPipeline")
        self.fn_bind_descriptor_sets = self.device_call("vkCmdBindDescriptorSets")
        self.fn_push_constants = self.device_call("vkCmdPushConstants")
        self.fn_dispatch = self.device_call("vkCmdDispatch")
        self.fn_dispatch_indirect = self.device_call("vkCmdDispatchIndirect")
        self.fn_copy_buffer = self.device_call("vkCmdCopyBuffer")
        self.fn_cmd_fill_buffer = self.device_call("vkCmdFillBuffer")
        self.fn_cmd_draw = self.device_call("vkCmdDraw")
        self.fn_cmd_draw_indexed = self.device_call("vkCmdDrawIndexed")
        self.fn_cmd_bind_index_buffer = self.device_call("vkCmdBindIndexBuffer")
        self.fn_cmd_bind_vertex_buffers = self.device_call("vkCmdBindVertexBuffers")
        self.fn_cmd_set_viewport = self.device_call("vkCmdSetViewport")
        self.fn_cmd_set_scissor = self.device_call("vkCmdSetScissor")
        self.fn_reset_command_pool = self.device_call("vkResetCommandPool")
        self.fn_begin_rendering = self.device_call("vkCmdBeginRendering")
        if self.fn_begin_rendering == 0:
            self.fn_begin_rendering = self.device_call("vkCmdBeginRenderingKHR")
        self.fn_end_rendering = self.device_call("vkCmdEndRendering")
        if self.fn_end_rendering == 0:
            self.fn_end_rendering = self.device_call("vkCmdEndRenderingKHR")
        self.fn_draw_indirect = self.device_call("vkCmdDrawIndirect")
        self.fn_draw_indexed_indirect = self.device_call("vkCmdDrawIndexedIndirect")
        if self.has_draw_indirect_count:
            self.fn_draw_indexed_indirect_count = self.device_call("vkCmdDrawIndexedIndirectCount")
            self.fn_draw_indirect_count = self.device_call("vkCmdDrawIndirectCount")
        self.fn_pipeline_barrier = self.device_call("vkCmdPipelineBarrier")
        self.fn_write_timestamp = self.device_call("vkCmdWriteTimestamp")
        self.fn_copy_buffer_to_image = self.device_call("vkCmdCopyBufferToImage")
        self.fn_reset_query_pool = self.device_call("vkCmdResetQueryPool")
        self.fn_get_query_results = self.device_call("vkGetQueryPoolResults")
        self.fn_queue_submit = self.device_call("vkQueueSubmit")
        if self.has_sync2:
            self.fn_queue_submit2 = self.device_call("vkQueueSubmit2")
            if self.fn_queue_submit2 == 0:
                self.fn_queue_submit2 = self.device_call("vkQueueSubmit2KHR")
            self.fn_pipeline_barrier2 = self.device_call("vkCmdPipelineBarrier2")
            if self.fn_pipeline_barrier2 == 0:
                self.fn_pipeline_barrier2 = self.device_call("vkCmdPipelineBarrier2KHR")
        if self.has_hdr_metadata:
            self.fn_set_hdr_metadata = self.device_call("vkSetHdrMetadataEXT")
        if self.has_device_fault:
            self.fn_get_device_fault_info = self.device_call("vkGetDeviceFaultInfoEXT")
        self.fn_wait_semaphores = self.device_call("vkWaitSemaphores")
        self.fn_signal_semaphore = self.device_call("vkSignalSemaphore")
        self.fn_update_descriptors = self.device_call("vkUpdateDescriptorSets")
        if self.has_external_memory_fd:
            self.fn_get_memory_fd = self.device_call("vkGetMemoryFdKHR")
        if self.has_external_semaphore_fd:
            self.fn_get_semaphore_fd = self.device_call("vkGetSemaphoreFdKHR")
        if self.ctrl_ptr != 0:
            ref ctrl = _vk_ctrl_ptr(self.ctrl_ptr)[unsafe_offset=0]
            ctrl.fn_destroy_buffer = self.fn_destroy_buffer
            ctrl.fn_free_memory = self.fn_free_memory
            ctrl.fn_destroy_image = self.device_call("vkDestroyImage")
            ctrl.fn_destroy_image_view = self.device_call("vkDestroyImageView")
            if self.has_ray_query:
                ctrl.fn_destroy_accel = self.device_call("vkDestroyAccelerationStructureKHR")
        return self.error.byte_length() == 0

    def create_queue_objects(mut self) -> Bool:
        self.rewind()
        var slot = self.scratch(8)
        var kind = self.scratch(32)
        put32(kind, TYPE_SEMAPHORE_TYPE_CREATE_INFO)
        put32(kind + 16, SEMAPHORE_TIMELINE)
        var info = self.scratch(24)
        put32(info, TYPE_SEMAPHORE_CREATE_INFO)
        put64(info + 8, kind)
        if not self.check(call4(self.device_call("vkCreateSemaphore"), self.device, info, 0, slot), "vkCreateSemaphore"):
            return False
        self.timeline = get64(slot)
        var pool = self.scratch(24)
        put32(pool, TYPE_COMMAND_POOL_CREATE_INFO)
        put32(pool + 16, COMMAND_POOL_RESET_BUFFER)
        put32(pool + 20, self.family)
        if not self.check(call4(self.device_call("vkCreateCommandPool"), self.device, pool, 0, slot), "vkCreateCommandPool"):
            return False
        self.command_pool = get64(slot)
        self.side_pool = self.command_pool
        if self.side_index >= 0:
            if not self.check(call4(self.device_call("vkCreateSemaphore"), self.device, info, 0, slot), "vkCreateSemaphore"):
                return False
            self.side_timeline = get64(slot)
            if self.side_family != self.family:
                put32(pool + 20, self.side_family)
                if not self.check(call4(self.device_call("vkCreateCommandPool"), self.device, pool, 0, slot), "vkCreateCommandPool"):
                    return False
                self.side_pool = get64(slot)
        self.transfer_pool = self.command_pool
        if self.transfer_index >= 0:
            if not self.check(call4(self.device_call("vkCreateSemaphore"), self.device, info, 0, slot), "vkCreateSemaphore(transfer)"):
                return False
            self.transfer_timeline = get64(slot)
            if self.transfer_family != self.family:
                put32(pool + 20, self.transfer_family)
                if not self.check(call4(self.device_call("vkCreateCommandPool"), self.device, pool, 0, slot), "vkCreateCommandPool(transfer)"):
                    return False
                self.transfer_pool = get64(slot)
        return True

    def allocate_command_buffers(mut self, count: Int) -> Bool:
        self.rewind()
        var info = self.scratch(32)
        put32(info, TYPE_COMMAND_BUFFER_ALLOCATE_INFO)
        put64(info + 16, self.command_pool)
        put32(info + 28, UInt32(count))
        var list = self.scratch(count * 8)
        if not self.check(call3(self.device_call("vkAllocateCommandBuffers"), self.device, info, list), "vkAllocateCommandBuffers"):
            return False
        for index in range(count):
            self.command_buffers.append(get64(list + index * 8))
        return True

    def allocate_side_command_buffers(mut self, count: Int) -> Int:
        """Command buffers for the side queue, appended to `command_buffers`; the
        index of the first, -1 on failure. Record them as any other."""
        self.rewind()
        var info = self.scratch(32)
        put32(info, TYPE_COMMAND_BUFFER_ALLOCATE_INFO)
        put64(info + 16, self.side_pool)
        put32(info + 28, UInt32(count))
        var list = self.scratch(count * 8)
        if not self.check(call3(self.device_call("vkAllocateCommandBuffers"), self.device, info, list), "vkAllocateCommandBuffers"):
            return -1
        var first = len(self.command_buffers)
        for index in range(count):
            self.command_buffers.append(get64(list + index * 8))
        return first

    def has_side_queue(self) -> Bool:
        return self.side_index >= 0

    def has_transfer_queue(self) -> Bool:
        """True when a dedicated `VK_QUEUE_TRANSFER_BIT` DMA queue & timeline semaphore are available."""
        return self.transfer_index >= 0 and self.transfer_timeline != 0

    def allocate_transfer_command_buffers(mut self, count: Int) -> Int:
        """Allocates command buffers from the dedicated `VK_QUEUE_TRANSFER_BIT` pool (or main pool fallback)."""
        if not self.has_transfer_queue():
            return self.allocate_extra_command_buffers(count)
        self.rewind()
        var info = self.scratch(32)
        put32(info, TYPE_COMMAND_BUFFER_ALLOCATE_INFO)
        put64(info + 16, self.transfer_pool)
        put32(info + 28, UInt32(count))
        var list = self.scratch(count * 8)
        if not self.check(call3(self.device_call("vkAllocateCommandBuffers"), self.device, info, list), "vkAllocateCommandBuffers(transfer)"):
            return -1
        var first = len(self.command_buffers)
        for index in range(count):
            self.command_buffers.append(get64(list + index * 8))
        return first

    def transfer_timeline_value(mut self) -> UInt64:
        """Non-blocking query of the completed DMA transfer queue timeline value."""
        if not self.has_transfer_queue():
            return self.timeline_value()
        if self.device == 0 or self.robust.device_lost:
            return 0
        var saved = self.mark()
        var slot = self.scratch(8)
        var rc = call3(self.device_call("vkGetSemaphoreCounterValue"), self.device, self.transfer_timeline, slot)
        var val = UInt64(get64(slot)) if rc == SUCCESS else UInt64(0)
        self.reset_to(saved)
        return val

    def submit_transfer(
        mut self,
        frame: Int,
        wait_semaphore: Int = 0,
        wait_value: UInt64 = 0,
        wait_stage: Int = PIPELINE_TRANSFER,
    ) -> UInt64:
        """Submits `command_buffers[frame]` on the dedicated `VK_QUEUE_TRANSFER_BIT` queue with timeline signaling."""
        if not self.has_transfer_queue():
            if wait_semaphore != 0:
                return self.submit_with_wait(frame, wait_semaphore, wait_value, wait_stage)
            return self.submit(frame)
        if self._submit_blocked():
            return 0
        if not self.check(call1(self.fn_end_commands, self.command_buffers[frame]), "vkEndCommandBuffer(transfer)"):
            return 0
        var value = self.transfer_next
        if self.has_sync2 and self.fn_queue_submit2 != 0:
            var ws = List[VkSubmit2SemaphoreDesc]()
            if wait_semaphore != 0:
                ws.append(VkSubmit2SemaphoreDesc(wait_semaphore, wait_value, wait_stage, 0))
            var ss = List[VkSubmit2SemaphoreDesc]()
            ss.append(VkSubmit2SemaphoreDesc(self.transfer_timeline, value, PIPELINE_ALL_COMMANDS, 0))
            if not self._queue_submit2_impl(self.transfer_queue, self.command_buffers[frame], ws, ss, "vkQueueSubmit2(transfer)"):
                return 0
            self.transfer_next += 1
            return value
        self.rewind()
        var commands = self.scratch(8)
        put64(commands, self.command_buffers[frame])
        var semaphores = self.scratch(8)
        put64(semaphores, self.transfer_timeline)
        var values = self.scratch(8)
        put64(values, Int(value))
        var timeline = self.scratch(48)
        put32(timeline, TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO)
        put32(timeline + 32, 1)
        put64(timeline + 40, values)
        var info = self.scratch(72)
        put32(info, TYPE_SUBMIT_INFO)
        put64(info + 8, timeline)
        if wait_semaphore != 0:
            var waits = self.scratch(8)
            put64(waits, wait_semaphore)
            var stages = self.scratch(8)
            put32(stages, UInt32(wait_stage))
            var wait_vals = self.scratch(8)
            put64(wait_vals, Int(wait_value))
            put32(timeline + 16, 1)
            put64(timeline + 24, wait_vals)
            put32(info + 16, 1)
            put64(info + 24, waits)
            put64(info + 32, stages)
        put32(info + 40, 1)
        put64(info + 48, commands)
        put32(info + 56, 1)
        put64(info + 64, semaphores)
        if not self.check(call4(self.fn_queue_submit, self.transfer_queue, 1, info, 0), "vkQueueSubmit(transfer)"):
            return 0
        self.transfer_next += 1
        return value

    def wait_transfer(mut self, fence: UInt64) -> Bool:
        if not self.has_transfer_queue():
            return self.wait(fence)
        if self.robust.device_lost:
            return self.fail("the Vulkan device is lost; wait_transfer refused")
        self.rewind()
        var semaphores = self.scratch(8)
        put64(semaphores, self.transfer_timeline)
        var values = self.scratch(8)
        put64(values, Int(fence))
        var info = self.scratch(40)
        put32(info, TYPE_SEMAPHORE_WAIT_INFO)
        put32(info + 20, 1)
        put64(info + 24, semaphores)
        put64(info + 32, values)
        var result = call3(self.fn_wait_semaphores, self.device, info, WAIT_TIMEOUT_NS)
        if result == TIMEOUT:
            return self.fail("transfer queue wait timed out")
        return self.check(result, "vkWaitSemaphores(transfer)")

    def _queue_submit2_multi_impl(
        mut self,
        queue: Int,
        cmd_buffers: List[Int],
        waits: List[VkSubmit2SemaphoreDesc],
        signals: List[VkSubmit2SemaphoreDesc],
        label: String = "vkQueueSubmit2",
    ) -> Bool:
        """Submits 1..N command buffers in a single Vulkan 1.3 `vkQueueSubmit2` (`VkSubmitInfo2`) call."""
        self.rewind()
        var n_w = len(waits)
        var n_s = len(signals)
        var n_c = 0
        for i in range(len(cmd_buffers)):
            if cmd_buffers[i] != 0:
                n_c += 1
        var wait_ptr = self.scratch(n_w * 48) if n_w > 0 else 0
        for i in range(n_w):
            ref w = waits[i]
            var p = wait_ptr + i * 48
            put32(p, TYPE_SEMAPHORE_SUBMIT_INFO)
            put64(p + 16, w.semaphore)
            put64(p + 24, Int(w.value))
            put64(p + 32, w.stage_mask)
            put32(p + 40, w.device_index)
        var cmd_ptr = self.scratch(n_c * 32) if n_c > 0 else 0
        var ci = 0
        for i in range(len(cmd_buffers)):
            var cb = cmd_buffers[i]
            if cb != 0:
                var cp = cmd_ptr + ci * 32
                put32(cp, TYPE_COMMAND_BUFFER_SUBMIT_INFO)
                put64(cp + 16, cb)
                put32(cp + 24, 0)
                ci += 1
        var sig_ptr = self.scratch(n_s * 48) if n_s > 0 else 0
        for i in range(n_s):
            ref sg = signals[i]
            var p = sig_ptr + i * 48
            put32(p, TYPE_SEMAPHORE_SUBMIT_INFO)
            put64(p + 16, sg.semaphore)
            put64(p + 24, Int(sg.value))
            put64(p + 32, sg.stage_mask)
            put32(p + 40, sg.device_index)
        var info2 = self.scratch(64)
        put32(info2, TYPE_SUBMIT_INFO_2)
        put32(info2 + 16, 0)
        put32(info2 + 20, UInt32(n_w))
        put64(info2 + 24, wait_ptr)
        put32(info2 + 32, UInt32(n_c))
        put64(info2 + 40, cmd_ptr)
        put32(info2 + 48, UInt32(n_s))
        put64(info2 + 56, sig_ptr)
        if not self.check(call4(self.fn_queue_submit2, queue, 1, info2, 0), label):
            return False
        self.sync2_submits_count += 1
        return True

    def _queue_submit2_impl(
        mut self,
        queue: Int,
        cmd_buffer: Int,
        waits: List[VkSubmit2SemaphoreDesc],
        signals: List[VkSubmit2SemaphoreDesc],
        label: String = "vkQueueSubmit2",
    ) -> Bool:
        """Submits `cmd_buffer` using Vulkan 1.3 `vkQueueSubmit2` (`VkSubmitInfo2` + 64-bit `VkPipelineStageFlags2`)."""
        var cbs = List[Int](capacity=1)
        cbs.append(cmd_buffer)
        return self._queue_submit2_multi_impl(queue, cbs, waits, signals, label)

    def _queue_submit_legacy_multi_impl(
        mut self,
        queue: Int,
        cmd_buffers: List[Int],
        waits: List[VkSubmit2SemaphoreDesc],
        signals: List[VkSubmit2SemaphoreDesc],
        label: String = "vkQueueSubmit(multi-cmd)",
    ) -> Bool:
        """Vulkan 1.2 non-Sync2 multi-CB fallback for `submit_cmd_buffers2`, preserving all wait/signal
        binary and timeline semaphores (including `transfer_timeline` / `xfer_wait_val`, #008)."""
        var n_c = len(cmd_buffers)
        if n_c <= 0:
            return False
        self.rewind()
        var cmd_ptr = self.scratch(n_c * 8)
        for i in range(n_c):
            put64(cmd_ptr + i * 8, cmd_buffers[i])
        var n_w = len(waits)
        var wait_sems = self.scratch(max(1, n_w) * 8) if n_w > 0 else 0
        var wait_stages = self.scratch(max(1, n_w) * 4) if n_w > 0 else 0
        var wait_vals = self.scratch(max(1, n_w) * 8) if n_w > 0 else 0
        for i in range(n_w):
            put64(wait_sems + i * 8, waits[i].semaphore)
            var st = waits[i].stage_mask & 0x7FFFFFFF
            put32(wait_stages + i * 4, UInt32(st if st != 0 else PIPELINE_ALL_COMMANDS))
            put64(wait_vals + i * 8, Int(waits[i].value))
        var n_s = len(signals)
        var sig_sems = self.scratch(max(1, n_s) * 8) if n_s > 0 else 0
        var sig_vals = self.scratch(max(1, n_s) * 8) if n_s > 0 else 0
        for i in range(n_s):
            put64(sig_sems + i * 8, signals[i].semaphore)
            put64(sig_vals + i * 8, Int(signals[i].value))
        var tl_info = self.scratch(48)
        put32(tl_info, TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO)
        put32(tl_info + 16, UInt32(n_w))
        put64(tl_info + 24, wait_vals)
        put32(tl_info + 32, UInt32(n_s))
        put64(tl_info + 40, sig_vals)
        var info = self.scratch(72)
        put32(info, TYPE_SUBMIT_INFO)
        put64(info + 8, tl_info)
        put32(info + 16, UInt32(n_w))
        put64(info + 24, wait_sems)
        put64(info + 32, wait_stages)
        put32(info + 40, UInt32(n_c))
        put64(info + 48, cmd_ptr)
        put32(info + 56, UInt32(n_s))
        put64(info + 64, sig_sems)
        return self.check(call4(self.fn_queue_submit, queue, 1, info, 0), label)

    def submit_cmd_buffers2(
        mut self,
        cmd_buffers: List[Int],
        waits: List[VkSubmit2SemaphoreDesc],
        signals: List[VkSubmit2SemaphoreDesc],
        use_side_queue: Bool = False,
    ) -> Bool:
        """Submits one or more already-ended command buffers (e.g. from pooled `CommandRecorder`s) via `vkQueueSubmit2`
        (or automatic Vulkan 1.2 multi-CB `vkQueueSubmit` fallback with `transfer_timeline` propagation, #001/#008)."""
        if self._submit_blocked():
            return False
        var q = self.side_queue if (use_side_queue and self.has_side_queue()) else self.queue
        var eff_waits = waits.copy()
        if (not use_side_queue) and self.pending_transfer_wait_value != 0 and self.has_transfer_queue():
            var tw = self.pending_transfer_wait_value
            self.pending_transfer_wait_value = 0
            var already_has_xfer = False
            for i in range(len(eff_waits)):
                if eff_waits[i].semaphore == self.transfer_timeline:
                    already_has_xfer = True
                    break
            if not already_has_xfer:
                eff_waits.append(
                    VkSubmit2SemaphoreDesc(
                        self.transfer_timeline,
                        tw,
                        PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER | PIPELINE_TRANSFER,
                        0,
                    )
                )
        if self.has_sync2 and self.fn_queue_submit2 != 0:
            return self._queue_submit2_multi_impl(q, cmd_buffers, eff_waits, signals, "vkQueueSubmit2(multi-cmd)")
        return self._queue_submit_legacy_multi_impl(q, cmd_buffers, eff_waits, signals, "vkQueueSubmit(multi-cmd)")

    def submit_cmd_buffers2_timeline(
        mut self,
        cmd_buffers: List[Int],
        waits: List[VkSubmit2SemaphoreDesc],
        extra_signals: List[VkSubmit2SemaphoreDesc] = List[VkSubmit2SemaphoreDesc](),
        use_side_queue: Bool = False,
    ) -> UInt64:
        """Submits 1..N already-ended command buffers via `submit_cmd_buffers2` and advances the queue timeline."""
        var is_side = use_side_queue and self.has_side_queue()
        var value = self.side_next if is_side else self.next_signal
        var tl_sem = self.side_timeline if is_side else self.timeline
        var sigs = extra_signals.copy()
        # A host wait on this value permits recycling every submitted command buffer.
        sigs.append(VkSubmit2SemaphoreDesc(tl_sem, value, PIPELINE_ALL_COMMANDS, 0))
        if not self.submit_cmd_buffers2(cmd_buffers, waits, sigs, use_side_queue=is_side):
            return 0
        if is_side:
            self.side_next += 1
        else:
            self.next_signal += 1
        return value

    def submit_cmd_buffer2(
        mut self,
        cmd_buffer: Int,
        waits: List[VkSubmit2SemaphoreDesc],
        signals: List[VkSubmit2SemaphoreDesc],
        use_side_queue: Bool = False,
    ) -> Bool:
        """Submits an already-ended command buffer (e.g. from `CommandRecorder`) via `vkQueueSubmit2`."""
        var cbs = List[Int](capacity=1)
        cbs.append(cmd_buffer)
        return self.submit_cmd_buffers2(cbs, waits, signals, use_side_queue=use_side_queue)

    def submit_side(
        mut self,
        frame: Int,
        wait_semaphore: Int = 0,
        wait_value: UInt64 = 0,
        wait_stage: Int = PIPELINE_COMPUTE,
    ) -> UInt64:
        """End a side command buffer and queue it on the side queue. Its fence counts
        on the side timeline (wait with `wait_side`). Without a side queue it goes
        on the main queue, and the fence is a main one."""
        if not self.has_side_queue():
            if wait_semaphore != 0:
                return self.submit_with_wait(frame, wait_semaphore, wait_value, wait_stage)
            return self.submit(frame)
        if self._submit_blocked():
            return 0
        if self.barrier_batch.total_count() > 0:
            _ = self.flush_barrier_batch(frame)
        if not self.check(call1(self.fn_end_commands, self.command_buffers[frame]), "vkEndCommandBuffer"):
            return 0
        var value = self.side_next
        if self.has_sync2 and self.fn_queue_submit2 != 0:
            var ws = List[VkSubmit2SemaphoreDesc]()
            if wait_semaphore != 0:
                ws.append(VkSubmit2SemaphoreDesc(wait_semaphore, wait_value, wait_stage, 0))
            var ss = List[VkSubmit2SemaphoreDesc]()
            ss.append(VkSubmit2SemaphoreDesc(self.side_timeline, value, PIPELINE_ALL_COMMANDS, 0))
            if not self._queue_submit2_impl(self.side_queue, self.command_buffers[frame], ws, ss, "vkQueueSubmit2(side)"):
                return 0
            self.side_next += 1
            return value
        self.rewind()
        var commands = self.scratch(8)
        put64(commands, self.command_buffers[frame])
        var semaphores = self.scratch(8)
        put64(semaphores, self.side_timeline)
        var values = self.scratch(8)
        put64(values, Int(value))
        var timeline = self.scratch(48)
        put32(timeline, TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO)
        put32(timeline + 32, 1)
        put64(timeline + 40, values)
        var info = self.scratch(72)
        put32(info, TYPE_SUBMIT_INFO)
        put64(info + 8, timeline)
        if wait_semaphore != 0:
            var waits = self.scratch(8)
            put64(waits, wait_semaphore)
            var stages = self.scratch(8)
            put32(stages, UInt32(wait_stage))
            var wait_vals = self.scratch(8)
            put64(wait_vals, Int(wait_value))
            put32(timeline + 16, 1)
            put64(timeline + 24, wait_vals)
            put32(info + 16, 1)
            put64(info + 24, waits)
            put64(info + 32, stages)
        put32(info + 40, 1)
        put64(info + 48, commands)
        put32(info + 56, 1)
        put64(info + 64, semaphores)
        if not self.check(call4(self.fn_queue_submit, self.side_queue, 1, info, 0), "vkQueueSubmit"):
            return 0
        self.side_next += 1
        return value

    def set_pending_transfer_wait(mut self, transfer_value: UInt64):
        """Arms the next `submit(frame)` call to wait GPU-side on `self.transfer_timeline >= transfer_value`."""
        if transfer_value > self.pending_transfer_wait_value:
            self.pending_transfer_wait_value = transfer_value

    def submit_with_wait_transfer(
        mut self,
        frame: Int,
        transfer_value: UInt64,
        wait_stage: Int = PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER | PIPELINE_TRANSFER,
    ) -> UInt64:
        """GPU-side timeline wait on `self.transfer_timeline` without stalling the CPU via `vkWaitSemaphores`."""
        if transfer_value == 0 or not self.has_transfer_queue():
            return self.submit(frame)
        return self.submit_with_wait(frame, self.transfer_timeline, transfer_value, wait_stage)

    def submit_with_wait(
        mut self,
        frame: Int,
        wait_semaphore: Int = 0,
        wait_value: UInt64 = 0,
        wait_stage: Int = PIPELINE_COMPUTE,
        wait_semaphore2: Int = 0,
        wait_value2: UInt64 = 0,
        wait_stage2: Int = PIPELINE_TOP,
    ) -> UInt64:
        """Ends command buffer `frame` and submits on `self.queue`, optionally waiting on 1-2 timeline semaphores."""
        if wait_semaphore == 0 and wait_semaphore2 == 0:
            return self.submit(frame)
        if self._submit_blocked():
            return 0
        if self.barrier_batch.total_count() > 0:
            _ = self.flush_barrier_batch(frame)
        if not self.check(call1(self.fn_end_commands, self.command_buffers[frame]), "vkEndCommandBuffer"):
            return 0
        var value = self.next_signal
        var xfer_wait_val = UInt64(0)
        if self.pending_transfer_wait_value != 0 and self.has_transfer_queue():
            xfer_wait_val = self.pending_transfer_wait_value
            self.pending_transfer_wait_value = 0
        if self.has_sync2 and self.fn_queue_submit2 != 0:
            var ws = List[VkSubmit2SemaphoreDesc]()
            if wait_semaphore != 0:
                ws.append(VkSubmit2SemaphoreDesc(wait_semaphore, wait_value, wait_stage, 0))
            if wait_semaphore2 != 0:
                ws.append(VkSubmit2SemaphoreDesc(wait_semaphore2, wait_value2, wait_stage2, 0))
            if xfer_wait_val != 0 and wait_semaphore != self.transfer_timeline and wait_semaphore2 != self.transfer_timeline:
                ws.append(
                    VkSubmit2SemaphoreDesc(
                        self.transfer_timeline,
                        xfer_wait_val,
                        PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER | PIPELINE_TRANSFER,
                        0,
                    )
                )
            var ss = List[VkSubmit2SemaphoreDesc]()
            ss.append(
                VkSubmit2SemaphoreDesc(
                    self.timeline, value, PIPELINE_ALL_COMMANDS, 0
                )
            )
            if not self._queue_submit2_impl(self.queue, self.command_buffers[frame], ws, ss, "vkQueueSubmit2(wait)"):
                return 0
            self.next_signal += 1
            return value
        self.rewind()
        var commands = self.scratch(8)
        put64(commands, self.command_buffers[frame])
        var semaphores = self.scratch(8)
        put64(semaphores, self.timeline)
        var values = self.scratch(8)
        put64(values, Int(value))

        var need_xfer_w = (
            xfer_wait_val != 0
            and wait_semaphore != self.transfer_timeline
            and wait_semaphore2 != self.transfer_timeline
        )
        var w_cnt = (
            (1 if wait_semaphore != 0 else 0)
            + (1 if wait_semaphore2 != 0 else 0)
            + (1 if need_xfer_w else 0)
        )
        var waits = self.scratch(max(1, w_cnt) * 8)
        var stages = self.scratch(max(1, w_cnt) * 4)
        var wait_vals = self.scratch(max(1, w_cnt) * 8)
        var wi = 0
        if wait_semaphore != 0:
            put64(waits + wi * 8, wait_semaphore)
            put32(stages + wi * 4, UInt32(wait_stage))
            put64(wait_vals + wi * 8, Int(wait_value))
            wi += 1
        if wait_semaphore2 != 0:
            put64(waits + wi * 8, wait_semaphore2)
            put32(stages + wi * 4, UInt32(wait_stage2))
            put64(wait_vals + wi * 8, Int(wait_value2))
            wi += 1
        if need_xfer_w:
            put64(waits + wi * 8, self.transfer_timeline)
            put32(stages + wi * 4, UInt32(PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER | PIPELINE_TRANSFER))
            put64(wait_vals + wi * 8, Int(xfer_wait_val))

        var timeline = self.scratch(48)
        put32(timeline, TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO)
        put32(timeline + 16, UInt32(w_cnt))
        put64(timeline + 24, wait_vals)
        put32(timeline + 32, 1)
        put64(timeline + 40, values)

        var info = self.scratch(72)
        put32(info, TYPE_SUBMIT_INFO)
        put64(info + 8, timeline)
        put32(info + 16, UInt32(w_cnt))
        put64(info + 24, waits)
        put64(info + 32, stages)
        put32(info + 40, 1)
        put64(info + 48, commands)
        put32(info + 56, 1)
        put64(info + 64, semaphores)
        if not self.check(call4(self.fn_queue_submit, self.queue, 1, info, 0), "vkQueueSubmit"):
            return 0
        self.next_signal += 1
        return value

    def wait_side(mut self, fence: UInt64) -> Bool:
        if not self.has_side_queue():
            return self.wait(fence)
        if self.robust.device_lost:
            return self.fail("the Vulkan device is lost; wait refused")
        self.rewind()
        var semaphores = self.scratch(8)
        put64(semaphores, self.side_timeline)
        var values = self.scratch(8)
        put64(values, Int(fence))
        var info = self.scratch(40)
        put32(info, TYPE_SEMAPHORE_WAIT_INFO)
        put32(info + 20, 1)
        put64(info + 24, semaphores)
        put64(info + 32, values)
        var result = call3(self.fn_wait_semaphores, self.device, info, WAIT_TIMEOUT_NS)
        if result == TIMEOUT:
            return self.fail("side queue wait timed out")
        return self.check(result, "vkWaitSemaphores")

    def create_query_pool(mut self, count: Int) -> Bool:
        self.rewind()
        var info = self.scratch(32)
        put32(info, TYPE_QUERY_POOL_CREATE_INFO)
        put32(info + 20, QUERY_TIMESTAMP)
        put32(info + 24, UInt32(count))
        var slot = self.scratch(8)
        if not self.check(call4(self.device_call("vkCreateQueryPool"), self.device, info, 0, slot), "vkCreateQueryPool"):
            return False
        self.query_pool = get64(slot)
        return True

    # Memory.

    def memory_type(self, allowed: UInt32, required: UInt32, forbidden: UInt32) -> Int:
        var count = Int(get32(self.memory_properties))
        for index in range(count):
            var flags = get32(self.memory_properties + 4 + index * 8)
            # Bits past the four core ones need features this backend does not enable.
            if (allowed >> UInt32(index)) & 1 != 0 and (flags & required) == required and (flags & forbidden) == 0:
                return index
        return -1

    def allocation(mut self, size: Int, type_index: Int, next_struct: Int) -> Int:
        """Device memory of this type, or 0 if the heap says no. Out-of-memory (real, injected by
        `robust.fault`, or a soft allocation over budget) returns 0 and is counted, never raised."""
        if self.robust.device_lost:
            return 0
        if self.robust.fault.take_alloc_failure():
            _ = self.robust.note_result(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkAllocateMemory (injected fault)")
            return 0
        if self._soft_allocation_refused(size, type_index):
            return 0
        var info = self.scratch(32)
        put32(info, TYPE_MEMORY_ALLOCATE_INFO)
        put64(info + 8, next_struct)
        put64(info + 16, size)
        put32(info + 24, UInt32(type_index))
        var slot = self.scratch(8)
        var result = call4(self.fn_allocate_memory, self.device, info, 0, slot)
        if result != SUCCESS:
            _ = self.robust.note_result(result, "vkAllocateMemory")
            return 0
        return get64(slot)

    def suballoc_block_count(self) -> Int:
        if self.ctrl_ptr == 0:
            return 0
        var count = 0
        ref blocks = _vk_ctrl_ptr(self.ctrl_ptr)[unsafe_offset=0].mem_blocks
        for addr in blocks:
            if addr != 0:
                count += 1
        return count

    def suballoc_live_count(self) -> Int:
        if self.ctrl_ptr == 0:
            return 0
        var total = 0
        ref blocks = _vk_ctrl_ptr(self.ctrl_ptr)[unsafe_offset=0].mem_blocks
        for addr in blocks:
            if addr != 0:
                total += _vk_block_ptr(addr)[unsafe_offset=0].live_allocs
        return total

    def _is_memory_type_host_visible(self, type_index: Int) -> Bool:
        if type_index < 0 or self.memory_properties == 0:
            return False
        var flags = get32(self.memory_properties + 4 + type_index * 8)
        return (flags & MEMORY_HOST_VISIBLE) != 0

    def _is_memory_type_device_local(self, type_index: Int) -> Bool:
        if type_index < 0 or self.memory_properties == 0:
            return False
        var flags = get32(self.memory_properties + 4 + type_index * 8)
        return (flags & MEMORY_DEVICE_LOCAL) != 0

    def _attach_vk_buf_state(mut self, mut buf: GpuBuffer):
        if self.ctrl_ptr == 0 or buf.vk_buffer == 0:
            return
        var st_raw = external_call["calloc", Int](Int(1), max(128, size_of[_GpuBufferControl]()))
        ref st = _buf_ctrl_ptr(st_raw)[unsafe_offset=0]
        var cb: ReleaseVkBufferFn = _vk_ctrl_release_buffer
        st.ref_count = 1
        st.destroyed = False
        st.backend_kind = 1
        st.ctrl_ptr = self.ctrl_ptr
        st.release_fn = Pointer(to=cb).unsafe_bitcast[Int]()[unsafe_offset=0]
        st.vk_buffer = buf.vk_buffer
        st.vk_memory = buf.vk_memory
        st.vk_memory_offset = buf.vk_memory_offset
        st.vk_suballoc_block = buf.vk_suballoc_block
        st.vk_suballoc_meta = buf.vk_suballoc_meta
        ref ctrl = _vk_ctrl_ptr(self.ctrl_ptr)[unsafe_offset=0]
        ctrl.ref_count += 1
        buf.state_ptr = st_raw

    def _suballoc_memory(
        mut self,
        size: Int,
        alignment: Int,
        type_index: Int,
        map_host: Bool,
        bda: Bool,
        next_struct: Int,
        is_optimal_image: Bool = False,
    ) -> Tuple[Int, Int, Int, Int, UInt32]:
        """Sub-allocates from 64 MiB per-(memoryTypeIndex, bda, is_optimal_image) `OffsetAllocator` slabs,
        keeping linear buffers and optimal-tiling images on separate slabs to satisfy `bufferImageGranularity`
        and falling back to dedicated `vkAllocateMemory` for >32 MiB or special-flag allocations.
        Returns `(vk_memory, byte_offset, cpu_mapped_addr, block_idx, oa_meta)`."""
        if self.ctrl_ptr == 0:
            return (0, 0, 0, -1, OA_UNUSED)
        if self.robust.device_lost:
            return (0, 0, 0, -1, OA_UNUSED)
        if self.robust.fault.take_alloc_failure():
            _ = self.robust.note_result(VK_ERROR_OUT_OF_DEVICE_MEMORY, "memory request (injected fault)")
            return (0, 0, 0, -1, OA_UNUSED)
        if self._soft_allocation_refused(size, type_index):
            return (0, 0, 0, -1, OA_UNUSED)  # optional allocation over the VRAM budget
        ref blocks = _vk_ctrl_ptr(self.ctrl_ptr)[unsafe_offset=0].mem_blocks
        var unit_bytes = VK_SUBALLOC_UNIT_BYTES
        if is_optimal_image and self.buffer_image_granularity > unit_bytes:
            unit_bytes = self.buffer_image_granularity
        var can_suballoc = (
            size <= VK_SUBALLOC_DEDICATED_THRESHOLD
            and alignment <= unit_bytes
            and unit_bytes <= (VK_SUBALLOC_FALLBACK_BLOCK_BYTES // 16)
            and (next_struct == 0 or bda)
        )
        if can_suballoc:
            for bi in range(len(blocks)):
                var addr = blocks[bi]
                if addr == 0:
                    continue
                ref blk = _vk_block_ptr(addr)[unsafe_offset=0]
                if blk.memory_type_index != type_index or blk.bda != bda or blk.is_optimal_image != is_optimal_image:
                    continue
                var blk_unit = blk.unit_bytes if blk.unit_bytes > 0 else VK_SUBALLOC_UNIT_BYTES
                if alignment > blk_unit:
                    continue
                if map_host and blk.mapped_ptr == 0:
                    continue
                var units = UInt32(max(1, (size + blk_unit - 1) // blk_unit))
                var alloc = blk.allocator.allocate(units)
                if alloc.ok():
                    blk.live_allocs += 1
                    var byte_off = Int(alloc.offset) * blk_unit
                    var cpu_ptr = (blk.mapped_ptr + byte_off) if (map_host and blk.mapped_ptr != 0) else 0
                    return (blk.memory, byte_off, cpu_ptr, bi, alloc.metadata)

            # Allocate a new 64 MiB (or 16 MiB fallback) slab for this (memoryTypeIndex, bda, is_optimal_image) bucket
            var blk_next = 0
            if bda:
                blk_next = self.scratch(24)
                put32(blk_next, TYPE_MEMORY_ALLOCATE_FLAGS_INFO)
                put32(blk_next + 16, MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT)
            var blk_size = VK_SUBALLOC_BLOCK_BYTES
            var blk_mem = self.allocation(blk_size, type_index, blk_next)
            if blk_mem == 0 and size <= VK_SUBALLOC_FALLBACK_BLOCK_BYTES:
                blk_size = VK_SUBALLOC_FALLBACK_BLOCK_BYTES
                blk_mem = self.allocation(blk_size, type_index, blk_next)
            if blk_mem != 0:
                var mapped = 0
                if map_host or self._is_memory_type_host_visible(type_index):
                    var map_slot = self.scratch(8)
                    if call6(self.fn_map_memory, self.device, blk_mem, 0, WHOLE_SIZE, 0, map_slot) == SUCCESS:
                        mapped = get64(map_slot)
                    elif map_host:
                        _ = call3(self.fn_free_memory, self.device, blk_mem, 0)
                        blk_mem = 0
                if blk_mem != 0:
                    var raw = external_call["calloc", Int](Int(1), max(64, size_of[VulkanMemBlock]()))
                    var p = _vk_block_ptr(raw)
                    __get_address_as_uninit_lvalue(p._mlir_value) = VulkanMemBlock(
                        blk_mem,
                        type_index,
                        blk_size,
                        mapped,
                        bda,
                        self.device,
                        self.fn_free_memory,
                        self.ctrl_ptr,
                        is_optimal_image,
                        unit_bytes,
                    )
                    var bi = -1
                    for slot_i in range(len(blocks)):
                        if blocks[slot_i] == 0:
                            bi = slot_i
                            blocks[slot_i] = raw
                            break
                    if bi < 0:
                        bi = len(blocks)
                        blocks.append(raw)
                    ref blk = _vk_block_ptr(raw)[unsafe_offset=0]
                    var units = UInt32(max(1, (size + unit_bytes - 1) // unit_bytes))
                    var alloc = blk.allocator.allocate(units)
                    if alloc.ok():
                        blk.live_allocs += 1
                        var byte_off = Int(alloc.offset) * unit_bytes
                        var cpu_ptr = (blk.mapped_ptr + byte_off) if (map_host and blk.mapped_ptr != 0) else 0
                        return (blk.memory, byte_off, cpu_ptr, bi, alloc.metadata)

        # Dedicated fallback (>32 MiB, external/export, large alignment, or slab OOM)
        var ded_mem = self.allocation(size, type_index, next_struct)
        if ded_mem == 0:
            return (0, 0, 0, -1, OA_UNUSED)
        var ded_cpu = 0
        if map_host:
            var map_slot = self.scratch(8)
            if call6(self.fn_map_memory, self.device, ded_mem, 0, WHOLE_SIZE, 0, map_slot) != SUCCESS:
                _ = call3(self.fn_free_memory, self.device, ded_mem, 0)
                return (0, 0, 0, -1, OA_UNUSED)
            ded_cpu = get64(map_slot)
        return (ded_mem, 0, ded_cpu, -1, OA_UNUSED)

    def _subfree_memory(mut self, vk_memory: Int, block_idx: Int, byte_offset: Int, oa_meta: UInt32):
        if block_idx == -2 or self.ctrl_ptr == 0:
            return
        _vk_ctrl_subfree(_vk_ctrl_ptr(self.ctrl_ptr)[unsafe_offset=0], vk_memory, block_idx, byte_offset, oa_meta)

    def _destroy_mem_blocks(mut self):
        if self.ctrl_ptr != 0:
            _vk_ctrl_destroy_mem_blocks(_vk_ctrl_ptr(self.ctrl_ptr)[unsafe_offset=0])

    def _populate_queue_sharing(mut self, info: Int, sharing_off: Int, qcnt_off: Int, pq_off: Int, concurrent: Bool):
        if concurrent and self.side_index >= 0 and self.side_family != self.family:
            var q_arr = self.scratch(8)
            put32(q_arr + 0, self.family)
            put32(q_arr + 4, self.side_family)
            put32(info + sharing_off, 1)  # VK_SHARING_MODE_CONCURRENT
            put32(info + qcnt_off, 2)
            put64(info + pq_off, q_arr)

    def create_buffer(
        mut self,
        size: Int,
        local: Bool,
        shared: Bool = False,
        cpu_reads: Bool = False,
        concurrent: Bool = False,
    ) -> GpuBuffer:
        """A mapped storage buffer. Local memory is the GPU's own, reachable by the CPU
        through a resizable BAR; where that is too small, or `local` is False, it is
        the CPU's memory. With `cpu_reads` that memory is cached: reading a frame from
        write-combined memory takes seven times as long. Size 0 reports failure."""
        self.rewind()
        var rounded = (size + 4095) & ~4095
        var external = 0
        var export = 0
        if shared and self.has_dma_buf:
            external = self.scratch(24)
            put32(external, TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO)
            put32(external + 16, HANDLE_DMA_BUF)
            export = self.scratch(24)
            put32(export, TYPE_EXPORT_MEMORY_ALLOCATE_INFO)
            put32(export + 16, HANDLE_DMA_BUF)
        var info = self.scratch(56)
        put32(info, TYPE_BUFFER_CREATE_INFO)
        put64(info + 8, external)
        put64(info + 24, rounded)
        put32(info + 32, BUFFER_USAGE)
        self._populate_queue_sharing(info, 36, 40, 48, concurrent)
        var slot = self.scratch(8)
        if call4(self.fn_create_buffer, self.device, info, 0, slot) != SUCCESS:
            _ = self.fail("vkCreateBuffer failed for " + String(rounded) + " bytes")
            return GpuBuffer()
        var buffer = get64(slot)
        var requirements = self.scratch(24)
        _ = call3(self.fn_get_buffer_requirements, self.device, buffer, requirements)
        var needed = get64(requirements)
        var align = get64(requirements + 8)
        var allowed = get32(requirements + 16)
        var host = MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT
        var extras = ~(MEMORY_DEVICE_LOCAL | MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT | MEMORY_HOST_CACHED)
        var memory = 0
        var mem_offset = 0
        var cpu_addr = 0
        var blk_idx = -1
        var oa_meta = OA_UNUSED
        var is_vram = False
        if local:
            var bar = -1
            if cpu_reads:
                bar = self.memory_type(allowed, host | MEMORY_DEVICE_LOCAL | MEMORY_HOST_CACHED, extras)
            if bar < 0:
                bar = self.memory_type(allowed, host | MEMORY_DEVICE_LOCAL, extras)
            if bar >= 0:
                var res = self._suballoc_memory(needed, align, bar, True, False, export)
                memory = res[0]
                mem_offset = res[1]
                cpu_addr = res[2]
                blk_idx = res[3]
                oa_meta = res[4]
                is_vram = memory != 0
        if memory == 0:
            # Write-combined where the CPU only writes, which is the faster way to do that.
            var system = -1
            if cpu_reads:
                system = self.memory_type(allowed, host | MEMORY_HOST_CACHED, extras | MEMORY_DEVICE_LOCAL)
                # Unified-memory GPUs can advertise DEVICE_LOCAL on every heap.
                if system < 0:
                    system = self.memory_type(allowed, host | MEMORY_HOST_CACHED, extras)
            if system < 0:
                system = self.memory_type(allowed, host, extras | MEMORY_DEVICE_LOCAL | MEMORY_HOST_CACHED)
            if system < 0:
                system = self.memory_type(allowed, host, extras)
            if system >= 0:
                var res = self._suballoc_memory(needed, align, system, True, False, export)
                memory = res[0]
                mem_offset = res[1]
                cpu_addr = res[2]
                blk_idx = res[3]
                oa_meta = res[4]
                is_vram = self._is_memory_type_device_local(system)
        if memory == 0:
            _ = call3(self.fn_destroy_buffer, self.device, buffer, 0)
            _ = self.fail("no memory for a buffer of " + String(rounded) + " bytes")
            return GpuBuffer()
        if call4(self.fn_bind_buffer_memory, self.device, buffer, memory, mem_offset) != SUCCESS:
            _ = call3(self.fn_destroy_buffer, self.device, buffer, 0)
            self._subfree_memory(memory, blk_idx, mem_offset, oa_meta)
            _ = self.fail("buffer binding failed")
            return GpuBuffer()
        var mapped = GpuBuffer(0, rounded, 0, cpu_addr)
        mapped.vk_buffer = buffer
        mapped.vk_memory = memory
        mapped.vk_memory_offset = mem_offset
        mapped.vk_suballoc_block = blk_idx
        mapped.vk_suballoc_meta = oa_meta
        mapped.vram = is_vram
        self._attach_vk_buf_state(mapped)
        return mapped^

    def create_buffer_dynamic(
        mut self,
        size: Int,
        usage: UInt32 = BUFFER_USAGE,
        cpu_reads: Bool = False,
        concurrent: Bool = False,
    ) -> GpuBuffer:
        """Allocates a persistently-mapped dynamic buffer: zero-copy `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`
        on UMA (GB10, Apple Silicon) or ReBAR, falling back cleanly to host-coherent memory on discrete GPUs."""
        var eff_usage = usage | BUFFER_USAGE
        if self.is_uma:
            return self.create_buffer_bda(
                size,
                extra_usage=eff_usage,
                host_visible=True,
                cpu_reads=cpu_reads,
                concurrent=concurrent,
            )
        if eff_usage == BUFFER_USAGE:
            return self.create_buffer(size, local=(not cpu_reads), cpu_reads=cpu_reads, concurrent=concurrent)
        return self.create_buffer_bda(
            size,
            extra_usage=eff_usage,
            host_visible=True,
            cpu_reads=cpu_reads,
            concurrent=concurrent,
        )

    def create_buffer_device_local(
        mut self,
        size: Int,
        usage: UInt32 = BUFFER_USAGE,
        bda: Bool = False,
        concurrent: Bool = False,
    ) -> GpuBuffer:
        """Allocates a true `DEVICE_LOCAL`-only VRAM buffer (`cpu_address == 0` when non-host-visible VRAM exists)."""
        var extra = usage | (BUFFER_USAGE_DEVICE_ADDRESS if bda else UInt32(0))
        return self.create_buffer_bda(size, extra_usage=extra, host_visible=False, cpu_reads=False, concurrent=concurrent)

    def create_buffer_unbound(
        mut self,
        size: Int,
        mut out_req: VkMemReq,
        usage: UInt32 = BUFFER_USAGE,
        bda: Bool = False,
        concurrent: Bool = True,
    ) -> GpuBuffer:
        """Creates a `VkBuffer` without backing memory and queries its `VkMemoryRequirements` for `AaaRenderGraph` aliasing."""
        self.rewind()
        out_req = VkMemReq()
        var rounded = max(4096, (size + 4095) & ~4095)
        var extra = usage | (BUFFER_USAGE_DEVICE_ADDRESS if (bda and self.has_bda) else UInt32(0))
        var info = self.scratch(56)
        put32(info, TYPE_BUFFER_CREATE_INFO)
        put64(info + 24, rounded)
        put32(info + 32, BUFFER_USAGE | extra)
        self._populate_queue_sharing(info, 36, 40, 48, concurrent)
        var slot = self.scratch(8)
        if call4(self.fn_create_buffer, self.device, info, 0, slot) != SUCCESS:
            _ = self.fail("vkCreateBuffer (unbound) failed")
            return GpuBuffer()
        var buffer = get64(slot)
        var req_raw = self.scratch(24)
        _ = call3(self.fn_get_buffer_requirements, self.device, buffer, req_raw)
        out_req = VkMemReq(get64(req_raw), max(1, get64(req_raw + 8)), get32(req_raw + 16))
        var out = GpuBuffer(0, rounded, 0, 0)
        out.vk_buffer = buffer
        out.vk_suballoc_block = -2
        out.vram = True
        self._attach_vk_buf_state(out)
        return out^

    def create_aliased_heap(
        mut self,
        size: Int,
        memory_type_bits: UInt32 = 0xFFFFFFFF,
        local: Bool = True,
        bda: Bool = False,
    ) -> Int:
        """Allocates a shared `VkDeviceMemory` heap for `AaaRenderGraph` aliased transient resources."""
        if self.device == 0 or size <= 0:
            return 0
        self.rewind()
        var extras = ~(MEMORY_DEVICE_LOCAL | MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT | MEMORY_HOST_CACHED)
        var mt = -1
        if local:
            mt = self.memory_type(memory_type_bits, MEMORY_DEVICE_LOCAL, extras | MEMORY_HOST_VISIBLE)
            if mt < 0:
                mt = self.memory_type(memory_type_bits, MEMORY_DEVICE_LOCAL, MEMORY_HOST_VISIBLE)
            if mt < 0:
                mt = self.memory_type(memory_type_bits, MEMORY_DEVICE_LOCAL, 0)
        if mt < 0:
            mt = self.memory_type(memory_type_bits, 0, 0)
        if mt < 0:
            _ = self.fail("no memory type for aliased heap")
            return 0
        var next_ptr = 0
        if bda and self.has_bda:
            next_ptr = self.scratch(24)
            put32(next_ptr, TYPE_MEMORY_ALLOCATE_FLAGS_INFO)
            put32(next_ptr + 16, MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT)
        var mem = self.allocation(size, mt, next_ptr)
        if mem != 0:
            self.aliased_heaps.append(mem)
        return mem

    def destroy_aliased_heap(mut self, heap_mem: Int):
        if heap_mem == 0 or self.device == 0:
            return
        _ = call3(self.fn_free_memory, self.device, heap_mem, 0)
        var i = 0
        while i < len(self.aliased_heaps):
            if self.aliased_heaps[i] == heap_mem:
                _ = self.aliased_heaps.pop(i)
            else:
                i += 1

    def bind_buffer_aliased(mut self, mut buf: GpuBuffer, heap_mem: Int, offset: Int) -> Bool:
        """Binds an unbound `GpuBuffer` into `heap_mem` at `offset` (`vk_suballoc_block = -2`, `vk_memory = 0` so `destroy_buffer` never frees the shared heap)."""
        if self.device == 0 or buf.vk_buffer == 0 or heap_mem == 0:
            return False
        if call4(self.fn_bind_buffer_memory, self.device, buf.vk_buffer, heap_mem, offset) != SUCCESS:
            _ = self.fail("vkBindBufferMemory (aliased) failed")
            return False
        buf.vk_memory = 0
        buf.vk_memory_offset = offset
        buf.vk_suballoc_block = -2
        buf.vram = True
        if buf.state_ptr != 0:
            ref st = _buf_ctrl_ptr(buf.state_ptr)[unsafe_offset=0]
            st.vk_memory = 0
            st.vk_memory_offset = offset
            st.vk_suballoc_block = -2
        return True

    def destroy_buffer(mut self, buffer: GpuBuffer):
        """Release a buffer the GPU has finished with. The empty value is ignored."""
        if buffer.size == 0 or buffer.vk_buffer == 0:
            return
        if buffer.state_ptr != 0:
            ref st = _buf_ctrl_ptr(buffer.state_ptr)[unsafe_offset=0]
            if st.destroyed:
                return
            st.destroyed = True
        if self.device != 0:
            _ = call3(self.fn_destroy_buffer, self.device, buffer.vk_buffer, 0)
            if buffer.vk_suballoc_block != -2:
                self._subfree_memory(
                    buffer.vk_memory, buffer.vk_suballoc_block, buffer.vk_memory_offset, buffer.vk_suballoc_meta
                )

    def export_buffer(mut self, buffer: GpuBuffer) -> Int:
        """Share a buffer as a dmabuf file descriptor. Returns -1 on failure."""
        if not self.has_dma_buf:
            _ = self.fail("this driver cannot share buffers as dmabufs")
            return -1
        self.rewind()
        var info = self.scratch(32)
        put32(info, TYPE_MEMORY_GET_FD_INFO)
        put64(info + 16, buffer.vk_memory)
        put32(info + 24, HANDLE_DMA_BUF)
        var slot = self.scratch(8)
        if call3(self.fn_get_memory_fd, self.device, info, slot) != SUCCESS:
            _ = self.fail("vkGetMemoryFdKHR failed")
            return -1
        return Int(Int32(get32(slot)))

    def query_device_uuid(mut self) -> List[UInt8]:
        """Return the 16-byte `VkPhysicalDeviceIDProperties.deviceUUID`, or empty if unavailable."""
        var out = List[UInt8]()
        if self.instance == 0 or self.physical == 0:
            return out^
        var fn_props2 = self.instance_call("vkGetPhysicalDeviceProperties2")
        if fn_props2 == 0:
            return out^
        var saved = self.mark()
        var id_props = self.scratch(64)
        put32(id_props, TYPE_PHYSICAL_DEVICE_ID_PROPERTIES)
        put64(id_props + 8, 0)
        var props2 = self.scratch(840)
        put32(props2, TYPE_PHYSICAL_DEVICE_PROPERTIES_2)
        put64(props2 + 8, id_props)
        _ = call2(fn_props2, self.physical, props2)
        var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=id_props + 16)
        for i in range(16):
            out.append(p[unsafe_offset=i])
        self.reset_to(saved)
        return out^

    def create_buffer_exportable_opaque_fd(
        mut self,
        size: Int,
        mut out_dedicated: Bool,
        mut out_alloc_bytes: Int,
        prefer_host_visible: Bool = True,
        cpu_reads: Bool = True,
        concurrent: Bool = False,
    ) -> GpuBuffer:
        """Allocate a dedicated `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT` GPU buffer for zero-copy
        CUDA/HIP interop.

        Sets `out_dedicated` and `out_alloc_bytes` and returns the allocated `GpuBuffer`
        (`vk_buffer == 0` on failure). Uses `VkMemoryDedicatedAllocateInfo` so CUDA/HIP can import
        via `OPAQUE_FD` cleanly without DMA-BUF mismatches.
        """
        out_dedicated = False
        out_alloc_bytes = 0
        if not self.has_external_memory_fd or self.device == 0 or size <= 0:
            return GpuBuffer()
        self.rewind()
        var rounded = max(4096, (size + 4095) & ~4095)

        # Query external buffer properties for OPAQUE_FD (best-effort)
        var require_dedicated = True
        var fn_ext_props = self.instance_call("vkGetPhysicalDeviceExternalBufferProperties")
        if fn_ext_props != 0:
            var ext_info = self.scratch(32)
            put32(ext_info, TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO)
            put32(ext_info + 16, 0)
            put32(ext_info + 20, BUFFER_USAGE)
            put32(ext_info + 24, HANDLE_OPAQUE_FD)
            var ext_props = self.scratch(32)
            put32(ext_props, TYPE_EXTERNAL_BUFFER_PROPERTIES)
            _ = call3(fn_ext_props, self.physical, ext_info, ext_props)
            var feat = get32(ext_props + 16)
            if (feat & EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) == 0:
                return GpuBuffer()
            require_dedicated = True

        var external = self.scratch(24)
        put32(external, TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO)
        put64(external + 8, 0)
        put32(external + 16, HANDLE_OPAQUE_FD)

        var info = self.scratch(56)
        put32(info, TYPE_BUFFER_CREATE_INFO)
        put64(info + 8, external)
        put64(info + 24, rounded)
        put32(info + 32, BUFFER_USAGE)
        self._populate_queue_sharing(info, 36, 40, 48, concurrent)
        var slot = self.scratch(8)
        if call4(self.fn_create_buffer, self.device, info, 0, slot) != SUCCESS:
            _ = self.fail("vkCreateBuffer (OPAQUE_FD) failed")
            return GpuBuffer()
        var buffer = get64(slot)

        var requirements = self.scratch(24)
        _ = call3(self.fn_get_buffer_requirements, self.device, buffer, requirements)
        var needed = max(rounded, get64(requirements))
        var allowed = get32(requirements + 16)
        var host = MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT
        var extras = ~(MEMORY_DEVICE_LOCAL | MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT | MEMORY_HOST_CACHED)

        var mt = -1
        var map_host = False
        if prefer_host_visible:
            # 1. Best: DEVICE_LOCAL + HOST_VISIBLE + HOST_COHERENT (+ CACHED if cpu_reads)
            if cpu_reads:
                mt = self.memory_type(allowed, MEMORY_DEVICE_LOCAL | host | MEMORY_HOST_CACHED, extras)
            if mt < 0:
                mt = self.memory_type(allowed, MEMORY_DEVICE_LOCAL | host, extras)
            if mt >= 0:
                map_host = True
        if mt < 0:
            # 2. Pure DEVICE_LOCAL VRAM (discrete GPU without ReBAR)
            mt = self.memory_type(allowed, MEMORY_DEVICE_LOCAL, extras | MEMORY_HOST_VISIBLE)
            if mt < 0:
                mt = self.memory_type(allowed, MEMORY_DEVICE_LOCAL, extras)
            if mt >= 0:
                map_host = prefer_host_visible and self._is_memory_type_host_visible(mt)
        if mt < 0 and prefer_host_visible:
            # 3. Host-visible coherent fallback
            mt = self.memory_type(allowed, host, extras)
            if mt >= 0:
                map_host = True
        if mt < 0:
            _ = call3(self.fn_destroy_buffer, self.device, buffer, 0)
            _ = self.fail("no compatible memory type for OPAQUE_FD buffer")
            return GpuBuffer()

        # Chain VkExportMemoryAllocateInfo -> VkMemoryDedicatedAllocateInfo
        var dedicated_info = 0
        if require_dedicated:
            dedicated_info = self.scratch(32)
            put32(dedicated_info, TYPE_MEMORY_DEDICATED_ALLOCATE_INFO)
            put64(dedicated_info + 8, 0)
            put64(dedicated_info + 16, 0)
            put64(dedicated_info + 24, buffer)
        var export_info = self.scratch(24)
        put32(export_info, TYPE_EXPORT_MEMORY_ALLOCATE_INFO)
        put64(export_info + 8, dedicated_info)
        put32(export_info + 16, HANDLE_OPAQUE_FD)

        var memory = self.allocation(needed, mt, export_info)
        if memory == 0 and require_dedicated:
            # Retry without dedicated info if driver prefers non-dedicated export
            put64(export_info + 8, 0)
            require_dedicated = False
            memory = self.allocation(needed, mt, export_info)
        if memory == 0:
            _ = call3(self.fn_destroy_buffer, self.device, buffer, 0)
            _ = self.fail("vkAllocateMemory (OPAQUE_FD) failed")
            return GpuBuffer()

        var cpu_addr = 0
        if map_host:
            var map_slot = self.scratch(8)
            if call6(self.fn_map_memory, self.device, memory, 0, WHOLE_SIZE, 0, map_slot) == SUCCESS:
                cpu_addr = get64(map_slot)

        if call4(self.fn_bind_buffer_memory, self.device, buffer, memory, 0) != SUCCESS:
            _ = call3(self.fn_destroy_buffer, self.device, buffer, 0)
            _ = call3(self.fn_free_memory, self.device, memory, 0)
            _ = self.fail("vkBindBufferMemory (OPAQUE_FD) failed")
            return GpuBuffer()

        var mapped = GpuBuffer(0, rounded, 0, cpu_addr)
        mapped.vk_buffer = buffer
        mapped.vk_memory = memory
        mapped.vk_memory_offset = 0
        mapped.vk_suballoc_block = -1
        mapped.vk_suballoc_meta = OA_UNUSED
        mapped.vram = self._is_memory_type_device_local(mt)
        self._attach_vk_buf_state(mapped)
        out_dedicated = require_dedicated
        out_alloc_bytes = needed
        return mapped^

    def export_buffer_opaque_fd(mut self, buffer: GpuBuffer) -> Int:
        """Export an OPAQUE_FD buffer as a POSIX file descriptor (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`)."""
        if not self.has_external_memory_fd or self.fn_get_memory_fd == 0 or buffer.vk_memory == 0:
            return -1
        var saved = self.mark()
        var info = self.scratch(32)
        put32(info, TYPE_MEMORY_GET_FD_INFO)
        put64(info + 8, 0)
        put64(info + 16, buffer.vk_memory)
        put32(info + 24, HANDLE_OPAQUE_FD)
        var slot = self.scratch(8)
        var rc = call3(self.fn_get_memory_fd, self.device, info, slot)
        var fd = Int(Int32(get32(slot))) if rc == SUCCESS else -1
        self.reset_to(saved)
        return fd

    def create_image_exportable_opaque_fd(
        mut self,
        width: Int,
        height: Int,
        format: UInt32,
        usage: UInt32,
        mip_levels: Int = 1,
        cube: Bool = False,
        concurrent: Bool = False,
    ) -> VulkanImage:
        """Creates a dedicated optimal-tiled 2D `VkImage` exportable via
        `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT` for zero-copy cross-process/IPC sharing."""
        var out = VulkanImage()
        if not self.has_external_memory_fd or self.device == 0 or width <= 0 or height <= 0:
            return out^
        self.rewind()
        var layers = 6 if cube else 1
        var ext_img = self.scratch(24)
        put32(ext_img, TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO)
        put64(ext_img + 8, 0)
        put32(ext_img + 16, HANDLE_OPAQUE_FD)

        var info = self.scratch(88)
        put32(info, TYPE_IMAGE_CREATE_INFO)
        put64(info + 8, ext_img)
        if cube:
            put32(info + 16, IMAGE_CREATE_CUBE_COMPATIBLE)
        put32(info + 20, 1)  # VK_IMAGE_TYPE_2D
        put32(info + 24, format)
        put32(info + 28, UInt32(width))
        put32(info + 32, UInt32(height))
        put32(info + 36, 1)
        put32(info + 40, UInt32(max(1, mip_levels)))
        put32(info + 44, UInt32(layers))
        put32(info + 48, SAMPLE_COUNT_1)
        put32(info + 52, 0)  # VK_IMAGE_TILING_OPTIMAL
        put32(info + 56, usage)
        self._populate_queue_sharing(info, 60, 64, 72, concurrent)
        put32(info + 80, LAYOUT_UNDEFINED)

        var slot = self.scratch(8)
        if not self.check(call4(self.device_call("vkCreateImage"), self.device, info, 0, slot), "vkCreateImage(OPAQUE_FD)"):
            return out^
        var img = get64(slot)
        var req = self.scratch(24)
        _ = call3(self.device_call("vkGetImageMemoryRequirements"), self.device, img, req)
        var needed = get64(req)
        var allowed = get32(req + 16)
        var mt = -1
        if (usage & IMAGE_USAGE_TRANSIENT_ATTACHMENT) != 0:
            mt = self.memory_type(allowed, MEMORY_DEVICE_LOCAL | MEMORY_LAZILY_ALLOCATED, 0)
        if mt < 0:
            mt = self.memory_type(allowed, MEMORY_DEVICE_LOCAL, 0)
        if mt < 0:
            mt = self.memory_type(allowed, 0, 0)
        if mt < 0:
            _ = call3(self.device_call("vkDestroyImage"), self.device, img, 0)
            _ = self.fail("no compatible memory type for OPAQUE_FD image")
            return out^

        var dedicated_info = self.scratch(32)
        put32(dedicated_info, TYPE_MEMORY_DEDICATED_ALLOCATE_INFO)
        put64(dedicated_info + 8, 0)
        put64(dedicated_info + 16, img)
        put64(dedicated_info + 24, 0)

        var export_info = self.scratch(24)
        put32(export_info, TYPE_EXPORT_MEMORY_ALLOCATE_INFO)
        put64(export_info + 8, dedicated_info)
        put32(export_info + 16, HANDLE_OPAQUE_FD)

        var mem = self.allocation(needed, mt, export_info)
        if mem == 0:
            put64(export_info + 8, 0)
            mem = self.allocation(needed, mt, export_info)
        if mem == 0 or call4(self.device_call("vkBindImageMemory"), self.device, img, mem, 0) != SUCCESS:
            _ = call3(self.device_call("vkDestroyImage"), self.device, img, 0)
            if mem != 0:
                _ = call3(self.fn_free_memory, self.device, mem, 0)
            _ = self.fail("vkAllocateMemory/vkBindImageMemory (OPAQUE_FD image) failed")
            return out^

        var aspect = ASPECT_DEPTH if format == FORMAT_D32_SFLOAT else ASPECT_COLOR
        var view_info = self.scratch(80)
        put32(view_info, TYPE_IMAGE_VIEW_CREATE_INFO)
        put64(view_info + 24, img)
        put32(view_info + 32, IMAGE_VIEW_TYPE_CUBE if cube else IMAGE_VIEW_TYPE_2D)
        put32(view_info + 36, format)
        put32(view_info + 56, aspect)
        put32(view_info + 60, 0)
        put32(view_info + 64, UInt32(max(1, mip_levels)))
        put32(view_info + 68, 0)
        put32(view_info + 72, UInt32(layers))
        if not self.check(call4(self.device_call("vkCreateImageView"), self.device, view_info, 0, slot), "vkCreateImageView(OPAQUE_FD)"):
            _ = call3(self.device_call("vkDestroyImage"), self.device, img, 0)
            _ = call3(self.fn_free_memory, self.device, mem, 0)
            return out^

        out.image = img
        out.view = get64(slot)
        out.memory = mem
        out.memory_offset = 0
        out.suballoc_block = -1
        out.suballoc_meta = OA_UNUSED
        out.format = format
        out.width = width
        out.height = height
        out.mip_levels = max(1, mip_levels)
        out.layers = layers
        out.layout = LAYOUT_UNDEFINED
        out.memory_bytes = needed
        if self.ctrl_ptr != 0:
            _vk_ctrl_ptr(self.ctrl_ptr)[unsafe_offset=0].ref_count += 1
            out.ctrl_ptr = self.ctrl_ptr
        return out^

    def export_image_opaque_fd(mut self, image: VulkanImage) -> Int:
        """Export an OPAQUE_FD `VulkanImage` as a POSIX file descriptor (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`)."""
        if not self.has_external_memory_fd or self.fn_get_memory_fd == 0 or image.memory == 0:
            return -1
        var saved = self.mark()
        var info = self.scratch(32)
        put32(info, TYPE_MEMORY_GET_FD_INFO)
        put64(info + 8, 0)
        put64(info + 16, image.memory)
        put32(info + 24, HANDLE_OPAQUE_FD)
        var slot = self.scratch(8)
        var rc = call3(self.fn_get_memory_fd, self.device, info, slot)
        var fd = Int(Int32(get32(slot))) if rc == SUCCESS else -1
        self.reset_to(saved)
        return fd

    def create_exportable_timeline_semaphore(mut self, initial_value: UInt64 = 0) -> Int:
        """Create a Vulkan timeline semaphore exportable as `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT`."""
        if not self.has_external_semaphore_fd or self.device == 0:
            return 0
        var saved = self.mark()
        var export_info = self.scratch(24)
        put32(export_info, TYPE_EXPORT_SEMAPHORE_CREATE_INFO)
        put64(export_info + 8, 0)
        put32(export_info + 16, SEMAPHORE_HANDLE_OPAQUE_FD)

        var kind = self.scratch(32)
        put32(kind, TYPE_SEMAPHORE_TYPE_CREATE_INFO)
        put64(kind + 8, export_info)
        put32(kind + 16, SEMAPHORE_TIMELINE)
        put64(kind + 24, Int(initial_value))

        var info = self.scratch(24)
        put32(info, TYPE_SEMAPHORE_CREATE_INFO)
        put64(info + 8, kind)

        var slot = self.scratch(8)
        var rc = call4(self.device_call("vkCreateSemaphore"), self.device, info, 0, slot)
        var sem = get64(slot) if rc == SUCCESS else 0
        self.reset_to(saved)
        return sem

    def export_timeline_semaphore_fd(mut self, semaphore: Int) -> Int:
        """Export a timeline semaphore as an `OPAQUE_FD` POSIX file descriptor via `vkGetSemaphoreFdKHR`."""
        if not self.has_external_semaphore_fd or self.fn_get_semaphore_fd == 0 or semaphore == 0:
            return -1
        var saved = self.mark()
        var info = self.scratch(32)
        put32(info, TYPE_SEMAPHORE_GET_FD_INFO)
        put64(info + 8, 0)
        put64(info + 16, semaphore)
        put32(info + 24, SEMAPHORE_HANDLE_OPAQUE_FD)
        var slot = self.scratch(8)
        var rc = call3(self.fn_get_semaphore_fd, self.device, info, slot)
        var fd = Int(Int32(get32(slot))) if rc == SUCCESS else -1
        self.reset_to(saved)
        return fd

    def destroy_semaphore(mut self, semaphore: Int):
        """Destroy a `VkSemaphore` handle created by `create_exportable_timeline_semaphore` / `create_binary_semaphore`."""
        if self.device != 0 and semaphore != 0:
            _ = call3(self.device_call("vkDestroySemaphore"), self.device, semaphore, 0)

    def signal_timeline_semaphore(mut self, semaphore: Int, value: UInt64) -> Bool:
        """Host-signal a Vulkan timeline semaphore to `value` via `vkSignalSemaphore`."""
        if self.device == 0 or semaphore == 0 or self.fn_signal_semaphore == 0 or self.robust.device_lost:
            return False
        var saved = self.mark()
        var info = self.scratch(32)
        put32(info, TYPE_SEMAPHORE_SIGNAL_INFO)
        put64(info + 8, 0)
        put64(info + 16, semaphore)
        put64(info + 24, Int(value))
        var rc = call2(self.fn_signal_semaphore, self.device, info)
        self.reset_to(saved)
        return rc == SUCCESS

    def wait_timeline_semaphore(
        mut self,
        semaphore: Int,
        value: UInt64,
        timeout_ns: UInt64 = UInt64(WAIT_TIMEOUT_NS),
    ) -> Bool:
        """Host-wait on a Vulkan timeline semaphore reaching `value` via `vkWaitSemaphores`."""
        if self.device == 0 or semaphore == 0 or self.fn_wait_semaphores == 0 or self.robust.device_lost:
            return False
        var saved = self.mark()
        var semaphores = self.scratch(8)
        put64(semaphores, semaphore)
        var values = self.scratch(8)
        put64(values, Int(value))
        var info = self.scratch(40)
        put32(info, TYPE_SEMAPHORE_WAIT_INFO)
        put32(info + 20, 1)
        put64(info + 24, semaphores)
        put64(info + 32, values)
        var rc = call3(self.fn_wait_semaphores, self.device, info, Int(timeout_ns))
        self.reset_to(saved)
        return rc == SUCCESS

    def get_timeline_semaphore_value(mut self, semaphore: Int) -> UInt64:
        """Query the current counter value of a Vulkan timeline semaphore."""
        if self.device == 0 or semaphore == 0 or self.robust.device_lost:
            return 0
        var get_value = self.device_call("vkGetSemaphoreCounterValue")
        if get_value == 0:
            return 0
        var saved = self.mark()
        var slot = self.scratch(8)
        put64(slot, 0)
        var rc = call3(get_value, self.device, semaphore, slot)
        var v = UInt64(get64(slot)) if rc == SUCCESS else UInt64(0)
        self.reset_to(saved)
        return v

    def submit_with_external_sync(
        mut self,
        frame: Int,
        wait_semaphore: Int = 0,
        wait_value: UInt64 = 0,
        wait_stage: Int = PIPELINE_COMPUTE | PIPELINE_TRANSFER,
        signal_semaphore: Int = 0,
        signal_value: UInt64 = 0,
    ) -> UInt64:
        """End command buffer `frame` and submit on `self.queue`, optionally waiting on an external
        timeline semaphore and/or signaling an external timeline semaphore alongside `self.timeline`."""
        if wait_semaphore == 0 and signal_semaphore == 0:
            return self.submit(frame)
        if self._submit_blocked():
            return 0
        if not self.check(call1(self.fn_end_commands, self.command_buffers[frame]), "vkEndCommandBuffer"):
            return 0
        var value = self.next_signal
        var xfer_wait_val = UInt64(0)
        if self.pending_transfer_wait_value != 0 and self.has_transfer_queue():
            xfer_wait_val = self.pending_transfer_wait_value
            self.pending_transfer_wait_value = 0
        if self.has_sync2 and self.fn_queue_submit2 != 0:
            var ws = List[VkSubmit2SemaphoreDesc]()
            if wait_semaphore != 0:
                ws.append(VkSubmit2SemaphoreDesc(wait_semaphore, wait_value, wait_stage, 0))
            if xfer_wait_val != 0 and wait_semaphore != self.transfer_timeline:
                ws.append(
                    VkSubmit2SemaphoreDesc(
                        self.transfer_timeline,
                        xfer_wait_val,
                        PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER | PIPELINE_TRANSFER,
                        0,
                    )
                )
            var ss = List[VkSubmit2SemaphoreDesc]()
            var ext_sig_stage = PIPELINE_COMPUTE | PIPELINE_TRANSFER | PIPELINE_COLOR_ATTACHMENT_OUTPUT
            ss.append(VkSubmit2SemaphoreDesc(self.timeline, value, PIPELINE_ALL_COMMANDS, 0))
            if signal_semaphore != 0:
                ss.append(VkSubmit2SemaphoreDesc(signal_semaphore, signal_value, ext_sig_stage, 0))
            if not self._queue_submit2_impl(
                self.queue, self.command_buffers[frame], ws, ss, "vkQueueSubmit2(external sync)"
            ):
                return 0
            self.next_signal += 1
            return value
        self.rewind()
        var commands = self.scratch(8)
        put64(commands, self.command_buffers[frame])

        var need_xfer_w = xfer_wait_val != 0 and wait_semaphore != self.transfer_timeline
        var w_cnt = (1 if wait_semaphore != 0 else 0) + (1 if need_xfer_w else 0)
        var waits = self.scratch(max(1, w_cnt) * 8)
        var stages = self.scratch(max(1, w_cnt) * 4)
        var wait_vals = self.scratch(max(1, w_cnt) * 8)
        var wi = 0
        if wait_semaphore != 0:
            put64(waits + wi * 8, wait_semaphore)
            put32(stages + wi * 4, UInt32(wait_stage))
            put64(wait_vals + wi * 8, Int(wait_value))
            wi += 1
        if need_xfer_w:
            put64(waits + wi * 8, self.transfer_timeline)
            put32(stages + wi * 4, UInt32(PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER | PIPELINE_TRANSFER))
            put64(wait_vals + wi * 8, Int(xfer_wait_val))

        var s_cnt = 2 if signal_semaphore != 0 else 1
        var sigs = self.scratch(16)
        var sig_vals = self.scratch(16)
        put64(sigs, self.timeline)
        put64(sig_vals, Int(value))
        if signal_semaphore != 0:
            put64(sigs + 8, signal_semaphore)
            put64(sig_vals + 8, Int(signal_value))

        var tl_info = self.scratch(48)
        put32(tl_info, TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO)
        put32(tl_info + 16, UInt32(w_cnt))
        put64(tl_info + 24, wait_vals if w_cnt > 0 else 0)
        put32(tl_info + 32, UInt32(s_cnt))
        put64(tl_info + 40, sig_vals)

        var info = self.scratch(72)
        put32(info, TYPE_SUBMIT_INFO)
        put64(info + 8, tl_info)
        put32(info + 16, UInt32(w_cnt))
        put64(info + 24, waits if w_cnt > 0 else 0)
        put64(info + 32, stages if w_cnt > 0 else 0)
        put32(info + 40, 1)
        put64(info + 48, commands)
        put32(info + 56, UInt32(s_cnt))
        put64(info + 64, sigs)
        if not self.check(call4(self.fn_queue_submit, self.queue, 1, info, 0), "vkQueueSubmit (external sync)"):
            return 0
        self.next_signal += 1
        return value

    # Pipelines.

    def create_layouts(mut self, bindings: Int, push_bytes: Int) -> Bool:
        self.rewind()
        self.layout_bindings = bindings
        var table = self.scratch(bindings * 24)
        for index in range(bindings):
            var entry = table + index * 24
            put32(entry, UInt32(index))
            put32(entry + 4, DESCRIPTOR_STORAGE_BUFFER)
            put32(entry + 8, 1)
            put32(entry + 12, STAGE_COMPUTE_SHADER)
        var info = self.scratch(32)
        put32(info, TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO)
        put32(info + 20, UInt32(bindings))
        put64(info + 24, table)
        var slot = self.scratch(8)
        if not self.check(call4(self.device_call("vkCreateDescriptorSetLayout"), self.device, info, 0, slot), "vkCreateDescriptorSetLayout"):
            return False
        self.descriptor_layout = get64(slot)
        var range_info = self.scratch(12)
        put32(range_info, STAGE_COMPUTE_SHADER)
        put32(range_info + 8, UInt32(push_bytes))
        var layouts = self.scratch(8)
        put64(layouts, self.descriptor_layout)
        var layout_info = self.scratch(48)
        put32(layout_info, TYPE_PIPELINE_LAYOUT_CREATE_INFO)
        put32(layout_info + 20, 1)
        put64(layout_info + 24, layouts)
        put32(layout_info + 32, 1)
        put64(layout_info + 40, range_info)
        if not self.check(call4(self.device_call("vkCreatePipelineLayout"), self.device, layout_info, 0, slot), "vkCreatePipelineLayout"):
            return False
        self.pipeline_layout = get64(slot)
        return True

    def create_pipeline(mut self, code: List[UInt32]) -> Bool:
        """Compile one compute shader and add it to `pipelines`."""
        self.rewind()
        var module_info = self.scratch(40)
        put32(module_info, TYPE_SHADER_MODULE_CREATE_INFO)
        put64(module_info + 24, len(code) * 4)
        put64(module_info + 32, Int(code.unsafe_ptr()))
        var slot = self.scratch(8)
        if not self.check(call4(self.device_call("vkCreateShaderModule"), self.device, module_info, 0, slot), "vkCreateShaderModule"):
            return False
        var module = get64(slot)
        var info = self.scratch(96)
        put32(info, TYPE_COMPUTE_PIPELINE_CREATE_INFO)
        put32(info + 24, TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
        put32(info + 44, STAGE_COMPUTE_SHADER)
        put64(info + 48, module)
        put64(info + 56, self.text("main"))
        put64(info + 72, self.pipeline_layout)
        put32(info + 88, 0xFFFFFFFF)
        var result = call6(self.device_call("vkCreateComputePipelines"), self.device, self.pipeline_cache, 1, info, 0, slot)
        var pipeline = get64(slot)
        _ = call3(self.device_call("vkDestroyShaderModule"), self.device, module, 0)
        if not self.check(result, "vkCreateComputePipelines"):
            return False
        self.pipelines.append(pipeline)
        return True

    def create_descriptor_sets(mut self, count: Int, bindings: Int) -> List[Int]:
        """Replace the whole pool: sets last until the next resize."""
        var sets = List[Int]()
        self.rewind()
        var slot = self.scratch(8)
        if self.descriptor_pool == 0:
            var size = self.scratch(8)
            put32(size, DESCRIPTOR_STORAGE_BUFFER)
            put32(size + 4, UInt32(count * bindings))
            var pool = self.scratch(40)
            put32(pool, TYPE_DESCRIPTOR_POOL_CREATE_INFO)
            put32(pool + 20, UInt32(count))
            put32(pool + 24, 1)
            put64(pool + 32, size)
            if not self.check(call4(self.device_call("vkCreateDescriptorPool"), self.device, pool, 0, slot), "vkCreateDescriptorPool"):
                return sets^
            self.descriptor_pool = get64(slot)
        else:
            _ = call3(self.device_call("vkResetDescriptorPool"), self.device, self.descriptor_pool, 0)
        var layouts = self.scratch(count * 8)
        for index in range(count):
            put64(layouts + index * 8, self.descriptor_layout)
        var info = self.scratch(40)
        put32(info, TYPE_DESCRIPTOR_SET_ALLOCATE_INFO)
        put64(info + 16, self.descriptor_pool)
        put32(info + 24, UInt32(count))
        put64(info + 32, layouts)
        var list = self.scratch(count * 8)
        if not self.check(call3(self.device_call("vkAllocateDescriptorSets"), self.device, info, list), "vkAllocateDescriptorSets"):
            return sets^
        for index in range(count):
            sets.append(get64(list + index * 8))
        return sets^

    def create_side_descriptor_sets(mut self, count: Int) -> List[Int]:
        """Sets in a pool of their own, for work outside the frame (GPU meshing): a
        resize resets the frame's pool and would take them with it. Same layout, so
        the pool holds every binding of it; the user writes the ones it reads."""
        var sets = List[Int]()
        var bindings = self.layout_bindings
        self.rewind()
        var slot = self.scratch(8)
        var size = self.scratch(8)
        put32(size, DESCRIPTOR_STORAGE_BUFFER)
        put32(size + 4, UInt32(count * bindings))
        var pool_info = self.scratch(40)
        put32(pool_info, TYPE_DESCRIPTOR_POOL_CREATE_INFO)
        put32(pool_info + 20, UInt32(count))
        put32(pool_info + 24, 1)
        put64(pool_info + 32, size)
        if not self.check(call4(self.device_call("vkCreateDescriptorPool"), self.device, pool_info, 0, slot), "vkCreateDescriptorPool"):
            return sets^
        var pool = get64(slot)
        self.side_pools.append(pool)
        var layouts = self.scratch(count * 8)
        for index in range(count):
            put64(layouts + index * 8, self.descriptor_layout)
        var info = self.scratch(40)
        put32(info, TYPE_DESCRIPTOR_SET_ALLOCATE_INFO)
        put64(info + 16, pool)
        put32(info + 24, UInt32(count))
        put64(info + 32, layouts)
        var list = self.scratch(count * 8)
        if not self.check(call3(self.device_call("vkAllocateDescriptorSets"), self.device, info, list), "vkAllocateDescriptorSets"):
            return sets^
        for index in range(count):
            sets.append(get64(list + index * 8))
        return sets^

    def write_descriptor(mut self, descriptor_set: Int, binding: Int, buffer: GpuBuffer):
        self.rewind()
        var target = self.scratch(24)
        put64(target, buffer.vk_buffer)
        put64(target + 16, WHOLE_SIZE)
        var write = self.scratch(64)
        put32(write, TYPE_WRITE_DESCRIPTOR_SET)
        put64(write + 16, descriptor_set)
        put32(write + 24, UInt32(binding))
        put32(write + 32, 1)
        put32(write + 36, DESCRIPTOR_STORAGE_BUFFER)
        put64(write + 48, target)
        _ = call5(self.fn_update_descriptors, self.device, 1, write, 0, 0)

    # Commands. One command buffer per frame set, recorded afresh each frame.

    def begin_commands(mut self, frame: Int, reusable: Bool = False) -> Bool:
        """Reset and record a primary buffer. For reusable work, end it once
        and submit via submit_cmd_buffers2_timeline. Wait for completion
        before each replay or reset. Keep all referenced resources alive
        and restore the recorded initial layouts before replaying.
        """
        if frame < 0 or frame >= len(self.command_buffers):
            return False
        self.barrier_batch.clear()
        self.rewind()
        var commands = self.command_buffers[frame]
        if not self.check(call2(self.fn_reset_commands, commands, 0), "vkResetCommandBuffer"):
            return False
        var info = self.scratch(32)
        put32(info, TYPE_COMMAND_BUFFER_BEGIN_INFO)
        put32(info + 16, 0 if reusable else COMMAND_ONE_TIME)
        return self.check(call2(self.fn_begin_commands, commands, info), "vkBeginCommandBuffer")

    def barrier(mut self, frame: Int, source_stage: Int, source_access: UInt32, target_stage: Int, target_access: UInt32):
        self.rewind()
        var info = self.scratch(24)
        put32(info, TYPE_MEMORY_BARRIER)
        put32(info + 16, source_access)
        put32(info + 20, target_access)
        _ = call10(self.fn_pipeline_barrier, self.command_buffers[frame], source_stage, target_stage, 0, 1, info, 0, 0, 0, 0)

    def pass_barrier(mut self, frame: Int):
        """One pass's writes reach the next pass's reads."""
        self.barrier(frame, PIPELINE_COMPUTE, ACCESS_SHADER_WRITE, PIPELINE_COMPUTE, ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)

    def dispatch(mut self, frame: Int, pipeline: Int, descriptor_set: Int, push: List[UInt32], groups_x: Int, groups_y: Int):
        self._auto_flush_barriers(frame)
        self.rewind()
        var commands = self.command_buffers[frame]
        var sets = self.scratch(8)
        put64(sets, descriptor_set)
        _ = call3(self.fn_bind_pipeline, commands, BIND_POINT_COMPUTE, self.pipelines[pipeline])
        _ = call8(self.fn_bind_descriptor_sets, commands, BIND_POINT_COMPUTE, self.pipeline_layout, 0, 1, sets, 0, 0)
        _ = call6(self.fn_push_constants, commands, self.pipeline_layout, Int(STAGE_COMPUTE_SHADER), 0, len(push) * 4, Int(push.unsafe_ptr()))
        _ = call4(self.fn_dispatch, commands, groups_x, groups_y, 1)

    def dispatch_indirect(mut self, frame: Int, pipeline: Int, descriptor_set: Int, push: List[UInt32], arguments: GpuBuffer, offset: Int):
        """The group counts come from `arguments` at byte `offset`, written by an
        earlier pass: an `indirect_barrier` must stand between them."""
        self._auto_flush_barriers(frame)
        self.rewind()
        var commands = self.command_buffers[frame]
        var sets = self.scratch(8)
        put64(sets, descriptor_set)
        _ = call3(self.fn_bind_pipeline, commands, BIND_POINT_COMPUTE, self.pipelines[pipeline])
        _ = call8(self.fn_bind_descriptor_sets, commands, BIND_POINT_COMPUTE, self.pipeline_layout, 0, 1, sets, 0, 0)
        _ = call6(self.fn_push_constants, commands, self.pipeline_layout, Int(STAGE_COMPUTE_SHADER), 0, len(push) * 4, Int(push.unsafe_ptr()))
        _ = call3(self.fn_dispatch_indirect, commands, arguments.vk_buffer, offset)

    def indirect_barrier(mut self, frame: Int):
        """A pass's writes reach the next pass and the indirect dispatches' counts."""
        self.barrier(frame, PIPELINE_COMPUTE, ACCESS_SHADER_WRITE, PIPELINE_COMPUTE | PIPELINE_DRAW_INDIRECT, ACCESS_SHADER_READ | ACCESS_SHADER_WRITE | ACCESS_INDIRECT_READ)

    def reset_queries(mut self, frame: Int, first: Int, count: Int):
        _ = call4(self.fn_reset_query_pool, self.command_buffers[frame], self.query_pool, first, count)

    def write_timestamp(mut self, frame: Int, query: Int, stage: Int = PIPELINE_BOTTOM):
        _ = call4(self.fn_write_timestamp, self.command_buffers[frame], stage, self.query_pool, query)

    def read_queries(mut self, first: Int, count: Int, target: Int) -> Bool:
        """Copy finished timestamps as 64-bit values. Unfinished ones stay as they were."""
        return call8(self.fn_get_query_results, self.device, self.query_pool, first, count, count * 8, target, 8, QUERY_RESULT_64) == SUCCESS

    def read_clock(mut self) -> UInt64:
        """The counter that timestamps read, now. 0 on failure."""
        if self.fn_calibrate == 0:
            return 0
        self.rewind()
        var info = self.scratch(24)
        put32(info, TYPE_CALIBRATED_TIMESTAMP_INFO)
        put32(info + 16, TIME_DOMAIN_DEVICE)
        var value = self.scratch(8)
        var deviation = self.scratch(8)
        if call5(self.fn_calibrate, self.device, 1, info, value, deviation) != SUCCESS:
            return 0
        return UInt64(get64(value))

    def submit(mut self, frame: Int) -> UInt64:
        """End the frame's commands and queue them. Returns the fence, 0 on failure (check
        `is_device_lost()` to tell a lost device from an ordinary error)."""
        if self.pending_transfer_wait_value != 0 and self.has_transfer_queue():
            var tw = self.pending_transfer_wait_value
            self.pending_transfer_wait_value = 0
            return self.submit_with_wait(
                frame, self.transfer_timeline, tw, PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER | PIPELINE_TRANSFER
            )
        if self._submit_blocked():
            return 0
        if self.barrier_batch.total_count() > 0:
            _ = self.flush_barrier_batch(frame)
        if not self.check(call1(self.fn_end_commands, self.command_buffers[frame]), "vkEndCommandBuffer"):
            return 0
        var value = self.next_signal
        if self.has_sync2 and self.fn_queue_submit2 != 0:
            var ws = List[VkSubmit2SemaphoreDesc]()
            var ss = List[VkSubmit2SemaphoreDesc]()
            ss.append(
                VkSubmit2SemaphoreDesc(
                    self.timeline, value, PIPELINE_ALL_COMMANDS, 0
                )
            )
            if not self._queue_submit2_impl(self.queue, self.command_buffers[frame], ws, ss, "vkQueueSubmit2"):
                return 0
            self.next_signal += 1
            return value
        self.rewind()
        var commands = self.scratch(8)
        put64(commands, self.command_buffers[frame])
        var semaphores = self.scratch(8)
        put64(semaphores, self.timeline)
        var values = self.scratch(8)
        put64(values, Int(value))
        var timeline = self.scratch(48)
        put32(timeline, TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO)
        put32(timeline + 32, 1)
        put64(timeline + 40, values)
        var info = self.scratch(72)
        put32(info, TYPE_SUBMIT_INFO)
        put64(info + 8, timeline)
        put32(info + 40, 1)
        put64(info + 48, commands)
        put32(info + 56, 1)
        put64(info + 64, semaphores)
        if not self.check(call4(self.fn_queue_submit, self.queue, 1, info, 0), "vkQueueSubmit"):
            return 0
        self.next_signal += 1
        return value

    def wait(mut self, fence: UInt64) -> Bool:
        if self.robust.device_lost:
            return self.fail("the Vulkan device is lost; wait refused")
        self.rewind()
        var semaphores = self.scratch(8)
        put64(semaphores, self.timeline)
        var values = self.scratch(8)
        put64(values, Int(fence))
        var info = self.scratch(40)
        put32(info, TYPE_SEMAPHORE_WAIT_INFO)
        put32(info + 20, 1)
        put64(info + 24, semaphores)
        put64(info + 32, values)
        # Software Vulkan can JIT an entire pipeline on the first submission.
        # Keep this wait bounded even when the driver's shader cache is cold.
        var timeout_ns: Int = 30_000_000_000 if self.device_type == DEVICE_TYPE_CPU else WAIT_TIMEOUT_NS
        var result = call3(self.fn_wait_semaphores, self.device, info, timeout_ns)
        if result == TIMEOUT:
            return self.fail("fence wait timed out")
        return self.check(result, "vkWaitSemaphores")

    # Presentation through VK_KHR_wayland_surface.

    def create_binary_semaphore(mut self) -> Int:
        var saved = self.mark()
        var info = self.scratch(24)
        put32(info, TYPE_SEMAPHORE_CREATE_INFO)
        var slot = self.scratch(8)
        var ok = call4(self.device_call("vkCreateSemaphore"), self.device, info, 0, slot) == SUCCESS
        var sem = get64(slot) if ok else 0
        self.reset_to(saved)
        return sem

    def create_surface(mut self, display: Int, wayland_surface: Int, frames: Int) -> Bool:
        """Make a Vulkan surface of this libwayland surface, and check we can present to it."""
        if not self.has_wayland_surface or not self.has_swapchain:
            return self.fail("this driver has no Wayland swapchain")
        self.rewind()
        var info = self.scratch(40)
        put32(info, TYPE_WAYLAND_SURFACE_CREATE_INFO)
        put64(info + 24, display)
        put64(info + 32, wayland_surface)
        var slot = self.scratch(8)
        if not self.check(call4(self.instance_call("vkCreateWaylandSurfaceKHR"), self.instance, info, 0, slot), "vkCreateWaylandSurfaceKHR"):
            return False
        self.surface = get64(slot)
        self.robust.surface_kind = VK_SURFACE_WAYLAND
        self.robust.surf_a = display
        self.robust.surf_b = wayland_surface
        var supported = self.scratch(8)
        if not self.check(call4(self.instance_call("vkGetPhysicalDeviceSurfaceSupportKHR"), self.physical, Int(self.family), self.surface, supported), "vkGetPhysicalDeviceSurfaceSupportKHR"):
            return False
        if get32(supported) == 0:
            return self.fail("this queue cannot present to the window")
        self.rewind()
        for _ in range(frames):
            self.acquire_semaphores.append(self.create_binary_semaphore())
        return True

    def create_xcb_surface(mut self, connection: Int, window: Int, frames: Int = 2) -> Bool:
        """Make a Vulkan surface of this X11 XCB connection/window, and check we can present to it."""
        if not self.has_xcb_surface or not self.has_swapchain:
            return self.fail("this driver has no XCB swapchain")
        self.rewind()
        var info = self.scratch(40)
        put32(info, TYPE_XCB_SURFACE_CREATE_INFO)
        put64(info + 8, 0)
        put32(info + 16, 0)
        put64(info + 24, connection)
        put64(info + 32, window)
        var slot = self.scratch(8)
        if not self.check(call4(self.instance_call("vkCreateXcbSurfaceKHR"), self.instance, info, 0, slot), "vkCreateXcbSurfaceKHR"):
            return False
        self.surface = get64(slot)
        self.robust.surface_kind = VK_SURFACE_XCB
        self.robust.surf_a = connection
        self.robust.surf_b = window
        var supported = self.scratch(8)
        if not self.check(call4(self.instance_call("vkGetPhysicalDeviceSurfaceSupportKHR"), self.physical, Int(self.family), self.surface, supported), "vkGetPhysicalDeviceSurfaceSupportKHR"):
            return False
        if get32(supported) == 0:
            return self.fail("this queue cannot present to the X11 window")
        self.rewind()
        for _ in range(frames):
            self.acquire_semaphores.append(self.create_binary_semaphore())
        return True

    def create_win32_surface(mut self, hwnd: UInt64, hinstance: UInt64, frames: Int = 2) -> Bool:
        """Create a Vulkan surface for a Win32 HWND (`VK_KHR_win32_surface`, dynamically resolved)."""
        if not self.has_win32_surface or not self.has_swapchain:
            return self.fail("VK_KHR_win32_surface not available")
        if hwnd == 0:
            return self.fail("invalid Win32 hwnd")
        self.rewind()
        var info = self.scratch(40)
        put32(info, TYPE_WIN32_SURFACE_CREATE_INFO)
        put64(info + 8, 0)
        put32(info + 16, 0)
        put64(info + 24, Int(hinstance))
        put64(info + 32, Int(hwnd))
        var slot = self.scratch(8)
        var fn_create = self.instance_call("vkCreateWin32SurfaceKHR")
        if fn_create == 0:
            return self.fail("vkCreateWin32SurfaceKHR not found")
        if not self.check(call4(fn_create, self.instance, info, 0, slot), "vkCreateWin32SurfaceKHR"):
            return False
        self.surface = get64(slot)
        var supported = self.scratch(8)
        if not self.check(call4(self.instance_call("vkGetPhysicalDeviceSurfaceSupportKHR"), self.physical, Int(self.family), self.surface, supported), "vkGetPhysicalDeviceSurfaceSupportKHR"):
            return False
        if get32(supported) == 0:
            return self.fail("this queue cannot present to the Win32 window")
        self.rewind()
        for _ in range(frames):
            self.acquire_semaphores.append(self.create_binary_semaphore())
        return True

    def create_macos_surface(mut self, metal_layer: UInt64, frames: Int = 2) -> Bool:
        """Create a Vulkan surface for a macOS CAMetalLayer (`VK_EXT_metal_surface`, dynamically resolved)."""
        if not self.has_metal_surface or not self.has_swapchain:
            return self.fail("VK_EXT_metal_surface not available")
        if metal_layer == 0:
            return self.fail("invalid CAMetalLayer pointer")
        self.rewind()
        var info = self.scratch(32)
        put32(info, TYPE_METAL_SURFACE_CREATE_INFO)
        put64(info + 8, 0)
        put32(info + 16, 0)
        put64(info + 24, Int(metal_layer))
        var slot = self.scratch(8)
        var fn_create = self.instance_call("vkCreateMetalSurfaceEXT")
        if fn_create == 0:
            return self.fail("vkCreateMetalSurfaceEXT not found")
        if not self.check(call4(fn_create, self.instance, info, 0, slot), "vkCreateMetalSurfaceEXT"):
            return False
        self.surface = get64(slot)
        var supported = self.scratch(8)
        if not self.check(call4(self.instance_call("vkGetPhysicalDeviceSurfaceSupportKHR"), self.physical, Int(self.family), self.surface, supported), "vkGetPhysicalDeviceSurfaceSupportKHR"):
            return False
        if get32(supported) == 0:
            return self.fail("this queue cannot present to the Metal layer")
        self.rewind()
        for _ in range(frames):
            self.acquire_semaphores.append(self.create_binary_semaphore())
        return True

    def create_drm_display_surface(mut self, drm_fd: Int, connector: Int, width: Int, height: Int, refresh_mhz: Int, frames: Int = 2, exact_size: Bool = False) -> Bool:
        """Present straight to a KMS connector, no compositor: take the display through our
        DRM master fd (VK_EXT_acquire_drm_display), match the KMS mode, pick a plane that can
        show it, and make a display-plane surface. The swapchain is then the usual one.
        With `exact_size`, fail instead of taking another size when the display has no
        width x height mode (the swapchain must match a renderer that cannot scale)."""
        if not self.has_display_surface or not self.has_swapchain:
            return self.fail("this driver cannot present to a display directly (VK_KHR_display / VK_EXT_acquire_drm_display)")
        self.robust.surface_kind = VK_SURFACE_DRM
        self.robust.surf_a = drm_fd
        self.robust.surf_b = connector
        self.robust.surf_refresh_mhz = refresh_mhz
        self.robust.surf_exact = exact_size
        self.rewind()
        var slot = self.scratch(8)
        if not self.check(call4(self.instance_call("vkGetDrmDisplayEXT"), self.physical, drm_fd, connector, slot), "vkGetDrmDisplayEXT (is this the GPU behind the DRM card?)"):
            return False
        var display = get64(slot)
        if not self.check(call3(self.instance_call("vkAcquireDrmDisplayEXT"), self.physical, drm_fd, display), "vkAcquireDrmDisplayEXT (needs DRM master)"):
            return False
        self.display = display
        # The display's modes.
        self.rewind()
        var count_slot = self.scratch(8)
        var list_modes = self.instance_call("vkGetDisplayModePropertiesKHR")
        _ = call4(list_modes, self.physical, display, count_slot, 0)
        var mode_count = Int(get32(count_slot))
        var modes = self.scratch(max(1, mode_count) * DISPLAY_MODE_PROPERTIES_BYTES)
        if not self.check(call4(list_modes, self.physical, display, count_slot, modes), "vkGetDisplayModePropertiesKHR"):
            return False
        mode_count = Int(get32(count_slot))
        var widths = List[Int]()
        var heights = List[Int]()
        var rates = List[Int]()
        for index in range(mode_count):
            widths.append(Int(get32(modes + index * DISPLAY_MODE_PROPERTIES_BYTES + 8)))
            heights.append(Int(get32(modes + index * DISPLAY_MODE_PROPERTIES_BYTES + 12)))
            rates.append(Int(get32(modes + index * DISPLAY_MODE_PROPERTIES_BYTES + 16)))
        var chosen = choose_display_mode(widths, heights, rates, width, height, refresh_mhz)
        if chosen < 0:
            return self.fail("the display offers no modes")
        if exact_size and (widths[chosen] != width or heights[chosen] != height):
            return self.fail("the display has no " + String(width) + "x" + String(height) + " mode")
        var mode = get64(modes + chosen * DISPLAY_MODE_PROPERTIES_BYTES)
        var mode_w = widths[chosen]
        var mode_h = heights[chosen]
        # A plane that can show this display: unused or already on it.
        var list_planes = self.instance_call("vkGetPhysicalDeviceDisplayPlanePropertiesKHR")
        _ = call3(list_planes, self.physical, count_slot, 0)
        var plane_count = Int(get32(count_slot))
        var planes = self.scratch(max(1, plane_count) * DISPLAY_PLANE_PROPERTIES_BYTES)
        if not self.check(call3(list_planes, self.physical, count_slot, planes), "vkGetPhysicalDeviceDisplayPlanePropertiesKHR"):
            return False
        var supported_list = self.instance_call("vkGetDisplayPlaneSupportedDisplaysKHR")
        var plane = -1
        var stack = 0
        for index in range(Int(get32(count_slot))):
            var current = get64(planes + index * DISPLAY_PLANE_PROPERTIES_BYTES)
            if current != 0 and current != display:
                continue
            var display_count = self.scratch(8)
            _ = call4(supported_list, self.physical, index, display_count, 0)
            var displays = self.scratch(max(1, Int(get32(display_count))) * 8)
            _ = call4(supported_list, self.physical, index, display_count, displays)
            for d in range(Int(get32(display_count))):
                if get64(displays + d * 8) == display:
                    plane = index
                    stack = Int(get32(planes + index * DISPLAY_PLANE_PROPERTIES_BYTES + 8))
                    break
            if plane >= 0:
                break
        if plane < 0:
            return self.fail("no display plane can show this connector")
        var capabilities = self.scratch(80)
        _ = call4(self.instance_call("vkGetDisplayPlaneCapabilitiesKHR"), self.physical, mode, plane, capabilities)
        var alphas = get32(capabilities)
        var info = self.scratch(64)
        put32(info, TYPE_DISPLAY_SURFACE_CREATE_INFO)
        put64(info + 24, mode)
        put32(info + 32, UInt32(plane))
        put32(info + 36, UInt32(stack))
        put32(info + 40, SURFACE_TRANSFORM_IDENTITY)
        put_float(info + 44, 1.0)
        put32(info + 48, DISPLAY_ALPHA_OPAQUE if (alphas & DISPLAY_ALPHA_OPAQUE) != 0 or alphas == 0 else (alphas & (~alphas + 1)))
        put32(info + 52, UInt32(mode_w))
        put32(info + 56, UInt32(mode_h))
        var surface_slot = self.scratch(8)
        if not self.check(call4(self.instance_call("vkCreateDisplayPlaneSurfaceKHR"), self.instance, info, 0, surface_slot), "vkCreateDisplayPlaneSurfaceKHR"):
            return False
        self.surface = get64(surface_slot)
        var supported = self.scratch(8)
        if not self.check(call4(self.instance_call("vkGetPhysicalDeviceSurfaceSupportKHR"), self.physical, Int(self.family), self.surface, supported), "vkGetPhysicalDeviceSurfaceSupportKHR"):
            return False
        if get32(supported) == 0:
            return self.fail("this queue cannot present to the display")
        self.rewind()
        for _ in range(frames):
            self.acquire_semaphores.append(self.create_binary_semaphore())
        return True

    def release_display(mut self):
        """Hand the KMS connector back (VK_EXT_direct_mode_display)."""
        if self.display != 0 and self.instance != 0:
            self.rewind()
            _ = call2(self.instance_call("vkReleaseDisplayEXT"), self.physical, self.display)
        self.display = 0

    def attach_surface(
        mut self,
        wl_display: Int = 0,
        wl_surface: Int = 0,
        xcb_conn: Int = 0,
        xcb_win: Int = 0,
        width: Int = 0,
        height: Int = 0,
        prefer_mailbox: Bool = True,
        prefer_hdr10: Bool = False,
        drm_fd: Int = -1,
        drm_connector: Int = 0,
        drm_refresh_mhz: Int = 60000,
        drm_exact_size: Bool = False,
    ) -> SwapchainHandle:
        """Attaches a Wayland, XCB or KMS display surface and creates swapchain with FIFO/MAILBOX/HDR10.
        For KMS pass the window's DRM fd and connector (`KmsWindow.drm_fd`, `.connector_id`),
        its mode size as width/height, and `drm_refresh_mhz`."""
        if wl_display != 0 and wl_surface != 0:
            if not self.create_surface(wl_display, wl_surface, 2):
                return SwapchainHandle()
        elif xcb_conn != 0 and xcb_win != 0:
            if not self.create_xcb_surface(xcb_conn, xcb_win, 2):
                return SwapchainHandle()
        elif drm_fd >= 0 and drm_connector != 0:
            if not self.create_drm_display_surface(drm_fd, drm_connector, width, height, drm_refresh_mhz, 2, drm_exact_size):
                self.release_display()
                return SwapchainHandle()
        else:
            return SwapchainHandle()

        var sw = width if width > 0 else 1280
        var sh = height if height > 0 else 720
        if not self.create_swapchain(sw, sh, prefer_mailbox=prefer_mailbox, prefer_hdr10=prefer_hdr10):
            return SwapchainHandle()

        return SwapchainHandle(
            self.surface,
            self.swapchain,
            self.swapchain_width,
            self.swapchain_height,
            self.swapchain_format,
            self.swapchain_color_space,
            self.swapchain_present_mode,
            len(self.images),
            self.is_hdr,
        )

    def attach_win32_surface(
        mut self,
        hwnd: UInt64,
        hinstance: UInt64 = 0,
        width: Int = 1280,
        height: Int = 720,
        prefer_mailbox: Bool = True,
        prefer_hdr10: Bool = False,
    ) -> SwapchainHandle:
        """Attaches a Win32 HWND surface and initializes a Vulkan swapchain (`VK_KHR_win32_surface`)."""
        if not self.create_win32_surface(hwnd, hinstance, 2):
            return SwapchainHandle()
        var sw = width if width > 0 else 1280
        var sh = height if height > 0 else 720
        if not self.create_swapchain(sw, sh, prefer_mailbox=prefer_mailbox, prefer_hdr10=prefer_hdr10):
            return SwapchainHandle()
        return SwapchainHandle(
            self.surface,
            self.swapchain,
            self.swapchain_width,
            self.swapchain_height,
            self.swapchain_format,
            self.swapchain_color_space,
            self.swapchain_present_mode,
            len(self.images),
            self.is_hdr,
        )

    def attach_macos_surface(
        mut self,
        metal_layer: UInt64,
        width: Int = 1280,
        height: Int = 720,
        prefer_mailbox: Bool = True,
        prefer_hdr10: Bool = False,
    ) -> SwapchainHandle:
        """Attaches a macOS CAMetalLayer surface and initializes a Vulkan swapchain (`VK_EXT_metal_surface`)."""
        if not self.create_macos_surface(metal_layer, 2):
            return SwapchainHandle()
        var sw = width if width > 0 else 1280
        var sh = height if height > 0 else 720
        if not self.create_swapchain(sw, sh, prefer_mailbox=prefer_mailbox, prefer_hdr10=prefer_hdr10):
            return SwapchainHandle()
        return SwapchainHandle(
            self.surface,
            self.swapchain,
            self.swapchain_width,
            self.swapchain_height,
            self.swapchain_format,
            self.swapchain_color_space,
            self.swapchain_present_mode,
            len(self.images),
            self.is_hdr,
        )

    def create_image_view(mut self, img: Int, format: UInt32, aspect: UInt32 = ASPECT_COLOR) -> Int:
        var saved = self.mark()
        var view_info = self.scratch(80)
        put32(view_info, TYPE_IMAGE_VIEW_CREATE_INFO)
        put64(view_info + 24, img)
        put32(view_info + 32, IMAGE_VIEW_TYPE_2D)
        put32(view_info + 36, format)
        put32(view_info + 56, aspect)
        put32(view_info + 60, 0)
        put32(view_info + 64, 1)
        put32(view_info + 68, 0)
        put32(view_info + 72, 1)
        var slot = self.scratch(8)
        var res = call4(self.device_call("vkCreateImageView"), self.device, view_info, 0, slot)
        var view = get64(slot)
        self.reset_to(saved)
        if not self.check(res, "vkCreateImageView"):
            return 0
        return view

    def destroy_image_view(mut self, view: Int):
        if view != 0:
            _ = call3(self.device_call("vkDestroyImageView"), self.device, view, 0)

    def create_swapchain(
        mut self,
        width: Int,
        height: Int,
        prefer_mailbox: Bool = True,
        prefer_hdr10: Bool = False,
        old_swapchain: UInt64 = 0,
        prefer_immediate: Bool = False,
    ) -> Bool:
        """Creates swapchain supporting FIFO/MAILBOX/IMMEDIATE and SDR/HDR10 PQ/Extended Linear sRGB."""
        self.robust.prefer_mailbox = prefer_mailbox
        self.robust.prefer_hdr10 = prefer_hdr10
        self.robust.prefer_immediate = prefer_immediate
        self.robust.surf_width = width
        self.robust.surf_height = height
        self.rewind()
        var capabilities = self.scratch(52)
        if not self.check(call3(self.instance_call("vkGetPhysicalDeviceSurfaceCapabilitiesKHR"), self.physical, self.surface, capabilities), "vkGetPhysicalDeviceSurfaceCapabilitiesKHR"):
            return False
        var min_img_count = get32(capabilities)
        var max_img_count = get32(capabilities + 4)
        var cur_w = get32(capabilities + 8)
        var cur_h = get32(capabilities + 12)
        var min_w = get32(capabilities + 16)
        var min_h = get32(capabilities + 20)
        var max_w = get32(capabilities + 24)
        var max_h = get32(capabilities + 28)
        var current_transform = get32(capabilities + 40)
        var supported_composite_alpha = get32(capabilities + 44)
        var sup_usages = get32(capabilities + 48)
        if (sup_usages & IMAGE_USAGE_TRANSFER_TARGET) == 0:
            return self.fail("swapchain images cannot be copied to")
        var list_formats = self.instance_call("vkGetPhysicalDeviceSurfaceFormatsKHR")
        var count_slot = self.scratch(8)
        _ = call4(list_formats, self.physical, self.surface, count_slot, 0)
        var count = Int(get32(count_slot))
        var formats = self.scratch(max(count, 1) * 8)
        _ = call4(list_formats, self.physical, self.surface, count_slot, formats)

        var chosen_format = FORMAT_B8G8R8A8_UNORM
        var chosen_color_space = COLOR_SPACE_SRGB_NONLINEAR
        var is_hdr = False

        if prefer_hdr10:
            for index in range(count):
                var fmt = get32(formats + index * 8)
                var cs = get32(formats + index * 8 + 4)
                if fmt == FORMAT_A2B10G10R10_UNORM_PACK32 and cs == COLOR_SPACE_HDR10_ST2084:
                    chosen_format = fmt
                    chosen_color_space = cs
                    is_hdr = True
                    break
            if not is_hdr:
                for index in range(count):
                    var fmt = get32(formats + index * 8)
                    var cs = get32(formats + index * 8 + 4)
                    if fmt == FORMAT_R16G16B16A16_SFLOAT and cs == COLOR_SPACE_EXTENDED_SRGB_LINEAR:
                        chosen_format = fmt
                        chosen_color_space = cs
                        is_hdr = True
                        break

        if not is_hdr:
            var found_sdr = False
            for index in range(count):
                var fmt = get32(formats + index * 8)
                var cs = get32(formats + index * 8 + 4)
                if (fmt == FORMAT_B8G8R8A8_UNORM or fmt == FORMAT_B8G8R8A8_SRGB or fmt == FORMAT_R8G8B8A8_UNORM) and cs == COLOR_SPACE_SRGB_NONLINEAR:
                    chosen_format = fmt
                    chosen_color_space = cs
                    found_sdr = True
                    break
            if not found_sdr and count > 0:
                chosen_format = get32(formats)
                chosen_color_space = get32(formats + 4)

        self.swapchain_format = chosen_format
        self.swapchain_color_space = chosen_color_space
        self.is_hdr = is_hdr

        var list_modes = self.instance_call("vkGetPhysicalDeviceSurfacePresentModesKHR")
        _ = call4(list_modes, self.physical, self.surface, count_slot, 0)
        var mode_count = Int(get32(count_slot))
        var modes = self.scratch(max(mode_count, 1) * 4)
        _ = call4(list_modes, self.physical, self.surface, count_slot, modes)

        var has_mailbox = False
        var has_immediate = False
        for index in range(mode_count):
            var pm = get32(modes + index * 4)
            if pm == PRESENT_MAILBOX:
                has_mailbox = True
            elif pm == PRESENT_IMMEDIATE:
                has_immediate = True

        var chosen_present_mode = PRESENT_FIFO
        if prefer_immediate and has_immediate:
            chosen_present_mode = PRESENT_IMMEDIATE
        elif prefer_mailbox and has_mailbox:
            chosen_present_mode = PRESENT_MAILBOX
        self.swapchain_present_mode = chosen_present_mode

        var minimum = min_img_count
        var maximum = max_img_count
        var wanted = max(minimum, UInt32(3) if chosen_present_mode == PRESENT_MAILBOX else UInt32(2))
        var eff_images = min(wanted, maximum) if maximum != 0 else wanted

        var final_w = UInt32(max(0, width))
        var final_h = UInt32(max(0, height))
        if cur_w != 0xFFFFFFFF and cur_h != 0xFFFFFFFF:
            final_w = cur_w
            final_h = cur_h
        else:
            # The surface takes any size within [minImageExtent, maxImageExtent].
            final_w = max(final_w, min_w)
            final_h = max(final_h, min_h)
            if max_w > 0:
                final_w = min(final_w, max_w)
            if max_h > 0:
                final_h = min(final_h, max_h)
        if final_w == 0 or final_h == 0:
            # Minimized (a zero current extent): a swapchain cannot be made. Keep the old one; the next
            # resize or OUT_OF_DATE once the window is visible again recreates it.
            return self.fail("surface extent is zero (window minimized); swapchain kept")

        var usage_flags = IMAGE_USAGE_TRANSFER_TARGET | (sup_usages & IMAGE_USAGE_COLOR_ATTACHMENT)
        if (sup_usages & IMAGE_USAGE_STORAGE) != 0:
            usage_flags |= IMAGE_USAGE_STORAGE
        self.swapchain_usage_flags = usage_flags
        self.swapchain_has_color_attachment = (usage_flags & IMAGE_USAGE_COLOR_ATTACHMENT) != 0
        self.swapchain_has_storage = (usage_flags & IMAGE_USAGE_STORAGE) != 0 and (
            (self.get_format_optimal_features(chosen_format) & FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0
        )

        var prev_sc = Int(old_swapchain) if old_swapchain != 0 else self.swapchain
        var info = self.scratch(104)
        put32(info, TYPE_SWAPCHAIN_CREATE_INFO)
        put64(info + 24, self.surface)
        put32(info + 32, eff_images)
        put32(info + 36, chosen_format)
        put32(info + 40, chosen_color_space)
        put32(info + 44, final_w)
        put32(info + 48, final_h)
        put32(info + 52, 1)
        put32(info + 56, usage_flags)
        put32(info + 80, current_transform)
        var composite_alpha = (
            COMPOSITE_OPAQUE
            if (supported_composite_alpha & COMPOSITE_OPAQUE) != 0
            else (supported_composite_alpha & (~supported_composite_alpha + 1))
        )
        if composite_alpha == 0:
            composite_alpha = COMPOSITE_OPAQUE
        put32(info + 84, composite_alpha)
        put32(info + 88, chosen_present_mode)
        put32(info + 92, 1)
        put64(info + 96, prev_sc)
        var slot = self.scratch(8)
        if not self.check(call4(self.device_call("vkCreateSwapchainKHR"), self.device, info, 0, slot), "vkCreateSwapchainKHR"):
            return False
        var replaced = self.swapchain
        self.swapchain = get64(slot)
        self.swapchain_out_of_date = False
        if len(self.image_views) > 0:
            for v_idx in range(len(self.image_views)):
                self.destroy_image_view(self.image_views[v_idx])
            self.image_views.clear()
        if prev_sc != 0 and prev_sc != self.swapchain:
            _ = call3(self.device_call("vkDestroySwapchainKHR"), self.device, prev_sc, 0)
        if replaced != 0 and replaced != prev_sc and replaced != self.swapchain:
            _ = call3(self.device_call("vkDestroySwapchainKHR"), self.device, replaced, 0)
        self.swapchain_width = Int(final_w)
        self.swapchain_height = Int(final_h)
        var list_images = self.device_call("vkGetSwapchainImagesKHR")
        var img_count_slot = self.scratch(8)
        _ = call4(list_images, self.device, self.swapchain, img_count_slot, 0)
        var image_count = Int(get32(img_count_slot))
        var images = self.scratch(max(1, image_count) * 8)
        if not self.check(call4(list_images, self.device, self.swapchain, img_count_slot, images), "vkGetSwapchainImagesKHR"):
            return False
        self.images.clear()
        self.swapchain_image_layouts.clear()
        for index in range(image_count):
            self.images.append(get64(images + index * 8))
            self.swapchain_image_layouts.append(LAYOUT_UNDEFINED)
        while len(self.finished_semaphores) < image_count:
            self.finished_semaphores.append(self.create_binary_semaphore())
        for index in range(image_count):
            var view = self.create_image_view(self.images[index], chosen_format, ASPECT_COLOR)
            self.image_views.append(view)
        return True

    def get_format_optimal_features(mut self, format: UInt32) -> UInt32:
        if self.physical == 0 or self.instance == 0:
            return 0
        var saved = self.mark()
        var props = self.scratch(16)
        _ = call3(self.instance_call("vkGetPhysicalDeviceFormatProperties"), self.physical, Int(format), props)
        var features = get32(props + 4)  # optimalTilingFeatures
        self.reset_to(saved)
        return features

    def transition_swapchain_image(
        mut self,
        frame: Int,
        image: Int,
        new_layout: UInt32,
        src_stage: Int,
        src_access: UInt32,
        dst_stage: Int,
        dst_access: UInt32,
    ):
        if image < 0 or image >= len(self.images):
            return
        var old_layout = self.swapchain_image_layouts[image] if image < len(self.swapchain_image_layouts) else LAYOUT_UNDEFINED
        self.image_barrier(frame, image, old_layout, new_layout, src_stage, src_access, dst_stage, dst_access)
        if image < len(self.swapchain_image_layouts):
            self.swapchain_image_layouts[image] = new_layout

    def acquire_image(mut self, frame: Int) -> Int:
        """The next image to fill, or NO_IMAGE to skip presenting this frame. A lost device or surface
        latches `robust.device_lost` / `robust.surface_lost` for the owner to recover from."""
        if self.robust.device_lost or self.swapchain == 0:
            self.skipped += 1
            return NO_IMAGE
        self.rewind()
        var slot = self.scratch(8)
        var result = call6(self.device_call("vkAcquireNextImageKHR"), self.device, self.swapchain, ACQUIRE_TIMEOUT_NS, self.acquire_semaphores[frame], 0, slot)
        if result == SUCCESS:
            return Int(get32(slot))
        if result == SUBOPTIMAL:
            self.swapchain_out_of_date = True
            return Int(get32(slot))
        self.skipped += 1
        if result == ERROR_OUT_OF_DATE:
            self.swapchain_out_of_date = True
            self.wait_idle()
            if not self.robust.device_lost:
                # Same present mode and HDR choice as before, replacing (not leaking) the old swapchain.
                _ = self.create_swapchain(
                    self.swapchain_width,
                    self.swapchain_height,
                    prefer_mailbox=self.robust.prefer_mailbox,
                    prefer_hdr10=self.robust.prefer_hdr10,
                    old_swapchain=UInt64(self.swapchain),
                    prefer_immediate=self.robust.prefer_immediate,
                )
        elif result != TIMEOUT and result != NOT_READY:
            _ = self.robust.note_result(result, "vkAcquireNextImageKHR")
            self.error = "vkAcquireNextImageKHR returned " + String(result)
        return NO_IMAGE

    def image_barrier(mut self, frame: Int, image: Int, old_layout: UInt32, new_layout: UInt32, source_stage: Int, source_access: UInt32, target_stage: Int, target_access: UInt32):
        self.rewind()
        var barrier = self.scratch(72)
        put32(barrier, TYPE_IMAGE_MEMORY_BARRIER)
        put32(barrier + 16, source_access)
        put32(barrier + 20, target_access)
        put32(barrier + 24, old_layout)
        put32(barrier + 28, new_layout)
        put32(barrier + 32, 0xFFFFFFFF)
        put32(barrier + 36, 0xFFFFFFFF)
        put64(barrier + 40, self.images[image])
        put32(barrier + 48, ASPECT_COLOR)
        put32(barrier + 56, 1)
        put32(barrier + 64, 1)
        _ = call10(self.fn_pipeline_barrier, self.command_buffers[frame], source_stage, target_stage, 0, 0, 0, 0, 0, 1, barrier)

    def copy_to_image(
        mut self,
        frame: Int,
        source: GpuBuffer,
        row_pixels: Int,
        image: Int,
        buffer_offset: UInt64 = 0,
        copy_width: Int = 0,
        copy_height: Int = 0,
    ):
        """The finished frame, into the swapchain image, ready to present."""
        var cw = min(copy_width, self.swapchain_width) if copy_width > 0 else self.swapchain_width
        var ch = min(copy_height, self.swapchain_height) if copy_height > 0 else self.swapchain_height
        cw = max(1, min(cw, row_pixels)) if row_pixels > 0 else max(1, cw)
        ch = max(1, ch)
        var bpp = swapchain_format_bytes_per_pixel(self.swapchain_format)
        var stride_px = max(cw, row_pixels)
        var needed_bytes = Int(buffer_offset) + ((ch - 1) * stride_px + cw) * bpp
        if source.vk_buffer == 0 or source.size < needed_bytes:
            self.error = "copy_to_image source buffer byte size is smaller than target swapchain format stride"
            return
        self.barrier(frame, PIPELINE_COMPUTE, ACCESS_SHADER_WRITE, PIPELINE_TRANSFER, ACCESS_TRANSFER_READ)
        self.image_barrier(frame, image, LAYOUT_UNDEFINED, LAYOUT_TRANSFER_TARGET, PIPELINE_TOP, 0, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE)
        self.rewind()
        var region = self.scratch(56)
        put64(region, Int(buffer_offset))
        put32(region + 8, UInt32(row_pixels))
        put32(region + 16, ASPECT_COLOR)
        put32(region + 28, 1)
        put32(region + 44, UInt32(cw))
        put32(region + 48, UInt32(ch))
        put32(region + 52, 1)
        _ = call6(self.device_call("vkCmdCopyBufferToImage"), self.command_buffers[frame], source.vk_buffer, self.images[image], Int(LAYOUT_TRANSFER_TARGET), 1, region)
        self.image_barrier(frame, image, LAYOUT_TRANSFER_TARGET, LAYOUT_PRESENT, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE, PIPELINE_BOTTOM, 0)
        if image >= 0 and image < len(self.swapchain_image_layouts):
            self.swapchain_image_layouts[image] = LAYOUT_PRESENT

    def submit_cmd_buffers2_and_present(
        mut self,
        frame: Int,
        image: Int,
        cmd_buffers: List[Int],
        wait_stage: Int = PIPELINE_COMPUTE | PIPELINE_COLOR_ATTACHMENT_OUTPUT | PIPELINE_TRANSFER,
        extra_wait_sem: Int = 0,
        extra_wait_val: UInt64 = 0,
        extra_wait_stage: Int = PIPELINE_COMPUTE,
    ) -> UInt64:
        """Unified multi-CB swapchain submission (`submit_cmd_buffers2` + `vkQueuePresentKHR`) supporting
        both Vulkan 1.3 `vkQueueSubmit2` and Vulkan 1.2 legacy `vkQueueSubmit` with `transfer_timeline` (#001/#008)."""
        if self._submit_blocked() or len(cmd_buffers) == 0:
            return 0
        var value = self.next_signal
        var has_extra = extra_wait_sem != 0 and extra_wait_val > 0
        var ws = List[VkSubmit2SemaphoreDesc]()
        ws.append(VkSubmit2SemaphoreDesc(self.acquire_semaphores[frame], UInt64(0), wait_stage, 0))
        if has_extra:
            ws.append(VkSubmit2SemaphoreDesc(extra_wait_sem, extra_wait_val, extra_wait_stage, 0))
        var ss = List[VkSubmit2SemaphoreDesc]()
        var pres_sig_stage = PIPELINE_COLOR_ATTACHMENT_OUTPUT | PIPELINE_TRANSFER | PIPELINE_COMPUTE
        ss.append(VkSubmit2SemaphoreDesc(self.timeline, value, PIPELINE_ALL_COMMANDS, 0))
        ss.append(VkSubmit2SemaphoreDesc(self.finished_semaphores[image], UInt64(0), pres_sig_stage, 0))
        if not self.submit_cmd_buffers2(cmd_buffers, ws, ss, use_side_queue=False):
            return 0
        self.next_signal += 1
        self.rewind()
        var swapchains = self.scratch(8)
        put64(swapchains, self.swapchain)
        var indices = self.scratch(8)
        put32(indices, UInt32(image))
        var present_waits = self.scratch(8)
        put64(present_waits, self.finished_semaphores[image])
        var present = self.scratch(64)
        put32(present, TYPE_PRESENT_INFO)
        put32(present + 16, 1)
        put64(present + 24, present_waits)
        put32(present + 32, 1)
        put64(present + 40, swapchains)
        put64(present + 48, indices)
        if self.capture_display_timing and self.has_display_timing:
            var timing = self.scratch(16)
            # A zero desiredPresentTime leaves the normal presentation schedule intact.
            put32(timing, UInt32(self.presented + 1))
            var times_info = self.scratch(32)
            put32(times_info, TYPE_PRESENT_TIMES_INFO_GOOGLE)
            put32(times_info + 16, 1)
            put64(times_info + 24, timing)
            put64(present + 8, times_info)
        var result = call2(self.device_call("vkQueuePresentKHR"), self.queue, present)
        if result == SUCCESS:
            self.presented += 1
        elif result == SUBOPTIMAL:
            self.presented += 1
            self.swapchain_out_of_date = True
        elif result == ERROR_OUT_OF_DATE:
            self.skipped += 1
            self.swapchain_out_of_date = True
        else:
            _ = self.robust.note_result(result, "vkQueuePresentKHR")
            self.error = "vkQueuePresentKHR returned " + String(result)
        return value

    def submit_and_present(
        mut self,
        frame: Int,
        image: Int,
        wait_stage: Int = PIPELINE_COMPUTE | PIPELINE_COLOR_ATTACHMENT_OUTPUT | PIPELINE_TRANSFER,
        extra_wait_sem: Int = 0,
        extra_wait_val: UInt64 = 0,
        extra_wait_stage: Int = PIPELINE_COMPUTE,
    ) -> UInt64:
        """As `submit`, waiting for the acquired image (and optional timeline wait) and handing it to the compositor."""
        if self._submit_blocked():
            return 0
        self._auto_flush_barriers(frame)
        if not self.check(call1(self.fn_end_commands, self.command_buffers[frame]), "vkEndCommandBuffer"):
            return 0
        var cbs = List[Int](capacity=1)
        cbs.append(self.command_buffers[frame])
        return self.submit_cmd_buffers2_and_present(
            frame,
            image,
            cbs,
            wait_stage=wait_stage,
            extra_wait_sem=extra_wait_sem,
            extra_wait_val=extra_wait_val,
            extra_wait_stage=extra_wait_stage,
        )

    def refresh_cycle_ns(mut self) -> Int:
        """Nominal display refresh cycle, or zero when feedback is unavailable."""
        if not self.has_display_timing or self.swapchain == 0:
            return 0
        self.rewind()
        var duration = self.scratch(8)
        var query = self.device_call("vkGetRefreshCycleDurationGOOGLE")
        if query != 0 and call3(query, self.device, self.swapchain, duration) == SUCCESS:
            return get64(duration)
        return 0

    def collect_present_times(mut self, first_id: Int, mut actual_ns: List[Int]) -> Bool:
        """Drain available presentation-engine reports on the same thread that owns the swapchain."""
        if not self.has_display_timing or not self.capture_display_timing or self.swapchain == 0:
            return False
        self.rewind()
        var query = self.device_call("vkGetPastPresentationTimingGOOGLE")
        if query == 0:
            return False
        var count = self.scratch(8)
        var status = call4(query, self.device, self.swapchain, count, 0)
        if status != SUCCESS:
            return False
        var n = min(256, Int(get32(count)))
        if n == 0:
            return True
        put32(count, UInt32(n))
        # VkPastPresentationTimingGOOGLE is 40 bytes with actualPresentTime at offset 16.
        var reports = self.scratch(n * 40)
        status = call4(query, self.device, self.swapchain, count, reports)
        if status != SUCCESS and status != 5:  # VK_INCOMPLETE leaves more reports for the next poll.
            return False
        for i in range(min(n, Int(get32(count)))):
            var report = reports + 40 * i
            var when = get64(report + 16)
            if Int(get32(report)) >= first_id and when > 0:
                actual_ns.append(when)
        return True

    def close_swapchain(mut self):
        """Before the window goes: the driver holds buffers on its connection."""
        if self.surface == 0:
            return
        self.wait_idle()
        self.rewind()
        if len(self.image_views) > 0:
            for v_idx in range(len(self.image_views)):
                self.destroy_image_view(self.image_views[v_idx])
            self.image_views.clear()
        if self.swapchain != 0:
            _ = call3(self.device_call("vkDestroySwapchainKHR"), self.device, self.swapchain, 0)
            self.swapchain = 0
        self.swapchain_out_of_date = False
        self.rewind()
        var destroy = self.device_call("vkDestroySemaphore")
        for semaphore in self.acquire_semaphores:
            _ = call3(destroy, self.device, semaphore, 0)
        for semaphore in self.finished_semaphores:
            _ = call3(destroy, self.device, semaphore, 0)
        self.acquire_semaphores.clear()
        self.finished_semaphores.clear()
        self.images.clear()
        self.swapchain_image_layouts.clear()
        _ = call3(self.instance_call("vkDestroySurfaceKHR"), self.instance, self.surface, 0)
        self.surface = 0
        self.release_display()

    def validation_errors(self) -> Int:
        return get64(self.messages)

    def validation_warnings(self) -> Int:
        return get64(self.messages + 8)

    def wait_idle(mut self):
        if self.device != 0:
            self.rewind()
            var result = call1(self.device_call("vkDeviceWaitIdle"), self.device)
            if result != SUCCESS:
                _ = self.robust.note_result(result, "vkDeviceWaitIdle")

    def close(mut self):
        """Destroy everything but the buffers, which belong to their owner and must be
        gone by now. The validation layers report anything left over here."""
        if self.instance == 0:
            self._free_host_scratch()
            if self.library != 0:
                _ = dl_close(self.library)
                self.library = 0
                self.proc_instance = 0
                self.proc_device = 0
            return
        self.close_swapchain()
        self.rewind()
        if self.device != 0:
            _ = call1(self.device_call("vkDeviceWaitIdle"), self.device)
            if self.breadcrumb_buf.vk_buffer != 0:
                var b_buf = self.breadcrumb_buf^
                self.breadcrumb_buf = GpuBuffer()
                self.destroy_buffer(b_buf)
            for index in range(len(self.pipelines)):
                _ = call3(self.device_call("vkDestroyPipeline"), self.device, self.pipelines[index], 0)
            self.pipelines.clear()
            if self.pipeline_cache != 0:
                _ = call3(self.device_call("vkDestroyPipelineCache"), self.device, self.pipeline_cache, 0)
                self.pipeline_cache = 0
            self.pso_cache_dirty = False
            self.initial_pso_cache_bytes = 0
            self.rewind()
            if self.descriptor_pool != 0:
                _ = call3(self.device_call("vkDestroyDescriptorPool"), self.device, self.descriptor_pool, 0)
            for pool in self.side_pools:
                _ = call3(self.device_call("vkDestroyDescriptorPool"), self.device, pool, 0)
            self.side_pools.clear()
            if self.pipeline_layout != 0:
                _ = call3(self.device_call("vkDestroyPipelineLayout"), self.device, self.pipeline_layout, 0)
            if self.descriptor_layout != 0:
                _ = call3(self.device_call("vkDestroyDescriptorSetLayout"), self.device, self.descriptor_layout, 0)
            if self.query_pool != 0:
                _ = call3(self.device_call("vkDestroyQueryPool"), self.device, self.query_pool, 0)
            if self.transfer_pool != 0 and self.transfer_pool != self.command_pool and self.transfer_pool != self.side_pool:
                _ = call3(self.device_call("vkDestroyCommandPool"), self.device, self.transfer_pool, 0)
            self.transfer_pool = 0
            if self.transfer_timeline != 0:
                _ = call3(self.device_call("vkDestroySemaphore"), self.device, self.transfer_timeline, 0)
            self.transfer_timeline = 0
            self.pending_transfer_wait_value = 0
            if self.side_pool != 0 and self.side_pool != self.command_pool:
                _ = call3(self.device_call("vkDestroyCommandPool"), self.device, self.side_pool, 0)
            self.side_pool = 0
            if self.side_timeline != 0:
                _ = call3(self.device_call("vkDestroySemaphore"), self.device, self.side_timeline, 0)
            self.side_timeline = 0
            if self.command_pool != 0:
                _ = call3(self.device_call("vkDestroyCommandPool"), self.device, self.command_pool, 0)
            var fn_destroy_pool = self.device_call("vkDestroyCommandPool")
            for wp in self.worker_cmd_pools:
                if wp != 0 and fn_destroy_pool != 0:
                    _ = call3(fn_destroy_pool, self.device, wp, 0)
            self.worker_cmd_pools.clear()
            self.worker_cmd_buffers.clear()
            self.worker_secondary_cmd_buffers.clear()
            self.recorder_pool.clear()
            self.secondary_recorder_pool.clear()
            if self.timeline != 0:
                _ = call3(self.device_call("vkDestroySemaphore"), self.device, self.timeline, 0)
            for h_idx in range(len(self.aliased_heaps)):
                if self.aliased_heaps[h_idx] != 0:
                    _ = call3(self.fn_free_memory, self.device, self.aliased_heaps[h_idx], 0)
            self.aliased_heaps.clear()
            if self.ctrl_ptr != 0:
                _vk_ctrl_ptr(self.ctrl_ptr)[unsafe_offset=0].device_alive = False
            self._destroy_mem_blocks()
            _ = call2(self.device_call("vkDestroyDevice"), self.device, 0)
            self.device = 0
            self.device_call_cache.clear()
            self.device_call_cache_device = 0
            if self.ctrl_ptr != 0:
                ref ctrl = _vk_ctrl_ptr(self.ctrl_ptr)[unsafe_offset=0]
                ctrl.ref_count -= 1
                if ctrl.ref_count <= 0:
                    _vk_ctrl_free_block(self.ctrl_ptr)
                self.ctrl_ptr = 0
        self.rewind()
        if self.messenger != 0:
            _ = call3(self.instance_call("vkDestroyDebugUtilsMessengerEXT"), self.instance, self.messenger, 0)
        _ = call2(self.instance_call("vkDestroyInstance"), self.instance, 0)
        self.instance = 0
        self._free_host_scratch()
        if self.library != 0:
            _ = dl_close(self.library)
            self.library = 0
            self.proc_instance = 0
            self.proc_device = 0

    # ========================================================================
    # Vulkan 1.3 AAA Hardware Graphics, Bindless Images, Sync2 & Ray Tracing
    # ========================================================================

    def create_buffer_bda(
        mut self,
        size: Int,
        extra_usage: UInt32 = 0,
        host_visible: Bool = True,
        cpu_reads: Bool = False,
        concurrent: Bool = False,
    ) -> GpuBuffer:
        """Allocates a buffer with optional `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT` + `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT`."""
        self.rewind()
        var rounded = max(4096, (size + 4095) & ~4095)
        var use_bda = self.has_bda and ((extra_usage & BUFFER_USAGE_DEVICE_ADDRESS) != 0)
        var info = self.scratch(56)
        put32(info, TYPE_BUFFER_CREATE_INFO)
        put64(info + 24, rounded)
        put32(info + 32, BUFFER_USAGE | extra_usage)
        self._populate_queue_sharing(info, 36, 40, 48, concurrent)
        var slot = self.scratch(8)
        if call4(self.fn_create_buffer, self.device, info, 0, slot) != SUCCESS:
            _ = self.fail("vkCreateBuffer (BDA) failed")
            return GpuBuffer()
        var buffer = get64(slot)
        var requirements = self.scratch(24)
        _ = call3(self.fn_get_buffer_requirements, self.device, buffer, requirements)
        var needed = get64(requirements)
        var align = get64(requirements + 8)
        var allowed = get32(requirements + 16)

        var alloc_flags = 0
        if use_bda:
            alloc_flags = self.scratch(24)
            put32(alloc_flags, TYPE_MEMORY_ALLOCATE_FLAGS_INFO)
            put32(alloc_flags + 16, MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT)

        var memory = 0
        var mem_offset = 0
        var cpu_addr = 0
        var blk_idx = -1
        var oa_meta = OA_UNUSED
        var is_vram = False
        var extras = ~(MEMORY_DEVICE_LOCAL | MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT | MEMORY_HOST_CACHED)
        if not host_visible:
            var dev_only = self.memory_type(allowed, MEMORY_DEVICE_LOCAL, extras | MEMORY_HOST_VISIBLE)
            if dev_only < 0:
                dev_only = self.memory_type(allowed, MEMORY_DEVICE_LOCAL, MEMORY_HOST_VISIBLE)
            if dev_only < 0:
                dev_only = self.memory_type(allowed, MEMORY_DEVICE_LOCAL, 0)
            if dev_only >= 0:
                var res = self._suballoc_memory(needed, align, dev_only, False, use_bda, alloc_flags)
                memory = res[0]
                mem_offset = res[1]
                cpu_addr = res[2]
                blk_idx = res[3]
                oa_meta = res[4]
                is_vram = memory != 0
        if memory == 0:
            var host = MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT
            var mt = self.memory_type(allowed, host | (MEMORY_HOST_CACHED if cpu_reads else MEMORY_DEVICE_LOCAL), extras)
            if mt < 0:
                mt = self.memory_type(allowed, host, extras)
            if mt < 0:
                mt = self.memory_type(allowed, host, 0)
            if mt >= 0:
                var res = self._suballoc_memory(needed, align, mt, host_visible, use_bda, alloc_flags)
                memory = res[0]
                mem_offset = res[1]
                cpu_addr = res[2]
                blk_idx = res[3]
                oa_meta = res[4]
                is_vram = self._is_memory_type_device_local(mt)
        if memory == 0:
            _ = call3(self.fn_destroy_buffer, self.device, buffer, 0)
            _ = self.fail("no memory for BDA buffer")
            return GpuBuffer()
        if call4(self.fn_bind_buffer_memory, self.device, buffer, memory, mem_offset) != SUCCESS:
            _ = call3(self.fn_destroy_buffer, self.device, buffer, 0)
            self._subfree_memory(memory, blk_idx, mem_offset, oa_meta)
            return GpuBuffer()
        var out = GpuBuffer(0, rounded, 0, cpu_addr)
        out.vk_buffer = buffer
        out.vk_memory = memory
        out.vk_memory_offset = mem_offset
        out.vk_suballoc_block = blk_idx
        out.vk_suballoc_meta = oa_meta
        out.vram = is_vram
        self._attach_vk_buf_state(out)
        return out^

    def buffer_device_address(mut self, buffer: GpuBuffer) -> UInt64:
        if not self.has_bda or buffer.vk_buffer == 0:
            return 0
        self.rewind()
        var info = self.scratch(24)
        put32(info, TYPE_BUFFER_DEVICE_ADDRESS_INFO)
        put64(info + 16, buffer.vk_buffer)
        var fn_bda = self.device_call("vkGetBufferDeviceAddress")
        if fn_bda == 0:
            return 0
        # vkGetBufferDeviceAddress returns uint64_t in x0/rax!
        comptime CallBDA = def(Int, Int) thin abi("C") -> UInt64
        var slot = fn_bda
        return Pointer(to=slot).unsafe_bitcast[CallBDA]()[unsafe_offset=0](self.device, info)

    def create_image_2d(
        mut self,
        width: Int,
        height: Int,
        format: UInt32,
        usage: UInt32,
        mip_levels: Int = 1,
        cube: Bool = False,
        concurrent: Bool = False,
    ) -> VulkanImage:
        """Creates an optimal-tiled 2D or 6-face Cubemap `VkImage` + `VkDeviceMemory` + `VkImageView`."""
        var out = VulkanImage()
        self.rewind()
        var layers = 6 if cube else 1
        var info = self.scratch(88)
        put32(info, TYPE_IMAGE_CREATE_INFO)
        if cube:
            put32(info + 16, IMAGE_CREATE_CUBE_COMPATIBLE)
        put32(info + 20, 1)  # VK_IMAGE_TYPE_2D
        put32(info + 24, format)
        put32(info + 28, UInt32(width))
        put32(info + 32, UInt32(height))
        put32(info + 36, 1)
        put32(info + 40, UInt32(max(1, mip_levels)))
        put32(info + 44, UInt32(layers))
        put32(info + 48, SAMPLE_COUNT_1)
        put32(info + 52, 0)  # VK_IMAGE_TILING_OPTIMAL
        put32(info + 56, usage)
        self._populate_queue_sharing(info, 60, 64, 72, concurrent)
        put32(info + 80, LAYOUT_UNDEFINED)
        var slot = self.scratch(8)
        if not self.check(call4(self.device_call("vkCreateImage"), self.device, info, 0, slot), "vkCreateImage"):
            return out^
        var img = get64(slot)
        var req = self.scratch(24)
        _ = call3(self.device_call("vkGetImageMemoryRequirements"), self.device, img, req)
        var needed = get64(req)
        var align = get64(req + 8)
        var allowed = get32(req + 16)
        var mt = -1
        if (usage & IMAGE_USAGE_TRANSIENT_ATTACHMENT) != 0:
            mt = self.memory_type(allowed, MEMORY_DEVICE_LOCAL | MEMORY_LAZILY_ALLOCATED, 0)
        if mt < 0:
            mt = self.memory_type(allowed, MEMORY_DEVICE_LOCAL, 0)
        if mt < 0:
            mt = self.memory_type(allowed, 0, 0)
        if mt < 0:
            _ = call3(self.device_call("vkDestroyImage"), self.device, img, 0)
            _ = self.fail("no memory type for VkImage")
            return out^
        var mem_res = self._suballoc_memory(needed, align, mt, False, False, 0, is_optimal_image=True)
        var mem = mem_res[0]
        var mem_off = mem_res[1]
        var blk_idx = mem_res[3]
        var oa_meta = mem_res[4]
        if mem == 0 or call4(self.device_call("vkBindImageMemory"), self.device, img, mem, mem_off) != SUCCESS:
            _ = call3(self.device_call("vkDestroyImage"), self.device, img, 0)
            if mem != 0:
                self._subfree_memory(mem, blk_idx, mem_off, oa_meta)
            _ = self.fail("VkImage allocation/bind failed")
            return out^
        var aspect = ASPECT_DEPTH if format == FORMAT_D32_SFLOAT else ASPECT_COLOR
        var view_info = self.scratch(80)
        put32(view_info, TYPE_IMAGE_VIEW_CREATE_INFO)
        put64(view_info + 24, img)
        put32(view_info + 32, IMAGE_VIEW_TYPE_CUBE if cube else IMAGE_VIEW_TYPE_2D)
        put32(view_info + 36, format)
        put32(view_info + 56, aspect)
        put32(view_info + 60, 0)
        put32(view_info + 64, UInt32(max(1, mip_levels)))
        put32(view_info + 68, 0)
        put32(view_info + 72, UInt32(layers))
        if not self.check(call4(self.device_call("vkCreateImageView"), self.device, view_info, 0, slot), "vkCreateImageView"):
            _ = call3(self.device_call("vkDestroyImage"), self.device, img, 0)
            self._subfree_memory(mem, blk_idx, mem_off, oa_meta)
            return out^
        out.image = img
        out.view = get64(slot)
        out.memory = mem
        out.memory_offset = mem_off
        out.suballoc_block = blk_idx
        out.suballoc_meta = oa_meta
        out.format = format
        out.width = width
        out.height = height
        out.mip_levels = max(1, mip_levels)
        out.layers = layers
        out.layout = LAYOUT_UNDEFINED
        out.memory_bytes = needed
        if self.ctrl_ptr != 0:
            _vk_ctrl_ptr(self.ctrl_ptr)[unsafe_offset=0].ref_count += 1
            out.ctrl_ptr = self.ctrl_ptr
        return out^

    def create_image_2d_unbound(
        mut self,
        width: Int,
        height: Int,
        format: UInt32,
        usage: UInt32,
        mut out_req: VkMemReq,
        mip_levels: Int = 1,
        cube: Bool = False,
        concurrent: Bool = True,
    ) -> VulkanImage:
        """Creates an optimal-tiled `VkImage` without backing memory and queries `VkMemReq` for `AaaRenderGraph` aliasing."""
        var out = VulkanImage()
        out_req = VkMemReq()
        self.rewind()
        var layers = 6 if cube else 1
        var info = self.scratch(88)
        put32(info, TYPE_IMAGE_CREATE_INFO)
        if cube:
            put32(info + 16, IMAGE_CREATE_CUBE_COMPATIBLE)
        put32(info + 20, 1)
        put32(info + 24, format)
        put32(info + 28, UInt32(width))
        put32(info + 32, UInt32(height))
        put32(info + 36, 1)
        put32(info + 40, UInt32(max(1, mip_levels)))
        put32(info + 44, UInt32(layers))
        put32(info + 48, SAMPLE_COUNT_1)
        put32(info + 52, 0)
        put32(info + 56, usage)
        self._populate_queue_sharing(info, 60, 64, 72, concurrent)
        put32(info + 80, LAYOUT_UNDEFINED)
        var slot = self.scratch(8)
        if not self.check(call4(self.device_call("vkCreateImage"), self.device, info, 0, slot), "vkCreateImage(unbound)"):
            return out^
        var img = get64(slot)
        var req_raw = self.scratch(24)
        _ = call3(self.device_call("vkGetImageMemoryRequirements"), self.device, img, req_raw)
        out_req = VkMemReq(get64(req_raw), max(1, get64(req_raw + 8)), get32(req_raw + 16))
        out.image = img
        out.view = 0
        out.memory = 0
        out.memory_offset = 0
        out.suballoc_block = -2
        out.format = format
        out.width = width
        out.height = height
        out.mip_levels = max(1, mip_levels)
        out.layers = layers
        out.layout = LAYOUT_UNDEFINED
        out.memory_bytes = out_req.size
        if self.ctrl_ptr != 0:
            _vk_ctrl_ptr(self.ctrl_ptr)[unsafe_offset=0].ref_count += 1
            out.ctrl_ptr = self.ctrl_ptr
        return out^

    def bind_image_aliased(
        mut self,
        mut img: VulkanImage,
        heap_mem: Int,
        offset: Int,
        cube: Bool = False,
    ) -> Bool:
        """Binds an unbound `VulkanImage` into `heap_mem` at `offset` and creates its `VkImageView`."""
        if self.device == 0 or img.image == 0 or heap_mem == 0:
            return False
        if call4(self.device_call("vkBindImageMemory"), self.device, img.image, heap_mem, offset) != SUCCESS:
            _ = self.fail("vkBindImageMemory (aliased) failed")
            return False
        img.memory = 0
        img.memory_offset = offset
        img.suballoc_block = -2
        self.rewind()
        var aspect = ASPECT_DEPTH if img.format == FORMAT_D32_SFLOAT else ASPECT_COLOR
        var view_info = self.scratch(80)
        put32(view_info, TYPE_IMAGE_VIEW_CREATE_INFO)
        put64(view_info + 24, img.image)
        put32(view_info + 32, IMAGE_VIEW_TYPE_CUBE if cube else IMAGE_VIEW_TYPE_2D)
        put32(view_info + 36, img.format)
        put32(view_info + 56, aspect)
        put32(view_info + 60, 0)
        put32(view_info + 64, UInt32(max(1, img.mip_levels)))
        put32(view_info + 68, 0)
        put32(view_info + 72, UInt32(max(1, img.layers)))
        var slot = self.scratch(8)
        if not self.check(call4(self.device_call("vkCreateImageView"), self.device, view_info, 0, slot), "vkCreateImageView(aliased)"):
            return False
        img.view = get64(slot)
        return True

    def destroy_image(mut self, mut img: VulkanImage):
        if img.view != 0 and self.device != 0:
            self.rewind()
            _ = call3(self.device_call("vkDestroyImageView"), self.device, img.view, 0)
        img.view = 0
        if img.image != 0 and self.device != 0:
            self.rewind()
            _ = call3(self.device_call("vkDestroyImage"), self.device, img.image, 0)
        img.image = 0
        if img.suballoc_block != -2 and img.memory != 0:
            self._subfree_memory(img.memory, img.suballoc_block, img.memory_offset, img.suballoc_meta)
        img.memory = 0
        img.memory_offset = 0
        img.suballoc_block = -1
        img.suballoc_meta = OA_UNUSED
        img.memory_bytes = 0
        if img.ctrl_ptr != 0:
            ref ctrl = _vk_ctrl_ptr(img.ctrl_ptr)[unsafe_offset=0]
            ctrl.ref_count -= 1
            if ctrl.ref_count <= 0:
                _vk_ctrl_free_block(img.ctrl_ptr)
            img.ctrl_ptr = 0

    def create_sampler(
        mut self,
        linear: Bool = True,
        max_anisotropy: Float32 = 16.0,
        clamp_to_edge: Bool = False,
        max_lod: Float32 = 16.0,
        min_lod: Float32 = 0.0,
    ) -> Int:
        self.rewind()
        var info = self.scratch(80)
        put32(info, TYPE_SAMPLER_CREATE_INFO)
        var flt = FILTER_LINEAR if linear else FILTER_NEAREST
        put32(info + 20, flt)
        put32(info + 24, flt)
        put32(info + 28, SAMPLER_MIPMAP_LINEAR if linear else 0)
        var addr = ADDRESS_MODE_CLAMP_TO_EDGE if clamp_to_edge else ADDRESS_MODE_REPEAT
        put32(info + 32, addr)
        put32(info + 36, addr)
        put32(info + 40, addr)
        if linear and max_anisotropy > Float32(1.0):
            put32(info + 48, 1)
            put_float(info + 52, max_anisotropy)
        put_float(info + 64, min_lod)
        put_float(info + 68, max_lod)
        var slot = self.scratch(8)
        if not self.check(call4(self.device_call("vkCreateSampler"), self.device, info, 0, slot), "vkCreateSampler"):
            return 0
        return get64(slot)

    def destroy_sampler(mut self, sampler: Int):
        if sampler != 0:
            self.rewind()
            _ = call3(self.device_call("vkDestroySampler"), self.device, sampler, 0)

    def begin_barrier_batch(mut self):
        """Starts collecting Sync2 barriers to emit in a single `VkDependencyInfo` via `flush_barrier_batch`."""
        self.barrier_batch.clear()

    def cmd_pipeline_barrier2_batch(mut self, frame: Int, batch: VkBarrierBatch) -> Int:
        """Emits all memory, buffer, and image barriers in `batch` with a SINGLE `vkCmdPipelineBarrier2` call."""
        var total = batch.total_count()
        if total == 0:
            return 0
        if frame < 0 or frame >= len(self.command_buffers):
            return 0
        var cb = self.command_buffers[frame]
        if self.has_sync2:
            self.rewind()
            var dep_ptr = _pack_barrier_batch_to_arena(batch, self.arena, self.arena_used, ARENA_BYTES)
            if dep_ptr == 0:
                return 0
            var fn_pb2 = self.fn_pipeline_barrier2 if self.fn_pipeline_barrier2 != 0 else self.device_call("vkCmdPipelineBarrier2")
            if fn_pb2 != 0 and cb != 0:
                _ = call2(fn_pb2, cb, dep_ptr)
            self.batched_barriers_flushed += 1
            return total
        # Fallback for pre-1.3 devices without Synchronization2
        for i in range(len(batch.memory_barriers)):
            ref m = batch.memory_barriers[i]
            self.barrier(frame, m.src_stage, UInt32(m.src_access), m.dst_stage, UInt32(m.dst_access))
        for i in range(len(batch.buffer_barriers)):
            ref b = batch.buffer_barriers[i]
            self.buffer_barrier2_raw(
                frame,
                b.buffer,
                b.offset,
                b.size,
                b.src_stage,
                b.src_access,
                b.dst_stage,
                b.dst_access,
                b.src_queue_family,
                b.dst_queue_family,
            )
        for i in range(len(batch.image_barriers)):
            ref im = batch.image_barriers[i]
            self.rewind()
            var barrier = self.scratch(72)
            put32(barrier, TYPE_IMAGE_MEMORY_BARRIER)
            put32(barrier + 16, UInt32(im.src_access))
            put32(barrier + 20, UInt32(im.dst_access))
            put32(barrier + 24, im.old_layout)
            put32(barrier + 28, im.new_layout)
            put32(barrier + 32, im.src_queue_family)
            put32(barrier + 36, im.dst_queue_family)
            put64(barrier + 40, im.image)
            put32(barrier + 48, im.aspect)
            put32(barrier + 52, im.base_mip)
            put32(barrier + 56, im.mip_count)
            put32(barrier + 60, im.base_layer)
            put32(barrier + 64, im.layer_count)
            if cb != 0 and self.fn_pipeline_barrier != 0:
                _ = call10(self.fn_pipeline_barrier, cb, im.src_stage, im.dst_stage, 0, 0, 0, 0, 0, 1, barrier)
        self.batched_barriers_flushed += 1
        return total

    def flush_barrier_batch(mut self, frame: Int) -> Int:
        var b = self.barrier_batch.copy()
        self.barrier_batch.clear()
        return self.cmd_pipeline_barrier2_batch(frame, b)

    def _auto_flush_barriers(mut self, frame: Int):
        if self.barrier_batch.total_count() > 0:
            _ = self.flush_barrier_batch(frame)

    def queue_memory_barrier2(mut self, src_stage: Int, src_access: Int, dst_stage: Int, dst_access: Int):
        """Queues a Sync2 memory barrier into `self.barrier_batch` (auto-merged & flushed before next command)."""
        self.barrier_batch.add_memory(src_stage, src_access, dst_stage, dst_access)

    def queue_buffer_barrier2(
        mut self,
        buffer: Int,
        offset: Int,
        size: Int,
        src_stage: Int,
        src_access: Int,
        dst_stage: Int,
        dst_access: Int,
        src_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
    ):
        """Queues a Sync2 buffer barrier into `self.barrier_batch` (auto-merged & flushed before next command)."""
        self.barrier_batch.add_buffer(
            buffer, offset, size, src_stage, src_access, dst_stage, dst_access, src_queue_family, dst_queue_family
        )

    def queue_image_barrier2(
        mut self,
        frame: Int,
        mut img: VulkanImage,
        new_layout: UInt32,
        src_stage: Int,
        src_access: Int,
        dst_stage: Int,
        dst_access: Int,
        src_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
    ):
        """Queues a Sync2 image layout barrier into `self.barrier_batch` (flushing first on same-image conflict)."""
        if self.barrier_batch.has_image_layout_conflict(img.image):
            _ = self.flush_barrier_batch(frame)
        var aspect = ASPECT_DEPTH if img.format == FORMAT_D32_SFLOAT else ASPECT_COLOR
        self.barrier_batch.add_image(
            img.image,
            img.layout,
            new_layout,
            src_stage,
            src_access,
            dst_stage,
            dst_access,
            aspect,
            0,
            UInt32(img.mip_levels),
            0,
            UInt32(img.layers),
            src_queue_family,
            dst_queue_family,
        )
        img.layout = new_layout

    def transition_image(
        mut self,
        frame: Int,
        mut img: VulkanImage,
        new_layout: UInt32,
        src_stage: Int,
        src_access: UInt32,
        dst_stage: Int,
        dst_access: UInt32,
        src_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
    ):
        var aspect = ASPECT_DEPTH if img.format == FORMAT_D32_SFLOAT else ASPECT_COLOR
        var sq = VK_QUEUE_FAMILY_IGNORED if src_queue_family == dst_queue_family else src_queue_family
        var dq = VK_QUEUE_FAMILY_IGNORED if src_queue_family == dst_queue_family else dst_queue_family
        self.rewind()
        if self.has_sync2:
            var imb2 = self.scratch(96)
            put32(imb2, TYPE_IMAGE_MEMORY_BARRIER_2)
            put64(imb2 + 16, src_stage)
            put64(imb2 + 24, Int(src_access))
            put64(imb2 + 32, dst_stage)
            put64(imb2 + 40, Int(dst_access))
            put32(imb2 + 48, img.layout)
            put32(imb2 + 52, new_layout)
            put32(imb2 + 56, sq)
            put32(imb2 + 60, dq)
            put64(imb2 + 64, img.image)
            put32(imb2 + 72, aspect)
            put32(imb2 + 76, 0)
            put32(imb2 + 80, UInt32(img.mip_levels))
            put32(imb2 + 84, 0)
            put32(imb2 + 88, UInt32(img.layers))
            var dep = self.scratch(64)
            put32(dep, TYPE_DEPENDENCY_INFO)
            put32(dep + 48, 1)
            put64(dep + 56, imb2)
            var fn_pb2 = self.fn_pipeline_barrier2 if self.fn_pipeline_barrier2 != 0 else self.device_call("vkCmdPipelineBarrier2")
            _ = call2(fn_pb2, self.command_buffers[frame], dep)
        else:
            var barrier = self.scratch(72)
            put32(barrier, TYPE_IMAGE_MEMORY_BARRIER)
            put32(barrier + 16, src_access)
            put32(barrier + 20, dst_access)
            put32(barrier + 24, img.layout)
            put32(barrier + 28, new_layout)
            put32(barrier + 32, sq)
            put32(barrier + 36, dq)
            put64(barrier + 40, img.image)
            put32(barrier + 48, aspect)
            put32(barrier + 52, 0)
            put32(barrier + 56, UInt32(img.mip_levels))
            put32(barrier + 60, 0)
            put32(barrier + 64, UInt32(img.layers))
            _ = call10(self.fn_pipeline_barrier, self.command_buffers[frame], src_stage, dst_stage, 0, 0, 0, 0, 0, 1, barrier)
        img.layout = new_layout

    def transition_image_mip_range(
        mut self,
        frame: Int,
        img: VulkanImage,
        base_mip: Int,
        level_count: Int,
        old_layout: UInt32,
        new_layout: UInt32,
        src_stage: Int,
        src_access: UInt32,
        dst_stage: Int,
        dst_access: UInt32,
        src_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
    ):
        if img.image == 0 or frame < 0 or frame >= len(self.command_buffers):
            return
        var aspect = ASPECT_DEPTH if img.format == FORMAT_D32_SFLOAT else ASPECT_COLOR
        var eff_base = max(0, min(img.mip_levels - 1, base_mip))
        var eff_cnt = max(1, min(img.mip_levels - eff_base, level_count))
        var sq = VK_QUEUE_FAMILY_IGNORED if src_queue_family == dst_queue_family else src_queue_family
        var dq = VK_QUEUE_FAMILY_IGNORED if src_queue_family == dst_queue_family else dst_queue_family
        self.rewind()
        if self.has_sync2:
            var imb2 = self.scratch(96)
            put32(imb2, TYPE_IMAGE_MEMORY_BARRIER_2)
            put64(imb2 + 16, src_stage)
            put64(imb2 + 24, Int(src_access))
            put64(imb2 + 32, dst_stage)
            put64(imb2 + 40, Int(dst_access))
            put32(imb2 + 48, old_layout)
            put32(imb2 + 52, new_layout)
            put32(imb2 + 56, sq)
            put32(imb2 + 60, dq)
            put64(imb2 + 64, img.image)
            put32(imb2 + 72, aspect)
            put32(imb2 + 76, UInt32(eff_base))
            put32(imb2 + 80, UInt32(eff_cnt))
            put32(imb2 + 84, 0)
            put32(imb2 + 88, UInt32(max(1, img.layers)))
            var dep = self.scratch(64)
            put32(dep, TYPE_DEPENDENCY_INFO)
            put32(dep + 48, 1)
            put64(dep + 56, imb2)
            var fn_pb2 = self.fn_pipeline_barrier2 if self.fn_pipeline_barrier2 != 0 else self.device_call("vkCmdPipelineBarrier2")
            _ = call2(fn_pb2, self.command_buffers[frame], dep)
        else:
            var barrier = self.scratch(72)
            put32(barrier, TYPE_IMAGE_MEMORY_BARRIER)
            put32(barrier + 16, src_access)
            put32(barrier + 20, dst_access)
            put32(barrier + 24, old_layout)
            put32(barrier + 28, new_layout)
            put32(barrier + 32, sq)
            put32(barrier + 36, dq)
            put64(barrier + 40, img.image)
            put32(barrier + 48, aspect)
            put32(barrier + 52, UInt32(eff_base))
            put32(barrier + 56, UInt32(eff_cnt))
            put32(barrier + 60, 0)
            put32(barrier + 64, UInt32(max(1, img.layers)))
            _ = call10(self.fn_pipeline_barrier, self.command_buffers[frame], src_stage, dst_stage, 0, 0, 0, 0, 0, 1, barrier)

    def memory_barrier2(mut self, frame: Int, src_stage: Int, src_access: Int, dst_stage: Int, dst_access: Int):
        if self.has_sync2:
            self.rewind()
            var mb2 = self.scratch(48)
            put32(mb2, TYPE_MEMORY_BARRIER_2)
            put64(mb2 + 16, src_stage)
            put64(mb2 + 24, src_access)
            put64(mb2 + 32, dst_stage)
            put64(mb2 + 40, dst_access)
            var dep = self.scratch(64)
            put32(dep, TYPE_DEPENDENCY_INFO)
            put32(dep + 20, 1)
            put64(dep + 24, mb2)
            var fn_pb2 = self.fn_pipeline_barrier2 if self.fn_pipeline_barrier2 != 0 else self.device_call("vkCmdPipelineBarrier2")
            _ = call2(fn_pb2, self.command_buffers[frame], dep)
        else:
            self.barrier(frame, src_stage, UInt32(src_access), dst_stage, UInt32(dst_access))

    def buffer_barrier2_raw(
        mut self,
        frame: Int,
        vk_buffer: Int,
        offset: Int,
        size: Int,
        src_stage: Int,
        src_access: Int,
        dst_stage: Int,
        dst_access: Int,
        src_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
    ):
        """Records a real per-buffer `VkBufferMemoryBarrier2` with optional queue-family ownership transfer."""
        if vk_buffer == 0:
            self.memory_barrier2(frame, src_stage, src_access, dst_stage, dst_access)
            return
        var sq = VK_QUEUE_FAMILY_IGNORED if src_queue_family == dst_queue_family else src_queue_family
        var dq = VK_QUEUE_FAMILY_IGNORED if src_queue_family == dst_queue_family else dst_queue_family
        self.rewind()
        var sz = size if size > 0 else WHOLE_SIZE
        if self.has_sync2:
            var bmb2 = self.scratch(80)
            put32(bmb2, TYPE_BUFFER_MEMORY_BARRIER_2)
            put64(bmb2 + 16, src_stage)
            put64(bmb2 + 24, src_access)
            put64(bmb2 + 32, dst_stage)
            put64(bmb2 + 40, dst_access)
            put32(bmb2 + 48, sq)
            put32(bmb2 + 52, dq)
            put64(bmb2 + 56, vk_buffer)
            put64(bmb2 + 64, offset)
            put64(bmb2 + 72, sz)
            var dep = self.scratch(64)
            put32(dep, TYPE_DEPENDENCY_INFO)
            put32(dep + 32, 1)
            put64(dep + 40, bmb2)
            var fn_pb2 = self.fn_pipeline_barrier2 if self.fn_pipeline_barrier2 != 0 else self.device_call("vkCmdPipelineBarrier2")
            _ = call2(fn_pb2, self.command_buffers[frame], dep)
        else:
            var bmb = self.scratch(56)
            put32(bmb, TYPE_BUFFER_MEMORY_BARRIER)
            put32(bmb + 16, UInt32(src_access))
            put32(bmb + 20, UInt32(dst_access))
            put32(bmb + 24, sq)
            put32(bmb + 28, dq)
            put64(bmb + 32, vk_buffer)
            put64(bmb + 40, offset)
            put64(bmb + 48, sz)
            _ = call10(self.fn_pipeline_barrier, self.command_buffers[frame], src_stage, dst_stage, 0, 0, 0, 1, bmb, 0, 0)

    def buffer_barrier2(
        mut self,
        frame: Int,
        buf: GpuBuffer,
        offset: Int,
        size: Int,
        src_stage: Int,
        src_access: Int,
        dst_stage: Int,
        dst_access: Int,
        src_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family: UInt32 = VK_QUEUE_FAMILY_IGNORED,
    ):
        self.buffer_barrier2_raw(
            frame,
            buf.vk_buffer,
            offset,
            size,
            src_stage,
            src_access,
            dst_stage,
            dst_access,
            src_queue_family,
            dst_queue_family,
        )

    def upload_image_mip(
        mut self,
        frame: Int,
        img: VulkanImage,
        staging: GpuBuffer,
        buf_offset: Int,
        mip_level: Int,
        mip_w: Int,
        mip_h: Int,
        base_layer: Int = 0,
        layer_count: Int = 1,
    ):
        self.rewind()
        var region = self.scratch(56)
        put64(region, buf_offset)
        put32(region + 16, ASPECT_COLOR)
        put32(region + 20, UInt32(mip_level))
        put32(region + 24, UInt32(base_layer))
        put32(region + 28, UInt32(layer_count))
        put32(region + 44, UInt32(max(1, mip_w)))
        put32(region + 48, UInt32(max(1, mip_h)))
        put32(region + 52, 1)
        _ = call6(
            self.device_call("vkCmdCopyBufferToImage"),
            self.command_buffers[frame],
            staging.vk_buffer,
            img.image,
            Int(LAYOUT_TRANSFER_TARGET),
            1,
            region,
        )

    def upload_image_subregion(
        mut self,
        frame: Int,
        img: VulkanImage,
        staging: GpuBuffer,
        buf_offset: Int,
        offset_x: Int,
        offset_y: Int,
        width: Int,
        height: Int,
        mip_level: Int = 0,
        base_layer: Int = 0,
        layer_count: Int = 1,
    ):
        self.rewind()
        var region = self.scratch(56)
        put64(region, buf_offset)
        put32(region + 8, UInt32(width))
        put32(region + 12, UInt32(height))
        put32(region + 16, ASPECT_COLOR)
        put32(region + 20, UInt32(mip_level))
        put32(region + 24, UInt32(base_layer))
        put32(region + 28, UInt32(layer_count))
        put32(region + 32, UInt32(offset_x))
        put32(region + 36, UInt32(offset_y))
        put32(region + 40, 0)
        put32(region + 44, UInt32(max(1, width)))
        put32(region + 48, UInt32(max(1, height)))
        put32(region + 52, 1)
        _ = call6(
            self.device_call("vkCmdCopyBufferToImage"),
            self.command_buffers[frame],
            staging.vk_buffer,
            img.image,
            Int(LAYOUT_TRANSFER_TARGET),
            1,
            region,
        )

    def copy_image_to_buffer(
        mut self,
        frame: Int,
        img: VulkanImage,
        dst_buf: GpuBuffer,
        width: Int,
        height: Int,
        dst_offset: Int = 0,
    ):
        var aspect = ASPECT_DEPTH if img.format == FORMAT_D32_SFLOAT else ASPECT_COLOR
        self.rewind()
        var region = self.scratch(56)
        put64(region, dst_offset)
        put32(region + 16, aspect)
        put32(region + 20, 0)
        put32(region + 24, 0)
        put32(region + 28, 1)
        put32(region + 44, UInt32(width))
        put32(region + 48, UInt32(height))
        put32(region + 52, 1)
        _ = call6(
            self.device_call("vkCmdCopyImageToBuffer"),
            self.command_buffers[frame],
            img.image,
            Int(LAYOUT_TRANSFER_SRC),
            dst_buf.vk_buffer,
            1,
            region,
        )

    def create_aaa_layouts(
        mut self,
        storage_count: Int,
        single_sampler_count: Int,
        max_bindless_textures: Int,
        has_tlas: Bool,
        push_bytes: Int,
        storage_image_count: Int = 0,
    ) -> Tuple[Int, Int]:
        """Builds a unified DescriptorSetLayout + PipelineLayout for AAA Graphics, Bindless & Ray-Query passes:
        - bindings `0 .. storage_count - 1`: Storage Buffers (`Vertex | Fragment | Compute`)
        - bindings `storage_count .. storage_count + single_sampler_count - 1`: Combined Image Samplers (VisBuffer, Depth, VSM, Cubemap, LUT)
        - binding `storage_count + single_sampler_count`: Bindless `sampler2D[max_bindless_textures]` (`PARTIALLY_BOUND | UPDATE_AFTER_BIND`)
        - next binding (if `has_tlas`): `VkAccelerationStructureKHR`
        - next `storage_image_count` bindings: `DESCRIPTOR_STORAGE_IMAGE` (`PARTIALLY_BOUND | UPDATE_AFTER_BIND`)
        """
        self.rewind()
        var total_bindings = (
            storage_count
            + single_sampler_count
            + (1 if max_bindless_textures > 0 else 0)
            + (1 if has_tlas else 0)
            + storage_image_count
        )
        var table = self.scratch(total_bindings * 24)
        var flags_arr = self.scratch(total_bindings * 4)
        var all_stages = STAGE_VERTEX_SHADER | STAGE_FRAGMENT_SHADER | STAGE_COMPUTE_SHADER
        var frag_comp = STAGE_FRAGMENT_SHADER | STAGE_COMPUTE_SHADER

        var b = 0
        for _ in range(storage_count):
            var e = table + b * 24
            put32(e, UInt32(b))
            put32(e + 4, DESCRIPTOR_STORAGE_BUFFER)
            put32(e + 8, 1)
            put32(e + 12, all_stages)
            put32(flags_arr + b * 4, DESCRIPTOR_BINDING_PARTIALLY_BOUND)
            b += 1

        for _ in range(single_sampler_count):
            var e = table + b * 24
            put32(e, UInt32(b))
            put32(e + 4, DESCRIPTOR_COMBINED_IMAGE_SAMPLER)
            put32(e + 8, 1)
            put32(e + 12, frag_comp)
            put32(flags_arr + b * 4, DESCRIPTOR_BINDING_PARTIALLY_BOUND | DESCRIPTOR_BINDING_UPDATE_AFTER_BIND)
            b += 1

        if max_bindless_textures > 0:
            var e = table + b * 24
            put32(e, UInt32(b))
            put32(e + 4, DESCRIPTOR_COMBINED_IMAGE_SAMPLER)
            put32(e + 8, UInt32(max_bindless_textures))
            put32(e + 12, frag_comp)
            put32(flags_arr + b * 4, DESCRIPTOR_BINDING_PARTIALLY_BOUND | DESCRIPTOR_BINDING_UPDATE_AFTER_BIND)
            b += 1

        if has_tlas:
            var e = table + b * 24
            put32(e, UInt32(b))
            put32(e + 4, DESCRIPTOR_ACCELERATION_STRUCTURE_KHR)
            put32(e + 8, 1)
            put32(e + 12, frag_comp)
            put32(flags_arr + b * 4, DESCRIPTOR_BINDING_PARTIALLY_BOUND)
            b += 1

        var storage_img_flags = DESCRIPTOR_BINDING_PARTIALLY_BOUND | (
            DESCRIPTOR_BINDING_UPDATE_AFTER_BIND if self.has_storage_image_uab else UInt32(0)
        )
        for _ in range(storage_image_count):
            var e = table + b * 24
            put32(e, UInt32(b))
            put32(e + 4, DESCRIPTOR_STORAGE_IMAGE)
            put32(e + 8, 1)
            put32(e + 12, STAGE_COMPUTE_SHADER)
            put32(flags_arr + b * 4, storage_img_flags)
            b += 1

        var bind_flags_info = self.scratch(32)
        put32(bind_flags_info, TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO)
        put32(bind_flags_info + 16, UInt32(total_bindings))
        put64(bind_flags_info + 24, flags_arr)

        var dsl_info = self.scratch(32)
        put32(dsl_info, TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO)
        put64(dsl_info + 8, bind_flags_info)
        put32(dsl_info + 16, DESCRIPTOR_LAYOUT_UPDATE_AFTER_BIND_POOL)
        put32(dsl_info + 20, UInt32(total_bindings))
        put64(dsl_info + 24, table)
        var slot = self.scratch(8)
        if not self.check(call4(self.device_call("vkCreateDescriptorSetLayout"), self.device, dsl_info, 0, slot), "vkCreateDescriptorSetLayout(AAA)"):
            return (0, 0)
        var dsl = get64(slot)

        var range_info = self.scratch(12)
        put32(range_info, all_stages)
        put32(range_info + 8, UInt32(push_bytes))
        var layouts = self.scratch(8)
        put64(layouts, dsl)
        var pl_info = self.scratch(48)
        put32(pl_info, TYPE_PIPELINE_LAYOUT_CREATE_INFO)
        put32(pl_info + 20, 1)
        put64(pl_info + 24, layouts)
        put32(pl_info + 32, UInt32(1) if push_bytes > 0 else UInt32(0))
        put64(pl_info + 40, range_info if push_bytes > 0 else 0)
        if not self.check(call4(self.device_call("vkCreatePipelineLayout"), self.device, pl_info, 0, slot), "vkCreatePipelineLayout(AAA)"):
            _ = call3(self.device_call("vkDestroyDescriptorSetLayout"), self.device, dsl, 0)
            return (0, 0)
        return (dsl, get64(slot))

    def allocate_aaa_descriptor_set(
        mut self,
        dsl: Int,
        storage_count: Int,
        single_sampler_count: Int,
        max_bindless_textures: Int,
        has_tlas: Bool,
        storage_image_count: Int = 0,
    ) -> Tuple[Int, Int]:
        self.rewind()
        var pool_types = 2 + (1 if has_tlas else 0) + (1 if storage_image_count > 0 else 0)
        var sizes = self.scratch(pool_types * 8)
        put32(sizes, DESCRIPTOR_STORAGE_BUFFER)
        put32(sizes + 4, UInt32(max(1, storage_count)))
        put32(sizes + 8, DESCRIPTOR_COMBINED_IMAGE_SAMPLER)
        put32(sizes + 12, UInt32(max(1, single_sampler_count + max_bindless_textures)))
        var p_off = 16
        if has_tlas:
            put32(sizes + p_off, DESCRIPTOR_ACCELERATION_STRUCTURE_KHR)
            put32(sizes + p_off + 4, 1)
            p_off += 8
        if storage_image_count > 0:
            put32(sizes + p_off, DESCRIPTOR_STORAGE_IMAGE)
            put32(sizes + p_off + 4, UInt32(storage_image_count))

        var pool_info = self.scratch(40)
        put32(pool_info, TYPE_DESCRIPTOR_POOL_CREATE_INFO)
        put32(pool_info + 16, DESCRIPTOR_POOL_UPDATE_AFTER_BIND)
        put32(pool_info + 20, 1)
        put32(pool_info + 24, UInt32(pool_types))
        put64(pool_info + 32, sizes)
        var slot = self.scratch(8)
        if not self.check(call4(self.device_call("vkCreateDescriptorPool"), self.device, pool_info, 0, slot), "vkCreateDescriptorPool(AAA)"):
            return (0, 0)
        var pool = get64(slot)

        var layouts = self.scratch(8)
        put64(layouts, dsl)
        var alloc_info = self.scratch(40)
        put32(alloc_info, TYPE_DESCRIPTOR_SET_ALLOCATE_INFO)
        put64(alloc_info + 16, pool)
        put32(alloc_info + 24, 1)
        put64(alloc_info + 32, layouts)
        if not self.check(call3(self.device_call("vkAllocateDescriptorSets"), self.device, alloc_info, slot), "vkAllocateDescriptorSets(AAA)"):
            _ = call3(self.device_call("vkDestroyDescriptorPool"), self.device, pool, 0)
            return (0, 0)
        return (pool, get64(slot))

    def allocate_aaa_descriptor_sets(
        mut self,
        dsl: Int,
        count: Int,
        storage_count: Int,
        single_sampler_count: Int,
        max_bindless_textures: Int,
        has_tlas: Bool,
        storage_image_count: Int = 0,
    ) -> Tuple[Int, List[Int]]:
        self.rewind()
        var pool_types = 2 + (1 if has_tlas else 0) + (1 if storage_image_count > 0 else 0)
        var sizes = self.scratch(pool_types * 8)
        put32(sizes, DESCRIPTOR_STORAGE_BUFFER)
        put32(sizes + 4, UInt32(max(1, storage_count * count)))
        put32(sizes + 8, DESCRIPTOR_COMBINED_IMAGE_SAMPLER)
        put32(sizes + 12, UInt32(max(1, (single_sampler_count + max_bindless_textures) * count)))
        var p_off = 16
        if has_tlas:
            put32(sizes + p_off, DESCRIPTOR_ACCELERATION_STRUCTURE_KHR)
            put32(sizes + p_off + 4, UInt32(count))
            p_off += 8
        if storage_image_count > 0:
            put32(sizes + p_off, DESCRIPTOR_STORAGE_IMAGE)
            put32(sizes + p_off + 4, UInt32(storage_image_count * count))

        var pool_info = self.scratch(40)
        put32(pool_info, TYPE_DESCRIPTOR_POOL_CREATE_INFO)
        put32(pool_info + 16, DESCRIPTOR_POOL_UPDATE_AFTER_BIND)
        put32(pool_info + 20, UInt32(count))
        put32(pool_info + 24, UInt32(pool_types))
        put64(pool_info + 32, sizes)
        var slot = self.scratch(8)
        if not self.check(call4(self.device_call("vkCreateDescriptorPool"), self.device, pool_info, 0, slot), "vkCreateDescriptorPool(AAA)"):
            return (0, List[Int]())
        var pool = get64(slot)

        var layouts = self.scratch(count * 8)
        for i in range(count):
            put64(layouts + i * 8, dsl)
        var alloc_info = self.scratch(40)
        put32(alloc_info, TYPE_DESCRIPTOR_SET_ALLOCATE_INFO)
        put64(alloc_info + 16, pool)
        put32(alloc_info + 24, UInt32(count))
        put64(alloc_info + 32, layouts)
        var set_slots = self.scratch(count * 8)
        if not self.check(call3(self.device_call("vkAllocateDescriptorSets"), self.device, alloc_info, set_slots), "vkAllocateDescriptorSets(AAA)"):
            _ = call3(self.device_call("vkDestroyDescriptorPool"), self.device, pool, 0)
            return (0, List[Int]())

        var out_sets = List[Int]()
        for i in range(count):
            out_sets.append(get64(set_slots + i * 8))
        return (pool, out_sets^)

    def write_aaa_texture(
        mut self,
        descriptor_set: Int,
        binding: Int,
        array_element: Int,
        sampler: Int,
        image_view: Int,
        image_layout: UInt32 = LAYOUT_SHADER_READ_ONLY,
    ):
        self.rewind()
        var img_info = self.scratch(24)
        put64(img_info, sampler)
        put64(img_info + 8, image_view)
        put32(img_info + 16, image_layout)
        var write = self.scratch(64)
        put32(write, TYPE_WRITE_DESCRIPTOR_SET)
        put64(write + 16, descriptor_set)
        put32(write + 24, UInt32(binding))
        put32(write + 28, UInt32(array_element))
        put32(write + 32, 1)
        put32(write + 36, DESCRIPTOR_COMBINED_IMAGE_SAMPLER)
        put64(write + 40, img_info)
        _ = call5(self.fn_update_descriptors, self.device, 1, write, 0, 0)

    def write_aaa_storage_image(
        mut self,
        descriptor_set: Int,
        binding: Int,
        image_view: Int,
        image_layout: UInt32 = LAYOUT_GENERAL,
    ):
        self.rewind()
        var img_info = self.scratch(24)
        put64(img_info, 0)
        put64(img_info + 8, image_view)
        put32(img_info + 16, image_layout)
        var write = self.scratch(64)
        put32(write, TYPE_WRITE_DESCRIPTOR_SET)
        put64(write + 16, descriptor_set)
        put32(write + 24, UInt32(binding))
        put32(write + 28, 0)
        put32(write + 32, 1)
        put32(write + 36, DESCRIPTOR_STORAGE_IMAGE)
        put64(write + 40, img_info)
        _ = call5(self.fn_update_descriptors, self.device, 1, write, 0, 0)

    def write_aaa_tlas(mut self, descriptor_set: Int, binding: Int, tlas_handle: Int):
        self.rewind()
        var handles = self.scratch(8)
        put64(handles, tlas_handle)
        var as_write = self.scratch(32)
        put32(as_write, TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR)
        put32(as_write + 16, 1)
        put64(as_write + 24, handles)
        var write = self.scratch(64)
        put32(write, TYPE_WRITE_DESCRIPTOR_SET)
        put64(write + 8, as_write)
        put64(write + 16, descriptor_set)
        put32(write + 24, UInt32(binding))
        put32(write + 32, 1)
        put32(write + 36, DESCRIPTOR_ACCELERATION_STRUCTURE_KHR)
        _ = call5(self.fn_update_descriptors, self.device, 1, write, 0, 0)

    def _build_specialization_info(mut self, spec_constants: List[VkSpecConstant]) -> Int:
        """Builds `VkSpecializationInfo` + `VkSpecializationMapEntry[]` + packed 32-bit data in scratch memory.
        Returns 0 when `spec_constants` is empty."""
        var n = len(spec_constants)
        if n == 0:
            return 0
        var entries = self.scratch(n * 16)
        var data = self.scratch(n * 4)
        for i in range(n):
            var e = entries + i * 16
            put32(e + 0, spec_constants[i].constant_id)  # constantID
            put32(e + 4, UInt32(i * 4))                  # offset
            put64(e + 8, 4)                              # size (size_t)
            put32(data + i * 4, spec_constants[i].value)
        var spec_info = self.scratch(32)
        put32(spec_info + 0, UInt32(n))                  # mapEntryCount
        put64(spec_info + 8, entries)                    # pMapEntries
        put64(spec_info + 16, n * 4)                     # dataSize (size_t)
        put64(spec_info + 24, data)                      # pData
        return spec_info

    def create_aaa_compute_pipeline(
        mut self,
        pipeline_layout: Int,
        code: List[UInt32],
        spec_constants: List[VkSpecConstant] = List[VkSpecConstant](),
    ) -> Int:
        self.rewind()
        var module_info = self.scratch(40)
        put32(module_info, TYPE_SHADER_MODULE_CREATE_INFO)
        put64(module_info + 24, len(code) * 4)
        put64(module_info + 32, Int(code.unsafe_ptr()))
        var slot = self.scratch(8)
        if not self.check(call4(self.device_call("vkCreateShaderModule"), self.device, module_info, 0, slot), "vkCreateShaderModule(AAA-Comp)"):
            return 0
        var module = get64(slot)
        var spec_ptr = self._build_specialization_info(spec_constants)
        var info = self.scratch(96)
        put32(info, TYPE_COMPUTE_PIPELINE_CREATE_INFO)
        put32(info + 24, TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
        put32(info + 44, STAGE_COMPUTE_SHADER)
        put64(info + 48, module)
        put64(info + 56, self.text("main"))
        put64(info + 64, spec_ptr)
        put64(info + 72, pipeline_layout)
        put32(info + 88, 0xFFFFFFFF)
        var result = call6(self.device_call("vkCreateComputePipelines"), self.device, self.pipeline_cache, 1, info, 0, slot)
        var pipeline = get64(slot)
        _ = call3(self.device_call("vkDestroyShaderModule"), self.device, module, 0)
        if not self.check(result, "vkCreateComputePipelines(AAA)"):
            return 0
        if pipeline != 0:
            self.pso_cache_dirty = True
        return pipeline

    @always_inline
    def sota_e_resolve(self, pipeline: Int) -> Int:
        if (pipeline & SOTA_E_PSO_TOKEN_MASK) != SOTA_E_PSO_TOKEN:
            return pipeline
        var idx = pipeline & 0xFFFFFFFF
        return self.sota_e_batch_handles[idx] if idx < len(self.sota_e_batch_handles) else 0

    def create_aaa_compute_pipeline_spec(
        mut self, pipeline_layout: Int, code: List[UInt32], spec_ids: List[UInt32], spec_values: List[UInt32]
    ) -> Int:
        var n = min(len(spec_ids), len(spec_values))
        var specs = List[VkSpecConstant](capacity=n)
        for i in range(n):
            specs.append(VkSpecConstant(spec_ids[i], spec_values[i]))
        return self.create_aaa_compute_pipeline(pipeline_layout, code, specs)

    def create_graphics_pipeline(
        mut self,
        pipeline_layout: Int,
        vert_spv: List[UInt32],
        frag_spv: List[UInt32],
        has_color: Bool,
        color_format: UInt32,
        depth_format: UInt32,
        depth_test: Bool = True,
        depth_write: Bool = True,
        depth_compare: UInt32 = COMPARE_GREATER_OR_EQUAL,
        cull_mode: UInt32 = CULL_MODE_NONE,
        front_face: UInt32 = FRONT_FACE_CCW,
        alpha_blend: Bool = False,
        vert_spec_constants: List[VkSpecConstant] = List[VkSpecConstant](),
        frag_spec_constants: List[VkSpecConstant] = List[VkSpecConstant](),
    ) -> Int:
        """Creates a Vulkan 1.3 `VK_KHR_dynamic_rendering` hardware graphics pipeline (Vertex + optional Fragment)."""
        self.rewind()
        var slot = self.scratch(8)
        var v_mod_info = self.scratch(40)
        put32(v_mod_info, TYPE_SHADER_MODULE_CREATE_INFO)
        put64(v_mod_info + 24, len(vert_spv) * 4)
        put64(v_mod_info + 32, Int(vert_spv.unsafe_ptr()))
        if not self.check(call4(self.device_call("vkCreateShaderModule"), self.device, v_mod_info, 0, slot), "vkCreateShaderModule(Vert)"):
            return 0
        var v_mod = get64(slot)

        var f_mod = 0
        var use_frag = len(frag_spv) > 0
        if use_frag:
            var f_mod_info = self.scratch(40)
            put32(f_mod_info, TYPE_SHADER_MODULE_CREATE_INFO)
            put64(f_mod_info + 24, len(frag_spv) * 4)
            put64(f_mod_info + 32, Int(frag_spv.unsafe_ptr()))
            if not self.check(call4(self.device_call("vkCreateShaderModule"), self.device, f_mod_info, 0, slot), "vkCreateShaderModule(Frag)"):
                _ = call3(self.device_call("vkDestroyShaderModule"), self.device, v_mod, 0)
                return 0
            f_mod = get64(slot)

        var entry_main = self.text("main")
        var v_spec_ptr = self._build_specialization_info(vert_spec_constants)
        var f_spec_ptr = self._build_specialization_info(frag_spec_constants) if use_frag else 0
        var stage_count = 2 if use_frag else 1
        var stages = self.scratch(stage_count * 48)
        put32(stages, TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
        put32(stages + 20, STAGE_VERTEX_SHADER)
        put64(stages + 24, v_mod)
        put64(stages + 32, entry_main)
        put64(stages + 40, v_spec_ptr)
        if use_frag:
            put32(stages + 48, TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
            put32(stages + 48 + 20, STAGE_FRAGMENT_SHADER)
            put64(stages + 48 + 24, f_mod)
            put64(stages + 48 + 32, entry_main)
            put64(stages + 48 + 40, f_spec_ptr)

        var vi = self.scratch(48)
        put32(vi, TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO)

        var ia = self.scratch(32)
        put32(ia, TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO)
        put32(ia + 20, TOPOLOGY_TRIANGLE_LIST)

        var vp = self.scratch(48)
        put32(vp, TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO)
        put32(vp + 20, 1)
        put32(vp + 32, 1)

        var rs = self.scratch(64)
        put32(rs, TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO)
        put32(rs + 32, cull_mode)
        put32(rs + 36, front_face)
        put_float(rs + 56, Float32(1.0))

        var ms = self.scratch(48)
        put32(ms, TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO)
        put32(ms + 20, SAMPLE_COUNT_1)

        var ds = self.scratch(104)
        put32(ds, TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO)
        put32(ds + 20, UInt32(1) if depth_test else UInt32(0))
        put32(ds + 24, UInt32(1) if depth_write else UInt32(0))
        put32(ds + 28, depth_compare)

        var cb_att = self.scratch(32)
        if alpha_blend:
            put32(cb_att + 0, 1)   # blendEnable = VK_TRUE
            put32(cb_att + 4, 6)   # VK_BLEND_FACTOR_SRC_ALPHA
            put32(cb_att + 8, 7)   # VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
            put32(cb_att + 12, 0)  # VK_BLEND_OP_ADD
            put32(cb_att + 16, 1)  # VK_BLEND_FACTOR_ONE
            put32(cb_att + 20, 7)  # VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
            put32(cb_att + 24, 0)  # VK_BLEND_OP_ADD
        put32(cb_att + 28, 0xF)  # RGBA write mask

        var cb = self.scratch(56)
        put32(cb, TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO)
        put32(cb + 28, UInt32(1) if has_color else UInt32(0))
        put64(cb + 32, cb_att if has_color else 0)

        var dyn_states = self.scratch(8)
        put32(dyn_states, DYNAMIC_STATE_VIEWPORT)
        put32(dyn_states + 4, DYNAMIC_STATE_SCISSOR)
        var dyn = self.scratch(32)
        put32(dyn, TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO)
        put32(dyn + 20, 2)
        put64(dyn + 24, dyn_states)

        var color_fmt_ptr = self.scratch(8)
        put32(color_fmt_ptr, color_format)
        var pr_info = self.scratch(40)
        put32(pr_info, TYPE_PIPELINE_RENDERING_CREATE_INFO)
        put32(pr_info + 20, UInt32(1) if has_color else UInt32(0))
        put64(pr_info + 24, color_fmt_ptr if has_color else 0)
        put32(pr_info + 32, depth_format)

        var gp = self.scratch(144)
        put32(gp, TYPE_GRAPHICS_PIPELINE_CREATE_INFO)
        put64(gp + 8, pr_info)
        put32(gp + 20, UInt32(stage_count))
        put64(gp + 24, stages)
        put64(gp + 32, vi)
        put64(gp + 40, ia)
        put64(gp + 56, vp)
        put64(gp + 64, rs)
        put64(gp + 72, ms)
        put64(gp + 80, ds)
        put64(gp + 88, cb)
        put64(gp + 96, dyn)
        put64(gp + 104, pipeline_layout)
        put32(gp + 128, 0xFFFFFFFF)

        var res = call6(self.device_call("vkCreateGraphicsPipelines"), self.device, self.pipeline_cache, 1, gp, 0, slot)
        var pipe = get64(slot)
        _ = call3(self.device_call("vkDestroyShaderModule"), self.device, v_mod, 0)
        if f_mod != 0:
            _ = call3(self.device_call("vkDestroyShaderModule"), self.device, f_mod, 0)
        if not self.check(res, "vkCreateGraphicsPipelines"):
            return 0
        if pipe != 0:
            self.pso_cache_dirty = True
        return pipe

    def destroy_pipeline(mut self, pipeline: Int):
        if pipeline != 0:
            self.rewind()
            _ = call3(self.device_call("vkDestroyPipeline"), self.device, pipeline, 0)

    def init_pipeline_cache(mut self, path: String = "") -> Bool:
        if self.device == 0 or self.pipeline_cache != 0:
            return False
        self.rewind()
        var info = self.scratch(40)
        put32(info, TYPE_PIPELINE_CACHE_CREATE_INFO)
        put64(info + 8, 0)
        put32(info + 16, 0)
        var has_data = False
        var data = List[UInt8]()
        if path.byte_length() > 0:
            data = read_bytes(path)
            if len(data) >= 32:
                has_data = True
        if has_data:
            put64(info + 24, len(data))
            put64(info + 32, Int(data.unsafe_ptr()))
        else:
            put64(info + 24, 0)
            put64(info + 32, 0)
        var slot = self.scratch(8)
        var res = call4(self.device_call("vkCreatePipelineCache"), self.device, info, 0, slot)
        if not self.check(res, "vkCreatePipelineCache"):
            return False
        self.pipeline_cache = get64(slot)
        self.pso_cache_dirty = False
        self.initial_pso_cache_bytes = len(data) if has_data else 0
        return True

    def save_pipeline_cache(mut self, path: String) -> Bool:
        if self.device == 0 or self.pipeline_cache == 0 or path.byte_length() == 0:
            return False
        if not self.pso_cache_dirty:
            return True
        self.rewind()
        var size_slot = self.scratch(8)
        put64(size_slot, 0)
        var res = call4(self.device_call("vkGetPipelineCacheData"), self.device, self.pipeline_cache, size_slot, 0)
        if not self.check(res, "vkGetPipelineCacheData(size)"):
            return False
        var sz = get64(size_slot)
        if sz <= 0:
            return False
        if self.initial_pso_cache_bytes > 0 and sz < self.initial_pso_cache_bytes:
            return True
        var data = List[UInt8](length=sz, fill=0)
        res = call4(self.device_call("vkGetPipelineCacheData"), self.device, self.pipeline_cache, size_slot, Int(data.unsafe_ptr()))
        if not self.check(res, "vkGetPipelineCacheData(data)"):
            return False
        self.pso_cache_dirty = False
        self.initial_pso_cache_bytes = sz
        return write_bytes(path, data)

    def destroy_aaa_descriptors(mut self, pool: Int, dsl: Int, pipeline_layout: Int):
        self.rewind()
        if pool != 0:
            _ = call3(self.device_call("vkDestroyDescriptorPool"), self.device, pool, 0)
        if pipeline_layout != 0:
            _ = call3(self.device_call("vkDestroyPipelineLayout"), self.device, pipeline_layout, 0)
        if dsl != 0:
            _ = call3(self.device_call("vkDestroyDescriptorSetLayout"), self.device, dsl, 0)

    def begin_rendering(
        mut self,
        frame: Int,
        rx: Int,
        ry: Int,
        rw: Int,
        rh: Int,
        has_color: Bool,
        color_view: Int,
        clear_color: Bool,
        clear_u0: UInt32,
        clear_u1: UInt32,
        has_depth: Bool,
        depth_view: Int,
        clear_depth: Bool,
        depth_clear_val: Float32 = 0.0,
        clear_u2: UInt32 = 0,
        clear_u3: UInt32 = 0,
        flags: UInt32 = 0,
        color_store: Bool = True,
        depth_store: Bool = True,
        color_load_dont_care: Bool = False,
    ):
        self._auto_flush_barriers(frame)
        self.rewind()
        var color_att = self.scratch(72)
        if has_color:
            put32(color_att, TYPE_RENDERING_ATTACHMENT_INFO)
            put64(color_att + 16, color_view)
            put32(color_att + 24, LAYOUT_COLOR_ATTACHMENT)
            put32(
                color_att + 44,
                LOAD_OP_CLEAR if clear_color else (LOAD_OP_DONT_CARE if color_load_dont_care else LOAD_OP_LOAD),
            )
            put32(color_att + 48, STORE_OP_STORE if color_store else STORE_OP_DONT_CARE)
            put32(color_att + 52, clear_u0)
            put32(color_att + 56, clear_u1)
            put32(color_att + 60, clear_u2)
            put32(color_att + 64, clear_u3)

        var depth_att = self.scratch(72)
        if has_depth:
            put32(depth_att, TYPE_RENDERING_ATTACHMENT_INFO)
            put64(depth_att + 16, depth_view)
            put32(depth_att + 24, LAYOUT_DEPTH_ATTACHMENT)
            put32(depth_att + 44, LOAD_OP_CLEAR if clear_depth else LOAD_OP_LOAD)
            put32(depth_att + 48, STORE_OP_STORE if depth_store else STORE_OP_DONT_CARE)
            put_float(depth_att + 52, depth_clear_val)

        var r_info = self.scratch(72)
        put32(r_info, TYPE_RENDERING_INFO)
        put32(r_info + 16, flags)
        put32(r_info + 20, UInt32(rx))
        put32(r_info + 24, UInt32(ry))
        put32(r_info + 28, UInt32(rw))
        put32(r_info + 32, UInt32(rh))
        put32(r_info + 36, 1)  # layerCount = 1
        put32(r_info + 44, UInt32(1) if has_color else UInt32(0))
        put64(r_info + 48, color_att if has_color else 0)
        put64(r_info + 56, depth_att if has_depth else 0)
        var fn_br = self.fn_begin_rendering if self.fn_begin_rendering != 0 else self.device_call("vkCmdBeginRendering")
        if fn_br == 0:
            fn_br = self.device_call("vkCmdBeginRenderingKHR")
        _ = call2(fn_br, self.command_buffers[frame], r_info)

    def end_rendering(mut self, frame: Int):
        self.rewind()
        var fn_er = self.fn_end_rendering if self.fn_end_rendering != 0 else self.device_call("vkCmdEndRendering")
        if fn_er == 0:
            fn_er = self.device_call("vkCmdEndRenderingKHR")
        _ = call1(fn_er, self.command_buffers[frame])

    def set_viewport_and_scissor(mut self, frame: Int, x: Int, y: Int, w: Int, h: Int, flip_y: Bool = True):
        self.rewind()
        var vp = self.scratch(24)
        put_float(vp + 0, Float32(x))
        put_float(vp + 4, Float32(y + h) if flip_y else Float32(y))
        put_float(vp + 8, Float32(w))
        put_float(vp + 12, Float32(-h) if flip_y else Float32(h))
        put_float(vp + 16, Float32(0.0))
        put_float(vp + 20, Float32(1.0))
        var fn_vp = self.fn_cmd_set_viewport if self.fn_cmd_set_viewport != 0 else self.device_call("vkCmdSetViewport")
        _ = call4(fn_vp, self.command_buffers[frame], 0, 1, vp)

        var sc = self.scratch(16)
        put32(sc + 0, UInt32(x))
        put32(sc + 4, UInt32(y))
        put32(sc + 8, UInt32(w))
        put32(sc + 12, UInt32(h))
        var fn_sc = self.fn_cmd_set_scissor if self.fn_cmd_set_scissor != 0 else self.device_call("vkCmdSetScissor")
        _ = call4(fn_sc, self.command_buffers[frame], 0, 1, sc)

    def bind_graphics_pipeline(
        mut self,
        frame: Int,
        pipeline: Int,
        pipeline_layout: Int,
        descriptor_set: Int,
        push: List[UInt32],
    ):
        self.rewind()
        var commands = self.command_buffers[frame]
        var sets = self.scratch(8)
        put64(sets, descriptor_set)
        var all_stages = Int(STAGE_VERTEX_SHADER | STAGE_FRAGMENT_SHADER | STAGE_COMPUTE_SHADER)
        _ = call3(self.fn_bind_pipeline, commands, BIND_POINT_GRAPHICS, pipeline)
        _ = call8(self.fn_bind_descriptor_sets, commands, BIND_POINT_GRAPHICS, pipeline_layout, 0, 1, sets, 0, 0)
        if len(push) > 0:
            _ = call6(self.fn_push_constants, commands, pipeline_layout, all_stages, 0, len(push) * 4, Int(push.unsafe_ptr()))

    def dispatch_aaa(
        mut self,
        frame: Int,
        pipeline: Int,
        pipeline_layout: Int,
        descriptor_set: Int,
        push: List[UInt32],
        groups_x: Int,
        groups_y: Int,
        groups_z: Int = 1,
    ):
        self._auto_flush_barriers(frame)
        self.rewind()
        var commands = self.command_buffers[frame]
        var sets = self.scratch(8)
        put64(sets, descriptor_set)
        var all_stages = Int(STAGE_VERTEX_SHADER | STAGE_FRAGMENT_SHADER | STAGE_COMPUTE_SHADER)
        _ = call3(self.fn_bind_pipeline, commands, BIND_POINT_COMPUTE, pipeline)
        _ = call8(self.fn_bind_descriptor_sets, commands, BIND_POINT_COMPUTE, pipeline_layout, 0, 1, sets, 0, 0)
        if len(push) > 0:
            _ = call6(self.fn_push_constants, commands, pipeline_layout, all_stages, 0, len(push) * 4, Int(push.unsafe_ptr()))
        _ = call4(self.fn_dispatch, commands, max(1, groups_x), max(1, groups_y), max(1, groups_z))

    def dispatch_indirect_aaa(
        mut self,
        frame: Int,
        pipeline: Int,
        pipeline_layout: Int,
        descriptor_set: Int,
        push: List[UInt32],
        arguments: GpuBuffer,
        offset: Int = 0,
    ):
        self._auto_flush_barriers(frame)
        self.rewind()
        var commands = self.command_buffers[frame]
        var sets = self.scratch(8)
        put64(sets, descriptor_set)
        var all_stages = Int(STAGE_VERTEX_SHADER | STAGE_FRAGMENT_SHADER | STAGE_COMPUTE_SHADER)
        _ = call3(self.fn_bind_pipeline, commands, BIND_POINT_COMPUTE, pipeline)
        _ = call8(self.fn_bind_descriptor_sets, commands, BIND_POINT_COMPUTE, pipeline_layout, 0, 1, sets, 0, 0)
        if len(push) > 0:
            _ = call6(self.fn_push_constants, commands, pipeline_layout, all_stages, 0, len(push) * 4, Int(push.unsafe_ptr()))
        _ = call3(self.fn_dispatch_indirect, commands, arguments.vk_buffer, offset)

    def draw(mut self, frame: Int, vertex_count: Int, instance_count: Int = 1, first_vertex: Int = 0, first_instance: Int = 0):
        self._auto_flush_barriers(frame)
        self.rewind()
        var fn_dr = self.fn_cmd_draw if self.fn_cmd_draw != 0 else self.device_call("vkCmdDraw")
        _ = call5(
            fn_dr,
            self.command_buffers[frame],
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        )

    def draw_indirect(
        mut self,
        frame: Int,
        indirect_buf: GpuBuffer,
        indirect_offset: Int,
        draw_count: Int,
        stride: Int = 16,
    ):
        if draw_count <= 0:
            return
        self.rewind()
        var fn_di = self.fn_draw_indirect if self.fn_draw_indirect != 0 else self.device_call("vkCmdDrawIndirect")
        _ = call5(
            fn_di,
            self.command_buffers[frame],
            indirect_buf.vk_buffer,
            indirect_offset,
            draw_count,
            stride,
        )

    def bind_vertex_buffer(
        mut self,
        frame: Int,
        buffer: GpuBuffer,
        offset: Int = 0,
        binding: Int = 0,
    ):
        """Binds a vertex `VkBuffer` at `binding` via cached `vkCmdBindVertexBuffers`."""
        self.rewind()
        var bufs = self.scratch(8)
        var offs = self.scratch(8)
        put64(bufs, buffer.vk_buffer)
        put64(offs, offset)
        var fn_bvb = (
            self.fn_cmd_bind_vertex_buffers
            if self.fn_cmd_bind_vertex_buffers != 0
            else self.device_call("vkCmdBindVertexBuffers")
        )
        _ = call5(fn_bvb, self.command_buffers[frame], binding, 1, bufs, offs)

    def bind_index_buffer(
        mut self,
        frame: Int,
        buffer: GpuBuffer,
        offset: Int = 0,
        index_type: UInt32 = INDEX_TYPE_UINT32,
    ):
        """Binds the GPU index buffer for hardware indexed rasterization."""
        self.rewind()
        var fn_bib = (
            self.fn_cmd_bind_index_buffer
            if self.fn_cmd_bind_index_buffer != 0
            else self.device_call("vkCmdBindIndexBuffer")
        )
        _ = call4(
            fn_bib,
            self.command_buffers[frame],
            buffer.vk_buffer,
            offset,
            Int(index_type),
        )

    def set_push_word(mut self, frame: Int, pipeline_layout: Int, word: Int, value: UInt32):
        self.rewind()
        var addr = self.scratch(4)
        put32(addr, value)
        var stages = Int(STAGE_VERTEX_SHADER | STAGE_FRAGMENT_SHADER | STAGE_COMPUTE_SHADER)
        _ = call6(self.fn_push_constants, self.command_buffers[frame], pipeline_layout, stages, word * 4, 4, addr)

    def draw_indexed(mut self, frame: Int, index_count: Int, instance_count: Int, first_index: Int, first_instance: Int):
        self._auto_flush_barriers(frame)
        self.rewind()
        var fn_di = (
            self.fn_cmd_draw_indexed if self.fn_cmd_draw_indexed != 0 else self.device_call("vkCmdDrawIndexed")
        )
        _ = call6(
            fn_di, self.command_buffers[frame],
            index_count, instance_count, first_index, 0, first_instance,
        )

    def draw_indexed_indirect(
        mut self,
        frame: Int,
        indirect_buf: GpuBuffer,
        indirect_offset: Int,
        draw_count: Int,
        stride: Int = 20,
    ):
        """Issues vkCmdDrawIndexedIndirect with 20-byte VkDrawIndexedIndirectCommand records."""
        if draw_count <= 0:
            return
        self._auto_flush_barriers(frame)
        self.rewind()
        var fn_dii = self.fn_draw_indexed_indirect if self.fn_draw_indexed_indirect != 0 else self.device_call("vkCmdDrawIndexedIndirect")
        _ = call5(
            fn_dii,
            self.command_buffers[frame],
            indirect_buf.vk_buffer,
            indirect_offset,
            draw_count,
            stride,
        )

    def draw_indexed_indirect_count(
        mut self,
        frame: Int,
        indirect_buf: GpuBuffer,
        indirect_offset: Int,
        count_buf: GpuBuffer,
        count_offset: Int,
        max_draw_count: Int,
        stride: Int = 20,
    ):
        """Issues vkCmdDrawIndexedIndirectCount with hardware count buffer, falling back to vkCmdDrawIndexedIndirect."""
        self._auto_flush_barriers(frame)
        self.rewind()
        if self.has_draw_indirect_count:
            var fn_diic = (
                self.fn_draw_indexed_indirect_count
                if self.fn_draw_indexed_indirect_count != 0
                else self.device_call("vkCmdDrawIndexedIndirectCount")
            )
            _ = call7(
                fn_diic,
                self.command_buffers[frame],
                indirect_buf.vk_buffer,
                indirect_offset,
                count_buf.vk_buffer,
                count_offset,
                max_draw_count,
                stride,
            )
        else:
            var fn_dii = (
                self.fn_draw_indexed_indirect
                if self.fn_draw_indexed_indirect != 0
                else self.device_call("vkCmdDrawIndexedIndirect")
            )
            _ = call5(
                fn_dii,
                self.command_buffers[frame],
                indirect_buf.vk_buffer,
                indirect_offset,
                max_draw_count,
                stride,
            )

    def copy_buffer(
        mut self,
        frame: Int,
        src: GpuBuffer,
        src_offset: Int,
        dst: GpuBuffer,
        dst_offset: Int,
        byte_count: Int,
    ):
        if byte_count <= 0 or src.vk_buffer == 0 or dst.vk_buffer == 0:
            return
        self._auto_flush_barriers(frame)
        self.rewind()
        var region = self.scratch(24)
        put64(region + 0, src_offset)
        put64(region + 8, dst_offset)
        put64(region + 16, byte_count)
        var fn_cb = self.fn_copy_buffer if self.fn_copy_buffer != 0 else self.device_call("vkCmdCopyBuffer")
        _ = call5(
            fn_cb,
            self.command_buffers[frame],
            src.vk_buffer,
            dst.vk_buffer,
            1,
            region,
        )

    def copy_buffer_strided(
        mut self,
        frame: Int,
        src: GpuBuffer,
        src_base: Int,
        src_stride: Int,
        dst: GpuBuffer,
        dst_base: Int,
        dst_stride: Int,
        elem_bytes: Int,
        count: Int,
    ):
        """Coalesces `count` strided buffer copies into a single `vkCmdCopyBuffer` call."""
        if count <= 0 or elem_bytes <= 0 or src.vk_buffer == 0 or dst.vk_buffer == 0:
            return
        self._auto_flush_barriers(frame)
        self.rewind()
        var regions = self.scratch(24 * count)
        for i in range(count):
            put64(regions + i * 24 + 0, src_base + i * src_stride)
            put64(regions + i * 24 + 8, dst_base + i * dst_stride)
            put64(regions + i * 24 + 16, elem_bytes)
        var fn_cb = self.fn_copy_buffer if self.fn_copy_buffer != 0 else self.device_call("vkCmdCopyBuffer")
        _ = call5(
            fn_cb,
            self.command_buffers[frame],
            src.vk_buffer,
            dst.vk_buffer,
            count,
            regions,
        )

    def fill_buffer(
        mut self,
        frame: Int,
        dst: GpuBuffer,
        dst_offset: Int,
        byte_count: Int,
        data: UInt32 = 0,
    ):
        """Fills `dst[dst_offset .. +byte_count]` on the GPU via cached `vkCmdFillBuffer` (4-byte aligned)."""
        if byte_count <= 0 or dst.vk_buffer == 0:
            return
        self._auto_flush_barriers(frame)
        self.rewind()
        var fn_fb = self.fn_cmd_fill_buffer if self.fn_cmd_fill_buffer != 0 else self.device_call("vkCmdFillBuffer")
        _ = call5(
            fn_fb,
            self.command_buffers[frame],
            dst.vk_buffer,
            dst_offset,
            byte_count,
            Int(data),
        )

    def draw_indirect_count(
        mut self,
        frame: Int,
        indirect_buf: GpuBuffer,
        indirect_offset: Int,
        count_buf: GpuBuffer,
        count_offset: Int,
        max_draw_count: Int,
        stride: Int = 16,
    ):
        self.rewind()
        if self.has_draw_indirect_count:
            var fn_dic = (
                self.fn_draw_indirect_count
                if self.fn_draw_indirect_count != 0
                else self.device_call("vkCmdDrawIndirectCount")
            )
            _ = call7(
                fn_dic,
                self.command_buffers[frame],
                indirect_buf.vk_buffer,
                indirect_offset,
                count_buf.vk_buffer,
                count_offset,
                max_draw_count,
                stride,
            )
        else:
            var fn_di = (
                self.fn_draw_indirect
                if self.fn_draw_indirect != 0
                else self.device_call("vkCmdDrawIndirect")
            )
            _ = call5(
                fn_di,
                self.command_buffers[frame],
                indirect_buf.vk_buffer,
                indirect_offset,
                max_draw_count,
                stride,
            )

    # Hardware Ray-Tracing Acceleration Structures (BLAS + TLAS)
    def build_blas_triangles(
        mut self,
        frame: Int,
        vertex_addr: UInt64,
        vertex_stride: Int,
        max_vertex: Int,
        index_addr: UInt64,
        triangle_count: Int,
        mut scratch_out: GpuBuffer,
        allow_update: Bool = False,
        allow_compaction: Bool = False,
    ) -> VulkanAccelStruct:
        var out = VulkanAccelStruct()
        if not self.has_ray_query or triangle_count <= 0:
            return out^
        var as_flags = (
            BUILD_AS_PREFER_FAST_TRACE_KHR
            | (BUILD_AS_ALLOW_UPDATE_KHR if allow_update else UInt32(0))
            | (BUILD_AS_ALLOW_COMPACTION_KHR if allow_compaction else UInt32(0))
        )
        self.rewind()
        var geom = self.scratch(96)
        put32(geom, TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
        put32(geom + 16, GEOMETRY_TYPE_TRIANGLES_KHR)
        # Embedded VkAccelerationStructureGeometryTrianglesDataKHR at geom + 24
        put32(geom + 24 + 0, TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR)
        put32(geom + 24 + 16, FORMAT_R32G32B32_SFLOAT)
        put64(geom + 24 + 24, Int(vertex_addr))
        put64(geom + 24 + 32, vertex_stride)
        put32(geom + 24 + 40, UInt32(max_vertex))
        put32(geom + 24 + 44, INDEX_TYPE_UINT32)
        put64(geom + 24 + 48, Int(index_addr))
        put32(geom + 88, GEOMETRY_OPAQUE_BIT_KHR)

        var build_info = self.scratch(80)
        put32(build_info, TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR)
        put32(build_info + 16, AS_TYPE_BOTTOM_LEVEL_KHR)
        put32(build_info + 20, as_flags)
        put32(build_info + 24, BUILD_AS_MODE_BUILD_KHR)
        put32(build_info + 48, 1)
        put64(build_info + 56, geom)

        var prim_cnt = self.scratch(8)
        put32(prim_cnt, UInt32(triangle_count))
        var sizes = self.scratch(40)
        put32(sizes, TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR)
        _ = call5(
            self.device_call("vkGetAccelerationStructureBuildSizesKHR"),
            self.device,
            BUILD_AS_TYPE_DEVICE_KHR,
            build_info,
            prim_cnt,
            sizes,
        )
        var as_bytes = max(4096, get64(sizes + 16))
        var scratch_bytes = max(4096, max(get64(sizes + 24), get64(sizes + 32)) + 256)

        var as_buf = self.create_buffer_bda(
            as_bytes,
            extra_usage=BUFFER_USAGE_AS_STORAGE_KHR | BUFFER_USAGE_DEVICE_ADDRESS,
            host_visible=False,
        )
        if scratch_out.size < scratch_bytes:
            if scratch_out.size > 0:
                self.destroy_buffer(scratch_out)
            scratch_out = self.create_buffer_bda(
                scratch_bytes,
                extra_usage=BUFFER_USAGE_DEVICE_ADDRESS,
                host_visible=False,
            )
        var scratch_addr = (self.buffer_device_address(scratch_out) + 255) & ~UInt64(255)

        self.rewind()
        var create_info = self.scratch(64)
        put32(create_info, TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR)
        put64(create_info + 24, as_buf.vk_buffer)
        put64(create_info + 40, as_bytes)
        put32(create_info + 48, AS_TYPE_BOTTOM_LEVEL_KHR)
        var slot = self.scratch(8)
        if not self.check(call4(self.device_call("vkCreateAccelerationStructureKHR"), self.device, create_info, 0, slot), "vkCreateAccelerationStructureKHR(BLAS)"):
            self.destroy_buffer(as_buf)
            return out^
        var handle = get64(slot)

        # Re-populate build_info after create_buffer_bda rewound scratch arena
        self.rewind()
        var geom2 = self.scratch(96)
        put32(geom2, TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
        put32(geom2 + 16, GEOMETRY_TYPE_TRIANGLES_KHR)
        put32(geom2 + 24 + 0, TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR)
        put32(geom2 + 24 + 16, FORMAT_R32G32B32_SFLOAT)
        put64(geom2 + 24 + 24, Int(vertex_addr))
        put64(geom2 + 24 + 32, vertex_stride)
        put32(geom2 + 24 + 40, UInt32(max_vertex))
        put32(geom2 + 24 + 44, INDEX_TYPE_UINT32)
        put64(geom2 + 24 + 48, Int(index_addr))
        put32(geom2 + 88, GEOMETRY_OPAQUE_BIT_KHR)

        var binfo2 = self.scratch(80)
        put32(binfo2, TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR)
        put32(binfo2 + 16, AS_TYPE_BOTTOM_LEVEL_KHR)
        put32(binfo2 + 20, as_flags)
        put32(binfo2 + 24, BUILD_AS_MODE_BUILD_KHR)
        put64(binfo2 + 40, handle)
        put32(binfo2 + 48, 1)
        put64(binfo2 + 56, geom2)
        put64(binfo2 + 72, Int(scratch_addr))

        var range_info = self.scratch(16)
        put32(range_info, UInt32(triangle_count))
        var pp_range = self.scratch(8)
        put64(pp_range, range_info)
        _ = call4(self.device_call("vkCmdBuildAccelerationStructuresKHR"), self.command_buffers[frame], 1, binfo2, pp_range)

        self.rewind()
        var addr_info = self.scratch(24)
        put32(addr_info, TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR)
        put64(addr_info + 16, handle)
        comptime CallASDA = def(Int, Int) thin abi("C") -> UInt64
        var fn_asda = self.device_call("vkGetAccelerationStructureDeviceAddressKHR")
        var as_da = Pointer(to=fn_asda).unsafe_bitcast[CallASDA]()[unsafe_offset=0](self.device, addr_info)

        out.handle = handle
        out.buffer = as_buf^
        out.device_address = as_da
        if self.ctrl_ptr != 0:
            _vk_ctrl_ptr(self.ctrl_ptr)[unsafe_offset=0].ref_count += 1
            out.ctrl_ptr = self.ctrl_ptr
        return out^

    def create_as_compacted_size_query_pool(mut self, count: Int) -> Int:
        """Creates a `VkQueryPool` for `VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR`."""
        if not self.has_ray_query or self.device == 0 or count <= 0:
            return 0
        self.rewind()
        var info = self.scratch(32)
        put32(info, TYPE_QUERY_POOL_CREATE_INFO)
        put32(info + 20, QUERY_TYPE_AS_COMPACTED_SIZE_KHR)
        put32(info + 24, UInt32(count))
        var slot = self.scratch(8)
        if not self.check(call4(self.device_call("vkCreateQueryPool"), self.device, info, 0, slot), "vkCreateQueryPool(AS-compact)"):
            return 0
        return get64(slot)

    def destroy_query_pool_handle(mut self, query_pool: Int):
        if self.device != 0 and query_pool != 0:
            _ = call3(self.device_call("vkDestroyQueryPool"), self.device, query_pool, 0)

    def cmd_write_as_compacted_size(
        mut self,
        frame: Int,
        accel: VulkanAccelStruct,
        query_pool: Int,
        query_index: Int,
    ):
        """Records `vkCmdResetQueryPool` + `vkCmdWriteAccelerationStructuresPropertiesKHR` for BLAS compaction."""
        if not self.has_ray_query or accel.handle == 0 or query_pool == 0:
            return
        self.rewind()
        var cmd = self.command_buffers[frame]
        _ = call4(self.fn_reset_query_pool, cmd, query_pool, query_index, 1)
        var p_as = self.scratch(8)
        put64(p_as, accel.handle)
        _ = call6(
            self.device_call("vkCmdWriteAccelerationStructuresPropertiesKHR"),
            cmd,
            1,
            p_as,
            Int(QUERY_TYPE_AS_COMPACTED_SIZE_KHR),
            query_pool,
            query_index,
        )

    def read_as_compacted_size(mut self, query_pool: Int, query_index: Int) -> Int:
        """Reads back the 64-bit compacted BLAS byte size from `query_pool[query_index]` (`0` if unavailable)."""
        if not self.has_ray_query or self.device == 0 or query_pool == 0:
            return 0
        self.rewind()
        var slot = self.scratch(8)
        put64(slot, 0)
        # flags = VK_QUERY_RESULT_64_BIT (1) | VK_QUERY_RESULT_WAIT_BIT (2) = 3
        var rc = call8(self.fn_get_query_results, self.device, query_pool, query_index, 1, 8, slot, 8, 3)
        if rc != SUCCESS:
            return 0
        return get64(slot)

    def cmd_copy_as_compact(
        mut self,
        frame: Int,
        src: VulkanAccelStruct,
        compacted_bytes: Int,
    ) -> VulkanAccelStruct:
        """Allocates a compacted BLAS of `compacted_bytes` and records `vkCmdCopyAccelerationStructureKHR(COMPACT)`."""
        var out = VulkanAccelStruct()
        if not self.has_ray_query or src.handle == 0 or compacted_bytes <= 0:
            return out^
        var aligned_b = max(256, (compacted_bytes + 255) & ~255)
        var as_buf = self.create_buffer_bda(
            aligned_b,
            extra_usage=BUFFER_USAGE_AS_STORAGE_KHR | BUFFER_USAGE_DEVICE_ADDRESS,
            host_visible=False,
        )
        if as_buf.vk_buffer == 0:
            return out^
        self.rewind()
        var create_info = self.scratch(64)
        put32(create_info, TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR)
        put64(create_info + 24, as_buf.vk_buffer)
        put64(create_info + 40, aligned_b)
        put32(create_info + 48, AS_TYPE_BOTTOM_LEVEL_KHR)
        var slot = self.scratch(8)
        if not self.check(call4(self.device_call("vkCreateAccelerationStructureKHR"), self.device, create_info, 0, slot), "vkCreateAccelerationStructureKHR(BLAS-Compact)"):
            self.destroy_buffer(as_buf)
            return out^
        var handle = get64(slot)

        self.rewind()
        var copy_info = self.scratch(40)
        put32(copy_info, TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR)
        put64(copy_info + 16, src.handle)
        put64(copy_info + 24, handle)
        put32(copy_info + 32, COPY_AS_MODE_COMPACT_KHR)
        _ = call2(self.device_call("vkCmdCopyAccelerationStructureKHR"), self.command_buffers[frame], copy_info)

        self.rewind()
        var addr_info = self.scratch(24)
        put32(addr_info, TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR)
        put64(addr_info + 16, handle)
        comptime CallASDA = def(Int, Int) thin abi("C") -> UInt64
        var fn_asda = self.device_call("vkGetAccelerationStructureDeviceAddressKHR")
        var as_da = Pointer(to=fn_asda).unsafe_bitcast[CallASDA]()[unsafe_offset=0](self.device, addr_info)

        out.handle = handle
        out.buffer = as_buf^
        out.device_address = as_da
        if self.ctrl_ptr != 0:
            _vk_ctrl_ptr(self.ctrl_ptr)[unsafe_offset=0].ref_count += 1
            out.ctrl_ptr = self.ctrl_ptr
        return out^

    def refit_blas_triangles(
        mut self,
        frame: Int,
        accel: VulkanAccelStruct,
        vertex_addr: UInt64,
        vertex_stride: Int,
        max_vertex: Int,
        index_addr: UInt64,
        triangle_count: Int,
        scratch_buf: GpuBuffer,
        rebuild_static: Bool = False,
        opaque: Bool = True,
        scratch_offset: Int = 0,
        keep_updatable: Bool = False,
    ):
        """Records an in-place `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` refit (or full
        `BUILD_KHR` SAH rebuild when `rebuild_static=True`; pass `keep_updatable=True` so subsequent
        frames can continue fast refits) at a 256B-aligned `scratch_offset` slice."""
        if not self.has_ray_query or accel.handle == 0 or triangle_count <= 0 or scratch_buf.size == 0:
            return
        var scratch_addr = (self.buffer_device_address(scratch_buf) + UInt64(max(0, scratch_offset)) + 255) & ~UInt64(255)
        self.rewind()
        var geom = self.scratch(96)
        put32(geom, TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
        put32(geom + 16, GEOMETRY_TYPE_TRIANGLES_KHR)
        put32(geom + 24 + 0, TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR)
        put32(geom + 24 + 16, FORMAT_R32G32B32_SFLOAT)
        put64(geom + 24 + 24, Int(vertex_addr))
        put64(geom + 24 + 32, vertex_stride)
        put32(geom + 24 + 40, UInt32(max_vertex))
        put32(geom + 24 + 44, INDEX_TYPE_UINT32)
        put64(geom + 24 + 48, Int(index_addr))
        put32(geom + 88, GEOMETRY_OPAQUE_BIT_KHR if opaque else UInt32(0))

        var binfo = self.scratch(80)
        put32(binfo, TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR)
        put32(binfo + 16, AS_TYPE_BOTTOM_LEVEL_KHR)
        var allow_upd_bit = BUILD_AS_ALLOW_UPDATE_KHR if (not rebuild_static or keep_updatable) else UInt32(0)
        put32(binfo + 20, BUILD_AS_PREFER_FAST_TRACE_KHR | allow_upd_bit)
        put32(binfo + 24, BUILD_AS_MODE_BUILD_KHR if rebuild_static else BUILD_AS_MODE_UPDATE_KHR)
        put64(binfo + 32, 0 if rebuild_static else accel.handle)
        put64(binfo + 40, accel.handle)
        put32(binfo + 48, 1)
        put64(binfo + 56, geom)
        put64(binfo + 72, Int(scratch_addr))

        var range_info = self.scratch(16)
        put32(range_info, UInt32(triangle_count))
        var pp_range = self.scratch(8)
        put64(pp_range, range_info)
        _ = call4(self.device_call("vkCmdBuildAccelerationStructuresKHR"), self.command_buffers[frame], 1, binfo, pp_range)

    def build_tlas_instances(
        mut self,
        frame: Int,
        instances_addr: UInt64,
        instance_count: Int,
        mut scratch_out: GpuBuffer,
    ) -> VulkanAccelStruct:
        var out = VulkanAccelStruct()
        if not self.has_ray_query or instance_count < 0:
            return out^
        self.rewind()
        var geom = self.scratch(96)
        put32(geom, TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
        put32(geom + 16, GEOMETRY_TYPE_INSTANCES_KHR)
        put32(geom + 24 + 0, TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR)
        put64(geom + 24 + 24, Int(instances_addr))
        put32(geom + 88, GEOMETRY_OPAQUE_BIT_KHR)

        var build_info = self.scratch(80)
        put32(build_info, TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR)
        put32(build_info + 16, AS_TYPE_TOP_LEVEL_KHR)
        put32(build_info + 20, BUILD_AS_PREFER_FAST_TRACE_KHR | BUILD_AS_ALLOW_UPDATE_KHR)
        put32(build_info + 24, BUILD_AS_MODE_BUILD_KHR)
        put32(build_info + 48, 1)
        put64(build_info + 56, geom)

        var prim_cnt = self.scratch(8)
        put32(prim_cnt, UInt32(instance_count))
        var sizes = self.scratch(40)
        put32(sizes, TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR)
        _ = call5(
            self.device_call("vkGetAccelerationStructureBuildSizesKHR"),
            self.device,
            BUILD_AS_TYPE_DEVICE_KHR,
            build_info,
            prim_cnt,
            sizes,
        )
        var as_bytes = max(4096, get64(sizes + 16))
        var scratch_bytes = max(4096, get64(sizes + 32) + 256)

        var as_buf = self.create_buffer_bda(
            as_bytes,
            extra_usage=BUFFER_USAGE_AS_STORAGE_KHR | BUFFER_USAGE_DEVICE_ADDRESS,
            host_visible=False,
        )
        if scratch_out.size < scratch_bytes:
            if scratch_out.size > 0:
                self.destroy_buffer(scratch_out)
            scratch_out = self.create_buffer_bda(
                scratch_bytes,
                extra_usage=BUFFER_USAGE_DEVICE_ADDRESS,
                host_visible=False,
            )
        var scratch_addr = (self.buffer_device_address(scratch_out) + 255) & ~UInt64(255)

        self.rewind()
        var create_info = self.scratch(64)
        put32(create_info, TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR)
        put64(create_info + 24, as_buf.vk_buffer)
        put64(create_info + 40, as_bytes)
        put32(create_info + 48, AS_TYPE_TOP_LEVEL_KHR)
        var slot = self.scratch(8)
        if not self.check(call4(self.device_call("vkCreateAccelerationStructureKHR"), self.device, create_info, 0, slot), "vkCreateAccelerationStructureKHR(TLAS)"):
            self.destroy_buffer(as_buf)
            return out^
        var handle = get64(slot)

        self.rewind()
        var geom2 = self.scratch(96)
        put32(geom2, TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
        put32(geom2 + 16, GEOMETRY_TYPE_INSTANCES_KHR)
        put32(geom2 + 24 + 0, TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR)
        put64(geom2 + 24 + 24, Int(instances_addr))
        put32(geom2 + 88, GEOMETRY_OPAQUE_BIT_KHR)

        var binfo2 = self.scratch(80)
        put32(binfo2, TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR)
        put32(binfo2 + 16, AS_TYPE_TOP_LEVEL_KHR)
        put32(binfo2 + 20, BUILD_AS_PREFER_FAST_TRACE_KHR)
        put32(binfo2 + 24, BUILD_AS_MODE_BUILD_KHR)
        put64(binfo2 + 40, handle)
        put32(binfo2 + 48, 1)
        put64(binfo2 + 56, geom2)
        put64(binfo2 + 72, Int(scratch_addr))

        var range_info = self.scratch(16)
        put32(range_info, UInt32(instance_count))
        var pp_range = self.scratch(8)
        put64(pp_range, range_info)
        _ = call4(self.device_call("vkCmdBuildAccelerationStructuresKHR"), self.command_buffers[frame], 1, binfo2, pp_range)

        out.handle = handle
        out.buffer = as_buf^
        if self.ctrl_ptr != 0:
            _vk_ctrl_ptr(self.ctrl_ptr)[unsafe_offset=0].ref_count += 1
            out.ctrl_ptr = self.ctrl_ptr
        return out^

    def ensure_tlas_capacity(
        mut self,
        mut tlas: VulkanAccelStruct,
        instances_addr: UInt64,
        max_instances_cap: Int,
        mut scratch_out: GpuBuffer,
    ) -> Bool:
        """Ensures `tlas` and `scratch_out` have sufficient capacity for up to `max_instances_cap` instances.
        Returns `True` if a new `VkAccelerationStructureKHR` handle was allocated (requiring descriptor update)."""
        if not self.has_ray_query or max_instances_cap <= 0:
            return False
        self.rewind()
        var geom = self.scratch(96)
        put32(geom, TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
        put32(geom + 16, GEOMETRY_TYPE_INSTANCES_KHR)
        put32(geom + 24 + 0, TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR)
        put64(geom + 24 + 24, Int(instances_addr))
        put32(geom + 88, GEOMETRY_OPAQUE_BIT_KHR)

        var build_info = self.scratch(80)
        put32(build_info, TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR)
        put32(build_info + 16, AS_TYPE_TOP_LEVEL_KHR)
        put32(build_info + 20, BUILD_AS_PREFER_FAST_TRACE_KHR | BUILD_AS_ALLOW_UPDATE_KHR)
        put32(build_info + 24, BUILD_AS_MODE_BUILD_KHR)
        put32(build_info + 48, 1)
        put64(build_info + 56, geom)

        var prim_cnt = self.scratch(8)
        put32(prim_cnt, UInt32(max_instances_cap))
        var sizes = self.scratch(40)
        put32(sizes, TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR)
        _ = call5(
            self.device_call("vkGetAccelerationStructureBuildSizesKHR"),
            self.device,
            BUILD_AS_TYPE_DEVICE_KHR,
            build_info,
            prim_cnt,
            sizes,
        )
        var as_bytes = max(4096, get64(sizes + 16))
        var scratch_bytes = max(4096, get64(sizes + 32) + 256)

        if scratch_out.size < scratch_bytes:
            if scratch_out.size > 0:
                self.destroy_buffer(scratch_out)
            scratch_out = self.create_buffer_bda(
                scratch_bytes,
                extra_usage=BUFFER_USAGE_DEVICE_ADDRESS,
                host_visible=False,
            )

        if tlas.handle != 0 and tlas.buffer.size >= as_bytes:
            return False

        if tlas.handle != 0:
            self.destroy_accel_struct(tlas)

        var as_buf = self.create_buffer_bda(
            as_bytes,
            extra_usage=BUFFER_USAGE_AS_STORAGE_KHR | BUFFER_USAGE_DEVICE_ADDRESS,
            host_visible=False,
        )
        self.rewind()
        var create_info = self.scratch(64)
        put32(create_info, TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR)
        put64(create_info + 24, as_buf.vk_buffer)
        put64(create_info + 40, as_bytes)
        put32(create_info + 48, AS_TYPE_TOP_LEVEL_KHR)
        var slot = self.scratch(8)
        if not self.check(call4(self.device_call("vkCreateAccelerationStructureKHR"), self.device, create_info, 0, slot), "vkCreateAccelerationStructureKHR(TLAS)"):
            self.destroy_buffer(as_buf)
            return False
        tlas.handle = get64(slot)
        tlas.buffer = as_buf^
        if self.ctrl_ptr != 0 and tlas.ctrl_ptr == 0:
            _vk_ctrl_ptr(self.ctrl_ptr)[unsafe_offset=0].ref_count += 1
            tlas.ctrl_ptr = self.ctrl_ptr
        return True

    def record_build_tlas(
        mut self,
        frame: Int,
        tlas: VulkanAccelStruct,
        instances_addr: UInt64,
        instance_count: Int,
        scratch_buf: GpuBuffer,
        update_in_place: Bool = False,
    ):
        """Records an inline `vkCmdBuildAccelerationStructuresKHR` into `tlas` (`BUILD_AS_MODE_UPDATE_KHR` fast-path when `update_in_place=True`)."""
        if not self.has_ray_query or tlas.handle == 0 or instance_count < 0 or scratch_buf.size == 0:
            return
        var scratch_addr = (self.buffer_device_address(scratch_buf) + 255) & ~UInt64(255)
        self.rewind()
        var geom = self.scratch(96)
        put32(geom, TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
        put32(geom + 16, GEOMETRY_TYPE_INSTANCES_KHR)
        put32(geom + 24 + 0, TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR)
        put64(geom + 24 + 24, Int(instances_addr))
        put32(geom + 88, GEOMETRY_OPAQUE_BIT_KHR)

        var binfo = self.scratch(80)
        put32(binfo, TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR)
        put32(binfo + 16, AS_TYPE_TOP_LEVEL_KHR)
        put32(binfo + 20, BUILD_AS_PREFER_FAST_TRACE_KHR | BUILD_AS_ALLOW_UPDATE_KHR)
        put32(binfo + 24, BUILD_AS_MODE_UPDATE_KHR if update_in_place else BUILD_AS_MODE_BUILD_KHR)
        put64(binfo + 32, tlas.handle if update_in_place else 0)
        put64(binfo + 40, tlas.handle)
        put32(binfo + 48, 1)
        put64(binfo + 56, geom)
        put64(binfo + 72, Int(scratch_addr))

        var range_info = self.scratch(16)
        put32(range_info, UInt32(instance_count))
        var pp_range = self.scratch(8)
        put64(pp_range, range_info)
        _ = call4(self.device_call("vkCmdBuildAccelerationStructuresKHR"), self.command_buffers[frame], 1, binfo, pp_range)

    def destroy_accel_struct(mut self, mut accel: VulkanAccelStruct):
        if accel.handle != 0 and self.device != 0:
            self.rewind()
            _ = call3(self.device_call("vkDestroyAccelerationStructureKHR"), self.device, accel.handle, 0)
        accel.handle = 0
        if accel.buffer.size > 0:
            self.destroy_buffer(accel.buffer)
            accel.buffer = GpuBuffer()
        accel.device_address = 0
        if accel.ctrl_ptr != 0:
            ref ctrl = _vk_ctrl_ptr(accel.ctrl_ptr)[unsafe_offset=0]
            ctrl.ref_count -= 1
            if ctrl.ref_count <= 0:
                _vk_ctrl_free_block(accel.ctrl_ptr)
            accel.ctrl_ptr = 0
