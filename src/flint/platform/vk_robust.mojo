"""Vulkan robustness state: device loss, out-of-memory, VRAM budgets and fault injection.

`VulkanGpu` owns one `VkRobustState`. Every failing Vulkan result goes through
`note_result`, which latches `VK_ERROR_DEVICE_LOST` (after which submits, waits
and acquires refuse to touch the device) and counts out-of-memory results so
callers can degrade instead of crashing.

`VkFaultHook` is the test seam: it can declare the device lost on the Nth submit
or fail the next N `vkAllocateMemory` calls as `VK_ERROR_OUT_OF_DEVICE_MEMORY`,
so the recovery paths run on a healthy GPU without crashing the driver.

The state also remembers how the presentation surface was attached (Wayland,
XCB or KMS, plus the swapchain preferences) so a renderer recreating its device
after a loss can attach the same window again.
"""
from std.collections import List

comptime VK_ERROR_OUT_OF_HOST_MEMORY: Int32 = -1
comptime VK_ERROR_OUT_OF_DEVICE_MEMORY: Int32 = -2
comptime VK_ERROR_DEVICE_LOST: Int32 = -4
comptime VK_ERROR_SURFACE_LOST: Int32 = -1000000000
comptime VK_MAX_MEMORY_HEAPS: Int = 16
comptime VK_HEAP_DEVICE_LOCAL: UInt32 = 1

comptime VK_SURFACE_NONE: Int = 0
comptime VK_SURFACE_WAYLAND: Int = 1
comptime VK_SURFACE_XCB: Int = 2
comptime VK_SURFACE_DRM: Int = 3

# `VkPhysicalDeviceMemoryBudgetPropertiesEXT` (VK_EXT_memory_budget).
comptime TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES: UInt32 = 1000237000
comptime TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2: UInt32 = 1000059006
comptime MEMORY_PROPERTIES_2_BYTES: Int = 16 + 520
comptime MEMORY_BUDGET_PROPERTIES_BYTES: Int = 16 + 16 * 8 * 2

# `VK_EXT_device_fault` constants & struct sizes (x86-64 C ABI).
comptime TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT: UInt32 = 1000341000
comptime TYPE_DEVICE_FAULT_COUNTS_EXT: UInt32 = 1000341001
comptime TYPE_DEVICE_FAULT_INFO_EXT: UInt32 = 1000341002
comptime DEVICE_FAULT_FEATURES_BYTES: Int = 24
comptime DEVICE_FAULT_COUNTS_BYTES: Int = 32
comptime DEVICE_FAULT_INFO_BYTES: Int = 296
comptime DEVICE_FAULT_ADDRESS_INFO_BYTES: Int = 24
comptime DEVICE_FAULT_VENDOR_INFO_BYTES: Int = 272

comptime VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT: UInt32 = 0
comptime VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT: UInt32 = 1
comptime VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT: UInt32 = 2
comptime VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT: UInt32 = 3
comptime VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT: UInt32 = 4
comptime VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_INVALID_EXT: UInt32 = 5
comptime VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_FAULT_EXT: UInt32 = 6
comptime VK_MAX_GPU_BREADCRUMBS: Int = 64


def vk_fault_address_type_name(addr_type: UInt32) -> String:
    if addr_type == VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT:
        return "READ_INVALID"
    if addr_type == VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT:
        return "WRITE_INVALID"
    if addr_type == VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT:
        return "EXECUTE_INVALID"
    if addr_type == VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT:
        return "IP_UNKNOWN"
    if addr_type == VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_INVALID_EXT:
        return "IP_INVALID"
    if addr_type == VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_FAULT_EXT:
        return "IP_FAULT"
    return "NONE"


def _read_c_string_fixed(ptr: Int, max_len: Int) -> String:
    if ptr == 0 or max_len <= 0:
        return String("")
    var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=ptr)
    var out = List[UInt8](capacity=min(max_len, 64))
    for i in range(max_len):
        var b = p[unsafe_offset=i]
        if b == 0:
            break
        out.append(b)
    return String(unsafe_from_utf8=out)


@fieldwise_init
struct VkDeviceFaultAddress(Copyable, ImplicitlyCopyable, Movable):
    """Decoded `VkDeviceFaultAddressInfoEXT` entry from `vkGetDeviceFaultInfoEXT`."""
    var address_type: UInt32
    var reported_address: UInt64
    var address_precision: UInt64


@fieldwise_init
struct VkDeviceFaultVendorInfo(Copyable, Movable):
    """Decoded `VkDeviceFaultVendorInfoEXT` entry from `vkGetDeviceFaultInfoEXT`."""
    var description: String
    var fault_code: UInt64
    var fault_data: UInt64


@fieldwise_init
struct VkGpuBreadcrumb(Copyable, Movable):
    """CPU/GPU pass breadcrumb recorded prior to submission for post-TDR fault diagnosis."""
    var pass_index: Int
    var pass_name: String
    var marker_value: UInt32
    var stage_bits: Int


struct VkDeviceFaultReport(Copyable, Movable):
    """Structured post-TDR crash dump combining `VK_EXT_device_fault` and GPU pass breadcrumbs."""
    var has_fault_info: Bool
    var description: String
    var address_infos: List[VkDeviceFaultAddress]
    var vendor_infos: List[VkDeviceFaultVendorInfo]
    var breadcrumbs: List[VkGpuBreadcrumb]
    var vendor_binary_size: UInt64

    def __init__(out self):
        self.has_fault_info = False
        self.description = String("")
        self.address_infos = List[VkDeviceFaultAddress]()
        self.vendor_infos = List[VkDeviceFaultVendorInfo]()
        self.breadcrumbs = List[VkGpuBreadcrumb]()
        self.vendor_binary_size = 0

    def format_report(self) -> String:
        var s = String("VkDeviceFaultReport(has_fault_info=")
        s += "true" if self.has_fault_info else "false"
        if self.description.byte_length() > 0:
            s += ", desc='" + self.description + "'"
        s += ", addrs=" + String(len(self.address_infos))
        s += ", vendors=" + String(len(self.vendor_infos))
        s += ", breadcrumbs=" + String(len(self.breadcrumbs)) + ")"
        for i in range(len(self.address_infos)):
            ref a = self.address_infos[i]
            s += "\n  addr[" + String(i) + "] type=" + vk_fault_address_type_name(a.address_type)
            s += " va=" + String(a.reported_address) + " prec=" + String(a.address_precision)
        for i in range(len(self.vendor_infos)):
            ref v = self.vendor_infos[i]
            s += "\n  vendor[" + String(i) + "] code=" + String(v.fault_code) + " data=" + String(v.fault_data)
            if v.description.byte_length() > 0:
                s += " desc='" + v.description + "'"
        if len(self.breadcrumbs) > 0:
            ref last_b = self.breadcrumbs[len(self.breadcrumbs) - 1]
            s += "\n  last_breadcrumb=pass[" + String(last_b.pass_index) + "]:" + last_b.pass_name
            s += " marker=" + String(last_b.marker_value)
        return s^


def vk_result_is_device_lost(result: Int32) -> Bool:
    return result == VK_ERROR_DEVICE_LOST


def vk_result_is_oom(result: Int32) -> Bool:
    return result == VK_ERROR_OUT_OF_HOST_MEMORY or result == VK_ERROR_OUT_OF_DEVICE_MEMORY


struct VkHeapBudget(Copyable, ImplicitlyCopyable, Movable):
    """One memory heap: its size, what the driver lets this process use, and what it uses now."""
    var heap_index: Int
    var size: Int
    var budget: Int
    var usage: Int
    var device_local: Bool
    var from_driver: Bool  # True: VK_EXT_memory_budget numbers; False: heap size and own slab bytes

    def __init__(out self):
        self.heap_index = 0
        self.size = 0
        self.budget = 0
        self.usage = 0
        self.device_local = False
        self.from_driver = False

    def headroom(self) -> Int:
        return max(0, self.budget - self.usage)


struct VkFaultHook(Copyable, ImplicitlyCopyable, Movable):
    """Injectable faults for tests. All off by default."""
    var lose_device_after_submits: Int  # -1 = off; 0 = the next submit reports VK_ERROR_DEVICE_LOST
    var fail_next_allocations: Int  # the next N vkAllocateMemory calls fail as VK_ERROR_OUT_OF_DEVICE_MEMORY
    var budget_override_bytes: Int  # > 0: every device-local heap reports this budget

    def __init__(out self):
        self.lose_device_after_submits = -1
        self.fail_next_allocations = 0
        self.budget_override_bytes = 0

    def clear(mut self):
        self.lose_device_after_submits = -1
        self.fail_next_allocations = 0
        self.budget_override_bytes = 0

    def tick_submit(mut self) -> Bool:
        """True when this submit must be reported as a lost device."""
        if self.lose_device_after_submits < 0:
            return False
        if self.lose_device_after_submits == 0:
            self.lose_device_after_submits = -1
            return True
        self.lose_device_after_submits -= 1
        return False

    def take_alloc_failure(mut self) -> Bool:
        if self.fail_next_allocations <= 0:
            return False
        self.fail_next_allocations -= 1
        return True


struct VkRobustState(Copyable, Movable):
    var device_lost: Bool
    var device_lost_reason: String
    var surface_lost: Bool
    var last_error_result: Int32
    var oom_events: Int
    var device_lost_events: Int
    var budget_refusals: Int
    var has_memory_budget: Bool
    var has_device_fault: Bool
    var breadcrumbs: List[VkGpuBreadcrumb]
    var last_fault_report: VkDeviceFaultReport
    var fault: VkFaultHook
    # Soft allocations (streamed mips, optional caches) are refused above this share of the heap budget.
    var soft_budget_percent: Int
    var soft_depth: Int
    # How the presentation surface was attached, for re-attaching after a device loss.
    var surface_kind: Int
    var surf_a: Int  # wl_display / xcb connection / drm fd
    var surf_b: Int  # wl_surface / xcb window / drm connector
    var surf_refresh_mhz: Int
    var surf_exact: Bool
    var surf_width: Int
    var surf_height: Int
    var prefer_mailbox: Bool
    var prefer_hdr10: Bool
    var prefer_immediate: Bool

    def __init__(out self):
        self.device_lost = False
        self.device_lost_reason = ""
        self.surface_lost = False
        self.last_error_result = 0
        self.oom_events = 0
        self.device_lost_events = 0
        self.budget_refusals = 0
        self.has_memory_budget = False
        self.has_device_fault = False
        self.breadcrumbs = List[VkGpuBreadcrumb]()
        self.last_fault_report = VkDeviceFaultReport()
        self.fault = VkFaultHook()
        self.soft_budget_percent = 90
        self.soft_depth = 0
        self.surface_kind = VK_SURFACE_NONE
        self.surf_a = 0
        self.surf_b = 0
        self.surf_refresh_mhz = 60000
        self.surf_exact = False
        self.surf_width = 0
        self.surf_height = 0
        self.prefer_mailbox = True
        self.prefer_hdr10 = False
        self.prefer_immediate = False

    def record_breadcrumb(
        mut self, pass_index: Int, pass_name: String, marker_value: UInt32, stage_bits: Int = 0
    ):
        """Records a GPU pass breadcrumb in a bounded ring for post-TDR crash diagnosis."""
        if len(self.breadcrumbs) >= VK_MAX_GPU_BREADCRUMBS:
            _ = self.breadcrumbs.pop(0)
        self.breadcrumbs.append(VkGpuBreadcrumb(pass_index, pass_name, marker_value, stage_bits))

    def clear_breadcrumbs(mut self):
        self.breadcrumbs.clear()

    def parse_device_fault_buffers(
        mut self,
        desc_ptr: Int,
        addr_count: Int,
        addr_ptr: Int,
        vendor_count: Int,
        vendor_ptr: Int,
        vendor_binary_size: UInt64 = 0,
    ) -> VkDeviceFaultReport:
        """Decodes raw `VkDeviceFaultInfoEXT` buffers and snapshots active GPU breadcrumbs."""
        var rep = VkDeviceFaultReport()
        rep.has_fault_info = True
        rep.description = _read_c_string_fixed(desc_ptr, 256)
        rep.vendor_binary_size = vendor_binary_size
        if addr_ptr != 0 and addr_count > 0:
            var n_addr = min(addr_count, 64)
            for i in range(n_addr):
                var base = addr_ptr + i * DEVICE_FAULT_ADDRESS_INFO_BYTES
                var atype = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=base)[unsafe_offset=0]
                var raddr = Pointer[UInt64, ImmutAnyOrigin](unsafe_from_address=base + 8)[unsafe_offset=0]
                var aprec = Pointer[UInt64, ImmutAnyOrigin](unsafe_from_address=base + 16)[unsafe_offset=0]
                rep.address_infos.append(VkDeviceFaultAddress(atype, raddr, aprec))
        if vendor_ptr != 0 and vendor_count > 0:
            var n_ven = min(vendor_count, 64)
            for i in range(n_ven):
                var base = vendor_ptr + i * DEVICE_FAULT_VENDOR_INFO_BYTES
                var vdesc = _read_c_string_fixed(base, 256)
                var vcode = Pointer[UInt64, ImmutAnyOrigin](unsafe_from_address=base + 256)[unsafe_offset=0]
                var vdata = Pointer[UInt64, ImmutAnyOrigin](unsafe_from_address=base + 264)[unsafe_offset=0]
                rep.vendor_infos.append(VkDeviceFaultVendorInfo(vdesc, vcode, vdata))
        for i in range(len(self.breadcrumbs)):
            rep.breadcrumbs.append(self.breadcrumbs[i].copy())
        self.last_fault_report = rep.copy()
        return rep^

    def snapshot_breadcrumbs_into_fault(mut self, reason: String) -> VkDeviceFaultReport:
        """Snapshots active breadcrumbs into `last_fault_report` when `VK_EXT_device_fault` is unavailable."""
        var rep = VkDeviceFaultReport()
        rep.has_fault_info = False
        rep.description = reason
        for i in range(len(self.breadcrumbs)):
            rep.breadcrumbs.append(self.breadcrumbs[i].copy())
        self.last_fault_report = rep.copy()
        return rep^

    def extract_fault_summary(self) -> String:
        return self.last_fault_report.format_report()

    def note_result(mut self, result: Int32, what: String) -> Bool:
        """Records a failing result. True when it is fatal for the device (device lost)."""
        if result >= 0:
            return False
        self.last_error_result = result
        if vk_result_is_device_lost(result):
            if not self.device_lost:
                self.device_lost_events += 1
                self.device_lost_reason = what
            self.device_lost = True
            return True
        if vk_result_is_oom(result):
            self.oom_events += 1
        elif result == VK_ERROR_SURFACE_LOST:
            self.surface_lost = True
        return False

    def soft_allocations_active(self) -> Bool:
        return self.soft_depth > 0
