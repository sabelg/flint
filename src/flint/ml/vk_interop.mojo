"""Zero-copy Vulkan <-> MAX GPU Interop Bridge (`flint.ml.vk_interop`).

Pure-Mojo 1.2 implementation with zero C/C++ wrapper libraries:
- `SharedGpuBuffer`: allocates a dedicated `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT` (`0x1`)
  Vulkan buffer (`vk.create_buffer_exportable_opaque_fd` + `vk.export_buffer_opaque_fd`) and imports
  it via runtime `dlopen`/`dlsym` into CUDA (`cuImportExternalMemory` /
  `cuExternalMemoryGetMappedBuffer`) or ROCm/HIP (`hipImportExternalMemory` /
  `hipExternalMemoryGetMappedBuffer`), returning a `Pointer[Float32, MutAnyOrigin]` compatible with
  `GpuMatmul.bind_external` and `max.gpu` kernels. Accepts a shared persistent MAX `DeviceContext`
  so zero per-buffer `DeviceContext()` allocations occur. Falls back to pinned-staging ONLY on
  software Vulkan or unsupported ICDs (never silently when `require_zero_copy=True` or on hardware
  GPUs under `FLINT_REQUIRE_GPU=1`).
- `SharedGpuTimeline`: creates an exportable Vulkan timeline semaphore
  (`VK_KHR_external_semaphore_fd` / `vk.create_exportable_timeline_semaphore`) + CUDA/HIP external
  timeline semaphore async wait/signal (`cuWaitExternalSemaphoresAsync` /
  `cuSignalExternalSemaphoresAsync`) executing on MAX's real `CUstream`/`hipStream_t`, with
  a host bridge on the same Vulkan semaphore where the driver cannot import one (ROCm on Linux),
  and a deterministic CPU counter without Vulkan timelines.
"""

from std.collections import List
from std.ffi import external_call
from std.os import getenv
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from flint.platform.max_context import open_max_context
from flint.ml.gpu import FP, GpuMatmul, max_stream_handle
from flint.ml.tensor import DT_BF16, DT_F16, DT_F32, DT_I32, DT_I64, DT_I8, dtype_bytes
from flint.platform.amdgpu import GpuBuffer
from flint.platform.dynlib import RTLD_LAZY, dl_close, dl_open, dl_sym
from flint.platform.os import close_fd
from flint.platform.vulkan import (
    HANDLE_OPAQUE_FD,
    SUCCESS,
    TYPE_SEMAPHORE_SIGNAL_INFO,
    TYPE_SEMAPHORE_WAIT_INFO,
    WAIT_TIMEOUT_NS,
    VulkanGpu,
)

# ---------------------------------------------------------------------------
# Interop Mode Constants & External Driver ABI Constants
# ---------------------------------------------------------------------------

comptime INTEROP_MODE_NONE: Int = 0
comptime INTEROP_MODE_ZERO_COPY_CUDA: Int = 1
comptime INTEROP_MODE_ZERO_COPY_HIP: Int = 2
comptime INTEROP_MODE_PINNED_STAGING_GPU: Int = 3

# ONNX TensorProto.UINT32 = 12 (4-byte unsigned integer staging for mesh indices/indirect args)
comptime DT_U32: Int = 12


@always_inline
def _interop_dtype_bytes(dtype: Int) -> Int:
    if dtype == DT_F32 or dtype == DT_I32 or dtype == DT_U32:
        return 4
    if dtype == DT_F16 or dtype == DT_BF16:
        return 2
    if dtype == DT_I64:
        return 8
    var bpe = dtype_bytes(dtype)
    return bpe if bpe > 0 else 4
comptime INTEROP_MODE_PINNED_STAGING_HOST: Int = 4

comptime _RTLD_NOLOAD: Int32 = 4
comptime TIMELINE_MODE_CPU_FALLBACK: Int = 0
comptime TIMELINE_MODE_EXTERNAL_CUDA: Int = 1
comptime TIMELINE_MODE_EXTERNAL_HIP: Int = 2
comptime TIMELINE_MODE_HOST_BRIDGE: Int = 3

comptime CU_SUCCESS: Int32 = 0
comptime CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD: UInt32 = 1
comptime CUDA_EXTERNAL_MEMORY_DEDICATED: UInt32 = 1
comptime CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD: UInt32 = 1
comptime CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD: UInt32 = 9

comptime VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT: UInt32 = HANDLE_OPAQUE_FD
comptime VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT: UInt32 = 1
comptime VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR: UInt32 = 1000079001

# CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS / WAIT_PARAMS are 144 bytes on 64-bit Linux (pad to 160).
comptime _EXT_SEM_PARAMS_BYTES: Int = 160

comptime _Call0 = def() thin abi("C") -> Int32
comptime _Call1 = def(Int) thin abi("C") -> Int32
comptime _Call2 = def(Int, Int) thin abi("C") -> Int32
comptime _Call3 = def(Int, Int, Int) thin abi("C") -> Int32
comptime _Call4 = def(Int, Int, Int, Int) thin abi("C") -> Int32


@always_inline
def _call0(fn_addr: Int) -> Int32:
    var slot = fn_addr
    return Pointer(to=slot).unsafe_bitcast[_Call0]()[unsafe_offset=0]()


@always_inline
def _call1(fn_addr: Int, a: Int) -> Int32:
    var slot = fn_addr
    return Pointer(to=slot).unsafe_bitcast[_Call1]()[unsafe_offset=0](a)


@always_inline
def _call2(fn_addr: Int, a: Int, b: Int) -> Int32:
    var slot = fn_addr
    return Pointer(to=slot).unsafe_bitcast[_Call2]()[unsafe_offset=0](a, b)


@always_inline
def _call3(fn_addr: Int, a: Int, b: Int, c: Int) -> Int32:
    var slot = fn_addr
    return Pointer(to=slot).unsafe_bitcast[_Call3]()[unsafe_offset=0](a, b, c)


@always_inline
def _call4(fn_addr: Int, a: Int, b: Int, c: Int, d: Int) -> Int32:
    var slot = fn_addr
    return Pointer(to=slot).unsafe_bitcast[_Call4]()[unsafe_offset=0](a, b, c, d)


@always_inline
def _put_u32(base: Int, offset: Int, value: UInt32):
    Pointer[UInt32, MutAnyOrigin](unsafe_from_address=base + offset).unsafe_store(value)


@always_inline
def _put_i32(base: Int, offset: Int, value: Int32):
    Pointer[Int32, MutAnyOrigin](unsafe_from_address=base + offset).unsafe_store(value)


@always_inline
def _put_u64(base: Int, offset: Int, value: UInt64):
    Pointer[UInt64, MutAnyOrigin](unsafe_from_address=base + offset).unsafe_store(value)


def _env_requires_gpu() -> Bool:
    var v = getenv("FLINT_REQUIRE_GPU")
    return v == "1" or v == "true" or v == "TRUE"


# ---------------------------------------------------------------------------
# Dynamic CUDA / HIP Driver Symbol Loader (Zero C/C++ Headers)
# ---------------------------------------------------------------------------


struct ExternalGpuDriver(Movable):
    """Runtime-probed CUDA/HIP external memory & semaphore symbols via `dlopen`/`dlsym`."""

    var lib_handle: Int
    var backend_mode: Int  # INTEROP_MODE_ZERO_COPY_CUDA / HIP / NONE
    var fn_import_ext_mem: Int
    var fn_map_ext_mem: Int
    var fn_map_ext_mip_array: Int
    var fn_mip_array_get_level: Int
    var fn_surf_obj_create: Int
    var fn_surf_obj_destroy: Int
    var fn_destroy_ext_mem: Int
    var fn_import_ext_sem: Int
    var fn_wait_ext_sem: Int
    var fn_signal_ext_sem: Int
    var fn_destroy_ext_sem: Int
    var fn_memcpy_htod: Int
    var fn_memcpy_dtoh: Int
    var fn_ctx_sync: Int
    var fn_ctx_get_device: Int
    var fn_device_get_uuid: Int
    var fn_stream_sync: Int
    var last_rc: Int32

    def __init__(out self):
        self.lib_handle = 0
        self.backend_mode = INTEROP_MODE_NONE
        self.fn_import_ext_mem = 0
        self.fn_map_ext_mem = 0
        self.fn_map_ext_mip_array = 0
        self.fn_mip_array_get_level = 0
        self.fn_surf_obj_create = 0
        self.fn_surf_obj_destroy = 0
        self.fn_destroy_ext_mem = 0
        self.fn_import_ext_sem = 0
        self.fn_wait_ext_sem = 0
        self.fn_signal_ext_sem = 0
        self.fn_destroy_ext_sem = 0
        self.fn_memcpy_htod = 0
        self.fn_memcpy_dtoh = 0
        self.fn_ctx_sync = 0
        self.fn_ctx_get_device = 0
        self.fn_device_get_uuid = 0
        self.fn_stream_sync = 0
        self.last_rc = CU_SUCCESS

    @staticmethod
    def probe() -> ExternalGpuDriver:
        """Probe system dynamic libraries for CUDA Driver API or ROCm HIP runtime."""
        var drv = ExternalGpuDriver()

        # 1. Try CUDA Driver API (libcuda.so.1 / libcuda.so). The library alone proves
        #    nothing: it can be installed on a machine whose GPU is from another vendor.
        var lib = dl_open("libcuda.so.1", RTLD_LAZY)
        if lib == 0:
            lib = dl_open("libcuda.so", RTLD_LAZY)
        if lib != 0:
            var init = dl_sym(lib, "cuInit")
            if init == 0 or _call1(init, 0) != CU_SUCCESS:
                _ = dl_close(lib)
                lib = 0
        if lib != 0:
            var imp_m = dl_sym(lib, "cuImportExternalMemory")
            var map_m = dl_sym(lib, "cuExternalMemoryGetMappedBuffer")
            var dst_m = dl_sym(lib, "cuDestroyExternalMemory")
            if imp_m != 0 and map_m != 0 and dst_m != 0:
                drv.lib_handle = lib
                drv.backend_mode = INTEROP_MODE_ZERO_COPY_CUDA
                drv.fn_import_ext_mem = imp_m
                drv.fn_map_ext_mem = map_m
                drv.fn_map_ext_mip_array = dl_sym(lib, "cuExternalMemoryGetMappedMipmappedArray")
                drv.fn_mip_array_get_level = dl_sym(lib, "cuMipmappedArrayGetLevel")
                drv.fn_surf_obj_create = dl_sym(lib, "cuSurfObjectCreate")
                drv.fn_surf_obj_destroy = dl_sym(lib, "cuSurfObjectDestroy")
                drv.fn_destroy_ext_mem = dst_m
                drv.fn_import_ext_sem = dl_sym(lib, "cuImportExternalSemaphore")
                drv.fn_wait_ext_sem = dl_sym(lib, "cuWaitExternalSemaphoresAsync")
                drv.fn_signal_ext_sem = dl_sym(lib, "cuSignalExternalSemaphoresAsync")
                drv.fn_destroy_ext_sem = dl_sym(lib, "cuDestroyExternalSemaphore")
                drv.fn_memcpy_htod = dl_sym(lib, "cuMemcpyHtoD_v2")
                drv.fn_memcpy_dtoh = dl_sym(lib, "cuMemcpyDtoH_v2")
                drv.fn_ctx_sync = dl_sym(lib, "cuCtxSynchronize")
                drv.fn_ctx_get_device = dl_sym(lib, "cuCtxGetDevice")
                var fn_uuid = dl_sym(lib, "cuDeviceGetUuid_v2")
                if fn_uuid == 0:
                    fn_uuid = dl_sym(lib, "cuDeviceGetUuid")
                drv.fn_device_get_uuid = fn_uuid
                drv.fn_stream_sync = dl_sym(lib, "cuStreamSynchronize")
                return drv^
            _ = dl_close(lib)

        # 2. Try ROCm HIP Runtime, starting with the copy MAX already loaded: handles
        #    and streams belong to one runtime, and several can be installed at once.
        lib = 0
        for name in ["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"]:
            if lib == 0:
                lib = dl_open(String(name), RTLD_LAZY | _RTLD_NOLOAD)
        for name in ["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"]:
            if lib == 0:
                lib = dl_open(String(name), RTLD_LAZY)
        if lib != 0:
            var imp_m = dl_sym(lib, "hipImportExternalMemory")
            var map_m = dl_sym(lib, "hipExternalMemoryGetMappedBuffer")
            var dst_m = dl_sym(lib, "hipDestroyExternalMemory")
            if imp_m != 0 and map_m != 0 and dst_m != 0:
                drv.lib_handle = lib
                drv.backend_mode = INTEROP_MODE_ZERO_COPY_HIP
                drv.fn_import_ext_mem = imp_m
                drv.fn_map_ext_mem = map_m
                drv.fn_map_ext_mip_array = dl_sym(lib, "hipExternalMemoryGetMappedMipmappedArray")
                drv.fn_mip_array_get_level = dl_sym(lib, "hipMipmappedArrayGetLevel")
                drv.fn_surf_obj_create = dl_sym(lib, "hipCreateSurfaceObject")
                drv.fn_surf_obj_destroy = dl_sym(lib, "hipDestroySurfaceObject")
                drv.fn_destroy_ext_mem = dst_m
                drv.fn_import_ext_sem = dl_sym(lib, "hipImportExternalSemaphore")
                drv.fn_wait_ext_sem = dl_sym(lib, "hipWaitExternalSemaphoresAsync")
                drv.fn_signal_ext_sem = dl_sym(lib, "hipSignalExternalSemaphoresAsync")
                drv.fn_destroy_ext_sem = dl_sym(lib, "hipDestroyExternalSemaphore")
                var hip_htod = dl_sym(lib, "hipMemcpyHtoD")
                if hip_htod == 0:
                    hip_htod = dl_sym(lib, "hipMemcpyHtoDAsync")
                drv.fn_memcpy_htod = hip_htod
                var hip_dtoh = dl_sym(lib, "hipMemcpyDtoH")
                if hip_dtoh == 0:
                    hip_dtoh = dl_sym(lib, "hipMemcpyDtoHAsync")
                drv.fn_memcpy_dtoh = hip_dtoh
                drv.fn_ctx_get_device = dl_sym(lib, "hipGetDevice")
                drv.fn_device_get_uuid = dl_sym(lib, "hipDeviceGetUuid")
                drv.fn_ctx_sync = dl_sym(lib, "hipDeviceSynchronize")
                drv.fn_stream_sync = dl_sym(lib, "hipStreamSynchronize")
                return drv^
            _ = dl_close(lib)

        return drv^

    def has_memory_interop(self) -> Bool:
        return (
            self.backend_mode != INTEROP_MODE_NONE
            and self.fn_import_ext_mem != 0
            and self.fn_map_ext_mem != 0
            and self.fn_destroy_ext_mem != 0
        )

    def has_semaphore_interop(self) -> Bool:
        return (
            self.backend_mode != INTEROP_MODE_NONE
            and self.fn_import_ext_sem != 0
            and self.fn_wait_ext_sem != 0
            and self.fn_signal_ext_sem != 0
            and self.fn_destroy_ext_sem != 0
        )

    def has_surface_interop(self) -> Bool:
        """True when mipmapped-array level query and surface object creation symbols resolved."""
        return (
            self.backend_mode != INTEROP_MODE_NONE
            and self.fn_map_ext_mip_array != 0
            and self.fn_mip_array_get_level != 0
            and self.fn_surf_obj_create != 0
        )

    def get_mipmapped_array_level(mut self, mip_array: Int, level: Int = 0) -> Tuple[Bool, Int]:
        """Extract level `level` `CUarray`/`hipArray_t` handle from a mapped mipmapped array."""
        if mip_array == 0 or level < 0 or self.fn_mip_array_get_level == 0:
            return False, 0
        var arr_slot = List[UInt64](length=1, fill=0)
        var rc = _call3(self.fn_mip_array_get_level, Int(arr_slot.unsafe_ptr()), mip_array, level)
        self.last_rc = rc
        if rc != CU_SUCCESS or arr_slot[0] == 0:
            return False, 0
        return True, Int(arr_slot[0])

    def create_surface_object(mut self, cu_array: Int) -> Tuple[Bool, Int]:
        """Create a CUDA `CUsurfObject` / HIP `hipSurfaceObject_t` bound to `cu_array` (`CU_RESOURCE_TYPE_ARRAY=0`)."""
        if cu_array == 0 or self.fn_surf_obj_create == 0:
            return False, 0
        # CUDA_RESOURCE_DESC (144 bytes on Linux 64-bit, zero-padded to 160):
        # resType@0 (u32 = 0 for CU_RESOURCE_TYPE_ARRAY), res.array.hArray@8 (u64)
        var res_desc = List[UInt8](length=160, fill=0)
        var rd = Int(res_desc.unsafe_ptr())
        _put_u32(rd, 0, UInt32(0))
        _put_u64(rd, 8, UInt64(cu_array))
        var surf_slot = List[UInt64](length=1, fill=0)
        var rc = _call2(self.fn_surf_obj_create, Int(surf_slot.unsafe_ptr()), rd)
        var _ka_rd = Int(Pointer(to=res_desc))
        _ = _ka_rd
        self.last_rc = rc
        if rc != CU_SUCCESS or surf_slot[0] == 0:
            return False, 0
        return True, Int(surf_slot[0])

    def destroy_surface_object(self, surf_obj: Int):
        if surf_obj != 0 and self.fn_surf_obj_destroy != 0:
            _ = _call1(self.fn_surf_obj_destroy, surf_obj)

    def query_cuda_device_uuid(self) -> List[UInt8]:
        """Return the 16-byte CUDA or HIP UUID of the active context's GPU, or empty if unavailable."""
        var out = List[UInt8]()
        if (
            self.backend_mode != INTEROP_MODE_ZERO_COPY_CUDA
            and self.backend_mode != INTEROP_MODE_ZERO_COPY_HIP
        ):
            return out^
        if self.fn_ctx_get_device == 0 or self.fn_device_get_uuid == 0:
            return out^
        var dev_slot = List[Int32](length=1, fill=-1)
        if _call1(self.fn_ctx_get_device, Int(dev_slot.unsafe_ptr())) != CU_SUCCESS:
            return out^
        var uuid = List[UInt8](length=16, fill=0)
        if _call2(self.fn_device_get_uuid, Int(uuid.unsafe_ptr()), Int(dev_slot[0])) != CU_SUCCESS:
            return out^
        return uuid^

    def _hip_pci_matches(self, vk_uuid: List[UInt8]) -> Bool:
        """Compare PCI addresses on AMD. HIP reports the card's serial as text, while Mesa's RADV fills
        `deviceUUID` with four little-endian words: PCI domain, bus, device and function."""
        var fn_pci = dl_sym(self.lib_handle, "hipDeviceGetPCIBusId")
        if fn_pci == 0 or self.fn_ctx_get_device == 0:
            return True
        var dev = List[Int32](length=1, fill=0)
        if _call1(self.fn_ctx_get_device, Int(dev.unsafe_ptr())) != CU_SUCCESS:
            return True
        var text = List[UInt8](length=32, fill=0)
        var rc = _call3(fn_pci, Int(text.unsafe_ptr()), len(text), Int(dev[0]))
        _ = dev^
        if rc != CU_SUCCESS:
            return True
        # "domain:bus:device.function" in hexadecimal
        var words = List[UInt32](length=1, fill=0)
        for i in range(len(text)):
            var c = UInt32(text[i])
            if c == 0:
                break
            if c == 58 or c == 46:
                words.append(0)
                continue
            var digit = c - 48 if c < 58 else (c | 32) - 87
            words[len(words) - 1] = words[len(words) - 1] * 16 + digit
        if len(words) != 4:
            return True
        for i in range(16):
            if UInt32(vk_uuid[i]) != (words[i // 4] >> UInt32(8 * (i % 4))) & 255:
                return False
        return True

    def device_uuid_matches(self, vk_uuid: List[UInt8]) -> Bool:
        """Verify that Vulkan and the active CUDA or HIP context use the same card (True when it cannot be told)."""
        if len(vk_uuid) != 16:
            return True
        if self.backend_mode == INTEROP_MODE_ZERO_COPY_HIP:
            return self._hip_pci_matches(vk_uuid)
        var cu_uuid = self.query_cuda_device_uuid()
        if len(cu_uuid) != 16:
            return True
        for i in range(16):
            if vk_uuid[i] != cu_uuid[i]:
                return False
        return True

    def import_fd_buffer(
        mut self,
        fd: Int,
        alloc_bytes: Int,
        map_bytes: Int = 0,
        offset: Int = 0,
        dedicated: Bool = False,
    ) -> Tuple[Bool, Int, Int]:
        """Attempt zero-copy import of an `OPAQUE_FD` external memory descriptor.

        Returns `(ok, ext_mem_handle, device_ptr_addr)`. When `ok` is True,
        CUDA/HIP owns `fd` (caller must NOT close `fd`). When `ok` is False,
        caller remains responsible for closing `fd`.
        """
        if not self.has_memory_interop() or fd < 0 or alloc_bytes <= 0:
            return False, 0, 0

        var map_len = map_bytes if map_bytes > 0 else alloc_bytes

        # CUDA_EXTERNAL_MEMORY_HANDLE_DESC (104 bytes on Linux 64-bit, zero-padded to 128)
        # type@0, handle.fd@8, size@24, flags@32
        var handle_desc = List[UInt8](length=128, fill=0)
        var hd_addr = Int(handle_desc.unsafe_ptr())
        _put_u32(hd_addr, 0, CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD)
        _put_i32(hd_addr, 8, Int32(fd))
        _put_u64(hd_addr, 24, UInt64(alloc_bytes))
        _put_u32(hd_addr, 32, CUDA_EXTERNAL_MEMORY_DEDICATED if dedicated else UInt32(0))

        var ext_mem_slot = List[UInt64](length=1, fill=0)
        var rc = _call2(self.fn_import_ext_mem, Int(ext_mem_slot.unsafe_ptr()), hd_addr)
        var _ka_hd = Int(Pointer(to=handle_desc))
        _ = _ka_hd
        self.last_rc = rc
        if rc != CU_SUCCESS or ext_mem_slot[0] == 0:
            return False, 0, 0
        var ext_mem = Int(ext_mem_slot[0])

        # CUDA_EXTERNAL_MEMORY_BUFFER_DESC (88 bytes on Linux 64-bit, zero-padded to 128)
        # offset@0, size@8, flags@16
        var buf_desc = List[UInt8](length=128, fill=0)
        var bd_addr = Int(buf_desc.unsafe_ptr())
        _put_u64(bd_addr, 0, UInt64(offset))
        _put_u64(bd_addr, 8, UInt64(map_len))
        _put_u32(bd_addr, 16, UInt32(0))

        var dev_ptr_slot = List[UInt64](length=1, fill=0)
        var map_rc = _call3(self.fn_map_ext_mem, Int(dev_ptr_slot.unsafe_ptr()), ext_mem, bd_addr)
        var _ka_bd = Int(Pointer(to=buf_desc))
        _ = _ka_bd
        self.last_rc = map_rc
        if map_rc != CU_SUCCESS or dev_ptr_slot[0] == 0:
            _ = _call1(self.fn_destroy_ext_mem, ext_mem)
            return False, 0, 0
        return True, ext_mem, Int(dev_ptr_slot[0])

    def memcpy_htod(self, dst_dev: Int, src_host: Int, byte_size: Int) -> Bool:
        if dst_dev == 0 or src_host == 0 or byte_size <= 0 or self.fn_memcpy_htod == 0:
            return False
        return _call3(self.fn_memcpy_htod, dst_dev, src_host, byte_size) == CU_SUCCESS

    def memcpy_dtoh(self, dst_host: Int, src_dev: Int, byte_size: Int) -> Bool:
        if dst_host == 0 or src_dev == 0 or byte_size <= 0 or self.fn_memcpy_dtoh == 0:
            return False
        return _call3(self.fn_memcpy_dtoh, dst_host, src_dev, byte_size) == CU_SUCCESS

    def synchronize_stream(self, stream: Int) -> Bool:
        if stream != 0 and self.fn_stream_sync != 0:
            return _call1(self.fn_stream_sync, stream) == CU_SUCCESS
        if self.fn_ctx_sync != 0:
            return _call0(self.fn_ctx_sync) == CU_SUCCESS
        return False

    def destroy_ext_mem(self, ext_mem: Int):
        if ext_mem != 0 and self.fn_destroy_ext_mem != 0:
            _ = _call1(self.fn_destroy_ext_mem, ext_mem)

    def import_fd_semaphore(mut self, fd: Int, is_timeline: Bool = True) -> Tuple[Bool, Int]:
        """Import a Vulkan external semaphore `OPAQUE_FD` into CUDA/HIP."""
        if not self.has_semaphore_interop() or fd < 0:
            return False, 0
        # CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC (96 bytes on Linux 64-bit, zero-padded to 128)
        # type@0, handle.fd@8, flags@24
        var sem_desc = List[UInt8](length=128, fill=0)
        var sd_addr = Int(sem_desc.unsafe_ptr())
        var htype = (
            CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD
            if is_timeline
            else CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD
        )
        _put_u32(sd_addr, 0, htype)
        _put_i32(sd_addr, 8, Int32(fd))
        _put_u32(sd_addr, 24, UInt32(0))

        var sem_slot = List[UInt64](length=1, fill=0)
        var rc = _call2(self.fn_import_ext_sem, Int(sem_slot.unsafe_ptr()), sd_addr)
        var _ka_sd = Int(Pointer(to=sem_desc))
        _ = _ka_sd
        self.last_rc = rc
        if rc != CU_SUCCESS or sem_slot[0] == 0:
            return False, 0
        return True, Int(sem_slot[0])

    def signal_ext_sem(mut self, ext_sem: Int, value: UInt64, stream: Int = 0) -> Bool:
        if ext_sem == 0 or self.fn_signal_ext_sem == 0:
            return False
        var sem_arr = List[UInt64](length=1, fill=UInt64(ext_sem))
        # CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS is 144 bytes; fence.value@0, flags@72
        var params = List[UInt8](length=_EXT_SEM_PARAMS_BYTES, fill=0)
        _put_u64(Int(params.unsafe_ptr()), 0, value)
        var rc = _call4(
            self.fn_signal_ext_sem,
            Int(sem_arr.unsafe_ptr()),
            Int(params.unsafe_ptr()),
            1,
            stream,
        )
        var _ka1 = Int(Pointer(to=sem_arr))
        var _ka2 = Int(Pointer(to=params))
        _ = _ka1
        _ = _ka2
        self.last_rc = rc
        return rc == CU_SUCCESS

    def wait_ext_sem(mut self, ext_sem: Int, value: UInt64, stream: Int = 0) -> Bool:
        if ext_sem == 0 or self.fn_wait_ext_sem == 0:
            return False
        var sem_arr = List[UInt64](length=1, fill=UInt64(ext_sem))
        # CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS is 144 bytes; fence.value@0, flags@72
        var params = List[UInt8](length=_EXT_SEM_PARAMS_BYTES, fill=0)
        _put_u64(Int(params.unsafe_ptr()), 0, value)
        var rc = _call4(
            self.fn_wait_ext_sem,
            Int(sem_arr.unsafe_ptr()),
            Int(params.unsafe_ptr()),
            1,
            stream,
        )
        var _ka1 = Int(Pointer(to=sem_arr))
        var _ka2 = Int(Pointer(to=params))
        _ = _ka1
        _ = _ka2
        self.last_rc = rc
        return rc == CU_SUCCESS

    def destroy_ext_sem(self, ext_sem: Int):
        if ext_sem != 0 and self.fn_destroy_ext_sem != 0:
            _ = _call1(self.fn_destroy_ext_sem, ext_sem)

    def __deinit__(deinit self):
        if self.lib_handle != 0:
            _ = dl_close(self.lib_handle)


# ---------------------------------------------------------------------------
# SharedGpuBuffer: Zero-Copy Vulkan <-> MAX GPU Buffer + Pinned-Staging Fallback
# ---------------------------------------------------------------------------


struct SharedGpuBuffer(Movable):
    """Shared Vulkan SSBO <-> MAX GPU buffer with true `OPAQUE_FD` zero-copy on hardware GPUs.

    - In `INTEROP_MODE_ZERO_COPY_CUDA` / `INTEROP_MODE_ZERO_COPY_HIP`, Vulkan and MAX GPU
      reference the exact same physical VRAM allocation via `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`
      with zero PCIe host staging copies.
    - In `INTEROP_MODE_PINNED_STAGING_GPU`, Vulkan host-mapped storage synchronizes with a
      resident MAX GPU `DeviceBuffer` via a pinned `HostBuffer` (used ONLY on software/unsupported ICDs).
    - In `INTEROP_MODE_PINNED_STAGING_HOST`, a deterministic CPU staging buffer backs the
      interface when no MAX GPU hardware is available.
    """

    var num_floats: Int
    var num_elements: Int
    var dtype: Int
    var byte_size: Int
    var mode: Int
    var has_vk_buffer: Bool
    var vk_buffer: GpuBuffer
    var exported_fd: Int
    var ext_mem_handle: Int
    var ext_dev_addr: Int
    var stream_handle: Int
    var driver: ExternalGpuDriver
    var has_max_ctx: Bool
    var max_ctx: Optional[DeviceContext[]]
    var max_dev_buf: Optional[DeviceBuffer[DType.float32]]
    var max_host_buf: Optional[HostBuffer[DType.float32]]
    var max_dev_bytes: Optional[DeviceBuffer[DType.uint8]]
    var max_host_bytes: Optional[HostBuffer[DType.uint8]]
    var host_fallback: List[Float32]
    var host_bytes_fallback: List[UInt8]
    var is_byte_typed: Bool
    var sync_vk_to_max_count: Int
    var sync_max_to_vk_count: Int

    def __init__(out self):
        self.num_floats = 0
        self.num_elements = 0
        self.dtype = DT_F32
        self.byte_size = 0
        self.mode = INTEROP_MODE_NONE
        self.has_vk_buffer = False
        self.vk_buffer = GpuBuffer()
        self.exported_fd = -1
        self.ext_mem_handle = 0
        self.ext_dev_addr = 0
        self.stream_handle = 0
        self.driver = ExternalGpuDriver()
        self.has_max_ctx = False
        self.max_ctx = None
        self.max_dev_buf = None
        self.max_host_buf = None
        self.max_dev_bytes = None
        self.max_host_bytes = None
        self.host_fallback = List[Float32]()
        self.host_bytes_fallback = List[UInt8]()
        self.is_byte_typed = False
        self.sync_vk_to_max_count = 0
        self.sync_max_to_vk_count = 0

    @staticmethod
    def from_vulkan(
        mut vk: VulkanGpu,
        num_floats: Int,
        try_zero_copy: Bool = True,
        try_max_gpu: Bool = True,
        shared_ctx: Optional[DeviceContext[]] = None,
        require_zero_copy: Bool = False,
    ) raises -> SharedGpuBuffer:
        """Allocate a Vulkan shared SSBO and bind it to MAX GPU via `OPAQUE_FD` zero-copy."""
        if num_floats <= 0:
            raise Error("SharedGpuBuffer.from_vulkan: num_floats must be positive")

        var buf = SharedGpuBuffer()
        buf.num_floats = num_floats
        buf.num_elements = num_floats
        buf.dtype = DT_F32
        buf.byte_size = num_floats * 4

        # Initialize or adopt the shared persistent MAX GPU DeviceContext.
        if shared_ctx:
            buf.max_ctx = shared_ctx.value()
            buf.has_max_ctx = True
            buf.stream_handle = max_stream_handle(buf.max_ctx.value())
        elif try_max_gpu:
            try:
                var ctx = open_max_context()
                buf.stream_handle = max_stream_handle(ctx)
                buf.max_ctx = ctx^
                buf.has_max_ctx = True
            except:
                buf.max_ctx = None
                buf.has_max_ctx = False

        # True hardware zero-copy path: OPAQUE_FD export -> CUDA/HIP import.
        var zero_copy_err = String("")
        if try_zero_copy and buf.has_max_ctx and vk.has_external_memory_fd:
            # Ensure MAX GPU has established the current CUDA/HIP context on this thread.
            try:
                buf.max_ctx.value().synchronize()
            except:
                pass
            var drv = ExternalGpuDriver.probe()
            if drv.has_memory_interop():
                var vk_uuid = vk.query_device_uuid()
                if not drv.device_uuid_matches(vk_uuid):
                    zero_copy_err = "Vulkan device UUID does not match active CUDA/HIP GPU"
                else:
                    var is_ded = False
                    var alloc_bytes = 0
                    var vk_buf = vk.create_buffer_exportable_opaque_fd(
                        buf.byte_size,
                        is_ded,
                        alloc_bytes,
                        prefer_host_visible=True,
                        cpu_reads=True,
                    )
                    if vk_buf.vk_buffer != 0:
                        var fd = vk.export_buffer_opaque_fd(vk_buf)
                        if fd >= 0:
                            var ok, ext_h, dev_addr = drv.import_fd_buffer(
                                fd,
                                alloc_bytes,
                                buf.byte_size,
                                0,
                                dedicated=is_ded,
                            )
                            if ok:
                                buf.vk_buffer = vk_buf^
                                buf.has_vk_buffer = True
                                buf.mode = drv.backend_mode
                                buf.ext_mem_handle = ext_h
                                buf.ext_dev_addr = dev_addr
                                buf.exported_fd = -1  # Ownership transferred to CUDA/HIP
                                buf.driver = drv^
                                return buf^
                            else:
                                _ = close_fd(fd)
                                zero_copy_err = "cuImportExternalMemory/Map failed (rc=" + String(drv.last_rc) + ")"
                        else:
                            zero_copy_err = "vkGetMemoryFdKHR(OPAQUE_FD) returned invalid fd"
                        vk.destroy_buffer(vk_buf)
                    else:
                        zero_copy_err = "create_buffer_exportable_opaque_fd failed"
            else:
                zero_copy_err = "CUDA/HIP external memory driver symbols unavailable"
            buf.driver = drv^

        var strict_hw = require_zero_copy or (
            try_zero_copy and _env_requires_gpu() and vk.device != 0 and vk.device_type != 4
        )
        if strict_hw:
            raise Error(
                "SharedGpuBuffer.from_vulkan: hardware zero-copy OPAQUE_FD interop failed on "
                + vk.device_name
                + " ("
                + (zero_copy_err if zero_copy_err.byte_length() > 0 else "missing VK_KHR_external_memory_fd or MAX GPU")
                + ")"
            )

        # Software Vulkan / unsupported ICD fallback: verified pinned-staging path.
        var fallback_vk = vk.create_buffer(buf.byte_size, local=True, shared=False, cpu_reads=True)
        if fallback_vk.vk_buffer == 0:
            return SharedGpuBuffer.from_staging(
                num_floats,
                try_max_gpu=try_max_gpu,
                shared_ctx=buf.max_ctx,
            )

        buf.vk_buffer = fallback_vk^
        buf.has_vk_buffer = True
        if buf.has_max_ctx:
            ref ctx = buf.max_ctx.value()
            buf.max_dev_buf = ctx.enqueue_create_buffer[DType.float32](num_floats)
            buf.max_host_buf = ctx.enqueue_create_host_buffer[DType.float32](num_floats)
            ctx.synchronize()
            buf.mode = INTEROP_MODE_PINNED_STAGING_GPU
        else:
            buf.host_fallback = List[Float32](length=num_floats, fill=Float32(0.0))
            buf.mode = INTEROP_MODE_PINNED_STAGING_HOST
        return buf^

    @staticmethod
    def from_staging(
        num_floats: Int,
        try_max_gpu: Bool = True,
        shared_ctx: Optional[DeviceContext[]] = None,
    ) raises -> SharedGpuBuffer:
        """Create a standalone verified pinned-staging interop buffer (works without Vulkan)."""
        if num_floats <= 0:
            raise Error("SharedGpuBuffer.from_staging: num_floats must be positive")
        var buf = SharedGpuBuffer()
        buf.num_floats = num_floats
        buf.num_elements = num_floats
        buf.dtype = DT_F32
        buf.byte_size = num_floats * 4
        buf.host_fallback = List[Float32](length=num_floats, fill=Float32(0.0))
        if shared_ctx:
            var ctx = shared_ctx.value()
            buf.max_dev_buf = ctx.enqueue_create_buffer[DType.float32](num_floats)
            buf.max_host_buf = ctx.enqueue_create_host_buffer[DType.float32](num_floats)
            ctx.synchronize()
            buf.stream_handle = max_stream_handle(ctx)
            buf.max_ctx = ctx^
            buf.has_max_ctx = True
            buf.mode = INTEROP_MODE_PINNED_STAGING_GPU
            return buf^
        if try_max_gpu:
            try:
                var ctx = open_max_context()
                buf.max_dev_buf = ctx.enqueue_create_buffer[DType.float32](num_floats)
                buf.max_host_buf = ctx.enqueue_create_host_buffer[DType.float32](num_floats)
                ctx.synchronize()
                buf.stream_handle = max_stream_handle(ctx)
                buf.max_ctx = ctx^
                buf.has_max_ctx = True
                buf.mode = INTEROP_MODE_PINNED_STAGING_GPU
                return buf^
            except:
                buf.max_ctx = None
                buf.has_max_ctx = False
        buf.mode = INTEROP_MODE_PINNED_STAGING_HOST
        return buf^

    def is_zero_copy(self) -> Bool:
        return self.mode == INTEROP_MODE_ZERO_COPY_CUDA or self.mode == INTEROP_MODE_ZERO_COPY_HIP

    def has_gpu_device_memory(self) -> Bool:
        return self.is_zero_copy() or self.mode == INTEROP_MODE_PINNED_STAGING_GPU

    def mode_name(self) -> String:
        if self.mode == INTEROP_MODE_ZERO_COPY_CUDA:
            return "zero_copy_cuda"
        if self.mode == INTEROP_MODE_ZERO_COPY_HIP:
            return "zero_copy_hip"
        if self.mode == INTEROP_MODE_PINNED_STAGING_GPU:
            return "pinned_staging_gpu"
        if self.mode == INTEROP_MODE_PINNED_STAGING_HOST:
            return "pinned_staging_host"
        return "none"

    def max_device_addr(self) -> Int:
        """Raw device pointer address for MAX GPU kernels (or host fallback address when CPU-only)."""
        if self.is_zero_copy():
            return self.ext_dev_addr
        if self.mode == INTEROP_MODE_PINNED_STAGING_GPU:
            if self.is_byte_typed and self.max_dev_bytes:
                return Int(self.max_dev_bytes.value().unsafe_ptr())
            if self.max_dev_buf:
                return Int(self.max_dev_buf.value().unsafe_ptr())
        if self.has_vk_buffer and self.vk_buffer.cpu_address != 0:
            return self.vk_buffer.cpu_address
        if self.is_byte_typed and len(self.host_bytes_fallback) > 0:
            return Int(self.host_bytes_fallback.unsafe_ptr())
        if len(self.host_fallback) > 0:
            return Int(self.host_fallback.unsafe_ptr())
        return 0

    def max_device_ptr(self) -> FP:
        """`Pointer[Float32, MutAnyOrigin]` compatible with `GpuMatmul.bind_external` / `max.gpu`."""
        return FP(unsafe_from_address=self.max_device_addr())

    def max_device_byte_ptr(self) -> Pointer[UInt8, MutAnyOrigin]:
        """Byte-typed `Pointer[UInt8, MutAnyOrigin]` for compact F16/BF16/INT8/U8 GPU kernels."""
        return Pointer[UInt8, MutAnyOrigin](unsafe_from_address=self.max_device_addr())

    def max_device_u32_ptr(self) -> Pointer[UInt32, MutAnyOrigin]:
        """`Pointer[UInt32, MutAnyOrigin]` for zero-copy Vulkan<->MAX UInt32 index/indirect staging."""
        return Pointer[UInt32, MutAnyOrigin](unsafe_from_address=self.max_device_addr())

    def vk_mapped_addr(self) -> Int:
        """Vulkan host-visible mapped address (or host backing array when Vulkan is inactive)."""
        if self.has_vk_buffer and self.vk_buffer.cpu_address != 0:
            return self.vk_buffer.cpu_address
        if self.is_byte_typed and len(self.host_bytes_fallback) > 0:
            return Int(self.host_bytes_fallback.unsafe_ptr())
        if len(self.host_fallback) > 0:
            return Int(self.host_fallback.unsafe_ptr())
        if self.is_byte_typed and self.max_host_bytes:
            return Int(self.max_host_bytes.value().unsafe_ptr())
        if self.max_host_buf:
            return Int(self.max_host_buf.value().unsafe_ptr())
        return 0

    def bind_to_matmul(self, mut gm: GpuMatmul, slot: Int) raises:
        """Bind this shared buffer directly into a `GpuMatmul` external slot."""
        if self.dtype != DT_F32 or self.is_byte_typed:
            var bind_n = self.byte_size if (self.dtype == DT_I32 or self.dtype == DT_U32) else self.num_elements
            gm.bind_external_typed(slot, self.max_device_addr(), bind_n, self.dtype)
        else:
            gm.bind_external(slot, self.max_device_ptr(), self.num_floats)

    def alloc_matmul_slot(self, mut gm: GpuMatmul) raises -> Int:
        """Allocate a fresh non-colliding negative slot ID on `gm` bound to this shared buffer."""
        if self.dtype != DT_F32 or self.is_byte_typed:
            var bind_n = self.byte_size if (self.dtype == DT_I32 or self.dtype == DT_U32) else self.num_elements
            return gm.alloc_external_typed_slot(self.max_device_addr(), bind_n, self.dtype)
        return gm.alloc_external_slot(self.max_device_ptr(), self.num_floats)

    @staticmethod
    def from_vulkan_typed(
        mut vk: VulkanGpu,
        num_elements: Int,
        dtype: Int,
        try_zero_copy: Bool = True,
        try_max_gpu: Bool = True,
        shared_ctx: Optional[DeviceContext[]] = None,
        require_zero_copy: Bool = False,
    ) raises -> SharedGpuBuffer:
        """Allocate a typed (`DT_F16`/`DT_BF16`/`DT_F32`/`DT_U32`/`DT_I32`/`DT_I8`) Vulkan<->MAX VRAM buffer."""
        if num_elements <= 0:
            raise Error("SharedGpuBuffer.from_vulkan_typed: num_elements must be positive")
        var bpe = _interop_dtype_bytes(dtype)
        var total_bytes = max(1, num_elements * bpe)
        var n_f32_equiv = (total_bytes + 3) // 4
        var buf = SharedGpuBuffer.from_vulkan(
            vk, n_f32_equiv, try_zero_copy, try_max_gpu, shared_ctx, require_zero_copy
        )
        buf.num_elements = num_elements
        buf.dtype = dtype
        buf.byte_size = total_bytes
        if not buf.is_zero_copy():
            buf.is_byte_typed = True
            buf.host_bytes_fallback = List[UInt8](length=total_bytes, fill=0)
            if buf.mode == INTEROP_MODE_PINNED_STAGING_GPU and buf.has_max_ctx:
                ref ctx = buf.max_ctx.value()
                buf.max_dev_bytes = ctx.enqueue_create_buffer[DType.uint8](total_bytes)
                buf.max_host_bytes = ctx.enqueue_create_host_buffer[DType.uint8](total_bytes)
                buf.max_dev_buf = None
                buf.max_host_buf = None
                ctx.synchronize()
        return buf^

    @staticmethod
    def from_host_typed(
        num_elements: Int,
        dtype: Int,
        try_max_gpu: Bool = True,
        shared_ctx: Optional[DeviceContext[]] = None,
    ) raises -> SharedGpuBuffer:
        """Allocate a byte-typed (`UInt8`-backed) dtype-tagged (`DT_F16`/`DT_BF16`/`DT_F32`/`DT_U32`/`DT_I8`) buffer."""
        if num_elements <= 0:
            raise Error("SharedGpuBuffer.from_host_typed: num_elements must be positive")
        var bpe = _interop_dtype_bytes(dtype)
        var total_bytes = max(1, num_elements * bpe)
        var buf = SharedGpuBuffer()
        buf.num_floats = (total_bytes + 3) // 4
        buf.num_elements = num_elements
        buf.dtype = dtype
        buf.byte_size = total_bytes
        buf.is_byte_typed = True
        buf.host_bytes_fallback = List[UInt8](length=total_bytes, fill=0)
        if shared_ctx:
            var ctx = shared_ctx.value()
            buf.max_dev_bytes = ctx.enqueue_create_buffer[DType.uint8](total_bytes)
            buf.max_host_bytes = ctx.enqueue_create_host_buffer[DType.uint8](total_bytes)
            ctx.synchronize()
            buf.stream_handle = max_stream_handle(ctx)
            buf.max_ctx = ctx^
            buf.has_max_ctx = True
            buf.mode = INTEROP_MODE_PINNED_STAGING_GPU
            return buf^
        if try_max_gpu:
            try:
                var ctx = open_max_context()
                buf.max_dev_bytes = ctx.enqueue_create_buffer[DType.uint8](total_bytes)
                buf.max_host_bytes = ctx.enqueue_create_host_buffer[DType.uint8](total_bytes)
                ctx.synchronize()
                buf.stream_handle = max_stream_handle(ctx)
                buf.max_ctx = ctx^
                buf.has_max_ctx = True
                buf.mode = INTEROP_MODE_PINNED_STAGING_GPU
                return buf^
            except:
                buf.max_ctx = None
                buf.has_max_ctx = False
        buf.mode = INTEROP_MODE_PINNED_STAGING_HOST
        return buf^

    def sync_vk_to_max(mut self) raises:
        """Make Vulkan-side writes visible to MAX GPU (true zero-copy: zero host copies)."""
        if self.is_zero_copy():
            return
        self.sync_vk_to_max_count += 1
        if self.mode == INTEROP_MODE_PINNED_STAGING_GPU and self.has_max_ctx:
            var src_addr = self.vk_mapped_addr()
            if src_addr != 0:
                ref ctx = self.max_ctx.value()
                if self.is_byte_typed and self.max_host_bytes and self.max_dev_bytes:
                    ref hb = self.max_host_bytes.value()
                    ref db = self.max_dev_bytes.value()
                    var h_addr = Int(hb.unsafe_ptr())
                    if src_addr != h_addr:
                        _ = external_call["memcpy", Int](h_addr, src_addr, self.byte_size)
                    ctx.enqueue_copy(
                        db.create_sub_buffer[DType.uint8](0, self.byte_size),
                        hb.create_sub_buffer[DType.uint8](0, self.byte_size),
                    )
                    ctx.synchronize()
                elif self.max_host_buf and self.max_dev_buf:
                    ref hbuf = self.max_host_buf.value()
                    ref dbuf = self.max_dev_buf.value()
                    var h_addr = Int(hbuf.unsafe_ptr())
                    if src_addr != h_addr:
                        _ = external_call["memcpy", Int](h_addr, src_addr, self.byte_size)
                    ctx.enqueue_copy(
                        dbuf.create_sub_buffer[DType.float32](0, self.num_floats),
                        hbuf.create_sub_buffer[DType.float32](0, self.num_floats),
                    )
                    ctx.synchronize()

    def sync_max_to_vk(mut self) raises:
        """Make MAX GPU kernel outputs visible to Vulkan/host (true zero-copy: zero host copies)."""
        if self.is_zero_copy():
            if self.has_max_ctx:
                self.max_ctx.value().synchronize()
            return
        self.sync_max_to_vk_count += 1
        if self.mode == INTEROP_MODE_PINNED_STAGING_GPU and self.has_max_ctx:
            ref ctx = self.max_ctx.value()
            if self.is_byte_typed and self.max_host_bytes and self.max_dev_bytes:
                ref hb = self.max_host_bytes.value()
                ref db = self.max_dev_bytes.value()
                ctx.enqueue_copy(
                    hb.create_sub_buffer[DType.uint8](0, self.byte_size),
                    db.create_sub_buffer[DType.uint8](0, self.byte_size),
                )
                ctx.synchronize()
                var dst_addr = self.vk_mapped_addr()
                var h_addr = Int(hb.unsafe_ptr())
                if dst_addr != 0 and dst_addr != h_addr:
                    _ = external_call["memcpy", Int](dst_addr, h_addr, self.byte_size)
            elif self.max_host_buf and self.max_dev_buf:
                ref hbuf = self.max_host_buf.value()
                ref dbuf = self.max_dev_buf.value()
                ctx.enqueue_copy(
                    hbuf.create_sub_buffer[DType.float32](0, self.num_floats),
                    dbuf.create_sub_buffer[DType.float32](0, self.num_floats),
                )
                ctx.synchronize()
                var dst_addr = self.vk_mapped_addr()
                var h_addr = Int(hbuf.unsafe_ptr())
                if dst_addr != 0 and dst_addr != h_addr:
                    _ = external_call["memcpy", Int](dst_addr, h_addr, self.byte_size)

    def write_host_bytes(mut self, src: List[UInt8]) raises:
        """Write raw byte payload (F16/BF16/INT8/U8) from host into VRAM and sync to MAX GPU."""
        var nb = min(len(src), self.byte_size)
        if nb <= 0:
            return
        if self.is_zero_copy() and self.ext_dev_addr != 0 and self.driver.fn_memcpy_htod != 0:
            _ = self.driver.memcpy_htod(self.ext_dev_addr, Int(src.unsafe_ptr()), nb)
            return
        var dst_addr = self.vk_mapped_addr()
        if dst_addr != 0:
            _ = external_call["memcpy", Int](dst_addr, Int(src.unsafe_ptr()), nb)
            self.sync_vk_to_max()

    def read_host_bytes(mut self) raises -> List[UInt8]:
        """Synchronize MAX GPU writes back and return raw bytes (`List[UInt8]`)."""
        self.sync_max_to_vk()
        var out = List[UInt8](length=self.byte_size, fill=0)
        if self.byte_size <= 0:
            return out^
        if self.is_zero_copy() and self.ext_dev_addr != 0 and self.driver.fn_memcpy_dtoh != 0:
            _ = self.driver.memcpy_dtoh(Int(out.unsafe_ptr()), self.ext_dev_addr, self.byte_size)
            return out^
        var src_addr = self.vk_mapped_addr()
        if src_addr != 0:
            _ = external_call["memcpy", Int](Int(out.unsafe_ptr()), src_addr, self.byte_size)
        return out^

    def write_host(mut self, src: List[Float32]) raises:
        """Write float32 payload from host into the shared buffer and make visible to MAX GPU."""
        var n = min(len(src), self.num_floats)
        if n <= 0:
            return
        var bytes = n * 4
        if self.is_zero_copy() and self.ext_dev_addr != 0 and self.driver.fn_memcpy_htod != 0:
            _ = self.driver.memcpy_htod(self.ext_dev_addr, Int(src.unsafe_ptr()), bytes)
            return
        var dst_addr = self.vk_mapped_addr()
        if dst_addr != 0:
            _ = external_call["memcpy", Int](dst_addr, Int(src.unsafe_ptr()), bytes)
            self.sync_vk_to_max()

    def read_host(mut self) raises -> List[Float32]:
        """Synchronize MAX GPU writes back and return a host `List[Float32]` copy."""
        self.sync_max_to_vk()
        var out = List[Float32](length=self.num_floats, fill=Float32(0.0))
        if self.num_floats <= 0:
            return out^
        if self.is_zero_copy() and self.ext_dev_addr != 0 and self.driver.fn_memcpy_dtoh != 0:
            _ = self.driver.memcpy_dtoh(Int(out.unsafe_ptr()), self.ext_dev_addr, self.byte_size)
            return out^
        var src_addr = self.vk_mapped_addr()
        if src_addr != 0:
            _ = external_call["memcpy", Int](Int(out.unsafe_ptr()), src_addr, self.byte_size)
        return out^

    def write_host_u32(mut self, src: List[UInt32]) raises:
        """Write UInt32 payload from host into a `DT_U32`/`DT_I32` typed shared buffer and sync to MAX GPU."""
        var n = min(len(src), self.byte_size // 4)
        if n <= 0:
            return
        var nb = n * 4
        if self.is_zero_copy() and self.ext_dev_addr != 0 and self.driver.fn_memcpy_htod != 0:
            _ = self.driver.memcpy_htod(self.ext_dev_addr, Int(src.unsafe_ptr()), nb)
            return
        var dst_addr = self.vk_mapped_addr()
        if dst_addr != 0:
            _ = external_call["memcpy", Int](dst_addr, Int(src.unsafe_ptr()), nb)
            self.sync_vk_to_max()

    def read_host_u32(mut self) raises -> List[UInt32]:
        """Synchronize MAX GPU writes back and return a host `List[UInt32]` copy."""
        self.sync_max_to_vk()
        var n = self.byte_size // 4
        var out = List[UInt32](length=max(0, n), fill=UInt32(0))
        if n <= 0:
            return out^
        var nb = n * 4
        if self.is_zero_copy() and self.ext_dev_addr != 0 and self.driver.fn_memcpy_dtoh != 0:
            _ = self.driver.memcpy_dtoh(Int(out.unsafe_ptr()), self.ext_dev_addr, nb)
            return out^
        var src_addr = self.vk_mapped_addr()
        if src_addr != 0:
            _ = external_call["memcpy", Int](Int(out.unsafe_ptr()), src_addr, nb)
        return out^

    def destroy_vulkan(mut self, mut vk: VulkanGpu):
        """Explicitly release the underlying Vulkan buffer (call before `vk` is destroyed)."""
        if self.ext_mem_handle != 0:
            self.driver.destroy_ext_mem(self.ext_mem_handle)
            self.ext_mem_handle = 0
            self.ext_dev_addr = 0
        if self.exported_fd >= 0:
            _ = close_fd(self.exported_fd)
            self.exported_fd = -1
        if self.has_vk_buffer:
            vk.destroy_buffer(self.vk_buffer)
            self.vk_buffer = GpuBuffer()
            self.has_vk_buffer = False

    def __deinit__(deinit self):
        if self.ext_mem_handle != 0:
            self.driver.destroy_ext_mem(self.ext_mem_handle)
        if self.exported_fd >= 0:
            _ = close_fd(self.exported_fd)


# ---------------------------------------------------------------------------
# SharedGpuTimeline: External Timeline Semaphore Sync + Deterministic CPU Fallback
# ---------------------------------------------------------------------------


struct SharedGpuTimeline(Movable):
    """Cross-API timeline semaphore synchronizing Vulkan and MAX GPU streams.

    Creates an exportable Vulkan timeline semaphore (`VK_KHR_external_semaphore_fd` / `OPAQUE_FD`)
    and imports it into CUDA/HIP (`cuImportExternalSemaphore` / `hipImportExternalSemaphore`) so
    Vulkan queue submissions and MAX GPU kernels synchronize directly on hardware with zero CPU
    polling. A driver that cannot import a timeline semaphore (ROCm on Linux) gets
    `TIMELINE_MODE_HOST_BRIDGE`: the same Vulkan semaphore, with the CPU waiting on it before MAX
    work is queued and signalling it once the MAX stream has drained. Every order the native mode
    guarantees still holds, at the cost of one CPU wait each way. Without any Vulkan semaphore it is
    a monotonic CPU counter.

    In host-bridge mode submit the Vulkan work that signals a value BEFORE calling `wait_on_max`
    for it, and call `signal_from_max` before submitting Vulkan work that waits on that value.
    """

    var mode: Int
    var value: UInt64
    var vk_semaphore: Int
    var vk_device: Int
    var vk_fn_signal_semaphore: Int
    var vk_fn_wait_semaphores: Int
    var owns_vk_semaphore: Bool
    var ext_sem_handle: Int
    var exported_fd: Int
    var default_stream: Int
    var max_ctx: Optional[DeviceContext[]]
    var driver: ExternalGpuDriver
    var wait_count: Int
    var signal_count: Int

    def __init__(out self, initial_value: UInt64 = 0):
        self.mode = TIMELINE_MODE_CPU_FALLBACK
        self.value = initial_value
        self.vk_semaphore = 0
        self.vk_device = 0
        self.vk_fn_signal_semaphore = 0
        self.vk_fn_wait_semaphores = 0
        self.owns_vk_semaphore = False
        self.ext_sem_handle = 0
        self.exported_fd = -1
        self.default_stream = 0
        self.max_ctx = None
        self.driver = ExternalGpuDriver()
        self.wait_count = 0
        self.signal_count = 0

    @staticmethod
    def from_vulkan(
        mut vk: VulkanGpu,
        initial_value: UInt64 = 0,
        shared_ctx: Optional[DeviceContext[]] = None,
        require_gpu_native: Bool = False,
    ) raises -> SharedGpuTimeline:
        """Create a cross-API exportable timeline semaphore bridge backed by Vulkan + CUDA/HIP."""
        var tl = SharedGpuTimeline(initial_value)
        if shared_ctx:
            tl.max_ctx = shared_ctx.value()
            tl.default_stream = max_stream_handle(tl.max_ctx.value())
            try:
                tl.max_ctx.value().synchronize()
            except:
                pass
        if vk.device == 0:
            if require_gpu_native:
                raise Error("SharedGpuTimeline.from_vulkan: Vulkan device not initialized")
            return tl^

        var fail_reason: String
        if vk.has_external_semaphore_fd:
            var drv = ExternalGpuDriver.probe()
            if drv.has_semaphore_interop():
                # Keep a live persistent DeviceContext on `tl` so `default_stream` is never dangling.
                if not tl.max_ctx:
                    try:
                        var ctx = open_max_context()
                        ctx.synchronize()
                        tl.default_stream = max_stream_handle(ctx)
                        tl.max_ctx = ctx^
                    except:
                        pass
                var sem = vk.create_exportable_timeline_semaphore(initial_value)
                if sem != 0:
                    var fd = vk.export_timeline_semaphore_fd(sem)
                    if fd >= 0:
                        var ok, sem_h = drv.import_fd_semaphore(fd, is_timeline=True)
                        if ok:
                            tl._adopt_vk_semaphore(vk, sem)
                            tl.mode = (
                                TIMELINE_MODE_EXTERNAL_CUDA
                                if drv.backend_mode == INTEROP_MODE_ZERO_COPY_CUDA
                                else TIMELINE_MODE_EXTERNAL_HIP
                            )
                            tl.ext_sem_handle = sem_h
                            tl.driver = drv^
                            return tl^
                        else:
                            _ = close_fd(fd)
                            fail_reason = "cuImportExternalSemaphore failed (rc=" + String(drv.last_rc) + ")"
                    else:
                        fail_reason = "vkGetSemaphoreFdKHR failed"
                    vk.destroy_semaphore(sem)
                else:
                    fail_reason = "create_exportable_timeline_semaphore failed"
            else:
                fail_reason = "CUDA/HIP external semaphore symbols unavailable"
            tl.driver = drv^
        else:
            fail_reason = "VK_KHR_external_semaphore_fd not supported by ICD"

        if not require_gpu_native and tl.max_ctx:
            var sem = vk.create_timeline_semaphore(initial_value)
            if sem != 0:
                tl._adopt_vk_semaphore(vk, sem)
                tl.mode = TIMELINE_MODE_HOST_BRIDGE
                return tl^

        if require_gpu_native or (_env_requires_gpu() and vk.device_type != 4):
            raise Error(
                "SharedGpuTimeline.from_vulkan: hardware external timeline semaphore failed on "
                + vk.device_name
                + " ("
                + fail_reason
                + ")"
            )
        tl.vk_semaphore = vk.timeline
        tl.owns_vk_semaphore = False
        return tl^

    def _adopt_vk_semaphore(mut self, vk: VulkanGpu, semaphore: Int):
        self.vk_semaphore = semaphore
        self.vk_device = vk.device
        self.vk_fn_signal_semaphore = vk.fn_signal_semaphore
        self.vk_fn_wait_semaphores = vk.fn_wait_semaphores
        self.owns_vk_semaphore = True

    def is_gpu_native(self) -> Bool:
        """True when MAX streams wait on and signal the Vulkan semaphore without the CPU."""
        return self.mode != TIMELINE_MODE_CPU_FALLBACK and self.ext_sem_handle != 0

    def is_synchronized(self) -> Bool:
        """True when Vulkan and MAX work is really ordered, natively or through the CPU."""
        return self.vk_semaphore != 0 and (self.is_gpu_native() or self.mode == TIMELINE_MODE_HOST_BRIDGE)

    def _drain_max(mut self, stream: Int) -> Bool:
        """Wait until all work queued on the MAX stream has finished."""
        if stream != 0 and stream != self.default_stream:
            return self.driver.synchronize_stream(stream)
        if not self.max_ctx:
            return False
        try:
            self.max_ctx.value().synchronize()
            return True
        except:
            return False

    def _host_signal(self, target_value: UInt64) -> Bool:
        if self.vk_device == 0 or self.vk_semaphore == 0 or self.vk_fn_signal_semaphore == 0:
            return False
        var info = List[UInt8](length=32, fill=0)
        var addr = Int(info.unsafe_ptr())
        _put_u32(addr, 0, TYPE_SEMAPHORE_SIGNAL_INFO)
        _put_u64(addr, 16, UInt64(self.vk_semaphore))
        _put_u64(addr, 24, target_value)
        var rc = _call2(self.vk_fn_signal_semaphore, self.vk_device, addr)
        var _ka = Int(Pointer(to=info))
        _ = _ka
        return rc == SUCCESS

    def _host_wait(self, target_value: UInt64) -> Bool:
        if self.vk_device == 0 or self.vk_semaphore == 0 or self.vk_fn_wait_semaphores == 0:
            return False
        var sems = List[UInt64](length=1, fill=UInt64(self.vk_semaphore))
        var vals = List[UInt64](length=1, fill=target_value)
        var info = List[UInt8](length=40, fill=0)
        var addr = Int(info.unsafe_ptr())
        _put_u32(addr, 0, TYPE_SEMAPHORE_WAIT_INFO)
        _put_u32(addr, 20, UInt32(1))
        _put_u64(addr, 24, UInt64(Int(sems.unsafe_ptr())))
        _put_u64(addr, 32, UInt64(Int(vals.unsafe_ptr())))
        var rc = _call3(self.vk_fn_wait_semaphores, self.vk_device, addr, Int(WAIT_TIMEOUT_NS))
        var _ka1 = Int(Pointer(to=sems))
        var _ka2 = Int(Pointer(to=vals))
        var _ka3 = Int(Pointer(to=info))
        _ = _ka1
        _ = _ka2
        _ = _ka3
        return rc == SUCCESS

    def current_value(self) -> UInt64:
        return self.value

    def next_value(mut self) -> UInt64:
        self.value += 1
        return self.value

    def signal_from_vulkan(mut self, target_value: UInt64):
        """Signal the real Vulkan timeline semaphore at `target_value` (or record in CPU fallback)."""
        if target_value > self.value:
            self.value = target_value
        self.signal_count += 1
        if self.is_synchronized():
            _ = self._host_signal(target_value)

    def signal_from_vulkan_vk(mut self, mut vk: VulkanGpu, target_value: UInt64) -> Bool:
        """Host-signal the real Vulkan timeline semaphore at `target_value` (or record in CPU mode)."""
        if target_value > self.value:
            self.value = target_value
        self.signal_count += 1
        if self.is_synchronized():
            return vk.signal_timeline_semaphore(self.vk_semaphore, target_value)
        return True

    def wait_on_max(mut self, target_value: UInt64, stream: Int = -1) -> Bool:
        """Enqueue a MAX GPU stream wait for Vulkan's timeline `target_value`."""
        self.wait_count += 1
        if self.is_gpu_native():
            var st = self.default_stream if stream < 0 else stream
            return self.driver.wait_ext_sem(self.ext_sem_handle, target_value, st)
        if self.mode == TIMELINE_MODE_HOST_BRIDGE:
            return self._host_wait(target_value)
        return self.value >= target_value

    def signal_from_max(mut self, target_value: UInt64, stream: Int = -1) -> Bool:
        """Enqueue a MAX GPU stream signal at `target_value` for Vulkan to await."""
        self.signal_count += 1
        if target_value > self.value:
            self.value = target_value
        if self.is_gpu_native():
            var st = self.default_stream if stream < 0 else stream
            return self.driver.signal_ext_sem(self.ext_sem_handle, target_value, st)
        if self.mode == TIMELINE_MODE_HOST_BRIDGE:
            # Signal even after a failed drain: Vulkan work may already be waiting on it.
            var drained = self._drain_max(self.default_stream if stream < 0 else stream)
            return self._host_signal(target_value) and drained
        return True

    def wait_on_vulkan(mut self, target_value: UInt64) -> Bool:
        """Wait on the real Vulkan timeline semaphore reaching `target_value` (or CPU fallback)."""
        self.wait_count += 1
        if self.is_synchronized():
            return self._host_wait(target_value)
        return self.value >= target_value

    def wait_on_vulkan_vk(mut self, mut vk: VulkanGpu, target_value: UInt64) -> Bool:
        """Wait on the real Vulkan timeline semaphore reaching `target_value`."""
        self.wait_count += 1
        if self.is_synchronized():
            return vk.wait_timeline_semaphore(self.vk_semaphore, target_value)
        return self.value >= target_value

    def destroy_vulkan(mut self, mut vk: VulkanGpu):
        """Release external semaphore handle and owned Vulkan timeline semaphore before `vk.close()`."""
        if self.ext_sem_handle != 0:
            self.driver.destroy_ext_sem(self.ext_sem_handle)
            self.ext_sem_handle = 0
        if self.exported_fd >= 0:
            _ = close_fd(self.exported_fd)
            self.exported_fd = -1
        if self.owns_vk_semaphore and self.vk_semaphore != 0:
            vk.destroy_semaphore(self.vk_semaphore)
            self.vk_semaphore = 0
            self.owns_vk_semaphore = False
        self.vk_device = 0
        self.vk_fn_signal_semaphore = 0
        self.vk_fn_wait_semaphores = 0

    def __deinit__(deinit self):
        if self.ext_sem_handle != 0:
            self.driver.destroy_ext_sem(self.ext_sem_handle)
        if self.exported_fd >= 0:
            _ = close_fd(self.exported_fd)


# ---------------------------------------------------------------------------
# SharedGpuImage: Zero-Copy Vulkan VkImage <-> CUDA/HIP Mipmapped Array Hook
# ---------------------------------------------------------------------------


struct SharedGpuImage(Movable):
    """External-memory import handle mapping an exported `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`
    `VkImage` allocation directly into a CUDA/HIP mipmapped array (`cuExternalMemoryGetMappedMipmappedArray`
    / `hipExternalMemoryGetMappedMipmappedArray`) with host-buffer fallback when hardware interop is absent."""

    var width: Int
    var height: Int
    var channels: Int
    var dtype: Int
    var byte_size: Int
    var mode: Int
    var ext_mem_handle: Int
    var mipmapped_array_handle: Int
    var level0_array_handle: Int
    var surface_object_handle: Int
    var driver: ExternalGpuDriver
    var host_pixels: List[UInt8]

    def __init__(out self):
        self.width = 0
        self.height = 0
        self.channels = 4
        self.dtype = DT_F16
        self.byte_size = 0
        self.mode = INTEROP_MODE_NONE
        self.ext_mem_handle = 0
        self.mipmapped_array_handle = 0
        self.level0_array_handle = 0
        self.surface_object_handle = 0
        self.driver = ExternalGpuDriver()
        self.host_pixels = List[UInt8]()

    @staticmethod
    def from_external_fd(
        fd: Int,
        alloc_bytes: Int,
        width: Int,
        height: Int,
        channels: Int = 4,
        dtype: Int = DT_F16,
        num_levels: Int = 1,
        dedicated: Bool = True,
    ) -> SharedGpuImage:
        """Imports an exported Vulkan `VkImage` opaque FD into CUDA/HIP mipmapped array memory."""
        var img = SharedGpuImage()
        img.width = max(1, width)
        img.height = max(1, height)
        img.channels = max(1, channels)
        img.dtype = dtype
        var bpe = max(1, dtype_bytes(dtype))
        img.byte_size = max(alloc_bytes, img.width * img.height * img.channels * bpe)
        var drv = ExternalGpuDriver.probe()
        if fd >= 0 and drv.has_memory_interop() and drv.fn_map_ext_mip_array != 0:
            # CUDA_EXTERNAL_MEMORY_HANDLE_DESC (104 B on 64-bit Linux, zero-padded to 128 B)
            # type@0, handle.fd@8, size@24, flags@32 (matches `import_fd_buffer` exact ABI)
            var hdesc = List[UInt8](length=128, fill=0)
            var hd = Int(hdesc.unsafe_ptr())
            _put_u32(hd, 0, CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD)
            _put_i32(hd, 8, Int32(fd))
            _put_u64(hd, 24, UInt64(img.byte_size))
            _put_u32(hd, 32, CUDA_EXTERNAL_MEMORY_DEDICATED if dedicated else UInt32(0))
            var ext_slot = List[UInt64](length=1, fill=0)
            var rc = _call2(drv.fn_import_ext_mem, Int(ext_slot.unsafe_ptr()), hd)
            var _ka_hd = Int(Pointer(to=hdesc))
            _ = _ka_hd
            var ext_h = Int(ext_slot[0])
            if rc == CU_SUCCESS and ext_h != 0:
                # CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC (zero-padded to 128 B):
                # offset@0 (u64), arrayDesc@8 (CUDA_ARRAY3D_DESCRIPTOR = 40 B padded to 8B align),
                # numLevels@48 (u32)
                var mdesc = List[UInt8](length=128, fill=0)
                var md = Int(mdesc.unsafe_ptr())
                _put_u64(md, 0, UInt64(0))
                _put_u64(md, 8, UInt64(img.width))
                _put_u64(md, 16, UInt64(img.height))
                _put_u64(md, 24, UInt64(0))
                # Format: CU_AD_FORMAT_HALF=0x10, FLOAT=0x20, UNSIGNED_INT8=0x01
                var cu_fmt = UInt32(0x20) if dtype == DT_F32 else (UInt32(0x10) if (dtype == DT_F16 or dtype == DT_BF16) else UInt32(0x01))
                _put_u32(md, 32, cu_fmt)
                _put_u32(md, 36, UInt32(img.channels))
                # CUDA_ARRAY3D_SURFACE_LDST (0x02) enables hardware `CUsurfObject` (`suld.b.2d` / `sust.b.2d`)
                _put_u32(md, 40, UInt32(0x02))
                _put_u32(md, 48, UInt32(max(1, num_levels)))
                var mip_slot = List[UInt64](length=1, fill=0)
                var rc2 = _call3(drv.fn_map_ext_mip_array, Int(mip_slot.unsafe_ptr()), ext_h, md)
                if rc2 != CU_SUCCESS or mip_slot[0] == 0:
                    _put_u32(md, 40, UInt32(0))
                    mip_slot[0] = 0
                    rc2 = _call3(drv.fn_map_ext_mip_array, Int(mip_slot.unsafe_ptr()), ext_h, md)
                var _ka_md = Int(Pointer(to=mdesc))
                _ = _ka_md
                var mip_h = Int(mip_slot[0])
                if rc2 == CU_SUCCESS and mip_h != 0:
                    img.ext_mem_handle = ext_h
                    img.mipmapped_array_handle = mip_h
                    var ok_lvl, arr_h = drv.get_mipmapped_array_level(mip_h, 0)
                    if ok_lvl and arr_h != 0:
                        img.level0_array_handle = arr_h
                        # The kernels that read a surface object are PTX (`suld`/`sust`).
                        if drv.backend_mode == INTEROP_MODE_ZERO_COPY_CUDA:
                            var ok_surf, surf_h = drv.create_surface_object(arr_h)
                            if ok_surf and surf_h != 0:
                                img.surface_object_handle = surf_h
                    img.mode = drv.backend_mode
                    img.driver = drv^
                    return img^
                drv.destroy_ext_mem(ext_h)
        if fd >= 0:
            _ = close_fd(fd)
        img.mode = INTEROP_MODE_PINNED_STAGING_HOST
        img.host_pixels = List[UInt8](length=img.byte_size, fill=0)
        return img^

    def is_zero_copy(self) -> Bool:
        return self.mode == INTEROP_MODE_ZERO_COPY_CUDA or self.mode == INTEROP_MODE_ZERO_COPY_HIP

    def has_surface_object(self) -> Bool:
        return self.surface_object_handle != 0

    def __deinit__(deinit self):
        if self.surface_object_handle != 0:
            self.driver.destroy_surface_object(self.surface_object_handle)
        if self.ext_mem_handle != 0:
            self.driver.destroy_ext_mem(self.ext_mem_handle)
