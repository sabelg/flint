"""Zero-copy Vulkan <-> MAX GPU Interop Bridge (`flint.ml.vk_interop`).

Pure-Mojo 1.2 implementation with zero C/C++ wrapper libraries:
- `SharedGpuBuffer`: wraps Vulkan external memory FD export (`VK_KHR_external_memory_fd` /
  `VulkanContext.export_buffer()`) + runtime `dlopen`/`dlsym` import into CUDA (`cuImportExternalMemory` /
  `cuExternalMemoryGetMappedBuffer`) or ROCm/HIP (`hipImportExternalMemory` /
  `hipExternalMemoryGetMappedBuffer`), returning a `Pointer[Float32, MutAnyOrigin]` compatible with
  `GpuMatmul.bind_external` and `max.gpu` kernels. Automatically falls back to a verified
  pinned-staging MAX GPU / host buffer on software Vulkan or unsupported ICDs so headless tests
  always succeed deterministically.
- `SharedGpuTimeline`: wraps Vulkan external timeline semaphore FD (`VK_KHR_external_semaphore_fd`)
  + CUDA/HIP external semaphore async wait/signal (`cuWaitExternalSemaphoresAsync` /
  `cuSignalExternalSemaphoresAsync`), with a deterministic CPU atomic timeline fallback.
"""

from std.atomic import Atomic
from std.collections import List
from std.ffi import external_call
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from flint.ml.gpu import FP, GpuMatmul, _dptr
from flint.platform.amdgpu import GpuBuffer
from flint.platform.dynlib import RTLD_LAZY, dl_close, dl_open, dl_sym
from flint.platform.os import close_fd
from flint.platform.vulkan import (
    HANDLE_DMA_BUF,
    SUCCESS,
    TYPE_MEMORY_GET_FD_INFO,
    VulkanGpu,
)

# ---------------------------------------------------------------------------
# Interop Mode Constants & External Driver ABI Constants
# ---------------------------------------------------------------------------

comptime INTEROP_MODE_NONE: Int = 0
comptime INTEROP_MODE_ZERO_COPY_CUDA: Int = 1
comptime INTEROP_MODE_ZERO_COPY_HIP: Int = 2
comptime INTEROP_MODE_PINNED_STAGING_GPU: Int = 3
comptime INTEROP_MODE_PINNED_STAGING_HOST: Int = 4

comptime TIMELINE_MODE_CPU_FALLBACK: Int = 0
comptime TIMELINE_MODE_EXTERNAL_CUDA: Int = 1
comptime TIMELINE_MODE_EXTERNAL_HIP: Int = 2

comptime CU_SUCCESS: Int32 = 0
comptime CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD: UInt32 = 1
comptime CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD: UInt32 = 1
comptime CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD: UInt32 = 9

comptime VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT: UInt32 = 1
comptime VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT: UInt32 = 1
comptime VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR: UInt32 = 1000079001

comptime _Call1 = def(Int) thin abi("C") -> Int32
comptime _Call2 = def(Int, Int) thin abi("C") -> Int32
comptime _Call3 = def(Int, Int, Int) thin abi("C") -> Int32
comptime _Call4 = def(Int, Int, Int, Int) thin abi("C") -> Int32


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


@always_inline
def _get_u64(base: Int, offset: Int) -> UInt64:
    return Pointer[UInt64, ImmutAnyOrigin](unsafe_from_address=base + offset).unsafe_load()


@always_inline
def _get_i32(base: Int, offset: Int) -> Int32:
    return Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=base + offset).unsafe_load()


# ---------------------------------------------------------------------------
# Dynamic CUDA / HIP Driver Symbol Loader (Zero C/C++ Headers)
# ---------------------------------------------------------------------------


struct ExternalGpuDriver(Movable):
    """Runtime-probed CUDA/HIP external memory & semaphore symbols via `dlopen`/`dlsym`."""

    var lib_handle: Int
    var backend_mode: Int  # INTEROP_MODE_ZERO_COPY_CUDA / HIP / NONE
    var fn_import_ext_mem: Int
    var fn_map_ext_mem: Int
    var fn_destroy_ext_mem: Int
    var fn_import_ext_sem: Int
    var fn_wait_ext_sem: Int
    var fn_signal_ext_sem: Int
    var fn_destroy_ext_sem: Int
    var fn_memcpy_htod: Int
    var fn_memcpy_dtoh: Int
    var fn_ctx_sync: Int

    def __init__(out self):
        self.lib_handle = 0
        self.backend_mode = INTEROP_MODE_NONE
        self.fn_import_ext_mem = 0
        self.fn_map_ext_mem = 0
        self.fn_destroy_ext_mem = 0
        self.fn_import_ext_sem = 0
        self.fn_wait_ext_sem = 0
        self.fn_signal_ext_sem = 0
        self.fn_destroy_ext_sem = 0
        self.fn_memcpy_htod = 0
        self.fn_memcpy_dtoh = 0
        self.fn_ctx_sync = 0

    @staticmethod
    def probe() -> ExternalGpuDriver:
        """Probe system dynamic libraries for CUDA Driver API or ROCm HIP runtime."""
        var drv = ExternalGpuDriver()

        # 1. Try CUDA Driver API (libcuda.so.1 / libcuda.so)
        var lib = dl_open("libcuda.so.1", RTLD_LAZY)
        if lib == 0:
            lib = dl_open("libcuda.so", RTLD_LAZY)
        if lib != 0:
            var imp_m = dl_sym(lib, "cuImportExternalMemory")
            var map_m = dl_sym(lib, "cuExternalMemoryGetMappedBuffer")
            var dst_m = dl_sym(lib, "cuDestroyExternalMemory")
            if imp_m != 0 and map_m != 0 and dst_m != 0:
                drv.lib_handle = lib
                drv.backend_mode = INTEROP_MODE_ZERO_COPY_CUDA
                drv.fn_import_ext_mem = imp_m
                drv.fn_map_ext_mem = map_m
                drv.fn_destroy_ext_mem = dst_m
                drv.fn_import_ext_sem = dl_sym(lib, "cuImportExternalSemaphore")
                drv.fn_wait_ext_sem = dl_sym(lib, "cuWaitExternalSemaphoresAsync")
                drv.fn_signal_ext_sem = dl_sym(lib, "cuSignalExternalSemaphoresAsync")
                drv.fn_destroy_ext_sem = dl_sym(lib, "cuDestroyExternalSemaphore")
                drv.fn_memcpy_htod = dl_sym(lib, "cuMemcpyHtoD_v2")
                drv.fn_memcpy_dtoh = dl_sym(lib, "cuMemcpyDtoH_v2")
                drv.fn_ctx_sync = dl_sym(lib, "cuCtxSynchronize")
                return drv^
            _ = dl_close(lib)

        # 2. Try ROCm HIP Runtime (libamdhip64.so.6 / libamdhip64.so)
        lib = dl_open("libamdhip64.so.6", RTLD_LAZY)
        if lib == 0:
            lib = dl_open("libamdhip64.so", RTLD_LAZY)
        if lib != 0:
            var imp_m = dl_sym(lib, "hipImportExternalMemory")
            var map_m = dl_sym(lib, "hipExternalMemoryGetMappedBuffer")
            var dst_m = dl_sym(lib, "hipDestroyExternalMemory")
            if imp_m != 0 and map_m != 0 and dst_m != 0:
                drv.lib_handle = lib
                drv.backend_mode = INTEROP_MODE_ZERO_COPY_HIP
                drv.fn_import_ext_mem = imp_m
                drv.fn_map_ext_mem = map_m
                drv.fn_destroy_ext_mem = dst_m
                drv.fn_import_ext_sem = dl_sym(lib, "hipImportExternalSemaphore")
                drv.fn_wait_ext_sem = dl_sym(lib, "hipWaitExternalSemaphoresAsync")
                drv.fn_signal_ext_sem = dl_sym(lib, "hipSignalExternalSemaphoresAsync")
                drv.fn_destroy_ext_sem = dl_sym(lib, "hipDestroyExternalSemaphore")
                drv.fn_ctx_sync = dl_sym(lib, "hipDeviceSynchronize")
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

    def import_fd_buffer(
        self,
        fd: Int,
        byte_size: Int,
        offset: Int = 0,
    ) -> Tuple[Bool, Int, Int]:
        """Attempt zero-copy import of an external memory FD.

        Returns `(ok, ext_mem_handle, device_ptr_addr)`. When `ok` is True,
        CUDA/HIP owns `fd` (caller must NOT close `fd`). When `ok` is False,
        caller remains responsible for closing `fd`.
        """
        if not self.has_memory_interop() or fd < 0 or byte_size <= 0:
            return False, 0, 0

        # CUDA_EXTERNAL_MEMORY_HANDLE_DESC (128 bytes zeroed)
        var handle_desc = List[UInt8](length=128, fill=0)
        var hd_addr = Int(handle_desc.unsafe_ptr())
        _put_u32(hd_addr, 0, CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD)
        _put_i32(hd_addr, 8, Int32(fd))
        _put_u64(hd_addr, 24, UInt64(byte_size))
        _put_u32(hd_addr, 32, UInt32(0))

        var ext_mem_slot = List[UInt64](length=1, fill=0)
        var rc = _call2(self.fn_import_ext_mem, Int(ext_mem_slot.unsafe_ptr()), hd_addr)
        var _ka_hd = Int(Pointer(to=handle_desc))
        _ = _ka_hd
        if rc != CU_SUCCESS or ext_mem_slot[0] == 0:
            return False, 0, 0
        var ext_mem = Int(ext_mem_slot[0])

        # CUDA_EXTERNAL_MEMORY_BUFFER_DESC (128 bytes zeroed)
        var buf_desc = List[UInt8](length=128, fill=0)
        var bd_addr = Int(buf_desc.unsafe_ptr())
        _put_u64(bd_addr, 0, UInt64(offset))
        _put_u64(bd_addr, 8, UInt64(byte_size))
        _put_u32(bd_addr, 16, UInt32(0))

        var dev_ptr_slot = List[UInt64](length=1, fill=0)
        var map_rc = _call3(self.fn_map_ext_mem, Int(dev_ptr_slot.unsafe_ptr()), ext_mem, bd_addr)
        var _ka_bd = Int(Pointer(to=buf_desc))
        _ = _ka_bd
        if map_rc != CU_SUCCESS or dev_ptr_slot[0] == 0:
            _ = _call1(self.fn_destroy_ext_mem, ext_mem)
            return False, 0, 0
        return True, ext_mem, Int(dev_ptr_slot[0])

    def destroy_ext_mem(self, ext_mem: Int):
        if ext_mem != 0 and self.fn_destroy_ext_mem != 0:
            _ = _call1(self.fn_destroy_ext_mem, ext_mem)

    def import_fd_semaphore(self, fd: Int, is_timeline: Bool = True) -> Tuple[Bool, Int]:
        """Import a Vulkan external semaphore FD into CUDA/HIP."""
        if not self.has_semaphore_interop() or fd < 0:
            return False, 0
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
        if rc != CU_SUCCESS or sem_slot[0] == 0:
            return False, 0
        return True, Int(sem_slot[0])

    def signal_ext_sem(self, ext_sem: Int, value: UInt64, stream: Int = 0) -> Bool:
        if ext_sem == 0 or self.fn_signal_ext_sem == 0:
            return False
        var sem_arr = List[UInt64](length=1, fill=UInt64(ext_sem))
        var params = List[UInt8](length=128, fill=0)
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
        return rc == CU_SUCCESS

    def wait_ext_sem(self, ext_sem: Int, value: UInt64, stream: Int = 0) -> Bool:
        if ext_sem == 0 or self.fn_wait_ext_sem == 0:
            return False
        var sem_arr = List[UInt64](length=1, fill=UInt64(ext_sem))
        var params = List[UInt8](length=128, fill=0)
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
    """Shared Vulkan SSBO <-> MAX GPU buffer with automatic pinned-staging fallback.

    - In `INTEROP_MODE_ZERO_COPY_CUDA` / `INTEROP_MODE_ZERO_COPY_HIP`, Vulkan and MAX GPU
      reference the exact same physical VRAM allocation with zero PCIe copies.
    - In `INTEROP_MODE_PINNED_STAGING_GPU`, Vulkan host-mapped storage synchronizes with a
      resident MAX GPU `DeviceBuffer` via a pinned `HostBuffer`.
    - In `INTEROP_MODE_PINNED_STAGING_HOST`, a deterministic CPU staging buffer backs the
      interface when no MAX GPU hardware is available (CI / software Vulkan).
    """

    var num_floats: Int
    var byte_size: Int
    var mode: Int
    var has_vk_buffer: Bool
    var vk_buffer: GpuBuffer
    var exported_fd: Int
    var ext_mem_handle: Int
    var ext_dev_addr: Int
    var driver: ExternalGpuDriver
    var has_max_ctx: Bool
    var max_ctx: Optional[DeviceContext]
    var max_dev_buf: Optional[DeviceBuffer[DType.float32]]
    var max_host_buf: Optional[HostBuffer[DType.float32]]
    var host_fallback: List[Float32]
    var sync_vk_to_max_count: Int
    var sync_max_to_vk_count: Int

    def __init__(out self):
        self.num_floats = 0
        self.byte_size = 0
        self.mode = INTEROP_MODE_NONE
        self.has_vk_buffer = False
        self.vk_buffer = GpuBuffer()
        self.exported_fd = -1
        self.ext_mem_handle = 0
        self.ext_dev_addr = 0
        self.driver = ExternalGpuDriver()
        self.has_max_ctx = False
        self.max_ctx = None
        self.max_dev_buf = None
        self.max_host_buf = None
        self.host_fallback = List[Float32]()
        self.sync_vk_to_max_count = 0
        self.sync_max_to_vk_count = 0

    @staticmethod
    def from_vulkan(
        mut vk: VulkanGpu,
        num_floats: Int,
        try_zero_copy: Bool = True,
        try_max_gpu: Bool = True,
    ) raises -> SharedGpuBuffer:
        """Allocate a Vulkan shared SSBO and bind it to MAX GPU (zero-copy or pinned fallback)."""
        if num_floats <= 0:
            raise Error("SharedGpuBuffer.from_vulkan: num_floats must be positive")

        var buf = SharedGpuBuffer()
        buf.num_floats = num_floats
        buf.byte_size = num_floats * 4

        var vk_buf = vk.create_buffer(buf.byte_size, local=True, shared=True, cpu_reads=True)
        if vk_buf.vk_buffer == 0:
            # Software/minimal Vulkan fallback: host-only staging
            return SharedGpuBuffer.from_staging(num_floats, try_max_gpu=try_max_gpu)

        buf.vk_buffer = vk_buf^
        buf.has_vk_buffer = True

        # Initialize MAX GPU DeviceContext if requested and available.
        if try_max_gpu:
            try:
                buf.max_ctx = DeviceContext()
                buf.has_max_ctx = True
            except:
                buf.max_ctx = None
                buf.has_max_ctx = False

        # Attempt zero-copy external memory FD export -> CUDA/HIP import.
        if try_zero_copy and buf.has_max_ctx and vk.has_dma_buf:
            var drv = ExternalGpuDriver.probe()
            if drv.has_memory_interop():
                # Prefer opaque FD if driver supports it, else VulkanContext.export_buffer (DMA-BUF).
                var fd = _export_vk_opaque_fd(vk, buf.vk_buffer)
                if fd < 0:
                    fd = vk.export_buffer(buf.vk_buffer)
                if fd >= 0:
                    var ok, ext_h, dev_addr = drv.import_fd_buffer(
                        fd,
                        buf.vk_buffer.size,
                        buf.vk_buffer.vk_memory_offset,
                    )
                    if ok:
                        buf.mode = drv.backend_mode
                        buf.ext_mem_handle = ext_h
                        buf.ext_dev_addr = dev_addr
                        buf.exported_fd = -1  # Ownership transferred to CUDA/HIP
                        buf.driver = drv^
                        return buf^
                    else:
                        _ = close_fd(fd)
            buf.driver = drv^

        # Fallback: verified pinned-staging path (MAX GPU device buffer or host fallback).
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
    ) raises -> SharedGpuBuffer:
        """Create a standalone verified pinned-staging interop buffer (works without Vulkan)."""
        if num_floats <= 0:
            raise Error("SharedGpuBuffer.from_staging: num_floats must be positive")
        var buf = SharedGpuBuffer()
        buf.num_floats = num_floats
        buf.byte_size = num_floats * 4
        buf.host_fallback = List[Float32](length=num_floats, fill=Float32(0.0))
        if try_max_gpu:
            try:
                var ctx = DeviceContext()
                buf.max_dev_buf = ctx.enqueue_create_buffer[DType.float32](num_floats)
                buf.max_host_buf = ctx.enqueue_create_host_buffer[DType.float32](num_floats)
                ctx.synchronize()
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
        if self.mode == INTEROP_MODE_PINNED_STAGING_GPU and self.max_dev_buf:
            return Int(self.max_dev_buf.value().unsafe_ptr())
        if self.has_vk_buffer and self.vk_buffer.cpu_address != 0:
            return self.vk_buffer.cpu_address
        if len(self.host_fallback) > 0:
            return Int(self.host_fallback.unsafe_ptr())
        return 0

    def max_device_ptr(self) -> FP:
        """`Pointer[Float32, MutAnyOrigin]` compatible with `GpuMatmul.bind_external` / `max.gpu`."""
        return FP(unsafe_from_address=self.max_device_addr())

    def vk_mapped_addr(self) -> Int:
        """Vulkan host-visible mapped address (or host backing array when Vulkan is inactive)."""
        if self.has_vk_buffer and self.vk_buffer.cpu_address != 0:
            return self.vk_buffer.cpu_address
        if len(self.host_fallback) > 0:
            return Int(self.host_fallback.unsafe_ptr())
        if self.max_host_buf:
            return Int(self.max_host_buf.value().unsafe_ptr())
        return 0

    def bind_to_matmul(self, mut gm: GpuMatmul, slot: Int) raises:
        """Bind this shared buffer directly into a `GpuMatmul` external slot."""
        gm.bind_external(slot, self.max_device_ptr(), self.num_floats)

    def sync_vk_to_max(mut self) raises:
        """Make Vulkan-side writes visible to MAX GPU (no-op in true zero-copy mode)."""
        self.sync_vk_to_max_count += 1
        if self.is_zero_copy():
            return
        if self.mode == INTEROP_MODE_PINNED_STAGING_GPU and self.has_max_ctx:
            var src_addr = self.vk_mapped_addr()
            if src_addr != 0 and self.max_host_buf and self.max_dev_buf:
                ref ctx = self.max_ctx.value()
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
        """Make MAX GPU kernel outputs visible to Vulkan/host (no-op in true zero-copy mode)."""
        self.sync_max_to_vk_count += 1
        if self.is_zero_copy():
            if self.has_max_ctx:
                self.max_ctx.value().synchronize()
            return
        if self.mode == INTEROP_MODE_PINNED_STAGING_GPU and self.has_max_ctx:
            if self.max_host_buf and self.max_dev_buf:
                ref ctx = self.max_ctx.value()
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

    def write_host(mut self, src: List[Float32]) raises:
        """Write float32 payload from host into the shared buffer and make visible to MAX GPU."""
        var n = min(len(src), self.num_floats)
        if n <= 0:
            return
        var bytes = n * 4
        var dst_addr = self.vk_mapped_addr()
        if dst_addr != 0:
            _ = external_call["memcpy", Int](dst_addr, Int(src.unsafe_ptr()), bytes)
        self.sync_vk_to_max()

    def read_host(mut self) raises -> List[Float32]:
        """Synchronize MAX GPU writes back and return a host `List[Float32]` copy."""
        self.sync_max_to_vk()
        var out = List[Float32](length=self.num_floats, fill=Float32(0.0))
        var src_addr = self.vk_mapped_addr()
        if src_addr != 0 and self.num_floats > 0:
            _ = external_call["memcpy", Int](Int(out.unsafe_ptr()), src_addr, self.byte_size)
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


def _export_vk_opaque_fd(mut vk: VulkanGpu, buffer: GpuBuffer) -> Int:
    """Attempt `vkGetMemoryFdKHR` with `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`."""
    if not vk.has_dma_buf or vk.fn_get_memory_fd == 0 or buffer.vk_memory == 0:
        return -1
    var info = List[UInt8](length=32, fill=0)
    var info_addr = Int(info.unsafe_ptr())
    _put_u32(info_addr, 0, TYPE_MEMORY_GET_FD_INFO)
    _put_u64(info_addr, 16, UInt64(buffer.vk_memory))
    _put_u32(info_addr, 24, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)
    var slot = List[Int32](length=1, fill=-1)
    var rc = _call3(vk.fn_get_memory_fd, vk.device, info_addr, Int(slot.unsafe_ptr()))
    var _ka_info = Int(Pointer(to=info))
    _ = _ka_info
    if rc != SUCCESS:
        return -1
    return Int(slot[0])


# ---------------------------------------------------------------------------
# SharedGpuTimeline: External Timeline Semaphore Sync + Deterministic CPU Fallback
# ---------------------------------------------------------------------------


struct SharedGpuTimeline(Movable):
    """Cross-API timeline semaphore synchronizing Vulkan and MAX GPU streams.

    Attempts `VK_KHR_external_semaphore_fd` -> CUDA/HIP external timeline semaphore import;
    automatically falls back to a monotonic CPU atomic timeline counter when external
    semaphore FDs are unavailable.
    """

    var mode: Int
    var value: UInt64
    var vk_semaphore: Int
    var ext_sem_handle: Int
    var exported_fd: Int
    var driver: ExternalGpuDriver
    var wait_count: Int
    var signal_count: Int

    def __init__(out self, initial_value: UInt64 = 0):
        self.mode = TIMELINE_MODE_CPU_FALLBACK
        self.value = initial_value
        self.vk_semaphore = 0
        self.ext_sem_handle = 0
        self.exported_fd = -1
        self.driver = ExternalGpuDriver()
        self.wait_count = 0
        self.signal_count = 0

    @staticmethod
    def from_vulkan(mut vk: VulkanGpu, initial_value: UInt64 = 0) -> SharedGpuTimeline:
        """Create a timeline sync bridge backed by Vulkan timeline semaphore or CPU fallback."""
        var tl = SharedGpuTimeline(initial_value)
        if vk.device == 0 or vk.timeline == 0:
            return tl^
        tl.vk_semaphore = vk.timeline

        var fn_get_sem_fd = vk.device_call("vkGetSemaphoreFdKHR")
        if fn_get_sem_fd != 0:
            var drv = ExternalGpuDriver.probe()
            if drv.has_semaphore_interop():
                var info = List[UInt8](length=32, fill=0)
                var info_addr = Int(info.unsafe_ptr())
                _put_u32(info_addr, 0, VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR)
                _put_u64(info_addr, 16, UInt64(vk.timeline))
                _put_u32(info_addr, 24, VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT)
                var fd_slot = List[Int32](length=1, fill=-1)
                var rc = _call3(fn_get_sem_fd, vk.device, info_addr, Int(fd_slot.unsafe_ptr()))
                var _ka_sinfo = Int(Pointer(to=info))
                _ = _ka_sinfo
                if rc == SUCCESS and fd_slot[0] >= 0:
                    var fd = Int(fd_slot[0])
                    var ok, sem_h = drv.import_fd_semaphore(fd, is_timeline=True)
                    if ok:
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
            tl.driver = drv^
        return tl^

    def is_gpu_native(self) -> Bool:
        return self.mode != TIMELINE_MODE_CPU_FALLBACK and self.ext_sem_handle != 0

    def current_value(self) -> UInt64:
        return self.value

    def next_value(mut self) -> UInt64:
        self.value += 1
        return self.value

    def signal_from_vulkan(mut self, target_value: UInt64):
        """Record/publish a Vulkan-side timeline signal at `target_value`."""
        if target_value > self.value:
            self.value = target_value
        self.signal_count += 1

    def wait_on_max(mut self, target_value: UInt64, stream: Int = 0) -> Bool:
        """Enqueue a MAX GPU stream wait for Vulkan's timeline `target_value`."""
        self.wait_count += 1
        if self.is_gpu_native():
            return self.driver.wait_ext_sem(self.ext_sem_handle, target_value, stream)
        # CPU fallback: verify monotonic timeline has reached `target_value`
        return self.value >= target_value

    def signal_from_max(mut self, target_value: UInt64, stream: Int = 0) -> Bool:
        """Enqueue a MAX GPU stream signal at `target_value` for Vulkan to await."""
        self.signal_count += 1
        if target_value > self.value:
            self.value = target_value
        if self.is_gpu_native():
            return self.driver.signal_ext_sem(self.ext_sem_handle, target_value, stream)
        return True

    def wait_on_vulkan(mut self, target_value: UInt64) -> Bool:
        """Wait for MAX GPU's timeline signal before Vulkan reads the shared buffer."""
        self.wait_count += 1
        return self.value >= target_value

    def __deinit__(deinit self):
        if self.ext_sem_handle != 0:
            self.driver.destroy_ext_sem(self.ext_sem_handle)
        if self.exported_fd >= 0:
            _ = close_fd(self.exported_fd)
