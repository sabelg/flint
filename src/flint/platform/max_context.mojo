"""Shared MAX device discovery for optional engine acceleration.

A Flint binary holds kernels for the accelerator it was built for (`mojo build` targets the GPU of
the building machine unless told otherwise). NVIDIA, AMD and Apple GPUs run from the same source,
but a binary moved to a GPU of another architecture has no code for it, and the driver reports that
only at the first kernel. `open_max_context` finds out at once, so callers fall back to the CPU.
"""

from std.ffi import _Global
from max.gpu import global_idx
from max.gpu.host import DeviceContext

comptime _PROBE_N = 32


def _init_probed() -> Int:
    return 0


# 1 once the probe has passed in this process.
comptime _PROBED = _Global["FLINT_MAX_CONTEXT_PROBED", _init_probed]


def _probe_kernel(dst: Pointer[UInt32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    dst[unsafe_offset=i] = UInt32(i) * 3 + 7


def open_max_context() raises -> DeviceContext[]:
    """The default MAX GPU, proven to run this binary's kernels. Raises when there is none."""
    var ctx = DeviceContext()
    if _PROBED.get_or_create_ptr()[unsafe_offset=0] == 1:
        return ctx^
    var name = ctx.device().get_name()
    try:
        var dev = ctx.enqueue_create_buffer[DType.uint32](_PROBE_N)
        var host = ctx.enqueue_create_host_buffer[DType.uint32](_PROBE_N)
        ctx.enqueue_function[_probe_kernel](
            Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(dev.unsafe_ptr())), grid_dim=1, block_dim=_PROBE_N
        )
        ctx.enqueue_copy(host, dev)
        ctx.synchronize()
        for i in range(_PROBE_N):
            if host[i] != UInt32(i) * 3 + 7:
                raise Error("wrong result")
        _ = dev^
    except e:
        raise Error(
            "The GPU (" + name + ") cannot run this build of Flint. Rebuild on this machine, or with "
            + "--target-accelerator set to this GPU: " + String(e)
        )
    _PROBED.get_or_create_ptr()[unsafe_offset=0] = 1
    return ctx^


def try_create_max_context() -> Optional[DeviceContext[]]:
    """`open_max_context`, or `None` when no GPU here can run this build."""
    try:
        return open_max_context()
    except:
        return None
