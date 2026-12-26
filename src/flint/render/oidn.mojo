"""Intel Open Image Denoise for finished path-traced pictures (`flint.render.oidn`).

The library is optional and never linked: it is opened at run time from `$FLINT_OIDN_DIR/lib`, then
`build/oidn/lib`, then the system. Get it from https://github.com/RenderKit/oidn/releases (Apache 2.0) and
unpack it so that `build/oidn/lib/libOpenImageDenoise.so.2` exists. It picks the fastest device it supports,
which includes Radeon (HIP), GeForce (CUDA) and Arc GPUs, and falls back to the CPU.

    var clean = denoised_photo(gpu)          # linear HDR, after `stage.capture_pixels()` in path-traced mode
"""
from flint.core.math import Vec3
from flint.platform.dynlib import dl_error, dl_open, dl_sym
from flint.platform.os import env_now
from flint.render.aaa_renderer import FlintAaaVulkanRenderer

comptime OIDN_DEVICE_DEFAULT: Int = 0
comptime OIDN_DEVICE_CPU: Int = 1
comptime OIDN_FORMAT_FLOAT3: Int = 3
comptime _F0 = def(Int32) abi("C") thin -> Int
comptime _F1 = def(Int, Int) abi("C") thin -> Int
comptime _F2 = def(Int, Int) abi("C") thin -> Int32
comptime _F3 = def(Int) abi("C") thin -> None
comptime _F4 = def(Int, Int, Int, Int) abi("C") thin -> None
comptime _F5 = def(Int, Int, Bool) abi("C") thin -> None
comptime _F6 = def(Int, Int, Int, Int32, Int, Int, Int, Int, Int) abi("C") thin -> None
comptime _LIB: String = "libOpenImageDenoise.so.2"


def _text(address: Int) -> String:
    var bytes = List[UInt8]()
    var at = address
    while at != 0:
        var b = Pointer[UInt8, origin=ImmAnyOrigin](unsafe_from_address=at)[unsafe_offset=0]
        if b == 0:
            break
        bytes.append(b)
        at += 1
    return String(unsafe_from_utf8=bytes) if len(bytes) > 0 else String()


struct Oidn(Movable):
    """One denoising device. Create it once and reuse it: start-up costs far more than a frame."""

    var lib: Int
    var device: Int

    def __init__(out self, device_type: Int = OIDN_DEVICE_DEFAULT) raises:
        self.lib = 0
        self.device = 0
        var folder = env_now("FLINT_OIDN_DIR")
        if folder != "":
            self.lib = dl_open(folder + "/lib/" + _LIB)
        if self.lib == 0:
            self.lib = dl_open(String("build/oidn/lib/") + _LIB)
        if self.lib == 0:
            self.lib = dl_open(String(_LIB))
        if self.lib == 0:
            raise Error("Open Image Denoise not found (see flint/render/oidn.mojo): " + dl_error())
        self.device = _call_handle(self._fn("oidnNewDevice"), device_type)
        if self.device == 0:
            raise Error("Open Image Denoise has no usable device")
        _call_void(self._fn("oidnCommitDevice"), self.device)
        self._check()

    def __deinit__(deinit self):
        if self.lib != 0 and self.device != 0:
            var release = dl_sym(self.lib, "oidnReleaseDevice")
            if release != 0:
                _call_void(release, self.device)

    def _fn(self, name: String) raises -> Int:
        var f = dl_sym(self.lib, name)
        if f == 0:
            raise Error("Open Image Denoise lacks " + name)
        return f

    def _check(self) raises:
        var message = List[Int](length=1, fill=0)
        var code = _call_int(self._fn("oidnGetDeviceError"), self.device, Int(message.unsafe_ptr()))
        if code != 0:
            raise Error("Open Image Denoise: " + _text(message[0]))

    def device_type(self) raises -> String:
        var name = String("type")
        var kind = _call_int(self._fn("oidnGetDeviceInt"), self.device, Int(name.as_c_string_span().ptr()))
        _ = name
        var names = ["default", "CPU", "SYCL", "CUDA", "HIP", "Metal"]
        return String(names[kind]) if 0 <= kind < len(names) else String(kind)

    def denoise(self, color: List[Vec3], guides: List[Float32], width: Int, height: Int) raises -> List[Vec3]:
        """`color` is linear HDR. `guides` holds albedo and normal, six floats a pixel, or nothing."""
        var n = width * height
        if n <= 0 or len(color) != n or (len(guides) != 0 and len(guides) != n * 6):
            raise Error("Denoise: image sizes do not match")
        var guided = len(guides) != 0
        var stride = 9 if guided else 3
        var words = List[Float32](length=n * stride, fill=0)
        for i in range(n):
            words[i * stride] = color[i].x
            words[i * stride + 1] = color[i].y
            words[i * stride + 2] = color[i].z
            if guided:
                for k in range(6):
                    words[i * stride + 3 + k] = guides[i * 6 + k]
        var buffer = _call_handle2(self._fn("oidnNewBuffer"), self.device, len(words) * 4)
        self._check()
        _call_copy(self._fn("oidnWriteBuffer"), buffer, 0, len(words) * 4, Int(words.unsafe_ptr()))
        var kind = String("RT")
        var filter = _call_handle2(self._fn("oidnNewFilter"), self.device, Int(kind.as_c_string_span().ptr()))
        _ = kind
        var image = self._fn("oidnSetFilterImage")
        var names = ["color", "albedo", "normal"]
        for k in range(3 if guided else 1):
            _call_image(image, filter, String(names[k]), buffer, width, height, k * 12, stride * 4, width * stride * 4)
        _call_image(image, filter, "output", buffer, width, height, 0, stride * 4, width * stride * 4)
        var hdr = String("hdr")
        _call_flag(self._fn("oidnSetFilterBool"), filter, Int(hdr.as_c_string_span().ptr()), True)
        _ = hdr
        _call_void(self._fn("oidnCommitFilter"), filter)
        _call_void(self._fn("oidnExecuteFilter"), filter)
        _call_copy(self._fn("oidnReadBuffer"), buffer, 0, len(words) * 4, Int(words.unsafe_ptr()))
        _call_void(self._fn("oidnReleaseFilter"), filter)
        _call_void(self._fn("oidnReleaseBuffer"), buffer)
        self._check()
        var out = List[Vec3](capacity=n)
        for i in range(n):
            out.append(Vec3(words[i * stride], words[i * stride + 1], words[i * stride + 2]))
        return out^


def _call_handle(f: Int, a: Int) -> Int:
    var slot = f
    return Pointer(to=slot).unsafe_bitcast[_F0]()[unsafe_offset=0](Int32(a))


def _call_handle2(f: Int, a: Int, b: Int) -> Int:
    var slot = f
    return Pointer(to=slot).unsafe_bitcast[_F1]()[unsafe_offset=0](a, b)


def _call_int(f: Int, a: Int, b: Int) -> Int:
    var slot = f
    return Int(Pointer(to=slot).unsafe_bitcast[_F2]()[unsafe_offset=0](a, b))


def _call_void(f: Int, a: Int):
    var slot = f
    Pointer(to=slot).unsafe_bitcast[_F3]()[unsafe_offset=0](a)


def _call_copy(f: Int, buffer: Int, offset: Int, size: Int, host: Int):
    var slot = f
    Pointer(to=slot).unsafe_bitcast[_F4]()[unsafe_offset=0](buffer, offset, size, host)


def _call_flag(f: Int, filter: Int, name: Int, value: Bool):
    var slot = f
    Pointer(to=slot).unsafe_bitcast[_F5]()[unsafe_offset=0](filter, name, value)


def _call_image(f: Int, filter: Int, var name: String, buffer: Int, w: Int, h: Int, offset: Int, pixel: Int, row: Int):
    var slot = f
    Pointer(to=slot).unsafe_bitcast[_F6]()[unsafe_offset=0](
        filter, Int(name.as_c_string_span().ptr()), buffer, Int32(OIDN_FORMAT_FLOAT3), w, h, offset, pixel, row
    )
    _ = name


def denoised_photo(mut gpu: FlintAaaVulkanRenderer) raises -> List[Vec3]:
    """The accumulated path-traced picture, denoised, in linear HDR."""
    var guides = gpu.readback_path_guides()
    return Oidn().denoise(gpu.readback_resolved_hdr(), guides, gpu.output_w, gpu.output_h)
