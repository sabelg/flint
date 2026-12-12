"""Flint v5 Zero-Copy Swapchain & Unified Display Surface (`swapchain_surface.mojo`).

Unifies all Linux presentation backends behind a pure-Mojo Vulkan WSI interface (zero C wrappers):
  1. `SURFACE_WAYLAND`: Windowed & fullscreen Wayland via pure-Mojo `WaylandBridge` (`VK_KHR_wayland_surface`).
  2. `SURFACE_X11_WIRE`: Pure-wire X11 (`flint.platform.x11`) offscreen Vulkan render + `MIT-SHM` / wire presentation
     (zero `libxcb` or `libX11` C library loading).
  3. `SURFACE_KMS_DISPLAY`: Direct bare-metal DRM/KMS scanout (`VK_KHR_display` + `VK_EXT_acquire_drm_display`).
  4. `SURFACE_HEADLESS`: Offscreen CI / benchmark virtual surface requiring zero display server.

Supports `PRESENT_MAILBOX`, `PRESENT_FIFO`, and `PRESENT_IMMEDIATE` pacing alongside:
  - `DISPLAY_SDR_SRGB` (`BGRA8`, `4` bytes/pixel)
  - `DISPLAY_HDR10_PQ` (`A2B10G10R10` `VK_COLOR_SPACE_HDR10_ST2084_EXT`, `4` bytes/pixel)
  - `DISPLAY_EXTENDED_SCRGB_FP16` (`R16G16B16A16_SFLOAT` `VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT`, `8` bytes/pixel)
"""
from std.math import exp2, max, min
from flint.platform.amdgpu import GpuBuffer
from flint.platform.os import env_flag
from flint.platform.vulkan import (
    COLOR_SPACE_EXTENDED_SRGB_LINEAR,
    COLOR_SPACE_HDR10_ST2084,
    COLOR_SPACE_SRGB_NONLINEAR,
    FORMAT_A2B10G10R10_UNORM_PACK32,
    FORMAT_B8G8R8A8_UNORM,
    FORMAT_R16G16B16A16_SFLOAT,
    NO_IMAGE,
    PRESENT_FIFO as VK_PRESENT_FIFO,
    PRESENT_IMMEDIATE as VK_PRESENT_IMMEDIATE,
    PRESENT_MAILBOX as VK_PRESENT_MAILBOX,
    SwapchainHandle,
    VkHdrMasteringMetadata,
    VulkanGpu,
    swapchain_format_bytes_per_pixel,
)
from flint.platform.android_window import AndroidWindow
from flint.platform.ios_window import IosWindow
from flint.platform.kms import DRM_EOTF_SMPTE_ST2084
from flint.platform.macos_window import CocoaWindow
from flint.platform.wayland import WaylandWindow
from flint.platform.win32_window import Win32Window
from flint.platform.x11 import X11Window

# Surface Backend Kinds
comptime SURFACE_HEADLESS: UInt32 = 0
comptime SURFACE_WAYLAND: UInt32 = 1
comptime SURFACE_X11_XCB: UInt32 = 2
comptime SURFACE_X11_WIRE: UInt32 = 2
comptime SURFACE_KMS_DISPLAY: UInt32 = 3
comptime SURFACE_COCOA_METAL: UInt32 = 4
comptime SURFACE_WIN32: UInt32 = 5
comptime SURFACE_ANDROID: UInt32 = 6
comptime SURFACE_IOS: UInt32 = 7

# Present Pacing Modes
comptime PRESENT_IMMEDIATE: UInt32 = VK_PRESENT_IMMEDIATE
comptime PRESENT_MAILBOX: UInt32 = VK_PRESENT_MAILBOX
comptime PRESENT_FIFO: UInt32 = VK_PRESENT_FIFO

# Display Color & Transfer Modes (matches `FlintAaaVulkanRenderer.display_mode`!)
comptime DISPLAY_SDR_SRGB: UInt32 = 0
comptime DISPLAY_HDR10_PQ: UInt32 = 1
comptime DISPLAY_LINEAR_SRGB: UInt32 = 2
comptime DISPLAY_EXTENDED_SCRGB_FP16: UInt32 = 3
comptime HDR_DEFAULT_PAPER_WHITE_NITS: Float32 = 203.0
comptime HDR_SCRGB_UNIT_NITS: Float32 = 80.0


@fieldwise_init
struct EdidHdrCapabilities(Copyable, ImplicitlyCopyable, Movable):
    """Parsed CTA-861.3 EDID HDR Static Metadata Data Block (`tag=7, ext_tag=6`)."""
    var valid: Bool
    var supports_sdr: Bool
    var supports_hdr10_pq: Bool
    var supports_hlg: Bool
    var max_luminance_nits: Float32
    var max_fall_nits: Float32
    var min_luminance_nits: Float32

    def __init__(out self):
        self.valid = False
        self.supports_sdr = True
        self.supports_hdr10_pq = False
        self.supports_hlg = False
        self.max_luminance_nits = Float32(1000.0)
        self.max_fall_nits = Float32(400.0)
        self.min_luminance_nits = Float32(0.0005)


def parse_edid_cta861_hdr_metadata(edid_bytes: List[UInt8]) -> EdidHdrCapabilities:
    """Pure-Mojo CTA-861.3 EDID parser extracting HDR10 PQ / HLG EOTF & mastering luminance limits.
    Accepts either a full multi-block EDID (`>= 256` bytes, base block + CTA-861 ext block `0x02`)
    or a standalone 128-byte CTA-861 extension block starting with `0x02, 0x03`."""
    var caps = EdidHdrCapabilities()
    var n = len(edid_bytes)
    if n < 128:
        return caps

    var blk_off = 0
    while blk_off + 128 <= n:
        if edid_bytes[blk_off] == UInt8(0x02) and edid_bytes[blk_off + 1] >= UInt8(0x03):
            var dtd_start = Int(edid_bytes[blk_off + 2])
            if dtd_start < 4 or dtd_start > 127:
                blk_off += 128
                continue
            var pos = 4
            while pos < dtd_start:
                var hdr_b = Int(edid_bytes[blk_off + pos])
                var tag = (hdr_b >> 5) & 7
                var length = hdr_b & 0x1F
                pos += 1
                if pos + length > dtd_start:
                    break
                # Extended Tag Block (tag == 7), Extended Tag 0x06 == HDR Static Metadata Data Block
                if tag == 7 and length >= 3 and edid_bytes[blk_off + pos] == UInt8(0x06):
                    var eotf = Int(edid_bytes[blk_off + pos + 1])
                    caps.valid = True
                    caps.supports_sdr = (eotf & 0x01) != 0
                    caps.supports_hdr10_pq = (eotf & 0x04) != 0
                    caps.supports_hlg = (eotf & 0x08) != 0
                    if length >= 4:
                        var cv_max = Int(edid_bytes[blk_off + pos + 3])
                        if cv_max > 0:
                            caps.max_luminance_nits = Float32(50.0) * exp2(Float32(cv_max) / Float32(32.0))
                    if length >= 5:
                        var cv_fall = Int(edid_bytes[blk_off + pos + 4])
                        if cv_fall > 0:
                            caps.max_fall_nits = Float32(50.0) * exp2(Float32(cv_fall) / Float32(32.0))
                    if length >= 6:
                        var cv_min = Int(edid_bytes[blk_off + pos + 5])
                        var ratio = Float32(cv_min) / Float32(255.0)
                        caps.min_luminance_nits = caps.max_luminance_nits * ratio * ratio / Float32(100.0)
                    return caps
                pos += length
        blk_off += 128
    return caps


def build_synthetic_cta861_hdr_edid(
    max_cv: UInt8 = 138,
    fall_cv: UInt8 = 96,
    min_cv: UInt8 = 1,
    eotf_mask: UInt8 = 0x0D,
) -> List[UInt8]:
    """Constructs a spec-valid 256-byte EDID (128B base + 128B CTA-861.3 HDR block) for tests/CI."""
    var out = List[UInt8](length=256, fill=UInt8(0))
    # EDID 1.4 base header signature + 1 extension block
    out[0] = 0x00; out[1] = 0xFF; out[2] = 0xFF; out[3] = 0xFF
    out[4] = 0xFF; out[5] = 0xFF; out[6] = 0xFF; out[7] = 0x00
    out[126] = 1  # 1 CTA-861 extension block
    # CTA-861.3 extension block at byte 128
    out[128] = 0x02  # CTA tag
    out[129] = 0x03  # revision 3
    out[130] = 11    # DTD offset (bytes 4..10 contain the 7-byte HDR block)
    out[131] = 0x00
    out[132] = UInt8((7 << 5) | 6)  # Extended tag (7), payload length 6
    out[133] = 0x06  # HDR Static Metadata Data Block
    out[134] = eotf_mask  # SDR + PQ (0x04) + HLG (0x08)
    out[135] = 0x01  # Static Metadata Type 1
    out[136] = max_cv
    out[137] = fall_cv
    out[138] = min_cv
    return out^


@always_inline
def resolve_swapchain_display_mode(format: UInt32, is_hdr: Bool) -> UInt32:
    """Maps negotiated `VkFormat` + HDR flag to exact renderer output encoding (`SDR`, `HDR10 PQ`, or `Extended scRGB FP16`)."""
    if format == FORMAT_R16G16B16A16_SFLOAT:
        return DISPLAY_EXTENDED_SCRGB_FP16
    if is_hdr:
        return DISPLAY_HDR10_PQ
    return DISPLAY_SDR_SRGB


@always_inline
def validate_present_source_bytes(
    format: UInt32,
    source_bytes: Int,
    source_width: Int,
    copy_width: Int,
    copy_height: Int,
    buffer_offset: UInt64 = 0,
) -> Bool:
    """Verifies that `source_bytes` satisfies the exact byte-per-pixel stride of `format` (`8` for `RGBA16F`, `4` for `BGRA8`/`RGB10A2`)."""
    if copy_width <= 0 or copy_height <= 0:
        return False
    var bpp = swapchain_format_bytes_per_pixel(format)
    var row_px = max(copy_width, source_width)
    var required = Int(buffer_offset) + ((copy_height - 1) * row_px + copy_width) * bpp
    return source_bytes >= required


@fieldwise_init
struct AcquiredFrame(Copyable, ImplicitlyCopyable, Movable):
    """Per-frame swapchain image acquisition token."""
    var image_index: Int
    var slot_index: Int
    var width: Int
    var height: Int
    var format: UInt32
    var display_mode: UInt32
    var is_headless: Bool
    var suboptimal: Bool
    var valid: Bool

    def __init__(out self):
        self.image_index = NO_IMAGE
        self.slot_index = 0
        self.width = 0
        self.height = 0
        self.format = FORMAT_B8G8R8A8_UNORM
        self.display_mode = DISPLAY_SDR_SRGB
        self.is_headless = True
        self.suboptimal = False
        self.valid = False

    @always_inline
    def active(self) -> Bool:
        return self.valid

    @always_inline
    def bytes_per_pixel(self) -> Int:
        return swapchain_format_bytes_per_pixel(self.format)


struct SwapchainSurface(Movable):
    """Unified zero-copy GPU WSI swapchain & headless CI surface manager (100% pure-Mojo, zero `libxcb`)."""
    var backend: UInt32
    var present_mode: UInt32
    var display_mode: UInt32
    var width: Int
    var height: Int
    var handle: SwapchainHandle
    var frames_presented: UInt64
    var resize_generations: Int
    var last_error: String
    var hdr_caps: EdidHdrCapabilities
    var hdr_metadata: VkHdrMasteringMetadata
    var paper_white_nits: Float32
    var peak_luminance_nits: Float32
    var hdr_metadata_applied: Bool
    var surface_paused: Bool
    var surface_loss_count: Int

    def __init__(out self):
        self.backend = SURFACE_HEADLESS
        self.present_mode = PRESENT_FIFO
        self.display_mode = DISPLAY_SDR_SRGB
        self.width = 0
        self.height = 0
        self.handle = SwapchainHandle()
        self.frames_presented = 0
        self.resize_generations = 0
        self.last_error = ""
        self.hdr_caps = EdidHdrCapabilities()
        self.hdr_metadata = VkHdrMasteringMetadata.bt2020_hdr10()
        self.paper_white_nits = HDR_DEFAULT_PAPER_WHITE_NITS
        self.peak_luminance_nits = Float32(1000.0)
        self.hdr_metadata_applied = False
        self.surface_paused = False
        self.surface_loss_count = 0

    def __moveinit__(out self, deinit existing: Self):
        self.backend = existing.backend
        self.present_mode = existing.present_mode
        self.display_mode = existing.display_mode
        self.width = existing.width
        self.height = existing.height
        self.handle = existing.handle^
        self.frames_presented = existing.frames_presented
        self.resize_generations = existing.resize_generations
        self.last_error = existing.last_error^
        self.hdr_caps = existing.hdr_caps
        self.hdr_metadata = existing.hdr_metadata
        self.paper_white_nits = existing.paper_white_nits
        self.peak_luminance_nits = existing.peak_luminance_nits
        self.hdr_metadata_applied = existing.hdr_metadata_applied
        self.surface_paused = existing.surface_paused
        self.surface_loss_count = existing.surface_loss_count
        existing.backend = SURFACE_HEADLESS
        existing.width = 0
        existing.height = 0
        existing.frames_presented = 0
        existing.resize_generations = 0
        existing.surface_paused = False

    def negotiate_hdr_metadata(
        mut self,
        mut vk: VulkanGpu,
        edid_bytes: List[UInt8] = List[UInt8](),
        paper_white_nits: Float32 = HDR_DEFAULT_PAPER_WHITE_NITS,
    ) -> VkHdrMasteringMetadata:
        """Negotiates CTA-861.3 EDID + `VK_EXT_hdr_metadata` mastering display & paper-white settings."""
        self.paper_white_nits = max(Float32(80.0), min(Float32(500.0), paper_white_nits))
        if len(edid_bytes) >= 128:
            var parsed = parse_edid_cta861_hdr_metadata(edid_bytes)
            if parsed.valid:
                self.hdr_caps = parsed
        var peak = max(Float32(250.0), min(Float32(10000.0), self.hdr_caps.max_luminance_nits))
        var fall = max(self.paper_white_nits, min(peak, self.hdr_caps.max_fall_nits))
        var min_l = max(Float32(0.0001), min(Float32(1.0), self.hdr_caps.min_luminance_nits))
        self.peak_luminance_nits = peak
        var meta = (
            VkHdrMasteringMetadata.rec709_scrgb(peak, min_l, peak, fall)
            if self.display_mode == DISPLAY_EXTENDED_SCRGB_FP16
            else VkHdrMasteringMetadata.bt2020_hdr10(peak, min_l, peak, fall)
        )
        self.hdr_metadata = meta
        if self.display_mode == DISPLAY_HDR10_PQ or self.display_mode == DISPLAY_EXTENDED_SCRGB_FP16:
            self.hdr_metadata_applied = vk.set_hdr_metadata(meta)
        else:
            self.hdr_metadata_applied = False
        return meta

    @always_inline
    def scrgb_paper_white_scale(self) -> Float32:
        """Paper-white scale in scRGB linear units (`1.0 == 80 nits`, default `203 / 80 = 2.5375`)."""
        return self.paper_white_nits / HDR_SCRGB_UNIT_NITS

    def __deinit__(deinit self):
        pass

    def backend_name(self) -> String:
        if self.backend == SURFACE_WAYLAND:
            return "Wayland-Vulkan"
        if self.backend == SURFACE_X11_XCB:
            return "X11-XCB-Vulkan" if self.handle.vk_swapchain != 0 else "X11-PureWire"
        if self.backend == SURFACE_KMS_DISPLAY:
            return "KMS-Display-Vulkan"
        if self.backend == SURFACE_COCOA_METAL:
            return "macOS-Cocoa-Metal-Vulkan"
        if self.backend == SURFACE_WIN32:
            return "Win32-Vulkan"
        if self.backend == SURFACE_ANDROID:
            return "Android-Vulkan"
        if self.backend == SURFACE_IOS:
            return "iOS-Metal-Vulkan"
        return "Headless-Offscreen"

    @always_inline
    def is_zero_copy_gpu(self) -> Bool:
        return (not self.surface_paused) and self.backend != SURFACE_HEADLESS and self.handle.vk_swapchain != 0

    @always_inline
    def is_hdr10(self) -> Bool:
        return self.display_mode == DISPLAY_HDR10_PQ

    @always_inline
    def is_scrgb_fp16(self) -> Bool:
        return self.display_mode == DISPLAY_EXTENDED_SCRGB_FP16

    @always_inline
    def bytes_per_pixel(self) -> Int:
        return swapchain_format_bytes_per_pixel(self.handle.format)

    def initialize_headless(
        mut self,
        width: Int,
        height: Int,
        display_mode: UInt32 = DISPLAY_SDR_SRGB,
        present_mode: UInt32 = PRESENT_FIFO,
    ) -> Bool:
        """Initializes an offscreen headless surface for CI, automated metrology, or server rendering."""
        self.backend = SURFACE_HEADLESS
        self.width = max(16, width)
        self.height = max(16, height)
        self.present_mode = present_mode
        self.display_mode = display_mode
        var is_hdr10 = display_mode == DISPLAY_HDR10_PQ
        var is_scrgb = display_mode == DISPLAY_EXTENDED_SCRGB_FP16
        var fmt = FORMAT_B8G8R8A8_UNORM
        var cs = COLOR_SPACE_SRGB_NONLINEAR
        if is_scrgb:
            fmt = FORMAT_R16G16B16A16_SFLOAT
            cs = COLOR_SPACE_EXTENDED_SRGB_LINEAR
        elif is_hdr10:
            fmt = FORMAT_A2B10G10R10_UNORM_PACK32
            cs = COLOR_SPACE_HDR10_ST2084
        self.handle = SwapchainHandle(
            0,
            0,
            self.width,
            self.height,
            fmt,
            cs,
            present_mode,
            2,
            is_hdr10 or is_scrgb,
        )
        self.last_error = ""
        return True

    def _adopt_live_swapchain(
        mut self,
        backend: UInt32,
        var sc: SwapchainHandle,
        mut vk: VulkanGpu,
        edid_bytes: List[UInt8] = List[UInt8](),
    ) -> Bool:
        self.backend = backend
        self.handle = sc^
        self.width = self.handle.width
        self.height = self.handle.height
        self.present_mode = self.handle.present_mode
        self.display_mode = resolve_swapchain_display_mode(self.handle.format, self.handle.is_hdr)
        self.surface_paused = False
        self.last_error = ""
        if self.handle.is_hdr or len(edid_bytes) >= 128:
            _ = self.negotiate_hdr_metadata(vk, edid_bytes)
        return True

    def initialize(
        mut self,
        mut window: WaylandWindow,
        mut vk: VulkanGpu,
        width: Int,
        height: Int,
        present_mode: UInt32 = PRESENT_MAILBOX,
        display_mode: UInt32 = DISPLAY_SDR_SRGB,
    ) -> Bool:
        """Attaches a zero-copy Vulkan swapchain across Wayland (`WaylandBridge`), KMS (`VK_KHR_display`),
        or X11 (`VK_KHR_xcb_surface`), falling back to `SURFACE_HEADLESS` when Vulkan WSI is unavailable."""
        var w = max(16, width)
        var h = max(16, height)
        var want_mailbox = present_mode == PRESENT_MAILBOX
        var want_imm = present_mode == PRESENT_IMMEDIATE
        var want_hdr = (
            display_mode == DISPLAY_HDR10_PQ or display_mode == DISPLAY_EXTENDED_SCRGB_FP16
        ) and vk.has_swapchain_colorspace

        if env_flag("FLINT_HEADLESS") or vk.device == 0 or not vk.has_swapchain:
            return self.initialize_headless(w, h, display_mode, present_mode)

        # 1. Direct DRM/KMS Display Plane Surface (`VK_KHR_display`) + real connector EDID/HDR metadata
        if window.using_kms:
            var sc_kms = window.attach_vulkan(vk, w, h, prefer_mailbox=False, prefer_hdr10=want_hdr)
            if sc_kms.vk_swapchain != 0:
                _ = self._adopt_live_swapchain(SURFACE_KMS_DISPLAY, sc_kms^, vk, window.kms.edid_bytes)
                if self.handle.is_hdr:
                    _ = window.kms.set_hdr_output_metadata(
                        eotf=DRM_EOTF_SMPTE_ST2084,
                        max_luminance_nits=self.peak_luminance_nits,
                        min_luminance_nits=self.hdr_caps.min_luminance_nits,
                        max_cll_nits=self.peak_luminance_nits,
                        max_fall_nits=self.hdr_caps.max_fall_nits,
                    )
                return True
            self.last_error = window.kms.last_error
            return self.initialize_headless(w, h, display_mode, present_mode)

        # 2. Live X11 GPU Presentation (`VK_KHR_xcb_surface` via `WaylandWindow.attach_vulkan`)
        if window.using_x11:
            var sc_x11 = window.attach_vulkan(vk, w, h, prefer_mailbox=want_mailbox, prefer_hdr10=want_hdr)
            if sc_x11.vk_swapchain != 0:
                return self._adopt_live_swapchain(SURFACE_X11_XCB, sc_x11^, vk)
            var ok_hl = self.initialize_headless(w, h, display_mode, present_mode)
            if window.x11.window_id != 0:
                self.backend = SURFACE_X11_WIRE
            return ok_hl

        # 3. Wayland Zero-Copy `VK_KHR_wayland_surface` via `WaylandBridge`
        if window.fd >= 0 and window.bridge.active() and window.bridge.surface_proxy != 0:
            if vk.create_surface(window.bridge.display, window.bridge.surface_proxy, 2):
                if vk.create_swapchain(
                    w,
                    h,
                    prefer_mailbox=want_mailbox,
                    prefer_hdr10=want_hdr,
                    old_swapchain=0,
                    prefer_immediate=want_imm,
                ):
                    var sc_wl = SwapchainHandle(
                        vk.surface,
                        vk.swapchain,
                        vk.swapchain_width,
                        vk.swapchain_height,
                        vk.swapchain_format,
                        vk.swapchain_color_space,
                        vk.swapchain_present_mode,
                        len(vk.images),
                        vk.is_hdr,
                    )
                    window.swapchain = SwapchainHandle(
                        vk.surface,
                        vk.swapchain,
                        vk.swapchain_width,
                        vk.swapchain_height,
                        vk.swapchain_format,
                        vk.swapchain_color_space,
                        vk.swapchain_present_mode,
                        len(vk.images),
                        vk.is_hdr,
                    )
                    window.gpu_width = sc_wl.width
                    window.gpu_height = sc_wl.height
                    window.fit_swapchain_to_window()
                    return self._adopt_live_swapchain(SURFACE_WAYLAND, sc_wl^, vk)

        self.last_error = vk.error
        return self.initialize_headless(w, h, display_mode, present_mode)

    def initialize_x11(
        mut self,
        mut x11: X11Window,
        mut vk: VulkanGpu,
        width: Int,
        height: Int,
        present_mode: UInt32 = PRESENT_MAILBOX,
        display_mode: UInt32 = DISPLAY_SDR_SRGB,
    ) -> Bool:
        """Attaches a live Vulkan swapchain (`SURFACE_X11_XCB`) directly to an `X11Window`."""
        var w = max(16, width)
        var h = max(16, height)
        var want_mailbox = present_mode == PRESENT_MAILBOX
        var want_hdr = (
            display_mode == DISPLAY_HDR10_PQ or display_mode == DISPLAY_EXTENDED_SCRGB_FP16
        ) and vk.has_swapchain_colorspace
        if env_flag("FLINT_HEADLESS") or vk.device == 0 or not vk.has_swapchain:
            return self.initialize_headless(w, h, display_mode, present_mode)
        var sc = x11.attach_vulkan(vk, width=w, height=h, prefer_mailbox=want_mailbox, prefer_hdr10=want_hdr)
        if sc.vk_swapchain != 0:
            return self._adopt_live_swapchain(SURFACE_X11_XCB, sc^, vk)
        self.last_error = vk.error
        return self.initialize_headless(w, h, display_mode, present_mode)

    def initialize_macos(
        mut self,
        mut mac_win: CocoaWindow,
        mut vk: VulkanGpu,
        width: Int,
        height: Int,
        present_mode: UInt32 = PRESENT_MAILBOX,
        display_mode: UInt32 = DISPLAY_SDR_SRGB,
    ) -> Bool:
        """Attaches a live MoltenVK `VK_EXT_metal_surface` swapchain (`SURFACE_COCOA_METAL`) to a `CocoaWindow`."""
        var w = max(16, width)
        var h = max(16, height)
        var want_mailbox = present_mode == PRESENT_MAILBOX
        var want_hdr = (
            display_mode == DISPLAY_HDR10_PQ or display_mode == DISPLAY_EXTENDED_SCRGB_FP16
        ) and vk.has_swapchain_colorspace
        if env_flag("FLINT_HEADLESS") or vk.device == 0 or not vk.has_swapchain:
            return self.initialize_headless(w, h, display_mode, present_mode)
        var sc = mac_win.attach_vulkan(vk, width=w, height=h, prefer_mailbox=want_mailbox, prefer_hdr10=want_hdr)
        if sc.vk_swapchain != 0:
            return self._adopt_live_swapchain(SURFACE_COCOA_METAL, sc^, vk)
        self.last_error = vk.error
        return self.initialize_headless(w, h, display_mode, present_mode)

    def initialize_win32(
        mut self,
        mut win32_win: Win32Window,
        mut vk: VulkanGpu,
        width: Int,
        height: Int,
        present_mode: UInt32 = PRESENT_MAILBOX,
        display_mode: UInt32 = DISPLAY_SDR_SRGB,
    ) -> Bool:
        """Attaches a live `VK_KHR_win32_surface` swapchain (`SURFACE_WIN32`) to a `Win32Window`."""
        var w = max(16, width)
        var h = max(16, height)
        var want_mailbox = present_mode == PRESENT_MAILBOX
        var want_hdr = (
            display_mode == DISPLAY_HDR10_PQ or display_mode == DISPLAY_EXTENDED_SCRGB_FP16
        ) and vk.has_swapchain_colorspace
        if env_flag("FLINT_HEADLESS") or vk.device == 0 or not vk.has_swapchain:
            return self.initialize_headless(w, h, display_mode, present_mode)
        var sc = win32_win.attach_vulkan(vk, width=w, height=h, prefer_mailbox=want_mailbox, prefer_hdr10=want_hdr)
        if sc.vk_swapchain != 0:
            return self._adopt_live_swapchain(SURFACE_WIN32, sc^, vk)
        self.last_error = vk.error
        return self.initialize_headless(w, h, display_mode, present_mode)

    def initialize_android(
        mut self,
        mut android_win: AndroidWindow,
        mut vk: VulkanGpu,
        width: Int,
        height: Int,
        present_mode: UInt32 = PRESENT_FIFO,
        display_mode: UInt32 = DISPLAY_SDR_SRGB,
    ) -> Bool:
        """Attaches a live `VK_KHR_android_surface` swapchain (`SURFACE_ANDROID`) to an `AndroidWindow`."""
        var w = max(16, width)
        var h = max(16, height)
        var want_mailbox = present_mode == PRESENT_MAILBOX
        var want_hdr = (
            display_mode == DISPLAY_HDR10_PQ or display_mode == DISPLAY_EXTENDED_SCRGB_FP16
        ) and vk.has_swapchain_colorspace
        if env_flag("FLINT_HEADLESS") or vk.device == 0 or not vk.has_swapchain:
            return self.initialize_headless(w, h, display_mode, present_mode)
        var sc = android_win.attach_vulkan(vk, width=w, height=h, prefer_mailbox=want_mailbox, prefer_hdr10=want_hdr)
        if sc.vk_swapchain != 0:
            return self._adopt_live_swapchain(SURFACE_ANDROID, sc^, vk)
        self.last_error = android_win.last_error if android_win.last_error.byte_length() > 0 else vk.error
        return self.initialize_headless(w, h, display_mode, present_mode)

    def initialize_ios(
        mut self,
        mut ios_win: IosWindow,
        mut vk: VulkanGpu,
        width: Int,
        height: Int,
        present_mode: UInt32 = PRESENT_FIFO,
        display_mode: UInt32 = DISPLAY_SDR_SRGB,
    ) -> Bool:
        """Attaches a live iOS MoltenVK `VK_EXT_metal_surface` swapchain (`SURFACE_IOS`) to an `IosWindow`."""
        var w = max(16, width)
        var h = max(16, height)
        var want_mailbox = present_mode == PRESENT_MAILBOX
        var want_hdr = (
            display_mode == DISPLAY_HDR10_PQ or display_mode == DISPLAY_EXTENDED_SCRGB_FP16
        ) and vk.has_swapchain_colorspace
        if env_flag("FLINT_HEADLESS") or vk.device == 0 or not vk.has_swapchain:
            return self.initialize_headless(w, h, display_mode, present_mode)
        var sc = ios_win.attach_vulkan(vk, width=w, height=h, prefer_mailbox=want_mailbox, prefer_hdr10=want_hdr)
        if sc.vk_swapchain != 0:
            return self._adopt_live_swapchain(SURFACE_IOS, sc^, vk)
        self.last_error = ios_win.last_error if ios_win.last_error.byte_length() > 0 else vk.error
        return self.initialize_headless(w, h, display_mode, present_mode)

    def detach_vulkan(mut self, mut vk: VulkanGpu, pause: Bool = True):
        """Detaches and destroys the live swapchain on `LIFECYCLE_SURFACE_LOST` without tearing down the Vulkan device."""
        if vk.surface != 0 or vk.swapchain != 0:
            vk.wait_idle()
            vk.close_swapchain()
        self.handle = SwapchainHandle()
        self.surface_paused = pause
        if pause:
            self.surface_loss_count += 1

    def resume_surface(mut self):
        """Clears `surface_paused` on `LIFECYCLE_SURFACE_RESTORED` so the runtime can re-attach a live swapchain."""
        self.surface_paused = False

    def recreate(
        mut self,
        mut vk: VulkanGpu,
        new_width: Int,
        new_height: Int,
    ) -> Bool:
        """Recreates the live Vulkan swapchain in-place passing `old_swapchain` (`VkSwapchainKHR`)
        across Wayland, X11, KMS, macOS Metal, Win32, Android, and iOS so resizes never drop the surface."""
        var nw = max(16, new_width)
        var nh = max(16, new_height)
        if self.backend == SURFACE_HEADLESS or self.surface_paused or vk.surface == 0:
            self.width = nw
            self.height = nh
            self.handle.width = nw
            self.handle.height = nh
            self.resize_generations += 1
            return True

        vk.wait_idle()
        var old_sc = UInt64(vk.swapchain)
        var want_hdr = self.display_mode == DISPLAY_HDR10_PQ or self.display_mode == DISPLAY_EXTENDED_SCRGB_FP16
        var ok = vk.create_swapchain(
            nw,
            nh,
            prefer_mailbox=(self.present_mode == PRESENT_MAILBOX),
            prefer_hdr10=want_hdr,
            old_swapchain=old_sc,
            prefer_immediate=(self.present_mode == PRESENT_IMMEDIATE),
        )
        if not ok:
            self.last_error = vk.error
            return False

        self.handle = SwapchainHandle(
            vk.surface,
            vk.swapchain,
            vk.swapchain_width,
            vk.swapchain_height,
            vk.swapchain_format,
            vk.swapchain_color_space,
            vk.swapchain_present_mode,
            len(vk.images),
            vk.is_hdr,
        )
        self.width = self.handle.width
        self.height = self.handle.height
        self.display_mode = resolve_swapchain_display_mode(self.handle.format, self.handle.is_hdr)
        if self.handle.is_hdr:
            _ = self.negotiate_hdr_metadata(vk)
        self.resize_generations += 1
        return True

    def acquire_next_frame(mut self, mut vk: VulkanGpu, slot_index: Int) -> AcquiredFrame:
        """Acquires the next swapchain image (or returns a virtual headless frame in CI/paused mode)."""
        if self.backend == SURFACE_HEADLESS or self.surface_paused or vk.swapchain == 0:
            return AcquiredFrame(
                0,
                slot_index,
                self.width,
                self.height,
                self.handle.format,
                self.display_mode,
                True,
                False,
                not self.surface_paused,
            )

        var img_idx = vk.acquire_image(slot_index)
        if img_idx == NO_IMAGE:
            return AcquiredFrame(
                NO_IMAGE,
                slot_index,
                vk.swapchain_width,
                vk.swapchain_height,
                vk.swapchain_format,
                self.display_mode,
                False,
                True,
                False,
            )

        self.width = vk.swapchain_width
        self.height = vk.swapchain_height
        self.display_mode = resolve_swapchain_display_mode(vk.swapchain_format, vk.is_hdr)
        return AcquiredFrame(
            img_idx,
            slot_index,
            vk.swapchain_width,
            vk.swapchain_height,
            vk.swapchain_format,
            self.display_mode,
            False,
            False,
            True,
        )

    def present_frame(
        mut self,
        mut vk: VulkanGpu,
        acquired: AcquiredFrame,
        source_buf: GpuBuffer,
        source_width: Int,
        source_height: Int,
        buffer_offset: UInt64 = 0,
    ) -> UInt64:
        """Blits/copies `min(source_extent, swapchain_extent)` into the acquired swapchain image and presents."""
        if not acquired.valid:
            return 0
        if acquired.is_headless or vk.swapchain == 0:
            var copy_w_hl = min(source_width, max(1, acquired.width))
            var copy_h_hl = min(source_height, max(1, acquired.height))
            if not validate_present_source_bytes(
                acquired.format,
                source_buf.size,
                source_width,
                copy_w_hl,
                copy_h_hl,
                buffer_offset,
            ):
                self.last_error = "present_frame source buffer too small for target format byte stride"
                return 0
            var f_hl = vk.submit(acquired.slot_index)
            if f_hl != 0:
                self.frames_presented += 1
            return f_hl

        var copy_w = min(source_width, vk.swapchain_width)
        var copy_h = min(source_height, vk.swapchain_height)
        if copy_w > 0 and copy_h > 0:
            if not validate_present_source_bytes(
                vk.swapchain_format,
                source_buf.size,
                source_width,
                copy_w,
                copy_h,
                buffer_offset,
            ):
                self.last_error = "present_frame source buffer too small for swapchain format byte stride"
                return 0
            vk.copy_to_image(
                acquired.slot_index,
                source_buf,
                source_width,
                acquired.image_index,
                buffer_offset,
                copy_w,
                copy_h,
            )
        var fence = vk.submit_and_present(acquired.slot_index, acquired.image_index)
        if fence != 0:
            self.frames_presented += 1
        return fence

    def present_direct(
        mut self,
        mut vk: VulkanGpu,
        acquired: AcquiredFrame,
        extra_wait_sem: Int = 0,
        extra_wait_val: UInt64 = 0,
    ) -> UInt64:
        """Presents an already directly-rendered swapchain image without any `buf_history` -> `copy_to_image` bounce."""
        if not acquired.valid:
            return 0
        if acquired.is_headless or vk.swapchain == 0:
            var f_hl = vk.submit(acquired.slot_index)
            if f_hl != 0:
                self.frames_presented += 1
            return f_hl
        var fence = vk.submit_and_present(
            acquired.slot_index,
            acquired.image_index,
            extra_wait_sem=extra_wait_sem,
            extra_wait_val=extra_wait_val,
        )
        if fence != 0:
            self.frames_presented += 1
        return fence

    def shutdown(mut self, mut vk: VulkanGpu, mut window: WaylandWindow):
        """Cleanly tears down the Vulkan swapchain before disconnecting any Wayland/KMS bridge."""
        window.swapchain = SwapchainHandle()
        window.gpu_width = 0
        window.gpu_height = 0
        if vk.surface != 0:
            vk.close_swapchain()
        self.handle = SwapchainHandle()
        self.backend = SURFACE_HEADLESS

    def shutdown_vk(mut self, mut vk: VulkanGpu):
        """Standalone teardown when no `WaylandWindow` reference is held."""
        if vk.surface != 0:
            vk.close_swapchain()
        self.handle = SwapchainHandle()
        self.backend = SURFACE_HEADLESS
