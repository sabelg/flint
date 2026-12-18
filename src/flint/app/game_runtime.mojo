"""Standard game runtime for Flint games (`flint.app.game_runtime`).

A game made with `flint.sh new` used to install only Transform, Window and Input and draw every
entity as a CPU-rasterised box, so a scene built in Studio looked nothing like the shipped game,
and anything using physics, audio or animation silently did nothing. This module is the one place
that wires a real game:

- `add_game_plugins(app, cfg)`: Transform, Window, Input, Physics, Nav, AI, Audio, Anim, Asset and
  Render plugins, plus `GamePresentPlugin`.
- `register_game_codecs(reg)`: every engine component codec, so scene files load every component
  instead of keeping unknown ones as opaque blobs.
- `GamePresentPlugin`: after `RenderPlugin` draws, attaches the renderer to the game window on the
  first frame, follows window resizes, and presents the frame (zero-copy swapchain when available,
  read-back + `WaylandWindow.present` otherwise). It also registers the built-in primitive meshes
  scene files refer to (`mesh_id` 0 = unit cube, 1 = unit sphere) when the game has registered none.
"""
from std.math import exp2, isfinite
from std.sys.info import CompilationTarget
from flint.ai.behavior_tree import AiPlugin, register_ai_codecs
from flint.ai.perception_plugin import PerceptionPlugin
from flint.anim.plugin import AnimPlugin, register_anim_codecs
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    ModHostBridgePlugin,
    ModUiOverlayResource,
    Resource,
    Resources,
    STAGE_LAST,
    STAGE_POST_UPDATE,
    STAGE_PRE_UPDATE,
    STAGE_SHUTDOWN,
)
from flint.app.hot_reload import (
    HotReloadHost,
    HotReloadTrustPolicy,
    HotReloadTrustPolicyResource,
    is_packaged_or_release_runtime,
    resolve_effective_plugin_pubkey,
)
from flint.app.settings import GameSettings, QUALITY_HIGH
from flint.app.window_plugin import WindowPlugin, WindowStateResource
from flint.assets.asset_plugin import AssetPlugin
from flint.assets.mesh_builder import MeshBuilder
from flint.audio.plugin import AudioPlugin, register_audio_codecs
from flint.audio.server import AudioServer
from flint.camera.plugin import CameraPlugin, register_camera_codecs
from flint.core.console import register_builtin_console_commands
from flint.core.cvars import CVAR_FLAG_USER_SETTING, CVarRegistry
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.ui.overlays import (
    FlintDevOverlays,
    KEY_LEFT_CTRL,
    KEY_LEFT_SUPER,
    KEY_RIGHT_CTRL,
    KEY_RIGHT_SUPER,
    KEY_V,
)
from flint.ui.tweaks import TweakPanel
from flint.ecs.world import ParallelCommands, World, comp_hash64
from flint.gameplay.inventory_save import register_gameplay_codecs
from flint.gameplay.plugin import GameplayPlugin
from flint.input.input_map import BIND_MOUSE_DELTA_2D, InputMap
from flint.input.plugin import InputPlugin, InputStateResource
from flint.nav.plugin import NavPlugin, register_nav_codecs
from flint.net.plugin import NetPlugin, register_net_codecs
from flint.physics.plugin import PhysicsPlugin, register_physics_codecs
from flint.platform.android_window import AndroidWindow
from flint.platform.audio import set_audio_session_active
from flint.platform.input import ImuState, InputState, MAX_PADS, TouchPoint
from flint.platform.ios_window import IosWindow
from flint.platform.os import (
    TARGET_OS_ANDROID,
    TARGET_OS_IOS,
    current_target_os,
    env_now,
    sandboxed_save_directory,
)
from flint.ui.context import UiContext
from flint.ui.hud import (
    COLORBLIND_NONE,
    COLORBLIND_TRITAN,
    HudAccessibilityConfig,
    HudSubtitleQueue,
    ScreenReaderBridge,
)
from flint.ui.theme import (
    HEADER_BAR_H,
    INSPECTOR_ROW_H,
    StudioTheme,
    TYPE_BODY_PX,
    TYPE_CAPTION_PX,
    TYPE_MONO_PX,
    TYPE_SECTION_PX,
    TYPE_TITLE_PX,
)
from flint.audio.speech import SpeechQueueResource, narrate_ui_focus
from flint.platform.traits import (
    AUDIO_INTERRUPTION_BEGAN,
    AUDIO_INTERRUPTION_ENDED,
    AUDIO_INTERRUPTION_ENDED_NO_RESUME,
    LIFECYCLE_AUDIO_INTERRUPTION,
    LIFECYCLE_LOW_MEMORY,
    LIFECYCLE_PAUSE,
    LIFECYCLE_RESUME,
    LIFECYCLE_SURFACE_LOST,
    LIFECYCLE_SURFACE_RESTORED,
    LIFECYCLE_TERMINATE,
    LifecycleEvent,
    SafeAreaInsets,
    THERMAL_CRITICAL,
    THERMAL_SERIOUS,
    ThermalPowerState,
    VKB_TYPE_TEXT,
    VirtualKeyboardConfig,
)
from flint.platform.vulkan import SwapchainHandle
from flint.platform.x11 import X11Window
from flint.render.aaa_visbuffer import AAA_MAX_BINDLESS, BIND_AAA_BINDLESS_TEX
from flint.render.font import SdfFont
from flint.render.material_graph import MaterialAsset
from flint.render.plugin import RenderPlugin, RenderPluginStateResource, register_render_codecs
from flint.render.render_world import RENDER_TIER_2_AAA_VISBUFFER_RT, RenderWorld, ScalableRenderer
from flint.render.swapchain_surface import (
    DISPLAY_SDR_SRGB,
    PRESENT_FIFO,
    PRESENT_MAILBOX,
)
from flint.scene import ComponentRegistry, TransformPlugin
from flint.traversal.plugin import TraversalPlugin, register_traversal_codecs

comptime GAME_MESH_CUBE: Int = 0
"""Built-in unit cube (1 m, centred) registered when a game registers no meshes of its own."""
comptime GAME_MESH_SPHERE: Int = 1
"""Built-in unit sphere (1 m diameter)."""


struct GameRuntimeConfig(Copyable, Movable):
    var title: String
    var width: Int
    var height: Int
    var headless: Bool
    var gravity: Float32
    var render_tier: UInt32
    var asset_root: String
    """Loose asset folder (`assets` by default); mounted packs are read before it."""
    var hot_reload_assets: Bool
    var vsync: Bool
    var enable_perception: Bool
    var enable_net: Bool
    var net_max_clients: Int
    var project_root: String
    var dev_mode: Bool
    var packaged: Bool
    var dev_overlays: Bool
    var plugin_trust_root: String
    var plugin_ed25519_pubkey_hex: String

    def __init__(
        out self,
        title: String = "Flint Game",
        width: Int = 1280,
        height: Int = 720,
        headless: Bool = False,
        gravity: Float32 = 9.81,
        render_tier: UInt32 = RENDER_TIER_2_AAA_VISBUFFER_RT,
        asset_root: String = "assets",
        hot_reload_assets: Bool = False,
        vsync: Bool = True,
        enable_perception: Bool = True,
        enable_net: Bool = False,
        net_max_clients: Int = 16,
        project_root: String = ".",
        dev_mode: Bool = False,
        packaged: Bool = False,
        dev_overlays: Bool = True,
        plugin_trust_root: String = "",
        plugin_ed25519_pubkey_hex: String = "",
    ):
        self.title = title
        self.width = width
        self.height = height
        self.headless = headless
        self.gravity = gravity
        self.render_tier = render_tier
        self.asset_root = asset_root
        self.hot_reload_assets = hot_reload_assets
        self.vsync = vsync
        self.enable_perception = enable_perception
        self.enable_net = enable_net
        self.net_max_clients = max(1, net_max_clients)
        self.project_root = project_root
        self.dev_mode = dev_mode
        self.packaged = packaged
        self.dev_overlays = dev_overlays
        self.plugin_trust_root = plugin_trust_root
        self.plugin_ed25519_pubkey_hex = plugin_ed25519_pubkey_hex


struct InstalledKitPluginsResource(Resource, Movable):
    """Tracks compile-time registered Flint Kit `EnginePlugin`s on `EngineApp` (#036)."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.app.InstalledKitPluginsResource")
    var kit_names: List[String]
    var plugin_names: List[String]
    var registry_loaded: Bool
    var compile_time_registered: Bool
    var installed_plugin_count: Int

    def __init__(out self):
        self.kit_names = List[String]()
        self.plugin_names = List[String]()
        self.registry_loaded = False
        self.compile_time_registered = False
        self.installed_plugin_count = 0

    def has_plugin(self, name: String) -> Bool:
        for i in range(len(self.plugin_names)):
            if self.plugin_names[i] == name:
                return True
        return False

    def add_plugin(mut self, name: String) -> Bool:
        if name.byte_length() == 0 or self.has_plugin(name):
            return False
        self.plugin_names.append(name)
        return True

    def add_kit(mut self, name: String) -> Bool:
        if name.byte_length() == 0:
            return False
        for i in range(len(self.kit_names)):
            if self.kit_names[i] == name:
                return False
        self.kit_names.append(name)
        return True

    def record_compile_time_plugin(mut self, kit_name: String, plugin_name: String) -> Bool:
        """Records a compile-time `EnginePlugin` installed from a Flint Kit (#036)."""
        self.registry_loaded = True
        self.compile_time_registered = True
        if kit_name.byte_length() > 0:
            _ = self.add_kit(kit_name)
        if self.add_plugin(plugin_name):
            self.installed_plugin_count += 1
            return True
        return False


def _default_noop_kit_registrar(_app: EngineApp) -> Int:
    return 0


def register_kit_plugin[P: EnginePlugin](
    mut app: EngineApp,
    kit_name: String,
    plugin_name: String,
    plugin: P,
) -> Bool:
    """Compile-time Flint Kit registration helper called by generated `.flint/packages/flint_kits_registry.mojo` (#036).

    Installs `plugin` onto `app` via `app.add_plugin(plugin)` and records `(kit_name, plugin_name)`
    in `InstalledKitPluginsResource` with zero runtime source-file parsing.
    """
    if not app.resources.has[InstalledKitPluginsResource]():
        app.insert_resource[InstalledKitPluginsResource](InstalledKitPluginsResource())
    var res_opt = app.resources.get_ptr_mut[InstalledKitPluginsResource]()
    if not res_opt:
        return False
    if res_opt.value()[unsafe_offset=0].has_plugin(plugin_name):
        return False
    app.add_plugin(plugin)
    var res_opt2 = app.resources.get_ptr_mut[InstalledKitPluginsResource]()
    if res_opt2:
        return res_opt2.value()[unsafe_offset=0].record_compile_time_plugin(kit_name, plugin_name)
    return True


def register_installed_kit_plugins[
    register_fn: def(mut EngineApp) thin -> Int
](mut app: EngineApp) -> Int:
    """Invokes the compile-time generated `flint_kits_registry.register_installed_kit_plugins(app)`
    entry point directly (zero runtime `.flint/packages/` string-parsing, #036)."""
    if not app.resources.has[InstalledKitPluginsResource]():
        app.insert_resource[InstalledKitPluginsResource](InstalledKitPluginsResource())
    var count = register_fn(app)
    var res_opt = app.resources.get_ptr_mut[InstalledKitPluginsResource]()
    if res_opt:
        res_opt.value()[unsafe_offset=0].registry_loaded = True
        res_opt.value()[unsafe_offset=0].compile_time_registered = True
    return count


def register_installed_kit_plugins(mut app: EngineApp, project_root: String = ".") -> Int:
    """Ensures `InstalledKitPluginsResource` exists on `app`.

    Runtime `.flint/packages/` Mojo source string-parsing is retired (#036); games install kits
    at compile time by importing `.flint/packages/flint_kits_registry.mojo` and calling
    `register_installed_kit_plugins[flint_kits_registry.register_installed_kit_plugins](app)` or
    `add_game_plugins_with_kits[flint_kits_registry.register_installed_kit_plugins](app, cfg)`.
    """
    _ = project_root
    if not app.resources.has[InstalledKitPluginsResource]():
        app.insert_resource[InstalledKitPluginsResource](InstalledKitPluginsResource())
    var res_opt = app.resources.get_ptr[InstalledKitPluginsResource]()
    return res_opt.value()[unsafe_offset=0].installed_plugin_count if res_opt else 0


def resolve_hot_reload_trust_policy(cfg: GameRuntimeConfig) -> HotReloadTrustPolicy:
    """Resolves the runtime `HotReloadTrustPolicy` (#025): enforces `HotReloadTrustPolicy.release_default(...)`
    on packaged and non-dev builds (fail-closed: canonical root allowlist + Ed25519 signature required),
    wiring `[hot_reload] pubkey` in `flint.toml` and compile-time `FLINT_EMBEDDED_PLUGIN_PUBKEY`."""
    var env_root = env_now("FLINT_PLUGIN_TRUST_ROOT")
    var trust_root = (
        cfg.plugin_trust_root
        if cfg.plugin_trust_root.byte_length() > 0
        else (env_root if env_root.byte_length() > 0 else cfg.project_root)
    )
    var release_mode = is_packaged_or_release_runtime(dev_mode=cfg.dev_mode, packaged=cfg.packaged)
    var pubkey = resolve_effective_plugin_pubkey(
        cfg.plugin_ed25519_pubkey_hex, cfg.project_root, release_mode=release_mode
    )
    if release_mode:
        return HotReloadTrustPolicy.release_default(trust_root, pubkey)
    return HotReloadTrustPolicy.workspace_default(
        trust_root,
        require_sig=pubkey.byte_length() > 0,
        ed25519_public_key_hex=pubkey,
        dev_mode=True,
    )


def create_game_hot_reload_host(app: EngineApp, stage_prefix: String = "") -> HotReloadHost:
    """Constructs a `HotReloadHost` pre-bound to `app`'s active `HotReloadTrustPolicyResource`
    (defaulting fail-closed to `HotReloadTrustPolicy.release_default("")`, #025)."""
    var pol_opt = app.resources.get_ptr[HotReloadTrustPolicyResource]()
    var pol = (
        pol_opt.value()[unsafe_offset=0].policy.copy()
        if pol_opt
        else HotReloadTrustPolicy.release_default(
            env_now("FLINT_PLUGIN_TRUST_ROOT"),
            resolve_effective_plugin_pubkey("", ".", release_mode=True),
        )
    )
    return HotReloadHost(stage_prefix=stage_prefix, trust_policy=pol)


def add_game_plugins(mut app: EngineApp, cfg: GameRuntimeConfig):
    """Installs the standard plugin set a game needs, in dependency order."""
    var trust_pol = resolve_hot_reload_trust_policy(cfg)
    var release_enforced = is_packaged_or_release_runtime(dev_mode=cfg.dev_mode, packaged=cfg.packaged)
    app.insert_resource[HotReloadTrustPolicyResource](
        HotReloadTrustPolicyResource(trust_pol, release_enforced)
    )
    app.add_plugin(TransformPlugin(snapshot_prev_in_fixed=True))
    app.add_plugin(WindowPlugin(headless=cfg.headless, width=cfg.width, height=cfg.height, title=cfg.title))
    app.add_plugin(InputPlugin(enable_evdev=not cfg.headless))
    app.add_plugin(AssetPlugin(loose_root=cfg.asset_root, enable_watcher=cfg.hot_reload_assets))
    app.add_plugin(PhysicsPlugin(gravity=cfg.gravity))
    app.add_plugin(NavPlugin(draw_debug=False))
    app.add_plugin(AiPlugin())
    if cfg.enable_perception:
        app.add_plugin(PerceptionPlugin())
    app.add_plugin(AudioPlugin(headless=cfg.headless))
    app.add_plugin(AnimPlugin())
    app.add_plugin(TraversalPlugin())
    app.add_plugin(GameplayPlugin())
    app.add_plugin(CameraPlugin())
    if cfg.enable_net:
        app.add_plugin(NetPlugin(max_clients=cfg.net_max_clients))
    app.add_plugin(ModHostBridgePlugin())
    app.add_plugin(RenderPlugin(tier=cfg.render_tier, width=cfg.width, height=cfg.height))
    var cfg_cvar_path = (
        cfg.project_root + "/cvars.cfg"
        if (cfg.project_root.byte_length() > 0 and cfg.project_root != ".")
        else String("cvars.cfg")
    )
    var auto_save_cfg = (not cfg.headless) or (cfg.project_root.byte_length() > 0 and cfg.project_root != ".")
    var effective_dev_overlays = cfg.dev_overlays and not (cfg.packaged and not cfg.dev_mode)
    app.add_plugin(
        GamePresentPlugin(
            vsync=cfg.vsync,
            cvars_cfg_path=cfg_cvar_path,
            auto_save_cvars=auto_save_cfg,
            dev_overlays=effective_dev_overlays,
        )
    )
    _ = register_installed_kit_plugins(app, cfg.project_root)


def add_game_plugins_with_kits[
    register_kits: def(mut EngineApp) thin -> Int
](mut app: EngineApp, cfg: GameRuntimeConfig) -> Int:
    """Installs all standard game plugins plus compile-time generated Flint Kit `EnginePlugin`s (#036)."""
    add_game_plugins(app, cfg)
    return register_installed_kit_plugins[register_kits](app)


def register_game_codecs(mut reg: ComponentRegistry):
    """Registers every engine component codec on `reg` (call on `ComponentRegistry.with_builtins()`)."""
    register_render_codecs(reg)
    register_physics_codecs(reg)
    register_nav_codecs(reg)
    register_ai_codecs(reg)
    register_audio_codecs(reg)
    register_anim_codecs(reg)
    register_gameplay_codecs(reg)
    register_traversal_codecs(reg)
    register_camera_codecs(reg)
    register_net_codecs(reg)


struct HudAccessibilityResource(Resource, Copyable, Movable):
    """Live HUD accessibility settings promoted into `Resources` and synchronized with `CVarRegistry` (#026)."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.app.HudAccessibilityResource")
    var config: HudAccessibilityConfig

    def __init__(out self, config: HudAccessibilityConfig = HudAccessibilityConfig()):
        self.config = config


struct GameUiContextResource(Resource, Movable):
    """Optional `UiContext` resource receiving live `SafeAreaInsets`, bidirectional `VirtualKeyboardConfig`,
    `HudAccessibilityConfig`, `HudSubtitleQueue` / `ScreenReaderBridge`, and locale updates (#026, #032, #035, #099)."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.app.GameUiContextResource")
    var ui: UiContext
    var hud_accessibility: HudAccessibilityConfig
    var applied_locale: String
    var subtitles: HudSubtitleQueue
    var screen_reader_bridge: ScreenReaderBridge

    def __init__(out self, preset_hud: Bool = True):
        self.ui = UiContext(preset_hud=preset_hud)
        self.hud_accessibility = HudAccessibilityConfig()
        self.applied_locale = "en"
        self.subtitles = HudSubtitleQueue()
        self.screen_reader_bridge = ScreenReaderBridge()


struct GamePresentStateResource(Resource, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.app.GamePresentStateResource")
    var attached: Bool
    var attach_failed: Bool
    var primitives_registered: Bool
    var frames_presented: Int
    var vsync: Bool
    var device_recoveries: Int
    """Times the GPU device was lost and rebuilt (textures and skinned meshes need re-uploading then)."""
    var recovery_failed: Bool
    var requested_render_scale: Float32
    var applied_render_scale: Float32
    # v8/v10/v12/v13 Live unified CVarRegistry synchronization, swapchain recreate, audio & UI forwarding.
    var cvars_registered_from_settings: Bool
    var cvars_synced_once: Bool
    var cvars_last_synced_epoch: UInt64
    var cvar_sync_runs: Int
    var cvar_sync_skips: Int
    var cvars_cfg_loaded_count: Int
    var cvars_cfg_path: String
    var cvars_auto_save: Bool
    var cvars_last_saved_epoch: UInt64
    var cvars_archive_saves: Int
    var settings_last_saved_epoch: UInt64
    var settings_json_saves: Int
    var audio_settings_applied: Bool
    var profile_timeline_attached: Bool
    var last_synced_quality: Int
    var applied_shadow_resolution: Int
    var applied_lod_bias: Float32
    var applied_ssr: Bool
    var applied_gi_bounces: Int
    var applied_anisotropy: Int
    var anisotropy_descriptor_rewrites: Int
    var mod_ui_primitives_emitted: Int
    var dev_overlays_pumped_frames: Int
    var dev_overlay_primitives_emitted: Int
    var dev_overlays_consumed_input: Bool
    var vsync_recreations: Int
    var hud_accessibility: HudAccessibilityConfig
    var applied_mouse_sensitivity: Float32
    var applied_invert_y: Bool
    var applied_ui_language: String
    # v7 Cross-OS & Mobile lifecycle, safe-area, virtual keyboard, thermal, touch, and IMU runtime state.
    var surface_paused: Bool
    var app_paused: Bool
    var audio_paused: Bool
    var surface_losses: Int
    var surface_restores: Int
    var low_memory_warnings: Int
    var safe_area_insets: SafeAreaInsets
    var virtual_keyboard: VirtualKeyboardConfig
    var request_vkb_show: Bool
    var request_vkb_input_type: Int
    var vkb_focus_active: Bool
    var thermal_power_state: ThermalPowerState
    var effective_fps_cap: Int
    var active_touch_count: Int
    var primary_touch: TouchPoint
    var imu_state: ImuState
    var active_save_dir: String
    var android_windows: List[AndroidWindow]
    var ios_windows: List[IosWindow]
    var last_dispatched_rumble_low: Array[Float32, MAX_PADS]
    var last_dispatched_rumble_high: Array[Float32, MAX_PADS]
    var haptic_rumble_dispatches: Int

    def __init__(out self, vsync: Bool = True):
        self.attached = False
        self.attach_failed = False
        self.primitives_registered = False
        self.frames_presented = 0
        self.vsync = vsync
        self.device_recoveries = 0
        self.recovery_failed = False
        self.requested_render_scale = Float32(1.0)
        self.applied_render_scale = Float32(1.0)
        self.cvars_registered_from_settings = False
        self.cvars_synced_once = False
        self.cvars_last_synced_epoch = UInt64(0)
        self.cvar_sync_runs = 0
        self.cvar_sync_skips = 0
        self.cvars_cfg_loaded_count = 0
        self.cvars_cfg_path = "cvars.cfg"
        self.cvars_auto_save = False
        self.cvars_last_saved_epoch = UInt64(0)
        self.cvars_archive_saves = 0
        self.settings_last_saved_epoch = UInt64(0)
        self.settings_json_saves = 0
        self.audio_settings_applied = False
        self.profile_timeline_attached = False
        self.last_synced_quality = QUALITY_HIGH
        self.applied_shadow_resolution = 2048
        self.applied_lod_bias = Float32(0.0)
        self.applied_ssr = True
        self.applied_gi_bounces = 1
        self.applied_anisotropy = 8
        self.anisotropy_descriptor_rewrites = 0
        self.mod_ui_primitives_emitted = 0
        self.dev_overlays_pumped_frames = 0
        self.dev_overlay_primitives_emitted = 0
        self.dev_overlays_consumed_input = False
        self.vsync_recreations = 0
        self.hud_accessibility = HudAccessibilityConfig()
        self.applied_mouse_sensitivity = Float32(1.0)
        self.applied_invert_y = False
        self.applied_ui_language = "en"
        self.surface_paused = False
        self.app_paused = False
        self.audio_paused = False
        self.surface_losses = 0
        self.surface_restores = 0
        self.low_memory_warnings = 0
        self.safe_area_insets = SafeAreaInsets()
        self.virtual_keyboard = VirtualKeyboardConfig()
        self.request_vkb_show = False
        self.request_vkb_input_type = VKB_TYPE_TEXT
        self.vkb_focus_active = False
        self.thermal_power_state = ThermalPowerState()
        self.effective_fps_cap = 60
        self.active_touch_count = 0
        self.primary_touch = TouchPoint()
        self.imu_state = ImuState()
        self.active_save_dir = sandboxed_save_directory(current_target_os(), "flint.game")
        self.android_windows = List[AndroidWindow]()
        self.ios_windows = List[IosWindow]()
        self.last_dispatched_rumble_low = Array[Float32, MAX_PADS](fill=Float32(0.0))
        self.last_dispatched_rumble_high = Array[Float32, MAX_PADS](fill=Float32(0.0))
        self.haptic_rumble_dispatches = 0

    def attach_android_window(mut self, var win: AndroidWindow):
        """Registers an `AndroidWindow` for mobile presentation, touch/IMU, safe-area & lifecycle pumping."""
        self.android_windows.clear()
        self.android_windows.append(win^)
        self.attached = False
        self.attach_failed = False

    def attach_ios_window(mut self, var win: IosWindow):
        """Registers an `IosWindow` for mobile presentation, touch/IMU, safe-area & lifecycle pumping."""
        self.ios_windows.clear()
        self.ios_windows.append(win^)
        self.attached = False
        self.attach_failed = False


def register_builtin_primitives(mut renderer: ScalableRenderer) -> Bool:
    """Registers the unit cube (`GAME_MESH_CUBE`) and unit sphere (`GAME_MESH_SPHERE`) if the renderer has
    no meshes yet, so `mesh_id` 0/1 in a scene file draws something real. Returns True if it did."""
    if len(renderer.cpu_mesh_materials) > 0:
        return False
    var mat = renderer.register_material(MaterialAsset(base_color=Vec3(0.8, 0.8, 0.8), roughness=0.6, metallic=0.0))
    var cube = MeshBuilder()
    cube.add_beveled_box(Vec3(0.0, 0.0, 0.0), Vec3(0.5, 0.5, 0.5), bevel=Float32(0.03))
    _ = renderer.register_mesh(cube^.finish(), mat, build_lods=False)
    var ball = MeshBuilder()
    ball.add_ellipsoid(Vec3(0.0, 0.0, 0.0), Vec3(0.5, 0.5, 0.5), rings=16, segments=24)
    _ = renderer.register_mesh(ball^.finish(), mat, build_lods=False)
    return True


def game_present_backend_for_target() -> String:
    """Returns the native presentation surface backend selected for the active target OS."""
    var target_os = current_target_os()
    if target_os == TARGET_OS_ANDROID:
        return "android_ndk_vulkan"
    if target_os == TARGET_OS_IOS:
        return "ios_uikit_metal_vulkan"
    comptime if CompilationTarget.is_macos():
        return "macos_cocoa_metal"
    elif CompilationTarget.is_linux():
        return "linux_wayland_x11_kms"
    else:
        return "win32_vulkan_gdi"


def attach_x11_window_surface(
    mut x11: X11Window,
    mut renderer: ScalableRenderer,
    width: Int,
    height: Int,
    vsync: Bool = True,
) -> Bool:
    """Attaches a live Vulkan XCB swapchain (`SURFACE_X11_XCB`) through `SwapchainSurface` so
    `renderer.surface.is_zero_copy_gpu()` and `x11.presents_on_gpu()` stay synchronized."""
    if not renderer.uses_vulkan():
        return True
    var mode = PRESENT_FIFO if vsync else PRESENT_MAILBOX
    _ = renderer.surface.initialize_x11(
        x11,
        renderer.gpu_slot[0].vk,
        width=width,
        height=height,
        present_mode=mode,
        display_mode=DISPLAY_SDR_SRGB,
    )
    renderer.gpu_slot[0].display_mode = renderer.surface.display_mode
    if renderer.surface.is_zero_copy_gpu() and x11.presents_on_gpu():
        renderer.gpu_slot[0].deferred_readback = False
        return True
    renderer.gpu_slot[0].deferred_readback = True
    return False


def _consume_lifecycle_transition(
    lc: LifecycleEvent,
    mut st: GamePresentStateResource,
    mut renderer: ScalableRenderer,
    audio_opt: Optional[Pointer[AudioServer, MutAnyOrigin]] = None,
):
    """Applies pause/resume/surface-loss/restoration/low-memory/audio-interruption transitions
    to present, GPU, and audio state (#032)."""
    if lc.kind == LIFECYCLE_PAUSE:
        st.app_paused = True
        st.audio_paused = True
        if audio_opt:
            _ = audio_opt.value()[unsafe_offset=0].pause_all()
        if current_target_os() == TARGET_OS_IOS:
            _ = set_audio_session_active(False)
    elif lc.kind == LIFECYCLE_RESUME:
        st.app_paused = False
        st.audio_paused = False
        if current_target_os() == TARGET_OS_IOS:
            _ = set_audio_session_active(True)
        if audio_opt:
            _ = audio_opt.value()[unsafe_offset=0].resume_all()
    elif lc.kind == LIFECYCLE_AUDIO_INTERRUPTION:
        if lc.reason_code == AUDIO_INTERRUPTION_BEGAN:
            st.audio_paused = True
            if audio_opt:
                _ = audio_opt.value()[unsafe_offset=0].on_audio_interruption_began()
            elif current_target_os() == TARGET_OS_IOS:
                _ = set_audio_session_active(False)
        else:
            var should_resume = lc.reason_code != AUDIO_INTERRUPTION_ENDED_NO_RESUME
            st.audio_paused = not should_resume
            if audio_opt:
                _ = audio_opt.value()[unsafe_offset=0].on_audio_interruption_ended(should_resume)
            elif should_resume and current_target_os() == TARGET_OS_IOS:
                _ = set_audio_session_active(True)
    elif lc.kind == LIFECYCLE_SURFACE_LOST:
        st.surface_paused = True
        st.attached = False
        st.attach_failed = False
        st.surface_losses += 1
        if renderer.uses_vulkan():
            renderer.surface.detach_vulkan(renderer.gpu_slot[0].vk, pause=True)
    elif lc.kind == LIFECYCLE_SURFACE_RESTORED:
        st.surface_paused = False
        st.attached = False
        st.attach_failed = False
        st.surface_restores += 1
        renderer.surface.resume_surface()
    elif lc.kind == LIFECYCLE_LOW_MEMORY:
        st.low_memory_warnings += 1
        var reduced = min(st.requested_render_scale, Float32(0.75))
        if reduced < st.requested_render_scale:
            st.requested_render_scale = reduced
            if renderer.uses_vulkan() and renderer.gpu_slot[0].set_render_scale(reduced):
                st.applied_render_scale = reduced
    elif lc.kind == LIFECYCLE_TERMINATE:
        st.app_paused = True
        st.surface_paused = True
        st.audio_paused = True
        if audio_opt:
            _ = audio_opt.value()[unsafe_offset=0].pause_all()
        if current_target_os() == TARGET_OS_IOS:
            _ = set_audio_session_active(False)
        if renderer.uses_vulkan():
            renderer.surface.detach_vulkan(renderer.gpu_slot[0].vk, pause=True)


def _consume_lifecycle_transition(
    lc: LifecycleEvent,
    mut st: GamePresentStateResource,
    mut renderer: ScalableRenderer,
    audio_opt: Optional[Pointer[AudioServer, ImmutAnyOrigin]],
):
    """Backward-compatible overload for callers passing `Optional[Pointer[AudioServer, ImmutAnyOrigin]]`."""
    var mut_opt = Optional[Pointer[AudioServer, MutAnyOrigin]](None)
    if audio_opt:
        mut_opt = Pointer[AudioServer, MutAnyOrigin](unsafe_from_address=Int(audio_opt.value()))
    _consume_lifecycle_transition(lc, st, renderer, mut_opt)


def flush_cvars_archive(mut resources: Resources, force: Bool = False) -> Bool:
    """Flushes dirty `CVAR_FLAG_ARCHIVE` CVars to `cvars.cfg` AND flushes `GameSettings` to
    `settings.json` whenever `CVAR_FLAG_USER_SETTING` CVars have changed (#026)."""
    var cv_opt = resources.get_ptr[CVarRegistry]()
    var st_opt = resources.get_ptr_mut[GamePresentStateResource]()
    if not cv_opt or not st_opt:
        return False
    ref cvars = cv_opt.value()[unsafe_offset=0]
    ref st = st_opt.value()[unsafe_offset=0]
    if not force and not st.cvars_auto_save:
        return False
    var saved_any = False
    if force or cvars.has_dirty_archive_since(st.cvars_last_saved_epoch):
        var path = st.cvars_cfg_path if st.cvars_cfg_path.byte_length() > 0 else String("cvars.cfg")
        if cvars.save_archive(path):
            st.cvars_last_saved_epoch = cvars.global_epoch
            st.cvars_archive_saves += 1
            saved_any = True
    var set_opt = resources.get_ptr_mut[GameSettings]()
    if set_opt and (force or cvars.has_dirty_user_setting_since(st.settings_last_saved_epoch)):
        ref settings = set_opt.value()[unsafe_offset=0]
        _ = settings.pull_from_cvars(cvars)
        if settings.save():
            st.settings_last_saved_epoch = cvars.global_epoch
            st.settings_json_saves += 1
            saved_any = True
    return saved_any


def drain_mobile_text_commits(mut st: GamePresentStateResource, mut input: InputState) -> Int:
    """Drains queued mobile IME / `UIKeyInput` text commits & delete-backward counts from
    attached `IosWindow` / `AndroidWindow` backends into `InputState` (#032)."""
    var drained = 0
    if len(st.ios_windows) > 0:
        var txt = st.ios_windows[0].drain_text_input()
        if txt.byte_length() > 0:
            input.push_text_utf8(txt)
            input.ime_commit += txt
            drained += txt.byte_length()
        var dels = st.ios_windows[0].drain_delete_backward_count()
        if dels > 0:
            input.ime_delete_before += dels
            input.set_key(259, True)  # KEY_BACKSPACE
            drained += dels
    if len(st.android_windows) > 0:
        var txt = st.android_windows[0].drain_text_input()
        if txt.byte_length() > 0:
            input.push_text_utf8(txt)
            input.ime_commit += txt
            drained += txt.byte_length()
        var dels = st.android_windows[0].drain_delete_backward_count()
        if dels > 0:
            input.ime_delete_before += dels
            input.set_key(259, True)  # KEY_BACKSPACE
            drained += dels
    return drained


def sync_ui_context_accessibility_and_locale(
    a11y: HudAccessibilityConfig,
    ui_language: String,
    mut ui: UiContext,
):
    """Forwards `HudAccessibilityConfig` (`hud_scale`, `text_scale`/`caption_size`,
    `high_contrast`, `colorblind_mode`, `subtitles_enabled`) and `ui_language`
    (`ui.set_locale(...)`) directly onto `UiContext` (#026, #099)."""
    if ui_language.byte_length() > 0:
        ui.set_locale(ui_language)
    var st_theme = StudioTheme.okabe_ito() if a11y.colorblind_mode != COLORBLIND_NONE else StudioTheme()
    if a11y.colorblind_mode == COLORBLIND_TRITAN:
        st_theme.accent_primary = a11y.hp_color(Float32(1.0))
        st_theme.play_mode = a11y.hp_color(Float32(1.0))
        st_theme.status_ok = a11y.hp_color(Float32(1.0))
        st_theme.status_warn = a11y.hp_color(Float32(0.5))
        st_theme.status_danger = a11y.hp_color(Float32(0.1))
    if a11y.high_contrast:
        st_theme.l0_canvas = a11y.panel_bg()
        st_theme.l1_shell = a11y.panel_bg()
        st_theme.l4_overlay = a11y.panel_bg()
        st_theme.border_subtle = a11y.panel_border()
        st_theme.border_control = a11y.panel_border()
        st_theme.border_strong = a11y.panel_border()
        st_theme.text_primary = a11y.text_primary()
        st_theme.text_secondary = a11y.text_primary()
        st_theme.text_muted = a11y.text_muted()
    var hs = a11y.effective_hud_scale()
    var ts = a11y.effective_text_scale()
    st_theme.font_title = TYPE_TITLE_PX * ts
    st_theme.font_section = TYPE_SECTION_PX * ts
    st_theme.font_body = TYPE_BODY_PX * ts
    st_theme.font_caption = TYPE_CAPTION_PX * ts
    st_theme.font_mono = TYPE_MONO_PX * ts
    st_theme.row_height = INSPECTOR_ROW_H * hs
    st_theme.header_height = HEADER_BAR_H * hs
    ui.set_studio_theme(st_theme)
    ui.theme.font_size = Float32(18.0) * ts
    ui.theme.row_height = Float32(30.0) * hs


def _push_vkb_to_backends(
    mut st: GamePresentStateResource,
    visible: Bool,
    input_type: Int,
    ui: UiContext,
    win_opt: Optional[Pointer[WindowStateResource, MutAnyOrigin]] = None,
):
    """Pushes a virtual-keyboard show/hide request to `WindowStateResource` and attached
    mobile/desktop `WindowBackend` instances, refreshing `st.virtual_keyboard` from live backend insets (#032)."""
    if win_opt:
        ref win_res = win_opt.value()[unsafe_offset=0]
        if visible:
            var cr = ui.text_caret_rect
            win_res.set_text_input(
                True,
                cr.x,
                cr.y,
                max(Float32(1.0), cr.w),
                max(Float32(1.0), cr.h),
            )
        else:
            win_res.set_text_input(False)
        comptime if CompilationTarget.is_macos():
            if len(win_res.macos_windows) > 0:
                win_res.macos_windows[0].set_virtual_keyboard(visible, input_type)
        elif not CompilationTarget.is_linux():
            if len(win_res.win32_windows) > 0:
                win_res.win32_windows[0].set_virtual_keyboard(visible, input_type)
    if len(st.android_windows) > 0:
        if (
            st.android_windows[0].virtual_keyboard_visible() != visible
            or st.android_windows[0].vkb.input_type != input_type
        ):
            st.android_windows[0].set_virtual_keyboard(visible, input_type)
        st.virtual_keyboard = st.android_windows[0].vkb
    elif len(st.ios_windows) > 0:
        if (
            st.ios_windows[0].virtual_keyboard_visible() != visible
            or st.ios_windows[0].vkb.input_type != input_type
        ):
            st.ios_windows[0].set_virtual_keyboard(visible, input_type)
        st.virtual_keyboard = st.ios_windows[0].vkb
    else:
        st.virtual_keyboard.visible = visible
        st.virtual_keyboard.input_type = input_type
        if visible:
            st.virtual_keyboard.inset_height_px = max(
                st.virtual_keyboard.inset_height_px, ui.virtual_keyboard_height
            )
        else:
            st.virtual_keyboard.inset_height_px = Float32(0.0)


def sync_ui_context_insets(
    mut st: GamePresentStateResource,
    mut ui: UiContext,
    win_opt: Optional[Pointer[WindowStateResource, MutAnyOrigin]] = None,
):
    """Bidirectionally synchronizes `SafeAreaInsets` and `VirtualKeyboardConfig` between `UiContext`,
    `GamePresentStateResource`, and `WindowStateResource` / `WindowBackend` (#032).

    When a `UiContext` text input requests keyboard focus (`ui.wants_text_input()`), pushes
    `request_vkb_show = True` to `WindowStateResource` and attached `WindowBackend` without
    overwriting the live focus request with stale `window.vkb` reads; when focus releases,
    cleanly dismisses the virtual keyboard.
    """
    ui.set_safe_area(st.safe_area_insets)
    var ui_wants_vkb = ui.wants_text_input()
    if ui_wants_vkb:
        st.request_vkb_show = True
        st.request_vkb_input_type = ui.virtual_keyboard.input_type
        st.vkb_focus_active = True
        _push_vkb_to_backends(st, True, st.request_vkb_input_type, ui, win_opt)
        ui.set_virtual_keyboard(st.virtual_keyboard)
    elif st.vkb_focus_active:
        st.request_vkb_show = False
        st.vkb_focus_active = False
        _push_vkb_to_backends(st, False, st.request_vkb_input_type, ui, win_opt)
        ui.set_virtual_keyboard(st.virtual_keyboard)
    else:
        st.request_vkb_show = False
        ui.set_virtual_keyboard(st.virtual_keyboard)


def _sync_mobile_telemetry_and_input(
    mut st: GamePresentStateResource,
    mut renderer: ScalableRenderer,
    mut resources: Resources,
    safe_area: SafeAreaInsets,
    thermal: ThermalPowerState,
    vkb: VirtualKeyboardConfig = VirtualKeyboardConfig(),
):
    """Updates safe-area insets, bidirectional virtual keyboard state, thermal/power throttling,
    active `TouchPoint`, 6-DOF `ImuState`, and forwards insets into `GameUiContextResource.ui` (#032)."""
    st.safe_area_insets = safe_area.clamped()
    var ui_opt = resources.get_ptr_mut[GameUiContextResource]()
    var ui_wants_vkb = ui_opt.value()[unsafe_offset=0].ui.wants_text_input() if ui_opt else False
    # Never overwrite a live UiContext text-input focus request with a stale `window.vkb` read (#032).
    if vkb.visible or (not ui_wants_vkb and not st.request_vkb_show):
        st.virtual_keyboard = vkb
    st.thermal_power_state = thermal
    st.effective_fps_cap = thermal.suggested_fps(60)
    if thermal.should_throttle() and renderer.uses_vulkan():
        var cap_scale = Float32(0.60) if thermal.thermal_state >= THERMAL_CRITICAL else Float32(0.75)
        var target_scale = min(st.requested_render_scale, cap_scale)
        if abs(target_scale - st.applied_render_scale) > Float32(1.0e-3):
            if renderer.gpu_slot[0].set_render_scale(target_scale):
                st.applied_render_scale = target_scale
    if ui_opt:
        sync_ui_context_insets(
            st,
            ui_opt.value()[unsafe_offset=0].ui,
            resources.get_ptr_mut[WindowStateResource](),
        )
    var inp_mut_opt = resources.get_ptr_mut[InputStateResource]()
    if inp_mut_opt:
        ref inp = inp_mut_opt.value()[unsafe_offset=0].input
        _ = drain_mobile_text_commits(st, inp)
        st.active_touch_count = inp.active_touch_count()
        st.primary_touch = TouchPoint()
        for i in range(len(inp.touches)):
            if inp.touches[i].active:
                st.primary_touch = inp.touches[i]
                break
        st.imu_state = inp.imu


def _pump_android_mobile_present(
    mut st: GamePresentStateResource,
    mut renderer: ScalableRenderer,
    mut resources: Resources,
) -> Bool:
    if len(st.android_windows) == 0:
        return False
    var inp_opt = resources.get_ptr_mut[InputStateResource]()
    if inp_opt:
        st.android_windows[0].poll_events(inp_opt.value()[unsafe_offset=0].input)
    var events = List[LifecycleEvent]()
    var lc = st.android_windows[0].poll_lifecycle_event()
    while lc.kind != 0:
        if lc.kind == LIFECYCLE_SURFACE_LOST and renderer.uses_vulkan():
            _ = st.android_windows[0].detach_vulkan(renderer.gpu_slot[0].vk)
        events.append(lc)
        lc = st.android_windows[0].poll_lifecycle_event()
    var safe_area = st.android_windows[0].safe_area_insets()
    var thermal = st.android_windows[0].thermal_power_state()
    var vkb = st.android_windows[0].vkb
    var fb = st.android_windows[0].framebuffer_size()
    var swapchain_recreate = st.android_windows[0].consume_swapchain_recreate()
    var audio_opt = resources.get_ptr_mut[AudioServer]()
    for i in range(len(events)):
        _consume_lifecycle_transition(events[i], st, renderer, audio_opt)
    if swapchain_recreate:
        st.attached = False
        st.attach_failed = False
        if renderer.uses_vulkan() and st.android_windows[0].presents_on_gpu():
            _ = st.android_windows[0].detach_vulkan(renderer.gpu_slot[0].vk)
        if fb[0] > 0 and fb[1] > 0 and (fb[0] != renderer.width or fb[1] != renderer.height):
            _ = renderer.resize(fb[0], fb[1])
    _sync_mobile_telemetry_and_input(st, renderer, resources, safe_area, thermal, vkb)
    if st.app_paused or st.surface_paused:
        return True
    if not st.attached and not st.attach_failed:
        if renderer.uses_vulkan():
            var mode = PRESENT_FIFO if st.vsync else PRESENT_MAILBOX
            _ = renderer.surface.initialize_android(
                st.android_windows[0], renderer.gpu_slot[0].vk, fb[0], fb[1], present_mode=mode
            )
            renderer.gpu_slot[0].display_mode = renderer.surface.display_mode
            if not renderer.surface.is_zero_copy_gpu():
                renderer.gpu_slot[0].deferred_readback = True
        st.attached = True
    if not renderer.surface.is_zero_copy_gpu() and not st.android_windows[0].presents_on_gpu():
        var px = renderer.readback_pixels()
        if len(px) >= renderer.width * renderer.height and renderer.width > 0:
            st.android_windows[0].present_argb(px, renderer.width, renderer.height)
    st.frames_presented += 1
    return True


def _pump_ios_mobile_present(
    mut st: GamePresentStateResource,
    mut renderer: ScalableRenderer,
    mut resources: Resources,
) -> Bool:
    if len(st.ios_windows) == 0:
        return False
    var inp_opt = resources.get_ptr_mut[InputStateResource]()
    if inp_opt:
        st.ios_windows[0].poll_events(inp_opt.value()[unsafe_offset=0].input)
    var events = List[LifecycleEvent]()
    var lc = st.ios_windows[0].poll_lifecycle_event()
    while lc.kind != 0:
        if lc.kind == LIFECYCLE_SURFACE_LOST and renderer.uses_vulkan():
            _ = st.ios_windows[0].detach_vulkan(renderer.gpu_slot[0].vk)
        events.append(lc)
        lc = st.ios_windows[0].poll_lifecycle_event()
    var safe_area = st.ios_windows[0].safe_area_insets()
    var thermal = st.ios_windows[0].thermal_power_state()
    var vkb = st.ios_windows[0].vkb
    var swapchain_recreate = st.ios_windows[0].consume_swapchain_recreate()
    var fb = st.ios_windows[0].framebuffer_size()
    var audio_opt = resources.get_ptr_mut[AudioServer]()
    for i in range(len(events)):
        _consume_lifecycle_transition(events[i], st, renderer, audio_opt)
    if swapchain_recreate:
        st.attached = False
        st.attach_failed = False
        if renderer.uses_vulkan() and st.ios_windows[0].presents_on_gpu():
            _ = st.ios_windows[0].detach_vulkan(renderer.gpu_slot[0].vk)
        if fb[0] > 0 and fb[1] > 0 and (fb[0] != renderer.width or fb[1] != renderer.height):
            _ = renderer.resize(fb[0], fb[1])
    _sync_mobile_telemetry_and_input(st, renderer, resources, safe_area, thermal, vkb)
    if st.app_paused or st.surface_paused:
        return True
    if not st.attached and not st.attach_failed:
        if renderer.uses_vulkan():
            var mode = PRESENT_FIFO if st.vsync else PRESENT_MAILBOX
            _ = renderer.surface.initialize_ios(
                st.ios_windows[0], renderer.gpu_slot[0].vk, fb[0], fb[1], present_mode=mode
            )
            renderer.gpu_slot[0].display_mode = renderer.surface.display_mode
            if not renderer.surface.is_zero_copy_gpu():
                renderer.gpu_slot[0].deferred_readback = True
        st.attached = True
    if not renderer.surface.is_zero_copy_gpu() and not st.ios_windows[0].presents_on_gpu():
        var px = renderer.readback_pixels()
        if len(px) >= renderer.width * renderer.height and renderer.width > 0:
            st.ios_windows[0].present_argb(px, renderer.width, renderer.height)
    st.frames_presented += 1
    return True


def sync_renderer_cvars(
    mut renderer: ScalableRenderer,
    cvars: CVarRegistry,
    mut st: GamePresentStateResource,
    rw_opt: Optional[Pointer[RenderWorld, MutAnyOrigin]] = None,
):
    """Reads `r.shadow_resolution`, `r.lod_bias`, `r.ssr`, `r.gi_bounces`, `r.anisotropy`,
    and `video.render_scale` from `CVarRegistry` and applies them live onto `ScalableRenderer`."""
    var h_sh = cvars.find_handle("r.shadow_resolution")
    if h_sh.valid():
        var sr = max(256, min(8192, cvars.get_int(h_sh)))
        st.applied_shadow_resolution = sr
        if renderer.uses_vulkan():
            ref gpu = renderer.gpu_slot[0]
            gpu.enable_vsm = sr >= 256
            gpu.enable_vsm_clipmap_cascades = sr >= 1024
            gpu.enable_rt_shadows = sr >= 2048 and gpu.vk.has_ray_query
            gpu.cloud_shadow_dim = max(64, min(512, sr // 8))
    var h_lb = cvars.find_handle("r.lod_bias")
    if h_lb.valid():
        var lb = cvars.get_float(h_lb)
        st.applied_lod_bias = lb
        if renderer.uses_vulkan():
            ref gpu = renderer.gpu_slot[0]
            var lod_scale = exp2(lb)
            gpu.max_lod_error_px = max(Float32(0.25), min(Float32(8.0), lod_scale))
            gpu.foliage_lod0_dist_sq = max(Float32(36.0), Float32(18.0 * 18.0) / max(Float32(0.25), lod_scale))
    var h_ssr = cvars.find_handle("r.ssr")
    if h_ssr.valid():
        var ssr_on = cvars.get_bool(h_ssr)
        st.applied_ssr = ssr_on
        if renderer.uses_vulkan():
            ref gpu = renderer.gpu_slot[0]
            gpu.enable_rt_reflections = ssr_on
            gpu.enable_spec_reblur = ssr_on
    var h_gi = cvars.find_handle("r.gi_bounces")
    if h_gi.valid():
        var bounces = max(0, min(4, cvars.get_int(h_gi)))
        st.applied_gi_bounces = bounces
        # Live GI defaults must not overwrite an active offline capture's bounce count.
        if not renderer.pt_enabled:
            renderer.pt_max_bounces = max(1, bounces)
        if renderer.uses_vulkan():
            ref gpu = renderer.gpu_slot[0]
            gpu.gi_bounces = bounces
            gpu.enable_rt_gi = bounces > 0
            gpu.enable_restir_gi = bounces > 0
        if rw_opt:
            rw_opt.value()[unsafe_offset=0].enable_restir_gi = bounces > 0
    var h_an = cvars.find_handle("r.anisotropy")
    if h_an.valid():
        var want_aniso = max(1, min(16, cvars.get_int(h_an)))
        var aniso_changed = want_aniso != st.applied_anisotropy
        st.applied_anisotropy = want_aniso
        if aniso_changed and renderer.uses_vulkan():
            ref gpu = renderer.gpu_slot[0]
            if gpu.active and gpu.vk.device != 0:
                gpu.vk.wait_idle()
                var old_aniso = gpu.samp_aniso16
                var old_min_lods = gpu.samp_aniso16_min_lod.copy()
                var new_samp = gpu.vk.create_sampler(
                    linear=True,
                    max_anisotropy=Float32(want_aniso),
                    clamp_to_edge=False,
                    max_lod=Float32(16.0),
                )
                if new_samp != 0:
                    gpu.samp_aniso16 = new_samp
                for m_lod in range(len(gpu.samp_aniso16_min_lod)):
                    var ms = gpu.vk.create_sampler(
                        linear=True,
                        max_anisotropy=Float32(want_aniso),
                        clamp_to_edge=False,
                        max_lod=Float32(16.0),
                        min_lod=Float32(m_lod),
                    )
                    if ms != 0:
                        gpu.samp_aniso16_min_lod[m_lod] = ms

                # Immediately rewrite every live BIND_AAA_BINDLESS_TEX descriptor slot on all
                # descriptor sets BEFORE destroying the old VkSampler handles so live sets never
                # reference a destroyed VkSampler (#026).
                var fb_view = (
                    gpu.bindless_images[gpu.fallback_white_slot].view
                    if (gpu.fallback_white_slot >= 0 and gpu.fallback_white_slot < len(gpu.bindless_images))
                    else 0
                )
                var n_imgs = len(gpu.bindless_images)
                for s_idx in range(n_imgs):
                    if s_idx == gpu.ui_font_atlas_slot and gpu.bindless_images[s_idx].view != 0:
                        continue  # Font atlas uses samp_linear_clamp
                    var view = gpu.bindless_images[s_idx].view
                    if view == 0:
                        view = fb_view
                    if view == 0:
                        continue
                    var min_mip = (
                        gpu.bindless_resident_min_mip[s_idx]
                        if s_idx < len(gpu.bindless_resident_min_mip)
                        else 0
                    )
                    var samp = gpu.samp_aniso16
                    if (
                        min_mip > 0
                        and min_mip < len(gpu.samp_aniso16_min_lod)
                        and gpu.samp_aniso16_min_lod[min_mip] != 0
                    ):
                        samp = gpu.samp_aniso16_min_lod[min_mip]
                    if samp != 0:
                        for ds_i in range(len(gpu.desc_sets)):
                            gpu.vk.write_aaa_texture(
                                gpu.desc_sets[ds_i], BIND_AAA_BINDLESS_TEX, s_idx, samp, view
                            )
                            if ds_i < len(gpu.desc_sets_alpha):
                                gpu.vk.write_aaa_texture(
                                    gpu.desc_sets_alpha[ds_i], BIND_AAA_BINDLESS_TEX, s_idx, samp, view
                                )
                if fb_view != 0 and gpu.samp_aniso16 != 0:
                    var prefill_end = min(256, AAA_MAX_BINDLESS)
                    for s_idx in range(n_imgs, prefill_end):
                        for ds_i in range(len(gpu.desc_sets)):
                            gpu.vk.write_aaa_texture(
                                gpu.desc_sets[ds_i],
                                BIND_AAA_BINDLESS_TEX,
                                s_idx,
                                gpu.samp_aniso16,
                                fb_view,
                            )
                            if ds_i < len(gpu.desc_sets_alpha):
                                gpu.vk.write_aaa_texture(
                                    gpu.desc_sets_alpha[ds_i],
                                    BIND_AAA_BINDLESS_TEX,
                                    s_idx,
                                    gpu.samp_aniso16,
                                    fb_view,
                                )
                # Patch any pending deferred descriptor writes that still reference old samplers.
                for ds_i in range(len(gpu.pending_bindless_desc_writes)):
                    for wi in range(len(gpu.pending_bindless_desc_writes[ds_i])):
                        var w = gpu.pending_bindless_desc_writes[ds_i][wi]
                        if w[1] == old_aniso and gpu.samp_aniso16 != 0:
                            gpu.pending_bindless_desc_writes[ds_i][wi] = (w[0], gpu.samp_aniso16, w[2])
                        else:
                            for m_lod in range(len(old_min_lods)):
                                if (
                                    old_min_lods[m_lod] != 0
                                    and w[1] == old_min_lods[m_lod]
                                    and m_lod < len(gpu.samp_aniso16_min_lod)
                                    and gpu.samp_aniso16_min_lod[m_lod] != 0
                                ):
                                    gpu.pending_bindless_desc_writes[ds_i][wi] = (
                                        w[0],
                                        gpu.samp_aniso16_min_lod[m_lod],
                                        w[2],
                                    )
                                    break
                st.anisotropy_descriptor_rewrites += 1

                if old_aniso != 0 and old_aniso != gpu.samp_aniso16:
                    gpu.vk.destroy_sampler(old_aniso)
                for m_lod in range(len(old_min_lods)):
                    if old_min_lods[m_lod] != 0 and old_min_lods[m_lod] != gpu.samp_aniso16_min_lod[m_lod]:
                        gpu.vk.destroy_sampler(old_min_lods[m_lod])
    var h_rs = cvars.find_handle("video.render_scale")
    if h_rs.valid():
        var want = max(Float32(0.5), min(Float32(1.0), cvars.get_float(h_rs)))
        if abs(want - st.requested_render_scale) > Float32(1.0e-3):
            st.requested_render_scale = want
            if renderer.uses_vulkan():
                if renderer.gpu_slot[0].set_render_scale(want):
                    st.applied_render_scale = want
            else:
                st.applied_render_scale = want


def apply_window_settings(
    mut settings: GameSettings,
    mut win_res: WindowStateResource,
    mut vsync_out: Bool,
) -> Bool:
    """Applies `GameSettings` (`width`, `height`, `fullscreen`, `vsync`) onto `WindowStateResource`
    via `settings.apply_window(...)`, invoking `CocoaWindow.resize()` / `Win32Window.resize()` and
    `toggle_fullscreen()` only when requested settings changed vs last applied (#031)."""
    return settings.apply_window(win_res, vsync_out)


def sync_input_and_ui_cvars(
    cvars: CVarRegistry,
    mut st: GamePresentStateResource,
    inp_map_opt: Optional[Pointer[InputMap, MutAnyOrigin]] = None,
    a11y_res_opt: Optional[Pointer[HudAccessibilityResource, MutAnyOrigin]] = None,
):
    """Forwards `input.*` (`input.mouse_sensitivity`, `input.invert_y`) onto `InputMap` mouse-look
    bindings and deduplicates `ui.*` accessibility CVars onto `HudAccessibilityConfig.from_cvars`
    (with `isfinite` guards on `ui.hud_scale` & `ui.text_scale`) + `HudAccessibilityResource` (#026, #099)."""
    var h_ms = cvars.find_handle("input.mouse_sensitivity")
    if h_ms.valid():
        var ms = cvars.get_float(h_ms)
        if isfinite(ms):
            st.applied_mouse_sensitivity = max(Float32(0.05), min(Float32(10.0), ms))
    var h_iy = cvars.find_handle("input.invert_y")
    if h_iy.valid():
        st.applied_invert_y = cvars.get_bool(h_iy)
    if inp_map_opt:
        ref imap = inp_map_opt.value()[unsafe_offset=0]
        for ci in range(len(imap.contexts)):
            for bi in range(len(imap.contexts[ci].bindings)):
                if imap.contexts[ci].bindings[bi].source_kind == BIND_MOUSE_DELTA_2D:
                    imap.contexts[ci].bindings[bi].curve.sensitivity = st.applied_mouse_sensitivity
                    imap.contexts[ci].bindings[bi].curve.invert_y = st.applied_invert_y
    var a11y = HudAccessibilityConfig.from_cvars(cvars)
    if not isfinite(a11y.hud_scale):
        a11y.hud_scale = Float32(1.0)
    else:
        a11y.hud_scale = max(Float32(0.75), min(Float32(1.75), a11y.hud_scale))
    st.hud_accessibility = a11y
    var h_loc = cvars.find_handle("ui.locale")
    var h_lng = cvars.find_handle("ui.language")
    var chosen_lang = String()
    if h_loc.valid() and h_lng.valid():
        var loc_v = cvars.get_string(h_loc)
        var lng_v = cvars.get_string(h_lng)
        var loc_ep = cvars.dirty_epochs[h_loc.index]
        var lng_ep = cvars.dirty_epochs[h_lng.index]
        if loc_ep > lng_ep and loc_v.byte_length() > 0:
            chosen_lang = loc_v
        elif lng_ep > loc_ep and lng_v.byte_length() > 0:
            chosen_lang = lng_v
        elif loc_v.byte_length() > 0 and loc_v != st.applied_ui_language:
            chosen_lang = loc_v
        elif lng_v.byte_length() > 0:
            chosen_lang = lng_v
        elif loc_v.byte_length() > 0:
            chosen_lang = loc_v
    elif h_loc.valid():
        chosen_lang = cvars.get_string(h_loc)
    elif h_lng.valid():
        chosen_lang = cvars.get_string(h_lng)
    if chosen_lang.byte_length() > 0:
        st.applied_ui_language = chosen_lang
    if a11y_res_opt:
        a11y_res_opt.value()[unsafe_offset=0].config = st.hud_accessibility


def _mirror_ui_locale_cvars(mut cvars: CVarRegistry, applied_lang: String):
    """Keeps `ui.locale` and `ui.language` synchronized in `CVarRegistry` (#099)."""
    if applied_lang.byte_length() == 0:
        return
    var h_loc = cvars.find_handle("ui.locale")
    if h_loc.valid() and cvars.get_string(h_loc) != applied_lang:
        _ = cvars.set_string(h_loc, applied_lang)
    var h_lng = cvars.find_handle("ui.language")
    if h_lng.valid() and cvars.get_string(h_lng) != applied_lang:
        _ = cvars.set_string(h_lng, applied_lang)


def _run_cvar_runtime_sync(mut resources: Resources):
    var cv_opt = resources.get_ptr_mut[CVarRegistry]()
    var st_opt = resources.get_ptr_mut[GamePresentStateResource]()
    if not cv_opt or not st_opt:
        return
    ref cvars = cv_opt.value()[unsafe_offset=0]
    ref st = st_opt.value()[unsafe_offset=0]
    var set_opt = resources.get_ptr_mut[GameSettings]()
    var tw_opt = resources.get_ptr_mut[TweakPanel]()
    var tw_dirty = False
    if tw_opt:
        ref tw_chk = tw_opt.value()[unsafe_offset=0]
        for ti in range(len(tw_chk.tweaks)):
            if tw_chk.tweaks[ti].dirty:
                tw_dirty = True
                break
    var aud_chk = resources.get_ptr[AudioServer]()
    var need_audio_init = (
        (not st.audio_settings_applied)
        and Bool(aud_chk)
        and aud_chk.value()[unsafe_offset=0].rt_core_addr != 0
    )
    var need_cvar_sync = (
        not st.cvars_synced_once
        or st.cvars_last_synced_epoch != cvars.global_epoch
        or tw_dirty
        or (Bool(set_opt) and not st.cvars_registered_from_settings)
        or need_audio_init
    )
    if not need_cvar_sync:
        st.cvar_sync_skips += 1
        # Keep non-CVar per-frame UI inset, focus narration & mobile IME hooks active on idle CVar epochs (#026).
        var ui_idle = resources.get_ptr_mut[GameUiContextResource]()
        if ui_idle:
            ref ui_res_idle = ui_idle.value()[unsafe_offset=0]
            sync_ui_context_insets(st, ui_res_idle.ui, resources.get_ptr_mut[WindowStateResource]())
            var a11y_idle = resources.get_ptr[HudAccessibilityResource]()
            var eff_a11y_idle = a11y_idle.value()[unsafe_offset=0].config if a11y_idle else st.hud_accessibility
            if eff_a11y_idle.screen_reader:
                var speech_idle = resources.get_ptr_mut[SpeechQueueResource]()
                if speech_idle:
                    _ = narrate_ui_focus(speech_idle.value()[unsafe_offset=0], ui_res_idle.ui)
                    _ = ui_res_idle.screen_reader_bridge.sync_subtitles(
                        ui_res_idle.ui, ui_res_idle.subtitles, eff_a11y_idle, speech_idle.value()[unsafe_offset=0].queue
                    )
        var inp_idle = resources.get_ptr_mut[InputStateResource]()
        if inp_idle:
            _ = drain_mobile_text_commits(st, inp_idle.value()[unsafe_offset=0].input)
        return
    var user_settings_changed = False
    if set_opt:
        ref settings = set_opt.value()[unsafe_offset=0]
        if not st.cvars_registered_from_settings:
            settings.register_and_sync_cvars(cvars)
            st.cvars_registered_from_settings = True
            st.last_synced_quality = settings.quality
            st.audio_settings_applied = False
            st.settings_last_saved_epoch = cvars.global_epoch
        var changed = settings.pull_from_cvars(cvars)
        user_settings_changed = changed
        if settings.quality != st.last_synced_quality:
            st.last_synced_quality = settings.quality
            settings.sync_quality_preset_cvars(cvars)
        var win_opt = resources.get_ptr_mut[WindowStateResource]()
        if win_opt:
            ref win_res = win_opt.value()[unsafe_offset=0]
            var vsync_changed = apply_window_settings(settings, win_res, st.vsync)
            if vsync_changed:
                var rend_v = resources.get_ptr_mut[ScalableRenderer]()
                if rend_v:
                    ref renderer = rend_v.value()[unsafe_offset=0]
                    renderer.surface.present_mode = PRESENT_FIFO if st.vsync else PRESENT_MAILBOX
                    var rw = max(64, win_res.width if win_res.width > 0 else renderer.width)
                    var rh = max(64, win_res.height if win_res.height > 0 else renderer.height)
                    _ = renderer.resize(rw, rh)
                    st.vsync_recreations += 1
        # Unconditionally apply frame-1 audio bus gains once AudioServer is attached & active, plus on any CVar change (#026).
        if changed or not st.audio_settings_applied:
            var aud_opt = resources.get_ptr[AudioServer]()
            if aud_opt:
                if settings.apply_audio(aud_opt.value()[unsafe_offset=0]) > 0:
                    st.audio_settings_applied = True
    elif not st.audio_settings_applied:
        var aud_opt = resources.get_ptr[AudioServer]()
        if aud_opt:
            var defaults = GameSettings()
            _ = defaults.pull_from_cvars(cvars)
            if defaults.apply_audio(aud_opt.value()[unsafe_offset=0]) > 0:
                st.audio_settings_applied = True
    var ov_opt = resources.get_ptr_mut[FlintDevOverlays]()
    if ov_opt:
        ov_opt.value()[unsafe_offset=0].bind_cvars(cvars)
        if tw_opt:
            ov_opt.value()[unsafe_offset=0].bind_tweaks(tw_opt.value()[unsafe_offset=0])
    if tw_opt:
        _ = tw_opt.value()[unsafe_offset=0].sync_cvars(cvars)
    var a11y_opt = resources.get_ptr_mut[HudAccessibilityResource]()
    sync_input_and_ui_cvars(
        cvars,
        st,
        resources.get_ptr_mut[InputMap](),
        a11y_opt,
    )
    _mirror_ui_locale_cvars(cvars, st.applied_ui_language)
    var ui_opt = resources.get_ptr_mut[GameUiContextResource]()
    if ui_opt:
        ref ui_res = ui_opt.value()[unsafe_offset=0]
        var eff_a11y = a11y_opt.value()[unsafe_offset=0].config if a11y_opt else st.hud_accessibility
        ui_res.hud_accessibility = eff_a11y
        ui_res.applied_locale = st.applied_ui_language
        sync_ui_context_accessibility_and_locale(eff_a11y, st.applied_ui_language, ui_res.ui)
        sync_ui_context_insets(st, ui_res.ui, resources.get_ptr_mut[WindowStateResource]())
        if eff_a11y.screen_reader:
            var speech_opt = resources.get_ptr_mut[SpeechQueueResource]()
            if speech_opt:
                _ = narrate_ui_focus(speech_opt.value()[unsafe_offset=0], ui_res.ui)
                _ = ui_res.screen_reader_bridge.sync_subtitles(
                    ui_res.ui, ui_res.subtitles, eff_a11y, speech_opt.value()[unsafe_offset=0].queue
                )
    var inp_mut = resources.get_ptr_mut[InputStateResource]()
    if inp_mut:
        _ = drain_mobile_text_commits(st, inp_mut.value()[unsafe_offset=0].input)
    var rend_opt = resources.get_ptr_mut[ScalableRenderer]()
    if rend_opt:
        sync_renderer_cvars(
            rend_opt.value()[unsafe_offset=0],
            cvars,
            st,
            resources.get_ptr_mut[RenderWorld](),
        )
    if st.cvars_auto_save and cvars.has_dirty_archive_since(st.cvars_last_saved_epoch):
        var path = st.cvars_cfg_path if st.cvars_cfg_path.byte_length() > 0 else String("cvars.cfg")
        if cvars.save_archive(path):
            st.cvars_last_saved_epoch = cvars.global_epoch
            st.cvars_archive_saves += 1
    if set_opt and (
        user_settings_changed or cvars.has_dirty_user_setting_since(st.settings_last_saved_epoch)
    ):
        ref settings_save = set_opt.value()[unsafe_offset=0]
        _ = settings_save.pull_from_cvars(cvars)
        if settings_save.save():
            st.settings_last_saved_epoch = cvars.global_epoch
            st.settings_json_saves += 1
    st.cvars_synced_once = True
    st.cvars_last_synced_epoch = cvars.global_epoch
    st.cvar_sync_runs += 1


def _sys_cvar_runtime_sync(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    _run_cvar_runtime_sync(res_ptr[unsafe_offset=0])


def _sys_cvar_archive_shutdown_flush(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    _ = flush_cvars_archive(res_ptr[unsafe_offset=0], force=False)


def emit_mod_ui_overlay_primitives(mut resources: Resources) -> Int:
    """Projects `ModUiOverlayResource.labels` into `RenderPluginStateResource.ui_draw_list` so
    mod HUD labels render cleanly inside the live UI/overlay render pass (#025)."""
    var ov_opt = resources.get_ptr[ModUiOverlayResource]()
    var rp_opt = resources.get_ptr_mut[RenderPluginStateResource]()
    if not ov_opt or not rp_opt:
        return 0
    ref ov = ov_opt.value()[unsafe_offset=0]
    var n_labels = len(ov.labels)
    if n_labels == 0:
        return 0
    ref ui = rp_opt.value()[unsafe_offset=0].ui_draw_list
    var rend_opt = resources.get_ptr[ScalableRenderer]()
    var has_font = False
    var font_slot = 0
    if rend_opt:
        ref rend = rend_opt.value()[unsafe_offset=0]
        for fi in range(len(rend.cpu_ui_fonts)):
            if len(rend.cpu_ui_fonts[fi].glyphs) > 0:
                has_font = True
                font_slot = fi
                break
    var before = ui.count()
    var text_scale = Float32(1.0)
    var st_opt = resources.get_ptr_mut[GamePresentStateResource]()
    if st_opt:
        text_scale = max(Float32(0.75), min(Float32(2.5), st_opt.value()[unsafe_offset=0].hud_accessibility.text_scale))
    var font_px = Float32(14.0) * text_scale
    for i in range(n_labels):
        ref lbl = ov.labels[i]
        var x = lbl.x
        var y = lbl.y
        var est_w = max(Float32(48.0), Float32(lbl.text.byte_length()) * font_px * Float32(0.58) + Float32(16.0))
        var est_h = font_px + Float32(10.0)
        # Translucent dark slate pill backdrop + crisp accent border
        ui.add_rect(
            x - Float32(6.0),
            y - Float32(4.0),
            est_w,
            est_h,
            UInt32(0xC8141A24),
            corner_radius=Float32(6.0),
            border_width=Float32(1.0),
            border_color=UInt32(0xFF4EA8DE),
        )
        if has_font and rend_opt:
            ui.add_text(
                font_slot,
                rend_opt.value()[unsafe_offset=0].cpu_ui_fonts[font_slot],
                lbl.text,
                x + Float32(2.0),
                y + Float32(1.0),
                font_px,
                UInt32(0xFFF4F7FB),
            )
    var emitted = max(0, ui.count() - before)
    if st_opt:
        st_opt.value()[unsafe_offset=0].mod_ui_primitives_emitted += emitted
    return emitted


def _sys_emit_mod_ui_overlay(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    _ = emit_mod_ui_overlay_primitives(res_ptr[unsafe_offset=0])


def _read_os_clipboard(mut resources: Resources) -> String:
    """Reads UTF-8 text from the active mobile or desktop OS clipboard (#026)."""
    var st_opt = resources.get_ptr_mut[GamePresentStateResource]()
    if st_opt:
        ref st = st_opt.value()[unsafe_offset=0]
        if len(st.ios_windows) > 0:
            return st.ios_windows[0].clipboard_get()
        if len(st.android_windows) > 0:
            return st.android_windows[0].clipboard_get()
    var win_opt = resources.get_ptr_mut[WindowStateResource]()
    if win_opt:
        return win_opt.value()[unsafe_offset=0].clipboard_get()
    return String()


def _write_os_clipboard(mut resources: Resources, text: String):
    """Writes UTF-8 text to the active mobile or desktop OS clipboard (#026)."""
    var st_opt = resources.get_ptr_mut[GamePresentStateResource]()
    if st_opt:
        ref st = st_opt.value()[unsafe_offset=0]
        if len(st.ios_windows) > 0:
            st.ios_windows[0].clipboard_set(text)
            return
        if len(st.android_windows) > 0:
            st.android_windows[0].clipboard_set(text)
            return
    var win_opt = resources.get_ptr_mut[WindowStateResource]()
    if win_opt:
        win_opt.value()[unsafe_offset=0].clipboard_set(text)


def pump_dev_overlays_input(mut resources: Resources) -> Bool:
    """Auto-pumps bound `FlintDevOverlays` and `TweakPanel` keyboard/UTF-8/mouse input and OS
    clipboard (`Ctrl+C`/`Ctrl+V`), synchronizing dirty tweaks back into `CVarRegistry` (#026/#099)."""
    var ov_opt = resources.get_ptr_mut[FlintDevOverlays]()
    var tw_opt = resources.get_ptr_mut[TweakPanel]()
    if not ov_opt and not tw_opt:
        return False
    var cv_opt = resources.get_ptr_mut[CVarRegistry]()
    if ov_opt:
        if cv_opt:
            ov_opt.value()[unsafe_offset=0].bind_cvars(cv_opt.value()[unsafe_offset=0])
        if tw_opt:
            ov_opt.value()[unsafe_offset=0].bind_tweaks(tw_opt.value()[unsafe_offset=0])
    var inp_opt = resources.get_ptr_mut[InputStateResource]()
    var consumed = False
    if inp_opt:
        ref inp = inp_opt.value()[unsafe_offset=0].input
        if ov_opt:
            ref ov = ov_opt.value()[unsafe_offset=0]
            var clip_in = String()
            if ov.console.open:
                var ctrl = (
                    inp.key_down(KEY_LEFT_CTRL)
                    or inp.key_down(KEY_RIGHT_CTRL)
                    or inp.key_down(KEY_LEFT_SUPER)
                    or inp.key_down(KEY_RIGHT_SUPER)
                )
                if ctrl and inp.key_pressed(KEY_V):
                    clip_in = _read_os_clipboard(resources)
            if cv_opt:
                consumed = ov.handle_input(inp, cv_opt.value()[unsafe_offset=0], clip_in)
            else:
                consumed = ov.handle_input(inp, clip_in)
            var copied = ov.consume_clipboard_copy()
            if copied[0]:
                _write_os_clipboard(resources, copied[1])
        if tw_opt and not consumed:
            ref tw = tw_opt.value()[unsafe_offset=0]
            var win_opt = resources.get_ptr[WindowStateResource]()
            var rend_opt = resources.get_ptr[ScalableRenderer]()
            var ptr_scale = Float32(1.0)
            if win_opt:
                if win_opt.value()[unsafe_offset=0].width > 0:
                    tw.canvas_w = win_opt.value()[unsafe_offset=0].width
                if win_opt.value()[unsafe_offset=0].height > 0:
                    tw.canvas_h = win_opt.value()[unsafe_offset=0].height
                ptr_scale = max(Float32(1.0), win_opt.value()[unsafe_offset=0].content_scale)
            elif rend_opt:
                if rend_opt.value()[unsafe_offset=0].width > 0:
                    tw.canvas_w = rend_opt.value()[unsafe_offset=0].width
                if rend_opt.value()[unsafe_offset=0].height > 0:
                    tw.canvas_h = rend_opt.value()[unsafe_offset=0].height
            var tw_used = tw.handle_input(inp, pointer_scale=ptr_scale)
            if tw_used:
                consumed = True
            if ov_opt:
                ov_opt.value()[unsafe_offset=0].show_cvars = tw.visible
            if cv_opt:
                _ = tw.sync_cvars(cv_opt.value()[unsafe_offset=0])
    var st_opt = resources.get_ptr_mut[GamePresentStateResource]()
    if st_opt:
        st_opt.value()[unsafe_offset=0].dev_overlays_pumped_frames += 1
        st_opt.value()[unsafe_offset=0].dev_overlays_consumed_input = consumed
    return consumed


def emit_dev_overlays_ui_primitives(mut resources: Resources) -> Int:
    """Projects visible `FlintDevOverlays` and `TweakPanel` overlays into
    `RenderPluginStateResource.ui_draw_list` (zero work when all overlays are closed, #026/#099)."""
    var ov_opt = resources.get_ptr_mut[FlintDevOverlays]()
    var tw_opt = resources.get_ptr_mut[TweakPanel]()
    if not ov_opt and not tw_opt:
        return 0
    var any_visible = False
    if ov_opt and ov_opt.value()[unsafe_offset=0].has_visible_overlay():
        any_visible = True
    if tw_opt and tw_opt.value()[unsafe_offset=0].visible:
        any_visible = True
    if not any_visible:
        return 0
    var rp_opt = resources.get_ptr_mut[RenderPluginStateResource]()
    if not rp_opt:
        return 0
    ref ui = rp_opt.value()[unsafe_offset=0].ui_draw_list
    var rend_opt = resources.get_ptr[ScalableRenderer]()
    var win_opt = resources.get_ptr[WindowStateResource]()
    var w = 1280
    var h = 720
    if rend_opt and rend_opt.value()[unsafe_offset=0].width > 0 and rend_opt.value()[unsafe_offset=0].height > 0:
        w = rend_opt.value()[unsafe_offset=0].width
        h = rend_opt.value()[unsafe_offset=0].height
    elif win_opt and win_opt.value()[unsafe_offset=0].width > 0 and win_opt.value()[unsafe_offset=0].height > 0:
        w = win_opt.value()[unsafe_offset=0].width
        h = win_opt.value()[unsafe_offset=0].height
    var font_slot = -1
    var font = SdfFont()
    if rend_opt:
        ref rend = rend_opt.value()[unsafe_offset=0]
        for fi in range(len(rend.cpu_ui_fonts)):
            if len(rend.cpu_ui_fonts[fi].glyphs) > 0 and rend.cpu_ui_fonts[fi].valid:
                font_slot = fi
                font = rend.cpu_ui_fonts[fi].copy()
                break
    var before = ui.count()
    if ov_opt:
        ref ov = ov_opt.value()[unsafe_offset=0]
        if tw_opt:
            ov.bind_tweaks(tw_opt.value()[unsafe_offset=0])
        if ov.show_gpu_inspector and rend_opt and rend_opt.value()[unsafe_offset=0].uses_vulkan():
            ov.sync_aaa_renderer(rend_opt.value()[unsafe_offset=0].gpu_slot[0])
        _ = ov.render_ui(ui, w, h, font_slot, font)
    elif tw_opt and tw_opt.value()[unsafe_offset=0].visible:
        tw_opt.value()[unsafe_offset=0].render(ui, w, h, font_slot, font)
    var emitted = max(0, ui.count() - before)
    var st_opt = resources.get_ptr_mut[GamePresentStateResource]()
    if st_opt:
        st_opt.value()[unsafe_offset=0].dev_overlay_primitives_emitted += emitted
    return emitted


def _sys_pump_dev_overlays_input(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    _ = pump_dev_overlays_input(res_ptr[unsafe_offset=0])


def _sys_emit_dev_overlays_ui(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    _ = emit_dev_overlays_ui_primitives(res_ptr[unsafe_offset=0])


def flush_runtime_gamepad_haptics(mut resources: Resources, duration_ms: Int = 50) -> Int:
    """Drives `CocoaWindow.set_gamepad_rumble`, `IosWindow.set_gamepad_rumble`, and
    `AndroidWindow.set_gamepad_rumble` directly from `InputStateResource` haptic rumble requests (#035).

    Reads per-slot `(rumble_strong, rumble_weak)` produced by `InputState.tick_haptics(...)` or
    `InputState.set_pad_rumble(...)` and dispatches updates (including zero-stop transitions) to
    every attached macOS/iOS/Android window backend.
    """
    var inp_opt = resources.get_ptr[InputStateResource]()
    var st_opt = resources.get_ptr_mut[GamePresentStateResource]()
    if not inp_opt or not st_opt:
        return 0
    ref inp = inp_opt.value()[unsafe_offset=0].input
    ref st = st_opt.value()[unsafe_offset=0]
    var win_opt = resources.get_ptr_mut[WindowStateResource]()
    var has_macos = Bool(win_opt) and len(win_opt.value()[unsafe_offset=0].macos_windows) > 0
    var has_ios = len(st.ios_windows) > 0
    var has_android = len(st.android_windows) > 0
    if not has_macos and not has_ios and not has_android:
        return 0

    var dispatched = 0
    var n_slots = min(MAX_PADS, len(inp.pads))
    for slot in range(n_slots):
        var low = inp.pads[slot].rumble_strong
        var high = inp.pads[slot].rumble_weak
        var active = low > Float32(1e-4) or high > Float32(1e-4)
        var prev_low = st.last_dispatched_rumble_low[slot]
        var prev_high = st.last_dispatched_rumble_high[slot]
        var prev_active = prev_low > Float32(1e-4) or prev_high > Float32(1e-4)
        var changed = (
            abs(low - prev_low) > Float32(1e-3) or abs(high - prev_high) > Float32(1e-3)
        )
        if not active and not (prev_active and changed):
            continue
        var eff_dur = max(16, duration_ms) if active else 0
        if has_macos:
            _ = win_opt.value()[unsafe_offset=0].macos_windows[0].set_gamepad_rumble(
                low, high, eff_dur, slot=slot
            )
        if has_ios:
            _ = st.ios_windows[0].set_gamepad_rumble(low, high, eff_dur, slot=slot)
        if has_android:
            _ = st.android_windows[0].set_gamepad_rumble(low, high, eff_dur, slot=slot)
        st.last_dispatched_rumble_low[slot] = low if active else Float32(0.0)
        st.last_dispatched_rumble_high[slot] = high if active else Float32(0.0)
        st.haptic_rumble_dispatches += 1
        dispatched += 1
    return dispatched


def _sys_game_present(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref resources = res_ptr[unsafe_offset=0]
    _run_cvar_runtime_sync(resources)
    _ = flush_runtime_gamepad_haptics(resources)
    var st_opt = resources.get_ptr_mut[GamePresentStateResource]()
    var rend_opt = resources.get_ptr_mut[ScalableRenderer]()
    var win_opt = resources.get_ptr_mut[WindowStateResource]()
    if not st_opt or not rend_opt or not win_opt:
        return
    ref st = st_opt.value()[unsafe_offset=0]
    ref renderer = rend_opt.value()[unsafe_offset=0]
    ref win_res = win_opt.value()[unsafe_offset=0]
    if not st.primitives_registered:
        st.primitives_registered = True
        _ = register_builtin_primitives(renderer)
    if renderer.uses_vulkan():
        ref gpu = renderer.gpu_slot[0]
        # A lost device (driver reset, GPU hang, eGPU unplug) is rebuilt instead of leaving a frozen window.
        if gpu.is_device_lost() and not st.recovery_failed:
            if gpu.recover_from_device_loss():
                st.device_recoveries += 1
            else:
                st.recovery_failed = True
        # The player's render-scale setting, applied when it changes.
        var set_opt = resources.get_ptr[GameSettings]()
        if set_opt:
            var want = set_opt.value()[unsafe_offset=0].render_scale
            if abs(want - st.requested_render_scale) > Float32(1.0e-3):
                st.requested_render_scale = want
                if gpu.set_render_scale(want):
                    st.applied_render_scale = want

    # Mobile backends (Android NDK / iOS UIKit+Metal) take precedence when explicitly attached or targeted.
    if len(st.android_windows) > 0:
        _ = _pump_android_mobile_present(st, renderer, resources)
        return
    if len(st.ios_windows) > 0:
        _ = _pump_ios_mobile_present(st, renderer, resources)
        return
    var runtime_os = current_target_os()
    if not win_res.headless and runtime_os == TARGET_OS_ANDROID:
        var aw = AndroidWindow()
        _ = aw.initialize(win_res.width, win_res.height)
        st.attach_android_window(aw^)
        _ = _pump_android_mobile_present(st, renderer, resources)
        return
    if not win_res.headless and runtime_os == TARGET_OS_IOS:
        var iw = IosWindow()
        _ = iw.initialize(win_res.width, win_res.height)
        st.attach_ios_window(iw^)
        _ = _pump_ios_mobile_present(st, renderer, resources)
        return

    if win_res.headless or not win_res.initialized:
        return

    comptime if CompilationTarget.is_macos():
        if len(win_res.macos_windows) == 0:
            return
        ref mac_win = win_res.macos_windows[0]
        var lc_mac = mac_win.poll_lifecycle_event()
        while lc_mac.kind != 0:
            if lc_mac.kind == LIFECYCLE_SURFACE_LOST and renderer.uses_vulkan():
                _ = mac_win.detach_vulkan(renderer.gpu_slot[0].vk)
            _consume_lifecycle_transition(lc_mac, st, renderer, resources.get_ptr_mut[AudioServer]())
            lc_mac = mac_win.poll_lifecycle_event()
        _sync_mobile_telemetry_and_input(
            st,
            renderer,
            resources,
            mac_win.safe_area_insets(),
            mac_win.thermal_power_state(),
            st.virtual_keyboard,
        )
        if st.app_paused or st.surface_paused:
            return
        if not st.attached and not st.attach_failed:
            if renderer.uses_vulkan():
                var mode = PRESENT_FIFO if st.vsync else PRESENT_MAILBOX
                _ = renderer.surface.initialize_macos(
                    mac_win,
                    renderer.gpu_slot[0].vk,
                    width=win_res.width,
                    height=win_res.height,
                    present_mode=mode,
                )
                renderer.gpu_slot[0].display_mode = renderer.surface.display_mode
                if not renderer.surface.is_zero_copy_gpu():
                    renderer.gpu_slot[0].deferred_readback = True
                else:
                    renderer.gpu_slot[0].deferred_readback = False
            st.attached = True
        if win_res.resized and win_res.width >= 64 and win_res.height >= 64:
            # `renderer.resize()` recreates the `SURFACE_COCOA_METAL` swapchain via `old_swapchain`.
            _ = renderer.resize(win_res.width, win_res.height)
        if not renderer.surface.is_zero_copy_gpu() and not mac_win.presents_on_gpu():
            var px = renderer.readback_pixels()
            if len(px) >= renderer.width * renderer.height and renderer.width > 0:
                mac_win.present_argb(px, renderer.width, renderer.height)
        st.frames_presented += 1
    elif CompilationTarget.is_linux():
        if len(win_res.windows) == 0:
            return
        ref lin_win = win_res.windows[0]
        # Consume display lifecycle events (e.g. KMS VT switch surface loss/restoration).
        var lc = lin_win.poll_lifecycle_event()
        while lc.kind != 0:
            if lc.kind == LIFECYCLE_SURFACE_LOST and renderer.uses_vulkan():
                _ = lin_win.detach_vulkan(renderer.gpu_slot[0].vk)
            _consume_lifecycle_transition(lc, st, renderer, resources.get_ptr_mut[AudioServer]())
            lc = lin_win.poll_lifecycle_event()
        _sync_mobile_telemetry_and_input(
            st,
            renderer,
            resources,
            lin_win.safe_area_insets(),
            lin_win.thermal_power_state(),
            st.virtual_keyboard,
        )
        if st.app_paused or st.surface_paused:
            return
        if not st.attached and not st.attach_failed:
            var mode = PRESENT_FIFO if st.vsync else PRESENT_MAILBOX
            if renderer.attach_window_surface(lin_win, present_mode=mode):
                st.attached = True
                if renderer.uses_vulkan() and renderer.gpu_slot[0].vk.swapchain == 0:
                    if lin_win.using_x11:
                        if attach_x11_window_surface(
                            lin_win.x11, renderer, win_res.width, win_res.height, vsync=st.vsync
                        ):
                            lin_win.swapchain = SwapchainHandle(
                                renderer.surface.handle.surface,
                                renderer.surface.handle.swapchain,
                                renderer.surface.handle.width,
                                renderer.surface.handle.height,
                                renderer.surface.handle.format,
                                renderer.surface.handle.color_space,
                                renderer.surface.handle.present_mode,
                                renderer.surface.handle.image_count,
                                renderer.surface.handle.is_hdr,
                            )
                            lin_win.gpu_width = lin_win.swapchain.width
                            lin_win.gpu_height = lin_win.swapchain.height
                    if renderer.gpu_slot[0].vk.swapchain == 0:
                        renderer.gpu_slot[0].deferred_readback = True  # no swapchain: present through read-back
                elif renderer.uses_vulkan():
                    renderer.gpu_slot[0].deferred_readback = False
            else:
                st.attach_failed = True
        if win_res.resized and win_res.width >= 64 and win_res.height >= 64:
            _ = renderer.resize(win_res.width, win_res.height)
        # `RenderPlugin` has drawn this frame by now (this system runs after it). With a zero-copy
        # swapchain the frame is already on screen; otherwise copy it into the window.
        if not renderer.surface.is_zero_copy_gpu() and not lin_win.presents_on_gpu():
            var px = renderer.readback_pixels()
            if len(px) >= renderer.width * renderer.height and renderer.width > 0:
                lin_win.present(px, renderer.width, renderer.height)
        st.frames_presented += 1
    else:
        if len(win_res.win32_windows) == 0:
            return
        ref win32_win = win_res.win32_windows[0]
        var lc_w = win32_win.poll_lifecycle_event()
        while lc_w.kind != 0:
            if lc_w.kind == LIFECYCLE_SURFACE_LOST and renderer.uses_vulkan():
                _ = win32_win.detach_vulkan(renderer.gpu_slot[0].vk)
            _consume_lifecycle_transition(lc_w, st, renderer, resources.get_ptr_mut[AudioServer]())
            lc_w = win32_win.poll_lifecycle_event()
        _sync_mobile_telemetry_and_input(
            st,
            renderer,
            resources,
            win32_win.safe_area_insets(),
            win32_win.thermal_power_state(),
            st.virtual_keyboard,
        )
        if st.app_paused or st.surface_paused:
            return
        if not st.attached and not st.attach_failed:
            if renderer.uses_vulkan():
                var mode = PRESENT_FIFO if st.vsync else PRESENT_MAILBOX
                _ = renderer.surface.initialize_win32(
                    win32_win,
                    renderer.gpu_slot[0].vk,
                    width=win_res.width,
                    height=win_res.height,
                    present_mode=mode,
                )
                renderer.gpu_slot[0].display_mode = renderer.surface.display_mode
                if not renderer.surface.is_zero_copy_gpu():
                    renderer.gpu_slot[0].deferred_readback = True
                else:
                    renderer.gpu_slot[0].deferred_readback = False
            st.attached = True
        if win_res.resized and win_res.width >= 64 and win_res.height >= 64:
            # `renderer.resize()` recreates the `SURFACE_WIN32` swapchain via `old_swapchain`.
            _ = renderer.resize(win_res.width, win_res.height)
        if not renderer.surface.is_zero_copy_gpu() and not win32_win.presents_on_gpu():
            var px = renderer.readback_pixels()
            if len(px) >= renderer.width * renderer.height and renderer.width > 0:
                win32_win.present_argb(px, renderer.width, renderer.height)
        st.frames_presented += 1


def _find_system_id(app: EngineApp, stage: Int, name: String) -> Int:
    ref sys = app.schedule.stages[stage].systems
    for i in range(len(sys)):
        if sys[i].name == name:
            return sys[i].id
    return -1


def attach_renderer_profile_timeline(mut app: EngineApp) -> Bool:
    """Attaches `app.profiler` (`ProfileTimeline`) to `FlintAaaVulkanRenderer` so GPU pass spans
    register distinct `GPU.<pass>` custom zone IDs on the engine timeline (#024)."""
    var rend_opt = app.resources.get_ptr_mut[ScalableRenderer]()
    if not rend_opt:
        return False
    ref renderer = rend_opt.value()[unsafe_offset=0]
    if not renderer.uses_vulkan():
        return False
    renderer.gpu_slot[0].attach_profile_timeline(app.profiler)
    var st_opt = app.resources.get_ptr_mut[GamePresentStateResource]()
    if st_opt:
        st_opt.value()[unsafe_offset=0].profile_timeline_attached = True
    return True


struct GamePresentPlugin(EnginePlugin, Copyable, Movable):
    """Presents `RenderPlugin`'s frame to the game window (see module docs). Add after `RenderPlugin`."""
    var vsync: Bool
    var cvars_cfg_path: String
    var auto_save_cvars: Bool
    var dev_overlays: Bool

    def __init__(
        out self,
        vsync: Bool = True,
        cvars_cfg_path: String = "cvars.cfg",
        auto_save_cvars: Bool = True,
        dev_overlays: Bool = True,
    ):
        self.vsync = vsync
        self.cvars_cfg_path = cvars_cfg_path
        self.auto_save_cvars = auto_save_cvars
        self.dev_overlays = dev_overlays

    def build(self, mut app: EngineApp):
        if not app.resources.has[CVarRegistry]():
            app.insert_resource[CVarRegistry](CVarRegistry())
        if not app.resources.has[GamePresentStateResource]():
            app.insert_resource[GamePresentStateResource](GamePresentStateResource(self.vsync))
        if not app.resources.has[HudAccessibilityResource]():
            app.insert_resource[HudAccessibilityResource](HudAccessibilityResource())
        if not app.resources.has[SpeechQueueResource]():
            app.insert_resource[SpeechQueueResource](SpeechQueueResource())
        if self.dev_overlays:
            if not app.resources.has[FlintDevOverlays]():
                app.insert_resource[FlintDevOverlays](FlintDevOverlays())
            if not app.resources.has[TweakPanel]():
                app.insert_resource[TweakPanel](TweakPanel())
        var cv_opt = app.resources.get_ptr_mut[CVarRegistry]()
        var st_opt = app.resources.get_ptr_mut[GamePresentStateResource]()
        if cv_opt and st_opt:
            ref cvars = cv_opt.value()[unsafe_offset=0]
            ref st = st_opt.value()[unsafe_offset=0]
            var set_opt = app.resources.get_ptr_mut[GameSettings]()
            var defaults = GameSettings()
            if set_opt:
                set_opt.value()[unsafe_offset=0].register_and_sync_cvars(cvars)
                st.cvars_registered_from_settings = True
                st.last_synced_quality = set_opt.value()[unsafe_offset=0].quality
            else:
                defaults.vsync = self.vsync
                defaults.register_and_sync_cvars(cvars)
            # Ensure HUD accessibility CVars exist (user-settings only, never duplicated into cvars.cfg, #026, #099).
            var a11y_flags = CVAR_FLAG_USER_SETTING
            _ = cvars.register_float(
                "ui.text_scale", Float32(1.0), Float32(0.75), Float32(2.0), a11y_flags, "UI text scale multiplier"
            )
            _ = cvars.register_float(
                "ui.hud_scale", Float32(1.0), Float32(0.75), Float32(1.75), a11y_flags, "HUD scale multiplier"
            )
            _ = cvars.register_bool("ui.high_contrast", False, a11y_flags, "high contrast HUD")
            _ = cvars.register_int(
                "ui.colorblind_mode", COLORBLIND_NONE, COLORBLIND_NONE, COLORBLIND_TRITAN, a11y_flags, "colorblind filter"
            )
            _ = cvars.register_bool(
                "ui.screen_reader", False, a11y_flags, "narrate focused UI controls via screen reader"
            )
            # Bind path-aware `save_cvars` / `load_cvars` and built-in console ConCommands (`list`/`log`/`mem`/`reset`/`crash`)
            # and load archived `cvars.cfg` BEFORE `FLINT_CVARS` (#026).
            var cfg_path = self.cvars_cfg_path if self.cvars_cfg_path.byte_length() > 0 else String("cvars.cfg")
            st.cvars_cfg_path = cfg_path
            st.cvars_auto_save = self.auto_save_cvars
            cvars.register_archive_commands(cfg_path)
            _ = register_builtin_console_commands(cvars)
            var prev_quality = set_opt.value()[unsafe_offset=0].quality if set_opt else defaults.quality
            var cfg_applied = cvars.load_archive(cfg_path)
            if cfg_applied == 0 and cfg_path != "cvars.cfg":
                cfg_applied = cvars.load_archive("cvars.cfg")
            st.cvars_cfg_loaded_count = cfg_applied
            # Parse getenv("FLINT_CVARS") overrides at startup so CLI/env CVar overrides take immediate effect.
            var env_applied = cvars.apply_env("FLINT_CVARS")
            if cfg_applied > 0 or env_applied > 0:
                if set_opt:
                    _ = set_opt.value()[unsafe_offset=0].pull_from_cvars(cvars)
                    if set_opt.value()[unsafe_offset=0].quality != prev_quality:
                        set_opt.value()[unsafe_offset=0].sync_quality_preset_cvars(cvars)
                        if env_applied > 0:
                            # Re-apply explicit `FLINT_CVARS` overrides (e.g. `r.shadow_resolution`) over the preset defaults.
                            _ = cvars.apply_env("FLINT_CVARS")
                    st.last_synced_quality = set_opt.value()[unsafe_offset=0].quality
                else:
                    _ = defaults.pull_from_cvars(cvars)
                    if defaults.quality != prev_quality:
                        defaults.sync_quality_preset_cvars(cvars)
                        if env_applied > 0:
                            _ = cvars.apply_env("FLINT_CVARS")
                    st.last_synced_quality = defaults.quality
                var h_vs = cvars.find_handle("video.vsync")
                if h_vs.valid():
                    st.vsync = cvars.get_bool(h_vs)
            st.cvars_last_saved_epoch = cvars.global_epoch
            st.settings_last_saved_epoch = cvars.global_epoch
            # Frame-1 unconditional audio bus gain push (#026 R8 regression fix).
            var aud_opt = app.resources.get_ptr[AudioServer]()
            if aud_opt:
                var applied_buses = (
                    set_opt.value()[unsafe_offset=0].apply_audio(aud_opt.value()[unsafe_offset=0])
                    if set_opt
                    else defaults.apply_audio(aud_opt.value()[unsafe_offset=0])
                )
                if applied_buses > 0:
                    st.audio_settings_applied = True
            var a11y_opt = app.resources.get_ptr_mut[HudAccessibilityResource]()
            sync_input_and_ui_cvars(
                cvars,
                st,
                app.resources.get_ptr_mut[InputMap](),
                a11y_opt,
            )
            _mirror_ui_locale_cvars(cvars, st.applied_ui_language)
            var ui_opt = app.resources.get_ptr_mut[GameUiContextResource]()
            if ui_opt:
                ref ui_res = ui_opt.value()[unsafe_offset=0]
                var eff_a11y = a11y_opt.value()[unsafe_offset=0].config if a11y_opt else st.hud_accessibility
                ui_res.hud_accessibility = eff_a11y
                ui_res.applied_locale = st.applied_ui_language
                sync_ui_context_accessibility_and_locale(eff_a11y, st.applied_ui_language, ui_res.ui)
                sync_ui_context_insets(st, ui_res.ui, app.resources.get_ptr_mut[WindowStateResource]())
            if self.dev_overlays:
                var ov_opt = app.resources.get_ptr_mut[FlintDevOverlays]()
                var tw_opt = app.resources.get_ptr_mut[TweakPanel]()
                if ov_opt:
                    ov_opt.value()[unsafe_offset=0].bind_cvars(cvars)
                    if tw_opt:
                        ov_opt.value()[unsafe_offset=0].bind_tweaks(tw_opt.value()[unsafe_offset=0])
                if tw_opt:
                    _ = tw_opt.value()[unsafe_offset=0].sync_cvars(cvars)
        # Wire GPU pass profiling onto EngineApp's live ProfileTimeline (#024).
        _ = attach_renderer_profile_timeline(app)
        if _find_system_id(app, STAGE_PRE_UPDATE, "flint.app.cvar_runtime_sync") < 0:
            _ = app.add_system(
                STAGE_PRE_UPDATE,
                "flint.app.cvar_runtime_sync",
                _sys_cvar_runtime_sync,
                exclusive=True,
            )
        if self.dev_overlays and _find_system_id(app, STAGE_PRE_UPDATE, "flint.app.dev_overlays_input") < 0:
            var cvar_sync_id = _find_system_id(app, STAGE_PRE_UPDATE, "flint.app.cvar_runtime_sync")
            _ = app.add_system(
                STAGE_PRE_UPDATE,
                "flint.app.dev_overlays_input",
                _sys_pump_dev_overlays_input,
                exclusive=True,
                after_system_id=cvar_sync_id,
            )
        if _find_system_id(app, STAGE_POST_UPDATE, "flint.app.mod_ui_overlay_emit") < 0:
            var mod_drain_id = _find_system_id(app, STAGE_POST_UPDATE, "mod.host_bridge.drain")
            _ = app.add_system(
                STAGE_POST_UPDATE,
                "flint.app.mod_ui_overlay_emit",
                _sys_emit_mod_ui_overlay,
                exclusive=True,
                after_system_id=mod_drain_id,
            )
        if self.dev_overlays and _find_system_id(app, STAGE_POST_UPDATE, "flint.app.dev_overlays_emit") < 0:
            var mod_emit_id = _find_system_id(app, STAGE_POST_UPDATE, "flint.app.mod_ui_overlay_emit")
            _ = app.add_system(
                STAGE_POST_UPDATE,
                "flint.app.dev_overlays_emit",
                _sys_emit_dev_overlays_ui,
                exclusive=True,
                after_system_id=mod_emit_id,
            )
        if _find_system_id(app, STAGE_SHUTDOWN, "flint.app.cvar_archive_shutdown_flush") < 0:
            _ = app.add_system(
                STAGE_SHUTDOWN,
                "flint.app.cvar_archive_shutdown_flush",
                _sys_cvar_archive_shutdown_flush,
                exclusive=True,
            )
        if _find_system_id(app, STAGE_LAST, "flint.app.game_present") >= 0:
            return
        var draw_id = _find_system_id(app, STAGE_LAST, "flint.render.extract_and_draw")
        _ = app.add_system(
            STAGE_LAST,
            "flint.app.game_present",
            _sys_game_present,
            exclusive=True,
            after_system_id=draw_id,
        )
