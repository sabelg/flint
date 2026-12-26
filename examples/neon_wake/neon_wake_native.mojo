"""Flint Neon Wake — 100% Pure Mojo 1.2 Native Vulkan 1.3 Companion.

Runs the deterministic 12-pilot TRON fighter-jet light-ribbon dogfight simulation
and renders a cyber-neon cityscape, swept-wing fighter jets, golden orbital halo,
and 3D banked light-wake ribbons directly through `FlintAaaVulkanRenderer`.

Build & verify (`--Werror` clean):
    pixi run mojo build -I src -I tests -O3 --fp-mode contract=off --Werror \
        examples/neon_wake/neon_wake_native.mojo -o /tmp/neon_wake_native
    /tmp/neon_wake_native --self-test --out /tmp/neon_wake_native.png
"""

from std.math import cos, sin, sqrt, atan2
from std.sys import argv
from flint.assets.image import write_png
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Quat, Vec3
from flint.core.transform import trs
from flint.render.aaa_bsdf import AaaMaterial
from flint.render.aaa_oit_volumetrics import TranslucentTriangleDesc
from flint.render.aaa_renderer import FlintAaaVulkanRenderer


comptime PILOT_COUNT: Int = 12
comptime MAX_TRAIL_PTS: Int = 48
comptime ARENA_HALF: Float32 = 520.0


@fieldwise_init
struct TrailSample(Copyable, ImplicitlyCopyable, Movable):
    var pos: Vec3
    var up: Vec3
    var half_h: Float32


@fieldwise_init
struct NeonPilot(Copyable, Movable):
    var id: Int
    var pos: Vec3
    var yaw: Float32
    var pitch: Float32
    var roll: Float32
    var speed: Float32
    var color: Vec3
    var alive: Bool
    var shield_timer: Float32
    var turn_bias: Float32
    var alt_target: Float32
    var trail: List[TrailSample]

    def forward(self) -> Vec3:
        var cy = cos(self.yaw)
        var sy = sin(self.yaw)
        var cp = cos(self.pitch)
        var sp = sin(self.pitch)
        return Vec3(sy * cp, sp, cy * cp)

    def up_vec(self) -> Vec3:
        var cy = cos(self.yaw)
        var sy = sin(self.yaw)
        var cp = cos(self.pitch)
        var sp = sin(self.pitch)
        var cr = cos(self.roll)
        var sr = sin(self.roll)
        var r0 = Vec3(cy, 0.0, -sy)
        var u0 = Vec3(-sy * sp, cp, -cy * sp)
        return Vec3(
            u0.x * cr - r0.x * sr,
            u0.y * cr - r0.y * sr,
            u0.z * cr - r0.z * sr,
        )

    def orientation(self) -> Quat:
        var q_yaw = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), self.yaw)
        var q_pitch = Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), -self.pitch)
        var q_roll = Quat.from_axis_angle(Vec3(0.0, 0.0, 1.0), self.roll)
        return q_yaw * q_pitch * q_roll


def _wrap_angle(a: Float32) -> Float32:
    var out = a
    var pi = Float32(3.14159265)
    var two_pi = pi * 2.0
    while out > pi:
        out -= two_pi
    while out < -pi:
        out += two_pi
    return out


def _pilot_color(i: Int) -> Vec3:
    if i == 0:
        return Vec3(0.10, 0.92, 1.00)
    if i == 1:
        return Vec3(1.00, 0.50, 0.08)
    if i == 2:
        return Vec3(0.68, 0.26, 1.00)
    if i == 3:
        return Vec3(0.16, 1.00, 0.48)
    if i == 4:
        return Vec3(1.00, 0.16, 0.58)
    if i == 5:
        return Vec3(1.00, 0.86, 0.16)
    if i == 6:
        return Vec3(0.18, 0.65, 1.00)
    if i == 7:
        return Vec3(1.00, 0.24, 0.22)
    if i == 8:
        return Vec3(0.42, 1.00, 0.92)
    if i == 9:
        return Vec3(0.94, 0.34, 1.00)
    if i == 10:
        return Vec3(0.76, 1.00, 0.18)
    return Vec3(1.00, 0.68, 0.32)


def create_pilots() -> List[NeonPilot]:
    var pilots = List[NeonPilot]()
    for i in range(PILOT_COUNT):
        var angle = Float32(i) * (6.2831853 / Float32(PILOT_COUNT))
        var radius = Float32(115.0) if i == 0 else Float32(105.0 + Float32(i % 3) * 52.0)
        var px = Float32(0.0) if i == 0 else cos(angle) * radius
        var pz = Float32(155.0) if i == 0 else sin(angle) * radius - 30.0
        var py = Float32(16.0) if i == 0 else Float32(14.0 + Float32(i % 4) * 10.0)
        var yaw = Float32(3.14159265) if i == 0 else _wrap_angle(angle + 1.95)
        var bias = (Float32(1.0) if (i % 2 == 0) else Float32(-1.0)) * (0.35 + Float32(i % 4) * 0.14)
        var trail = List[TrailSample]()
        pilots.append(
            NeonPilot(
                id=i,
                pos=Vec3(px, py, pz),
                yaw=yaw,
                pitch=0.0,
                roll=0.0,
                speed=Float32(104.0) if i == 0 else Float32(82.0 + Float32(i % 4) * 6.0),
                color=_pilot_color(i),
                alive=True,
                shield_timer=Float32(1.0) if i == 0 else Float32(0.0),
                turn_bias=bias,
                alt_target=py,
                trail=trail^,
            )
        )
    return pilots^


def step_pilots(mut pilots: List[NeonPilot], dt: Float32, sim_time: Float32) -> Int:
    """Advances all 12 jets deterministically and returns active ribbon proximity detections."""
    var collisions = 0
    for i in range(len(pilots)):
        var target_yaw_rate = pilots[i].turn_bias
        var px = pilots[i].pos.x
        var pz = pilots[i].pos.z
        if px > ARENA_HALF - 110.0 or px < -(ARENA_HALF - 110.0) or pz > ARENA_HALF - 110.0 or pz < -(ARENA_HALF - 110.0):
            var to_center = atan2(-px, -pz)
            var diff = _wrap_angle(to_center - pilots[i].yaw)
            target_yaw_rate = max(Float32(-1.4), min(Float32(1.4), diff * 1.8))
        elif i == 0:
            # Smooth heroic sweeping dive through central neon canyon
            var orbit_a = sim_time * 0.25
            var gx = sin(orbit_a) * 160.0
            var gz = cos(orbit_a) * 160.0 - 35.0
            var desired = atan2(gx - px, gz - pz)
            target_yaw_rate = max(Float32(-0.9), min(Float32(0.9), _wrap_angle(desired - pilots[i].yaw) * 1.4))

        pilots[i].yaw = _wrap_angle(pilots[i].yaw + target_yaw_rate * dt)
        var alt_err = (pilots[i].alt_target - pilots[i].pos.y) * 0.04
        pilots[i].pitch = max(Float32(-0.45), min(Float32(0.45), alt_err))
        var target_roll = max(Float32(-0.9), min(Float32(0.9), -target_yaw_rate * 0.65))
        pilots[i].roll += (target_roll - pilots[i].roll) * min(Float32(1.0), dt * 6.0)
        if pilots[i].shield_timer > 0.0:
            pilots[i].shield_timer = max(Float32(0.0), pilots[i].shield_timer - dt)

        var fwd = pilots[i].forward()
        pilots[i].pos = pilots[i].pos + fwd * (pilots[i].speed * dt)
        if pilots[i].pos.y < 6.0:
            pilots[i].pos.y = 6.0

        var tail = pilots[i].pos - fwd * 4.2
        var upv = pilots[i].up_vec()
        var n_trail = len(pilots[i].trail)
        var add_sample = n_trail == 0
        if not add_sample:
            var delta = tail - pilots[i].trail[n_trail - 1].pos
            if delta.length() >= 4.0:
                add_sample = True
        if add_sample:
            pilots[i].trail.append(TrailSample(tail, upv, Float32(2.6)))
            if len(pilots[i].trail) > MAX_TRAIL_PTS:
                var trimmed = List[TrailSample]()
                for k in range(1, len(pilots[i].trail)):
                    trimmed.append(pilots[i].trail[k])
                pilots[i].trail = trimmed^

    # Wake collision check across rival light-ribbons
    var hit_r2 = Float32(4.2 * 4.2)
    for i in range(len(pilots)):
        if pilots[i].shield_timer > 0.0:
            continue
        var ppos = pilots[i].pos
        for j in range(len(pilots)):
            if i == j:
                continue
            var tr_len = len(pilots[j].trail)
            for k in range(tr_len):
                var d = ppos - pilots[j].trail[k].pos
                if d.x * d.x + d.y * d.y + d.z * d.z < hit_r2:
                    collisions += 1
                    break
    return collisions


def build_fighter_mesh(mut ren: FlintAaaVulkanRenderer, mat_id: Int) -> Int:
    var mb = MeshBuilder()
    # Stealth fuselage + swept delta wings + twin vertical fins
    mb.add_beveled_box(Vec3(0.0, 0.0, 0.5), Vec3(1.1, 0.42, 4.6), 0.10)
    mb.add_beveled_box(Vec3(0.0, -0.06, -1.6), Vec3(4.8, 0.14, 1.7), 0.04)
    mb.add_beveled_box(Vec3(-1.35, 0.72, -2.9), Vec3(0.12, 0.95, 1.1), 0.02)
    mb.add_beveled_box(Vec3(1.35, 0.72, -2.9), Vec3(0.12, 0.95, 1.1), 0.02)
    var m = ren.add_mesh(mb^.finish(), mat_id)
    return m.mesh_id


def render_neon_wake_frame(out_png: String, self_test: Bool) raises:
    var width = 1280
    var height = 720
    var ren = FlintAaaVulkanRenderer(
        width=width,
        height=height,
        tsr_scale=1.0,
        max_draws=256,
        max_instances=256,
        env_cube_dim=64,
    )
    if not ren.active:
        raise Error("FlintAaaVulkanRenderer failed to initialize: " + ren.vk.error)

    ren.tsr_history_weight = 0.0
    ren.bloom_intensity = 0.52

    # Cyber-neon PBR + HDR emissive materials
    var m_floor = ren.add_material(AaaMaterial(base_color=Vec3(0.03, 0.06, 0.09), roughness=0.22, metallic=0.55))
    var m_tower = ren.add_material(AaaMaterial(base_color=Vec3(0.04, 0.07, 0.11), roughness=0.26, metallic=0.72))

    var cyan_mat = AaaMaterial(base_color=Vec3(0.10, 0.95, 1.0), roughness=0.15)
    cyan_mat.emissive = Vec3(0.25, 3.6, 4.8)
    var m_cyan = ren.add_material(cyan_mat)

    var gold_mat = AaaMaterial(base_color=Vec3(1.0, 0.80, 0.24), roughness=0.12, metallic=0.8)
    gold_mat.emissive = Vec3(5.2, 3.2, 0.65)
    var m_gold = ren.add_material(gold_mat)

    var orange_mat = AaaMaterial(base_color=Vec3(1.0, 0.48, 0.10), roughness=0.18)
    orange_mat.emissive = Vec3(4.2, 1.6, 0.25)
    var m_orange = ren.add_material(orange_mat)

    # Procedural city, grid, orbital halo & fighter meshes
    var floor_mb = MeshBuilder()
    floor_mb.add_beveled_box(Vec3(0.0, -1.0, 0.0), Vec3(650.0, 1.0, 650.0), 0.05)
    var floor_mesh = ren.add_mesh(floor_mb^.finish(), m_floor).mesh_id

    var grid_mb = MeshBuilder()
    for gi in range(-12, 13):
        var coord = Float32(gi) * 42.0
        grid_mb.add_beveled_box(Vec3(coord, 0.1, 0.0), Vec3(0.45, 0.08, 520.0), 0.01)
        grid_mb.add_beveled_box(Vec3(0.0, 0.1, coord), Vec3(520.0, 0.08, 0.45), 0.01)
    var grid_mesh = ren.add_mesh(grid_mb^.finish(), m_cyan).mesh_id

    var tower_mb = MeshBuilder()
    var trim_mb = MeshBuilder()
    for gx in range(-4, 5):
        for gz in range(-4, 5):
            if abs(gx) <= 1 and abs(gz) <= 1:
                continue
            if gx == 0 or gz == 0:
                continue
            var bx = Float32(gx) * 112.0
            var bz = Float32(gz) * 112.0
            var bh = Float32(58.0 + Float32(((gx * 7 + gz * 13) & 7)) * 18.0)
            var bw = Float32(18.0 + Float32((abs(gx + gz) % 3)) * 5.0)
            tower_mb.add_beveled_box(Vec3(bx, bh * 0.5, bz), Vec3(bw, bh * 0.5, bw), 0.3)
            trim_mb.add_beveled_box(Vec3(bx, bh + 0.4, bz), Vec3(bw + 0.3, 0.45, bw + 0.3), 0.05)
            trim_mb.add_beveled_box(Vec3(bx + bw + 0.15, bh * 0.5, bz + bw + 0.15), Vec3(0.35, bh * 0.5, 0.35), 0.02)
            trim_mb.add_beveled_box(Vec3(bx - bw - 0.15, bh * 0.5, bz + bw + 0.15), Vec3(0.35, bh * 0.5, 0.35), 0.02)
            trim_mb.add_beveled_box(Vec3(bx + bw + 0.15, bh * 0.5, bz - bw - 0.15), Vec3(0.35, bh * 0.5, 0.35), 0.02)
            trim_mb.add_beveled_box(Vec3(bx - bw - 0.15, bh * 0.5, bz - bw - 0.15), Vec3(0.35, bh * 0.5, 0.35), 0.02)
    var tower_mesh = ren.add_mesh(tower_mb^.finish(), m_tower).mesh_id
    var trim_mesh = ren.add_mesh(trim_mb^.finish(), m_cyan).mesh_id

    # Floating Golden Orbital Halo Ring in the skyline
    var halo_mb = MeshBuilder()
    var halo_segs = 32
    var halo_r = Float32(115.0)
    var halo_c = Vec3(0.0, 220.0, -390.0)
    for hs in range(halo_segs):
        var a0 = Float32(hs) * (6.2831853 / Float32(halo_segs))
        var hx = halo_c.x + cos(a0) * halo_r
        var hy = halo_c.y + sin(a0) * halo_r * 0.55
        var hz = halo_c.z + sin(a0) * halo_r * 0.82
        halo_mb.add_beveled_box(Vec3(hx, hy, hz), Vec3(12.0, 3.2, 3.2), 0.4)
    halo_mb.add_ellipsoid(halo_c, Vec3(18.0, 18.0, 18.0), 12, 18)
    var halo_mesh = ren.add_mesh(halo_mb^.finish(), m_gold).mesh_id

    var jet_cyan_mesh = build_fighter_mesh(ren, m_cyan)
    var jet_orange_mesh = build_fighter_mesh(ren, m_orange)

    # Pre-warm 12-pilot deterministic light-wake flight simulation (2.4 s @ 60 Hz)
    var pilots = create_pilots()
    var sim_t = Float32(0.0)
    var total_wake_hits = 0
    for _ in range(144):
        sim_t += Float32(1.0 / 60.0)
        total_wake_hits += step_pilots(pilots, Float32(1.0 / 60.0), sim_t)

    # Dynamic chase camera behind FLINT-1 looking into the cyber skyline & rival wakes
    var p0_pos = pilots[0].pos
    var p0_fwd = pilots[0].forward()
    var p0_up = pilots[0].up_vec()
    var eye = p0_pos - p0_fwd * 22.0 + p0_up * 6.0
    var target = p0_pos + p0_fwd * 55.0

    ren.begin_frame(eye, target, fov_y_deg=62.0, near_z=0.5)
    var ident = trs(Vec3(0.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0))
    ren.draw_instance(floor_mesh, ident)
    ren.draw_instance(grid_mesh, ident)
    ren.draw_instance(tower_mesh, ident)
    ren.draw_instance(trim_mesh, ident)
    ren.draw_instance(halo_mesh, ident)

    # Draw all 12 fighter jets + submit their 3D banked OIT translucent light-wake ribbons
    var ribbon_tris = 0
    for i in range(len(pilots)):
        var mid = jet_cyan_mesh if (i % 2 == 0) else jet_orange_mesh
        ren.draw_instance(mid, trs(pilots[i].pos, pilots[i].orientation(), Vec3(1.0, 1.0, 1.0)))
        var tr_len = len(pilots[i].trail)
        for k in range(tr_len - 1):
            var a = pilots[i].trail[k]
            var b = pilots[i].trail[k + 1]
            var a_top = a.pos + a.up * a.half_h
            var a_bot = a.pos - a.up * a.half_h
            var b_top = b.pos + b.up * b.half_h
            var b_bot = b.pos - b.up * b.half_h
            var fade = Float32(k + 1) / Float32(tr_len)
            var alpha = Float32(0.18) + Float32(0.55) * fade
            ren.submit_translucent_triangle(
                TranslucentTriangleDesc(a_top, b_top, b_bot, pilots[i].color * 2.4, alpha, 1.0, UInt32(0))
            )
            ren.submit_translucent_triangle(
                TranslucentTriangleDesc(a_top, b_bot, a_bot, pilots[i].color * 2.4, alpha, 1.0, UInt32(0))
            )
            ribbon_tris += 2

    var ok = ren.render_frame(capture_readback=True)
    if not ok:
        ren.shutdown()
        raise Error("FlintAaaVulkanRenderer.render_frame failed")

    var pixels = ren.readback_pixels()
    var non_black = 0
    var luma_sum = Float64(0.0)
    for i in range(len(pixels)):
        var px = pixels[i]
        var r = Float64((px >> 16) & 0xFF) / 255.0
        var g = Float64((px >> 8) & 0xFF) / 255.0
        var b = Float64(px & 0xFF) / 255.0
        var y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        luma_sum += y
        if y > 0.02:
            non_black += 1
    var non_black_ratio = Float64(non_black) / Float64(max(1, len(pixels)))
    var mean_luma = luma_sum / Float64(max(1, len(pixels)))

    if out_png.byte_length() > 0:
        var saved = write_png(out_png, pixels, width, height)
        if not saved:
            ren.shutdown()
            raise Error("Failed to write PNG: " + out_png)

    ren.shutdown()
    print(
        "[Flint Neon Wake Native Vulkan] "
        + String(width) + "x" + String(height)
        + " pilots=" + String(len(pilots))
        + " ribbon_tris=" + String(ribbon_tris)
        + " wake_hits=" + String(total_wake_hits)
        + " non_black=" + String(Int(non_black_ratio * 100.0)) + "%"
        + " mean_luma=" + String(Int(mean_luma * 1000.0)) + "/1000"
    )
    if self_test:
        if non_black_ratio < 0.05 or ribbon_tris < 100:
            raise Error("Self-test failed: frame unexpectedly dark or empty ribbons")
        print("[PASS] Flint Neon Wake native Vulkan 1.3 self-test verified!")


def main() raises:
    var args = argv()
    var self_test = False
    var out_png = String("")
    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--self-test":
            self_test = True
        elif a == "--out" and i + 1 < len(args):
            out_png = String(args[i + 1])
            i += 1
        i += 1
    render_neon_wake_frame(out_png, self_test)
