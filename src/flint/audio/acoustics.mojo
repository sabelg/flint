"""Bvh8 Raycast Spatial Acoustics, Portal Diffraction & Sabine RT60 Probe (`flint.audio.acoustics`).

Provides geometry-driven 3D acoustic propagation over `Bvh8MeshCollider`:
  - `AcousticMaterial` & `AcousticMaterialTable` (frequency-dependent absorption & transmission loss)
  - Multi-hit direct `Bvh8.raycast` transmission loss (`occlusion_gain`, `occlusion_cutoff_hz`)
  - 4-ray orthogonal aperture portal fan distinguishing narrow pillar `obstruction_factor`
    from sealed-room `room_occlusion_factor`
  - 6-ray listener room-enclosure Sabine `RT60 = 0.161 * V / A` probe driving FDN reverb decay
"""
from std.collections import List
from std.math import sqrt, exp, log, abs, isfinite, max, min, acos, cos, sin
from flint.core.math import Vec3
from flint.core.rng import DetRng
from flint.physics.bvh import Bvh8MeshCollider

comptime MAT_STRUCTURAL_DEFAULT: UInt16 = 0
comptime MAT_CONCRETE: UInt16 = 1
comptime MAT_METAL: UInt16 = 2
comptime MAT_WOOD: UInt16 = 3
comptime MAT_GLASS: UInt16 = 4
comptime MAT_CARPET: UInt16 = 5
comptime MAT_ROCK: UInt16 = 6
comptime MAT_FOLIAGE: UInt16 = 7

comptime CLEAR_CUTOFF_HZ: Float32 = 20000.0


struct AcousticMaterial(Copyable, ImplicitlyCopyable, Movable):
    """Acoustic surface properties for 3-band raycast transmission loss and Sabine reverb."""
    var id: UInt16
    var absorption_low: Float32
    var absorption_mid: Float32
    var absorption_high: Float32
    var transmission_loss_db: Float32
    var scattering: Float32
    var transmission_loss_low_db: Float32
    var transmission_loss_mid_db: Float32
    var transmission_loss_high_db: Float32

    def __init__(out self):
        self.id = MAT_STRUCTURAL_DEFAULT
        self.absorption_low = 0.05
        self.absorption_mid = 0.08
        self.absorption_high = 0.12
        self.transmission_loss_db = 24.0
        self.scattering = 0.15
        self.transmission_loss_low_db = 16.0
        self.transmission_loss_mid_db = 24.0
        self.transmission_loss_high_db = 32.0

    def __init__(
        out self,
        id: UInt16,
        absorption_low: Float32,
        absorption_mid: Float32,
        absorption_high: Float32,
        transmission_loss_db: Float32,
        scattering: Float32,
        transmission_loss_low_db: Float32 = -1.0,
        transmission_loss_mid_db: Float32 = -1.0,
        transmission_loss_high_db: Float32 = -1.0,
    ):
        self.id = id
        self.absorption_low = absorption_low
        self.absorption_mid = absorption_mid
        self.absorption_high = absorption_high
        self.transmission_loss_db = transmission_loss_db
        self.scattering = scattering
        # Acoustic mass law: low frequencies transmit more easily, high frequencies attenuate more
        self.transmission_loss_low_db = (
            transmission_loss_low_db
            if transmission_loss_low_db >= Float32(0.0)
            else transmission_loss_db * Float32(0.65)
        )
        self.transmission_loss_mid_db = (
            transmission_loss_mid_db
            if transmission_loss_mid_db >= Float32(0.0)
            else transmission_loss_db
        )
        self.transmission_loss_high_db = (
            transmission_loss_high_db
            if transmission_loss_high_db >= Float32(0.0)
            else transmission_loss_db * Float32(1.35)
        )


struct AcousticMaterialTable(Copyable, Movable):
    """Lookup table mapping triangle `material_id` (`UInt16`) to `AcousticMaterial`."""
    var materials: List[AcousticMaterial]

    def __init__(out self):
        self.materials = List[AcousticMaterial]()
        # 0: Default structural wall (concrete plaster)
        self.materials.append(AcousticMaterial(MAT_STRUCTURAL_DEFAULT, 0.05, 0.08, 0.12, 24.0, 0.15, 16.0, 24.0, 32.0))
        # 1: Dense poured concrete
        self.materials.append(AcousticMaterial(MAT_CONCRETE, 0.03, 0.06, 0.09, 28.0, 0.12, 20.0, 28.0, 38.0))
        # 2: Steel / bulkhead hull
        self.materials.append(AcousticMaterial(MAT_METAL, 0.02, 0.04, 0.06, 32.0, 0.08, 22.0, 32.0, 42.0))
        # 3: Timber / interior wood panel
        self.materials.append(AcousticMaterial(MAT_WOOD, 0.12, 0.15, 0.18, 14.0, 0.22, 9.0, 14.0, 21.0))
        # 4: Architectural glass
        self.materials.append(AcousticMaterial(MAT_GLASS, 0.18, 0.08, 0.05, 10.0, 0.06, 6.0, 10.0, 17.0))
        # 5: Heavy acoustic carpet / fabric
        self.materials.append(AcousticMaterial(MAT_CARPET, 0.15, 0.52, 0.72, 9.0, 0.45, 3.0, 9.0, 18.0))
        # 6: Cavern / stone rockface
        self.materials.append(AcousticMaterial(MAT_ROCK, 0.04, 0.07, 0.11, 30.0, 0.55, 22.0, 30.0, 40.0))
        # 7: Foliage / hedge canopy
        self.materials.append(AcousticMaterial(MAT_FOLIAGE, 0.10, 0.38, 0.62, 5.0, 0.75, 1.5, 5.0, 12.0))

    def get(self, mat_id: UInt16) -> AcousticMaterial:
        var idx = Int(mat_id)
        if idx >= 0 and idx < len(self.materials):
            return self.materials[idx]
        return self.materials[0]

    def set_material(mut self, mat_id: UInt16, mat: AcousticMaterial):
        var idx = Int(mat_id)
        while len(self.materials) <= idx:
            self.materials.append(AcousticMaterial())
        self.materials[idx] = mat


@fieldwise_init
struct AcousticOcclusionResult(Copyable, ImplicitlyCopyable, Movable):
    """Result of direct + 4-ray aperture portal fan acoustic raycast with 3-band transmission loss."""
    var direct_blocked: Bool
    var wall_hits: Int
    var fan_open_rays: Int
    var portal_openness: Float32
    var obstruction_factor: Float32
    var room_occlusion_factor: Float32
    var transmission_loss_db: Float32
    var occlusion_gain: Float32
    var occlusion_cutoff_hz: Float32
    var virtual_source_pos: Vec3
    var bend_angle_rad: Float32
    var tl_low_db: Float32
    var tl_mid_db: Float32
    var tl_high_db: Float32
    var gain_low: Float32
    var gain_mid: Float32
    var gain_high: Float32

    def __init__(out self):
        self.direct_blocked = False
        self.wall_hits = 0
        self.fan_open_rays = 4
        self.portal_openness = 1.0
        self.obstruction_factor = 0.0
        self.room_occlusion_factor = 0.0
        self.transmission_loss_db = 0.0
        self.occlusion_gain = 1.0
        self.occlusion_cutoff_hz = CLEAR_CUTOFF_HZ
        self.virtual_source_pos = Vec3()
        self.bend_angle_rad = 0.0
        self.tl_low_db = 0.0
        self.tl_mid_db = 0.0
        self.tl_high_db = 0.0
        self.gain_low = 1.0
        self.gain_mid = 1.0
        self.gain_high = 1.0


@fieldwise_init
struct RoomProbeResult(Copyable, ImplicitlyCopyable, Movable):
    """Result of 6-ray listener enclosure probe and Sabine `RT60` solver."""
    var hit_count: Int
    var enclosure_factor: Float32
    var mean_distance_m: Float32
    var estimated_volume_m3: Float32
    var sabine_rt60_sec: Float32
    var fdn_feedback: Float32
    var wet_send: Float32

    def __init__(out self):
        self.hit_count = 0
        self.enclosure_factor = 0.0
        self.mean_distance_m = 30.0
        self.estimated_volume_m3 = 0.0
        self.sabine_rt60_sec = 0.18
        self.fdn_feedback = 0.45
        self.wet_send = 0.06


@always_inline
def _db_to_linear(db: Float32) -> Float32:
    # 10^(db / 20) = exp(db * ln(10) / 20)
    return exp(db * Float32(0.11512925465))


@always_inline
def _orthonormal_basis(n: Vec3) -> Tuple[Vec3, Vec3]:
    var helper = Vec3(0.0, 1.0, 0.0) if abs(n.y) < Float32(0.9) else Vec3(1.0, 0.0, 0.0)
    var u = n.cross(helper).normalized()
    var v = n.cross(u).normalized()
    return (u, v)


def evaluate_emitter_acoustics(
    bvh: Bvh8MeshCollider,
    materials: AcousticMaterialTable,
    listener_pos: Vec3,
    emitter_pos: Vec3,
    aperture_radius: Float32 = 1.15,
) -> AcousticOcclusionResult:
    """Evaluates direct `Bvh8` multi-surface transmission loss and a 4-ray orthogonal
    aperture fan around the line-of-sight midpoint to distinguish narrow pillar
    obstruction from sealed-room wall occlusion."""
    var res = AcousticOcclusionResult()
    res.virtual_source_pos = emitter_pos
    var delta = emitter_pos - listener_pos
    var dist = delta.length()
    if dist <= Float32(0.08) or len(bvh.nodes) == 0 or bvh.root_node < 0:
        return res^

    var inv_d = Float32(1.0) / dist
    var dir = delta * inv_d
    var eps = Float32(0.025)

    # 1. Step along direct line-of-sight up to 4 walls to accumulate transmission loss,
    #    deduplicating closed-mesh exit backfaces and duplicate faces within wall thickness (~0.08 m).
    var cur_orig = listener_pos + dir * eps
    var traveled = eps
    var remaining = dist - Float32(2.0) * eps
    var total_tl_db = Float32(0.0)
    var total_tl_lo = Float32(0.0)
    var total_tl_mid = Float32(0.0)
    var total_tl_hi = Float32(0.0)
    var hits = 0
    var last_wall_t = Float32(-1.0)
    var inside_closed_wall = False
    var wall_merge_m = Float32(0.08)

    for _ in range(12):
        if hits >= 4 or remaining <= Float32(0.02):
            break
        var hit = bvh.raycast(cur_orig, dir, remaining)
        if not hit.hit:
            break
        var hit_t = traveled + hit.t
        var is_backface = hit.normal.dot(dir) > Float32(0.0)
        var within_thickness = last_wall_t >= Float32(0.0) and (hit_t - last_wall_t) < wall_merge_m

        if inside_closed_wall and is_backface:
            # Exiting a closed-mesh wall whose entry front face was already counted
            inside_closed_wall = False
        elif within_thickness:
            # Coplanar / double-sided / thin-wall face closer than wall thickness (~0.08 m)
            if is_backface:
                inside_closed_wall = False
        else:
            hits += 1
            var mat = materials.get(hit.material_id)
            total_tl_db += mat.transmission_loss_db
            total_tl_lo += mat.transmission_loss_low_db
            total_tl_mid += mat.transmission_loss_mid_db
            total_tl_hi += mat.transmission_loss_high_db
            last_wall_t = hit_t
            inside_closed_wall = not is_backface

        var advance = hit.t + eps
        cur_orig = cur_orig + dir * advance
        traveled += advance
        remaining -= advance

    res.direct_blocked = hits > 0
    res.wall_hits = hits

    # 2. 4-ray aperture portal fan via midpoint lateral probes:
    #    listener -> mid_offset -> emitter tests diffraction paths around columns/doorframes.
    var basis = _orthonormal_basis(dir)
    var u = basis[0]
    var v = basis[1]
    var mid = (listener_pos + emitter_pos) * Float32(0.5)
    var rad = min(aperture_radius, dist * Float32(0.45))

    var offsets = Array[Vec3, 4](fill=Vec3())
    offsets[0] = u * rad
    offsets[1] = u * (-rad)
    offsets[2] = v * rad
    offsets[3] = v * (-rad)

    var open_fan = 0
    var wp_sum = Vec3()
    var wp_w_sum = Float32(0.0)
    var bend_sum = Float32(0.0)
    for k in range(4):
        var waypoint = mid + offsets[k]
        var seg1 = waypoint - listener_pos
        var len1 = seg1.length()
        var seg2 = emitter_pos - waypoint
        var len2 = seg2.length()
        if len1 <= eps * Float32(2.0) or len2 <= eps * Float32(2.0):
            open_fan += 1
            continue
        var d1 = seg1 * (Float32(1.0) / len1)
        var d2 = seg2 * (Float32(1.0) / len2)
        # Overlap across `waypoint` by `eps` so a wall lying directly on the midpoint plane cannot slip between segments
        var h1 = bvh.raycast(listener_pos + d1 * eps, d1, len1)
        if not h1.hit:
            var h2 = bvh.raycast(waypoint - d2 * eps, d2, len2)
            if not h2.hit:
                open_fan += 1
                var inv_path = Float32(1.0) / max(Float32(0.05), len1 + len2)
                wp_sum = wp_sum + waypoint * inv_path
                wp_w_sum += inv_path
                var cos_b = max(Float32(-1.0), min(Float32(1.0), d1.dot(d2)))
                bend_sum += acos(cos_b) * inv_path

    res.fan_open_rays = open_fan
    res.portal_openness = Float32(open_fan) * Float32(0.25)

    if not res.direct_blocked:
        # Direct line of sight is clear, though partial grazing near portals adds subtle HF shadow
        var grazing_block = Float32(1.0) - res.portal_openness
        res.obstruction_factor = grazing_block * Float32(0.35)
        res.room_occlusion_factor = 0.0
        res.transmission_loss_db = grazing_block * Float32(2.0)
        res.tl_low_db = grazing_block * Float32(0.5)
        res.tl_mid_db = grazing_block * Float32(2.0)
        res.tl_high_db = grazing_block * Float32(4.0)
        res.gain_low = _db_to_linear(-res.tl_low_db)
        res.gain_mid = _db_to_linear(-res.tl_mid_db)
        res.gain_high = _db_to_linear(-res.tl_high_db)
        res.occlusion_gain = _db_to_linear(-res.transmission_loss_db)
        res.occlusion_cutoff_hz = CLEAR_CUTOFF_HZ - grazing_block * Float32(3500.0)
        res.virtual_source_pos = emitter_pos
        res.bend_angle_rad = 0.0
        return res^

    if wp_w_sum > Float32(1.0e-6):
        res.virtual_source_pos = wp_sum * (Float32(1.0) / wp_w_sum)
        res.bend_angle_rad = bend_sum / wp_w_sum
    else:
        res.virtual_source_pos = emitter_pos
        res.bend_angle_rad = 0.0

    # Direct line of sight is blocked:
    # - High portal_openness (e.g. 3..4 fan rays open) => narrow pillar OBSTRUCTION (diffraction wraps around)
    # - Zero portal_openness (0 fan rays open) => sealed room OCCLUSION (full wall transmission loss)
    res.obstruction_factor = res.portal_openness
    res.room_occlusion_factor = Float32(1.0) - res.portal_openness

    # Effective 3-band dB loss: low freqs diffract around pillars readily, high freqs suffer full shadow/mass-law TL
    var diff_lo = min(total_tl_lo, Float32(3.5))
    var diff_mid = min(total_tl_mid, Float32(7.5))
    var diff_hi = min(total_tl_hi, Float32(12.5))
    res.tl_low_db = diff_lo * res.portal_openness + total_tl_lo * res.room_occlusion_factor
    res.tl_mid_db = diff_mid * res.portal_openness + total_tl_mid * res.room_occlusion_factor
    res.tl_high_db = diff_hi * res.portal_openness + total_tl_hi * res.room_occlusion_factor
    res.gain_low = max(Float32(0.01), _db_to_linear(-res.tl_low_db))
    res.gain_mid = max(Float32(0.01), _db_to_linear(-res.tl_mid_db))
    res.gain_high = max(Float32(0.005), _db_to_linear(-res.tl_high_db))

    var diffracted_db = min(total_tl_db, Float32(7.5))
    var eff_db = diffracted_db * res.portal_openness + total_tl_db * res.room_occlusion_factor
    res.transmission_loss_db = eff_db
    res.occlusion_gain = max(Float32(0.01), _db_to_linear(-eff_db))

    # Low-pass cutoff driven by 3-band high-frequency TL (20 kHz clear -> ~2.4 kHz behind pillar -> < 500 Hz behind concrete)
    var sealed_cutoff = max(Float32(220.0), CLEAR_CUTOFF_HZ * exp(-total_tl_hi * Float32(0.125)))
    var pillar_cutoff = Float32(2400.0)
    res.occlusion_cutoff_hz = pillar_cutoff * res.portal_openness + sealed_cutoff * res.room_occlusion_factor
    return res^


def probe_room_sabine_rt60(
    bvh: Bvh8MeshCollider,
    materials: AcousticMaterialTable,
    listener_pos: Vec3,
    max_probe_dist: Float32 = 50.0,
) -> RoomProbeResult:
    """Casts 6 cardinal rays `(±X, ±Y, ±Z)` from `listener_pos` to estimate enclosure
    volume `V`, material-weighted absorption `A`, and Sabine `RT60 = 0.161 * V / A`."""
    var out = RoomProbeResult()
    if (
        len(bvh.nodes) == 0
        or bvh.root_node < 0
        or not isfinite(listener_pos.x)
        or not isfinite(listener_pos.y)
        or not isfinite(listener_pos.z)
    ):
        return out^

    var safe_max_dist = (
        max(Float32(0.35), min(Float32(200.0), max_probe_dist))
        if isfinite(max_probe_dist)
        else Float32(50.0)
    )

    var dirs = Array[Vec3, 6](fill=Vec3())
    dirs[0] = Vec3(1.0, 0.0, 0.0)
    dirs[1] = Vec3(-1.0, 0.0, 0.0)
    dirs[2] = Vec3(0.0, 1.0, 0.0)
    dirs[3] = Vec3(0.0, -1.0, 0.0)
    dirs[4] = Vec3(0.0, 0.0, 1.0)
    dirs[5] = Vec3(0.0, 0.0, -1.0)

    var dists = Array[Float32, 6](fill=safe_max_dist)
    var alphas = Array[Float32, 6](fill=1.0)  # Open sky = 100% absorption (anechoic escape)
    var hit_flags = Array[Bool, 6](fill=False)
    var hits = 0
    var hit_dist_sum = Float64(0.0)

    for i in range(6):
        var h = bvh.raycast(listener_pos, dirs[i], safe_max_dist)
        if h.hit:
            hits += 1
            hit_flags[i] = True
            var d = max(Float32(0.35), min(safe_max_dist, h.t)) if isfinite(h.t) else safe_max_dist
            dists[i] = d
            hit_dist_sum += Float64(d)
            var mat = materials.get(h.material_id)
            var ab = mat.absorption_mid if isfinite(mat.absorption_mid) else Float32(0.5)
            alphas[i] = max(Float32(0.02), min(Float32(0.99), ab))

    out.hit_count = hits
    out.enclosure_factor = Float32(hits) / Float32(6.0)

    if hits == 0:
        out.mean_distance_m = min(safe_max_dist, Float32(30.0))
        return out^

    # Clamp open-space (missed) rays so anechoic sky/horizon escapes never inflate virtual
    # room volume into a false giant-cathedral Sabine RT60.
    var mean_hit_dist = Float32(hit_dist_sum / Float64(hits))
    var open_ray_clamp = min(
        safe_max_dist,
        max(Float32(1.5), min(Float32(8.0), mean_hit_dist * Float32(1.5))),
    )
    var dist_sum = Float64(0.0)
    for i in range(6):
        if not hit_flags[i]:
            dists[i] = open_ray_clamp
        dist_sum += Float64(dists[i])
    out.mean_distance_m = Float32(min(3.4e38, dist_sum / 6.0))

    var wx64 = max(1.0, Float64(dists[0]) + Float64(dists[1]))
    var wy64 = max(1.0, Float64(dists[2]) + Float64(dists[3]))
    var wz64 = max(1.0, Float64(dists[4]) + Float64(dists[5]))
    var vol64 = wx64 * wy64 * wz64
    out.estimated_volume_m3 = Float32(min(3.4e38, vol64)) if isfinite(vol64) else Float32(3.4e38)

    var area_yz64 = wy64 * wz64
    var area_xz64 = wx64 * wz64
    var area_xy64 = wx64 * wy64
    var total_absorption64 = (
        area_yz64 * (Float64(alphas[0]) + Float64(alphas[1]))
        + area_xz64 * (Float64(alphas[2]) + Float64(alphas[3]))
        + area_xy64 * (Float64(alphas[4]) + Float64(alphas[5]))
    )

    var rt60_64 = 0.161 * vol64 / max(0.1, total_absorption64)
    var rt60 = Float32(max(0.08, min(6.5, rt60_64))) if isfinite(rt60_64) else Float32(6.5)
    out.sabine_rt60_sec = rt60

    # Mean FDN delay line length in StereoReverbFDN is ~2074 frames @ 48 kHz = 0.0432 s:
    # g = 10^(-3 * tau_mean / RT60)
    var tau_mean = Float32(0.0432)
    var fb = exp(Float32(-6.907755) * tau_mean / out.sabine_rt60_sec)
    out.fdn_feedback = max(Float32(0.25), min(Float32(0.93), fb))
    out.wet_send = Float32(0.05) + out.enclosure_factor * Float32(0.28)
    return out^


# ---------------------------------------------------------------------------
# Dynamic Acoustic Portal Diffraction
# ---------------------------------------------------------------------------


struct AcousticPortal(Copyable, ImplicitlyCopyable, Movable):
    """Dynamic doorway, window, or corridor opening for UTD acoustic diffraction."""
    var center: Vec3
    var normal: Vec3
    var half_width: Float32
    var half_height: Float32
    var openness: Float32  # 0.0 = closed, 1.0 = fully open
    var room_a: Int  # Optional room ID on +normal side (-1 = unassigned / geometric LOS)
    var room_b: Int  # Optional room ID on -normal side (-1 = unassigned / geometric LOS)

    def __init__(
        out self,
        center: Vec3 = Vec3(),
        normal: Vec3 = Vec3(0.0, 0.0, 1.0),
        half_width: Float32 = 0.85,
        half_height: Float32 = 1.15,
        openness: Float32 = 1.0,
        room_a: Int = -1,
        room_b: Int = -1,
    ):
        self.center = center
        self.normal = normal.normalized() if normal.length_squared() > Float32(1.0e-8) else Vec3(0.0, 0.0, 1.0)
        self.half_width = max(Float32(0.05), half_width)
        self.half_height = max(Float32(0.05), half_height)
        self.openness = max(Float32(0.0), min(Float32(1.0), openness if isfinite(openness) else Float32(1.0)))
        self.room_a = room_a
        self.room_b = room_b

    @always_inline
    def shares_room(self, other: AcousticPortal) -> Bool:
        """True if room IDs are unassigned or both portals share at least one room."""
        if (self.room_a < 0 and self.room_b < 0) or (other.room_a < 0 and other.room_b < 0):
            return True
        if self.room_a >= 0 and (self.room_a == other.room_a or self.room_a == other.room_b):
            return True
        if self.room_b >= 0 and (self.room_b == other.room_a or self.room_b == other.room_b):
            return True
        return False

    def closest_point_in_opening(self, target: Vec3) -> Vec3:
        var basis = _orthonormal_basis(self.normal)
        var u = basis[0]
        var v = basis[1]
        var rel = target - self.center
        var du = max(-self.half_width * self.openness, min(self.half_width * self.openness, rel.dot(u)))
        var dv = max(-self.half_height * self.openness, min(self.half_height * self.openness, rel.dot(v)))
        return self.center + u * du + v * dv

    def shortest_path_point(self, a: Vec3, b: Vec3) -> Vec3:
        """Finds the point `wp` inside this portal's open rectangle minimizing `|a - wp| + |wp - b|`
        via exact Fermat plane-intersection clamping plus 2-step convex refinement."""
        var d_a = (a - self.center).dot(self.normal)
        var d_b = (b - self.center).dot(self.normal)
        var b_eff = b
        if d_a * d_b > Float32(0.0):
            # Both on the same side of the portal plane: reflect `b` across plane for Fermat optimum
            b_eff = b - self.normal * (Float32(2.0) * d_b)
        var denom = abs(d_a) + abs(d_b)
        var plane_pt = (a + b) * Float32(0.5)
        if denom > Float32(1.0e-5):
            var t = abs(d_a) / denom
            plane_pt = a + (b_eff - a) * t
        var basis = _orthonormal_basis(self.normal)
        var u = basis[0]
        var v = basis[1]
        var hw = self.half_width * self.openness
        var hh = self.half_height * self.openness
        var rel = plane_pt - self.center
        var du = max(-hw, min(hw, rel.dot(u)))
        var dv = max(-hh, min(hh, rel.dot(v)))
        # 2-step projected Gauss-Newton refinement along portal axes for exact clamped minimum
        for _ in range(2):
            var wp = self.center + u * du + v * dv
            var va = wp - a
            var vb = wp - b
            var la = max(Float32(1.0e-4), va.length())
            var lb = max(Float32(1.0e-4), vb.length())
            var g = va * (Float32(1.0) / la) + vb * (Float32(1.0) / lb)
            var h_diag = Float32(1.0) / la + Float32(1.0) / lb
            if h_diag > Float32(1.0e-4):
                du = max(-hw, min(hw, du - g.dot(u) / h_diag))
                dv = max(-hh, min(hh, dv - g.dot(v) / h_diag))
        return self.center + u * du + v * dv


@fieldwise_init
struct PortalDiffractionResult(Copyable, ImplicitlyCopyable, Movable):
    """Acoustic diffraction path, virtual arrival direction, attenuation, 3-band gains, and HF cutoff through portals."""
    var direct_blocked: Bool
    var portal_index: Int
    var virtual_source_pos: Vec3
    var direct_dist: Float32
    var diffracted_path_dist: Float32
    var bend_angle_rad: Float32
    var attenuation_db: Float32
    var diffraction_gain: Float32
    var diffraction_cutoff_hz: Float32
    var gain_low: Float32
    var gain_mid: Float32
    var gain_high: Float32
    var hop_count: Int

    def __init__(out self):
        self.direct_blocked = False
        self.portal_index = -1
        self.virtual_source_pos = Vec3()
        self.direct_dist = 0.0
        self.diffracted_path_dist = 0.0
        self.bend_angle_rad = 0.0
        self.attenuation_db = 0.0
        self.diffraction_gain = 1.0
        self.diffraction_cutoff_hz = CLEAR_CUTOFF_HZ
        self.gain_low = 1.0
        self.gain_mid = 1.0
        self.gain_high = 1.0
        self.hop_count = 0


def _bvh_segment_clear(bvh: Bvh8MeshCollider, has_bvh: Bool, a: Vec3, b: Vec3, eps: Float32) -> Bool:
    if not has_bvh:
        return True
    var s = b - a
    var d = s.length()
    if d <= eps * Float32(2.0):
        return True
    var u = s * (Float32(1.0) / d)
    return not bvh.raycast(a + u * eps, u, max(Float32(0.01), d - Float32(2.0) * eps)).hit


struct AcousticPortalGraph(Copyable, Movable):
    """Precomputed room-portal connectivity graph for multi-room (>2 hop) Dijkstra diffraction."""
    var portals: List[AcousticPortal]
    var adj: List[List[Int]]
    var edge_dist: List[List[Float32]]

    def __init__(out self):
        self.portals = List[AcousticPortal]()
        self.adj = List[List[Int]]()
        self.edge_dist = List[List[Float32]]()

    def build(mut self, bvh: Bvh8MeshCollider, portals: List[AcousticPortal]):
        """Builds the room-portal visibility adjacency graph for an arbitrary number of portals."""
        self.portals = portals.copy()
        self.adj.clear()
        self.edge_dist.clear()
        var n = len(self.portals)
        for _ in range(n):
            self.adj.append(List[Int]())
            self.edge_dist.append(List[Float32]())
        var has_bvh = len(bvh.nodes) > 0 and bvh.root_node >= 0
        var eps = Float32(0.025)
        for i in range(n):
            var pi = self.portals[i]
            if pi.openness <= Float32(0.01):
                continue
            for j in range(i + 1, n):
                var pj = self.portals[j]
                if pj.openness <= Float32(0.01):
                    continue
                if not pi.shares_room(pj):
                    continue
                var wi = pi.closest_point_in_opening(pj.center)
                var wj = pj.closest_point_in_opening(wi)
                wi = pi.closest_point_in_opening(wj)
                var d = (wj - wi).length()
                if d <= eps * Float32(2.0):
                    continue
                if not _bvh_segment_clear(bvh, has_bvh, wi, wj, eps):
                    continue
                self.adj[i].append(j)
                self.edge_dist[i].append(d)
                self.adj[j].append(i)
                self.edge_dist[j].append(d)

    def evaluate(
        self,
        bvh: Bvh8MeshCollider,
        materials: AcousticMaterialTable,
        listener_pos: Vec3,
        emitter_pos: Vec3,
        max_hops: Int = 8,
    ) -> PortalDiffractionResult:
        """Runs Dijkstra over the prebuilt room-portal connectivity graph supporting arbitrary >2-hop chains."""
        return _evaluate_portal_diffraction_graph(
            bvh, materials, self.portals, self.adj, True, listener_pos, emitter_pos, max_hops
        )


def _score_portal_chain(
    bvh: Bvh8MeshCollider,
    has_bvh: Bool,
    portals: List[AcousticPortal],
    chain: List[Int],
    listener_pos: Vec3,
    emitter_pos: Vec3,
    direct_d: Float32,
    eps: Float32,
    mut best_db: Float32,
    mut res: PortalDiffractionResult,
):
    """Refines Fermat waypoints along a multi-hop portal chain, verifies BVH clearance, and updates `res`."""
    var m = len(chain)
    if m == 0:
        return
    var wps = List[Vec3](capacity=m)
    for k in range(m):
        wps.append(portals[chain[k]].center)
    # 2-pass Gauss-Seidel Fermat shortest-path refinement along the chain
    for _ in range(2):
        for k in range(m):
            var prev_pt = listener_pos if k == 0 else wps[k - 1]
            var next_pt = emitter_pos if k == m - 1 else wps[k + 1]
            wps[k] = portals[chain[k]].shortest_path_point(prev_pt, next_pt)

    # Verify clearance & accumulate exact length, UTD bend angles, and closure loss
    var path_d = Float32(0.0)
    var total_bend = Float32(0.0)
    var closure_db = Float32(0.0)
    var min_open = Float32(1.0)
    var prev_pt = listener_pos
    var prev_dir = Vec3()
    var has_prev_dir = False

    for k in range(m + 1):
        var cur_pt = wps[k] if k < m else emitter_pos
        var seg = cur_pt - prev_pt
        var seg_d = seg.length()
        if seg_d <= eps * Float32(2.0):
            return
        if not _bvh_segment_clear(bvh, has_bvh, prev_pt, cur_pt, eps):
            return
        var u = seg * (Float32(1.0) / seg_d)
        if has_prev_dir:
            var cos_b = max(Float32(-1.0), min(Float32(1.0), prev_dir.dot(u)))
            total_bend += acos(cos_b)
        prev_dir = u
        has_prev_dir = True
        path_d += seg_d
        prev_pt = cur_pt
        if k < m:
            var op = portals[chain[k]].openness
            min_open = min(min_open, op)
            var weight = Float32(18.0) if m == 1 else Float32(16.0)
            closure_db += (Float32(1.0) - op) * weight

    var excess_ratio = max(Float32(0.0), (path_d - direct_d) / max(Float32(0.25), direct_d))
    var path_cap = Float32(14.0) if m == 1 else Float32(18.0) + Float32(max(0, m - 2)) * Float32(3.0)
    var total_db = total_bend * Float32(3.8) + min(path_cap, excess_ratio * Float32(8.0)) + closure_db
    if total_db < best_db:
        best_db = total_db
        res.portal_index = chain[0]
        res.virtual_source_pos = wps[0]
        res.diffracted_path_dist = path_d
        res.bend_angle_rad = total_bend
        res.attenuation_db = total_db
        res.diffraction_gain = max(Float32(0.01), _db_to_linear(-total_db))
        res.gain_low = max(Float32(0.01), _db_to_linear(-total_db * Float32(0.55)))
        res.gain_mid = res.diffraction_gain
        res.gain_high = max(Float32(0.005), _db_to_linear(-total_db * Float32(1.45)))
        var min_cut = Float32(380.0) if m == 1 else Float32(320.0)
        res.diffraction_cutoff_hz = max(
            min_cut,
            CLEAR_CUTOFF_HZ * exp(-total_bend * Float32(0.85) - (Float32(1.0) - min_open) * Float32(1.8)),
        )
        res.hop_count = m


def _evaluate_portal_diffraction_graph(
    bvh: Bvh8MeshCollider,
    materials: AcousticMaterialTable,
    portals: List[AcousticPortal],
    precomputed_adj: List[List[Int]],
    use_precomputed_adj: Bool,
    listener_pos: Vec3,
    emitter_pos: Vec3,
    max_hops: Int = 8,
) -> PortalDiffractionResult:
    var res = PortalDiffractionResult()
    res.virtual_source_pos = emitter_pos
    var delta = emitter_pos - listener_pos
    var direct_d = delta.length()
    res.direct_dist = direct_d
    res.diffracted_path_dist = direct_d
    if direct_d <= Float32(0.08):
        return res

    var direct_dir = delta * (Float32(1.0) / direct_d)
    var eps = Float32(0.025)
    var has_bvh = len(bvh.nodes) > 0 and bvh.root_node >= 0
    var direct_hit = has_bvh and bvh.raycast(listener_pos + direct_dir * eps, direct_dir, max(Float32(0.01), direct_d - Float32(2.0) * eps)).hit
    res.direct_blocked = direct_hit
    if not direct_hit:
        return res

    # Baseline sealed-wall direct transmission fallback
    var occ = evaluate_emitter_acoustics(bvh, materials, listener_pos, emitter_pos)
    var best_db = occ.transmission_loss_db
    res.attenuation_db = best_db
    res.diffraction_gain = occ.occlusion_gain
    res.diffraction_cutoff_hz = occ.occlusion_cutoff_hz
    res.gain_low = occ.gain_low
    res.gain_mid = occ.gain_mid
    res.gain_high = occ.gain_high
    res.virtual_source_pos = occ.virtual_source_pos
    res.bend_angle_rad = occ.bend_angle_rad

    var n_portals = len(portals)
    if n_portals == 0:
        return res

    # 1. Exact single-hop shortest-path portal diffraction across all open portals
    var single_chain = List[Int](capacity=1)
    single_chain.append(0)
    for i in range(n_portals):
        if portals[i].openness <= Float32(0.01):
            continue
        single_chain[0] = i
        _score_portal_chain(
            bvh, has_bvh, portals, single_chain, listener_pos, emitter_pos, direct_d, eps, best_db, res
        )

    # 2. Multi-room (>2 hop) Dijkstra connectivity graph propagation (no 16-portal cap)
    var hop_limit = max(1, max_hops)
    if n_portals < 2 or hop_limit < 2:
        return res

    var inf_cost = Float32(1.0e30)
    var dist_cost = List[Float32](length=n_portals, fill=inf_cost)
    var parent = List[Int](length=n_portals, fill=-1)
    var hops = List[Int](length=n_portals, fill=0)
    var visited = List[Bool](length=n_portals, fill=False)
    var anchor_pt = List[Vec3](capacity=n_portals)
    var goal_clear = List[Bool](length=n_portals, fill=False)

    for i in range(n_portals):
        ref p = portals[i]
        anchor_pt.append(p.center)
        if p.openness <= Float32(0.01):
            continue
        # Seed portals directly visible from listener_pos
        var wl = p.closest_point_in_opening(listener_pos)
        var dl = (wl - listener_pos).length()
        if dl > eps * Float32(2.0) and _bvh_segment_clear(bvh, has_bvh, listener_pos, wl, eps):
            var closure_pen = (Float32(1.0) - p.openness) * Float32(6.0)
            dist_cost[i] = dl + closure_pen
            hops[i] = 1
            anchor_pt[i] = wl
        # Pre-check direct visibility from portal to emitter_pos
        var we = p.closest_point_in_opening(emitter_pos)
        var de = (emitter_pos - we).length()
        if de > eps * Float32(2.0) and _bvh_segment_clear(bvh, has_bvh, we, emitter_pos, eps):
            goal_clear[i] = True

    for _ in range(n_portals):
        var u = -1
        var best_u = inf_cost
        for i in range(n_portals):
            if not visited[i] and dist_cost[i] < best_u:
                best_u = dist_cost[i]
                u = i
        if u < 0:
            break
        visited[u] = True

        # If this portal reaches the emitter in >= 2 hops, reconstruct & score the exact refined chain
        if goal_clear[u] and hops[u] >= 2:
            var rev = List[Int](capacity=hops[u])
            var cur = u
            var guard = 0
            while cur >= 0 and guard <= hop_limit:
                rev.append(cur)
                cur = parent[cur]
                guard += 1
            var chain = List[Int](capacity=len(rev))
            for k in range(len(rev) - 1, -1, -1):
                chain.append(rev[k])
            _score_portal_chain(
                bvh, has_bvh, portals, chain, listener_pos, emitter_pos, direct_d, eps, best_db, res
            )

        if hops[u] >= hop_limit:
            continue

        ref pu = portals[u]
        if use_precomputed_adj and u < len(precomputed_adj):
            ref nbrs = precomputed_adj[u]
            for ni in range(len(nbrs)):
                var v = nbrs[ni]
                if v < 0 or v >= n_portals or visited[v] or portals[v].openness <= Float32(0.01):
                    continue
                ref pv = portals[v]
                var wv = pv.closest_point_in_opening(anchor_pt[u])
                var seg_d = (wv - anchor_pt[u]).length()
                if seg_d <= eps * Float32(2.0):
                    continue
                var cand = dist_cost[u] + seg_d + (Float32(1.0) - pv.openness) * Float32(6.0)
                if cand < dist_cost[v]:
                    dist_cost[v] = cand
                    parent[v] = u
                    hops[v] = hops[u] + 1
                    anchor_pt[v] = wv
        else:
            for v in range(n_portals):
                if v == u or visited[v] or portals[v].openness <= Float32(0.01):
                    continue
                ref pv = portals[v]
                if not pu.shares_room(pv):
                    continue
                var wu = pu.closest_point_in_opening(pv.center)
                var wv = pv.closest_point_in_opening(wu)
                wu = pu.closest_point_in_opening(wv)
                var seg_d = (wv - wu).length()
                if seg_d <= eps * Float32(2.0):
                    continue
                var cand = dist_cost[u] + seg_d + (Float32(1.0) - pv.openness) * Float32(6.0)
                if cand >= dist_cost[v]:
                    continue
                if not _bvh_segment_clear(bvh, has_bvh, wu, wv, eps):
                    continue
                dist_cost[v] = cand
                parent[v] = u
                hops[v] = hops[u] + 1
                anchor_pt[v] = wv

    return res


def evaluate_portal_diffraction(
    bvh: Bvh8MeshCollider,
    materials: AcousticMaterialTable,
    portals: List[AcousticPortal],
    listener_pos: Vec3,
    emitter_pos: Vec3,
    max_hops: Int = 8,
) -> PortalDiffractionResult:
    """Computes lowest-loss diffracted acoustic path (1-hop and multi-room >2-hop Dijkstra chaining)
    through dynamic `AcousticPortal`s when direct line-of-sight is blocked, shifting `virtual_source_pos`
    to the first open portal along the shortest path and computing UTD bend-angle + excess-path loss."""
    var empty_adj = List[List[Int]]()
    return _evaluate_portal_diffraction_graph(
        bvh, materials, portals, empty_adj, False, listener_pos, emitter_pos, max_hops
    )


# ---------------------------------------------------------------------------
# Multi-Band (Low/Mid/High) + Scattering Multi-Bounce BVH8 Acoustic Raytracer
# ---------------------------------------------------------------------------

comptime SPEED_OF_SOUND_MPS: Float32 = 343.0
comptime VOICE_ER_RING_LEN: Int = 8192  # Covers full 0.16 s early-reflection trace window @ 48 kHz (7680 samples)
comptime VOICE_ER_MAX_DELAY_SEC: Float32 = 0.16
comptime _ACOUSTIC_PI: Float32 = 3.14159265358979323846
comptime _ACOUSTIC_TAU: Float32 = 6.28318530717958647692
comptime _ACOUSTIC_GOLDEN_ANGLE: Float32 = 2.39996322972865332


@fieldwise_init
struct AcousticEarlyReflection(Copyable, ImplicitlyCopyable, Movable):
    """Geometry-coupled directional early reflection tap from multi-bounce BVH8 raytracing."""
    var delay_sec: Float32
    var direction: Vec3       # Unit direction from listener toward arrival reflection point
    var gain_low: Float32
    var gain_mid: Float32
    var gain_high: Float32
    var bounce_count: Int
    var scattering: Float32

    def __init__(out self):
        self.delay_sec = 0.0
        self.direction = Vec3(0.0, 0.0, -1.0)
        self.gain_low = 0.0
        self.gain_mid = 0.0
        self.gain_high = 0.0
        self.bounce_count = 1
        self.scattering = 0.15


struct MultiBandRoomAcoustics(Copyable, Movable):
    """3-band (low/mid/high) Eyring-Sabine reverb + directional early reflections from BVH8 rays."""
    var total_rays: Int
    var hit_rays: Int
    var total_bounces: Int
    var enclosure_factor: Float32
    var mean_free_path_m: Float32
    var estimated_volume_m3: Float32
    var estimated_surface_area_m2: Float32
    var mean_absorption_low: Float32
    var mean_absorption_mid: Float32
    var mean_absorption_high: Float32
    var mean_scattering: Float32
    var rt60_low: Float32
    var rt60_mid: Float32
    var rt60_high: Float32
    var fdn_feedback_low: Float32
    var fdn_feedback_mid: Float32
    var fdn_feedback_high: Float32
    var wet_send: Float32
    var early_reflections: List[AcousticEarlyReflection]

    def __init__(out self):
        self.total_rays = 0
        self.hit_rays = 0
        self.total_bounces = 0
        self.enclosure_factor = 0.0
        self.mean_free_path_m = 30.0
        self.estimated_volume_m3 = 0.0
        self.estimated_surface_area_m2 = 0.0
        self.mean_absorption_low = 1.0
        self.mean_absorption_mid = 1.0
        self.mean_absorption_high = 1.0
        self.mean_scattering = 0.2
        self.rt60_low = 0.18
        self.rt60_mid = 0.18
        self.rt60_high = 0.16
        self.fdn_feedback_low = 0.45
        self.fdn_feedback_mid = 0.45
        self.fdn_feedback_high = 0.40
        self.wet_send = 0.06
        self.early_reflections = List[AcousticEarlyReflection]()

    def to_room_probe_result(self) -> RoomProbeResult:
        """Projects 3-band room acoustics onto a backwards-compatible `RoomProbeResult`."""
        var out = RoomProbeResult()
        out.hit_count = min(6, Int(self.enclosure_factor * Float32(6.0) + Float32(0.5)))
        out.enclosure_factor = self.enclosure_factor
        out.mean_distance_m = self.mean_free_path_m * Float32(0.5)
        out.estimated_volume_m3 = self.estimated_volume_m3
        out.sabine_rt60_sec = self.rt60_mid
        out.fdn_feedback = self.fdn_feedback_mid
        out.wet_send = self.wet_send
        return out^


@always_inline
def _fibonacci_sphere_dir(i: Int, n: Int) -> Vec3:
    var y = Float32(1.0) - (Float32(i) + Float32(0.5)) * (Float32(2.0) / Float32(max(1, n)))
    var r = sqrt(max(Float32(0.0), Float32(1.0) - y * y))
    var phi = Float32(i) * _ACOUSTIC_GOLDEN_ANGLE
    return Vec3(cos(phi) * r, y, sin(phi) * r)


@always_inline
def _cosine_hemisphere_dir(normal: Vec3, u1: Float32, u2: Float32) -> Vec3:
    var r = sqrt(max(Float32(0.0), min(Float32(1.0), u1)))
    var phi = _ACOUSTIC_TAU * u2
    var basis = _orthonormal_basis(normal)
    var u = basis[0]
    var v = basis[1]
    var z = sqrt(max(Float32(0.0), Float32(1.0) - r * r))
    return (u * (r * cos(phi)) + v * (r * sin(phi)) + normal * z).normalized()


@always_inline
def _eyring_rt60(mfp: Float32, alpha: Float32, enclosure: Float32) -> Float32:
    """Eyring-Sabine RT60 from mean free path `MFP = 4V / S` and band absorption `alpha`:
    `RT60 = 0.161 * V / (-S * ln(1 - alpha)) = 0.04025 * MFP / (-ln(1 - alpha))`."""
    var a_eff = max(Float32(0.015), min(Float32(0.995), alpha * enclosure + Float32(1.0) - enclosure))
    var denom = max(Float32(0.015), -log(Float32(1.0) - a_eff))
    var rt = Float32(0.04025) * mfp / denom
    if not isfinite(rt):
        return Float32(0.18)
    return max(Float32(0.08), min(Float32(6.5), rt))


def _sort_early_reflections_by_delay(mut refs: List[AcousticEarlyReflection]):
    var n = len(refs)
    for i in range(1, n):
        var key = refs[i]
        var j = i - 1
        while j >= 0 and refs[j].delay_sec > key.delay_sec:
            refs[j + 1] = refs[j]
            j -= 1
        refs[j + 1] = key


def trace_multiband_room_acoustics(
    bvh: Bvh8MeshCollider,
    materials: AcousticMaterialTable,
    listener_pos: Vec3,
    source_pos: Vec3 = Vec3(),
    num_rays: Int = 24,
    max_bounces: Int = 3,
    max_ray_dist: Float32 = 60.0,
    seed: Int = 1337,
    has_source: Bool = False,
) -> MultiBandRoomAcoustics:
    """Traces multi-bounce stochastic + specular/scattered rays over `Bvh8MeshCollider` using all
    3 frequency bands (`absorption_low`, `absorption_mid`, `absorption_high`) and `scattering`
    from `AcousticMaterial`. Produces per-band Eyring-Sabine RT60 and geometry-coupled
    directional early reflections (for FOA/HOA or NUPOLA IR synthesis)."""
    var out = MultiBandRoomAcoustics()
    var rays = max(6, min(128, num_rays))
    var bounces = max(1, min(6, max_bounces))
    out.total_rays = rays
    if (
        len(bvh.nodes) == 0
        or bvh.root_node < 0
        or not isfinite(listener_pos.x)
        or not isfinite(listener_pos.y)
        or not isfinite(listener_pos.z)
    ):
        return out^

    var safe_max = max(Float32(0.5), min(Float32(200.0), max_ray_dist)) if isfinite(max_ray_dist) else Float32(60.0)
    var src = source_pos if has_source else listener_pos
    var eps = Float32(0.025)
    var rng = DetRng(UInt64(seed if seed != 0 else 1337))

    var primary_hits = 0
    var bounce_hits = 0
    var seg_len_sum = Float64(0.0)
    var seg_len_count = 0
    var r3_sum = Float64(0.0)
    var r2_sum = Float64(0.0)
    var abs_lo_sum = Float64(0.0)
    var abs_mid_sum = Float64(0.0)
    var abs_hi_sum = Float64(0.0)
    var scat_sum = Float64(0.0)
    var weight_sum = Float64(0.0)

    # First-order reflections and multi-bounce taps collected up to 160 ms
    var max_early_refs = 24

    for ri in range(rays):
        var ray_dir = _fibonacci_sphere_dir(ri, rays)
        var orig = listener_pos + ray_dir * eps
        var e_lo = Float32(1.0)
        var e_mid = Float32(1.0)
        var e_hi = Float32(1.0)
        var path_dist = Float32(0.0)
        var arrival_dir = ray_dir

        for b in range(bounces):
            var hit = bvh.raycast(orig, ray_dir, safe_max)
            if not hit.hit or not isfinite(hit.t):
                # Escaped to open sky/outdoors: add anechoic escape absorption weight
                var escape_w = Float64(0.65) if b == 0 else Float64(0.25)
                abs_lo_sum += escape_w
                abs_mid_sum += escape_w
                abs_hi_sum += escape_w
                weight_sum += escape_w
                break

            var d = max(Float32(0.15), min(safe_max, hit.t))
            path_dist += d
            if b == 0:
                primary_hits += 1
                r3_sum += Float64(d) * Float64(d) * Float64(d)
                r2_sum += Float64(d) * Float64(d)
            bounce_hits += 1
            seg_len_sum += Float64(d)
            seg_len_count += 1

            var mat = materials.get(hit.material_id)
            var a_lo = max(Float32(0.01), min(Float32(0.99), mat.absorption_low if isfinite(mat.absorption_low) else Float32(0.1)))
            var a_mid = max(Float32(0.01), min(Float32(0.99), mat.absorption_mid if isfinite(mat.absorption_mid) else Float32(0.12)))
            var a_hi = max(Float32(0.01), min(Float32(0.99), mat.absorption_high if isfinite(mat.absorption_high) else Float32(0.18)))
            var scat = max(Float32(0.0), min(Float32(1.0), mat.scattering if isfinite(mat.scattering) else Float32(0.2)))

            # Surface energy reflectance per band
            var refl_lo = sqrt(max(Float32(0.005), Float32(1.0) - a_lo))
            var refl_mid = sqrt(max(Float32(0.005), Float32(1.0) - a_mid))
            var refl_hi = sqrt(max(Float32(0.005), Float32(1.0) - a_hi))
            e_lo *= refl_lo
            e_mid *= refl_mid
            e_hi *= refl_hi

            var bw = Float64(1.0) / Float64(b + 1)
            abs_lo_sum += Float64(a_lo) * bw
            abs_mid_sum += Float64(a_mid) * bw
            abs_hi_sum += Float64(a_hi) * bw
            scat_sum += Float64(scat) * bw
            weight_sum += bw

            # Compute outward normal facing incoming ray
            var nrm = hit.normal
            if nrm.dot(ray_dir) > Float32(0.0):
                nrm = nrm * Float32(-1.0)
            var hit_pt = orig + ray_dir * d

            # Record geometry-coupled early reflection if visible to source (or self-echo when source == listener)
            if len(out.early_reflections) < max_early_refs:
                var to_src = src - hit_pt
                var d_src = to_src.length()
                var total_d = path_dist + d_src
                var delay_s = total_d / SPEED_OF_SOUND_MPS
                if delay_s >= Float32(0.0015) and delay_s <= Float32(0.16):
                    var src_visible = True
                    if d_src > Float32(0.1):
                        src_visible = _bvh_segment_clear(bvh, True, hit_pt + nrm * eps, src, eps)
                    if src_visible:
                        # Distance attenuation + air absorption (~high frequencies attenuate slightly more)
                        var dist_att = Float32(1.0) / max(Float32(1.0), total_d * Float32(0.65))
                        var air_hi = exp(-total_d * Float32(0.008))
                        var tap = AcousticEarlyReflection(
                            delay_s,
                            arrival_dir,
                            e_lo * dist_att,
                            e_mid * dist_att,
                            e_hi * dist_att * air_hi,
                            b + 1,
                            scat,
                        )
                        out.early_reflections.append(tap)

            # Next bounce direction: blend specular reflection with cosine-hemisphere scattering
            var spec = (ray_dir - nrm * (Float32(2.0) * ray_dir.dot(nrm))).normalized()
            var diff = _cosine_hemisphere_dir(nrm, rng.next_f32(), rng.next_f32())
            var next_dir = spec * (Float32(1.0) - scat) + diff * scat
            var nl2 = next_dir.length_squared()
            ray_dir = next_dir * (Float32(1.0) / sqrt(nl2)) if nl2 > Float32(1.0e-8) else spec
            if ray_dir.dot(nrm) < Float32(0.05):
                ray_dir = (ray_dir + nrm * Float32(0.2)).normalized()
            orig = hit_pt + nrm * eps

    out.hit_rays = primary_hits
    out.total_bounces = bounce_hits
    out.enclosure_factor = Float32(primary_hits) / Float32(rays)

    if primary_hits == 0 or seg_len_count == 0 or weight_sum <= 1.0e-6:
        return out^

    # Mean free path across all hit ray segments: for convex/closed rooms MFP = 4V/S
    # Note: first ray from interior point has average distance ~0.5 * MFP; bounce segments are ~1.0 * MFP
    var mfp = Float32(seg_len_sum / Float64(seg_len_count))
    if bounces == 1:
        mfp *= Float32(1.5)
    out.mean_free_path_m = max(Float32(0.5), min(Float32(120.0), mfp))

    # Spherical Monte Carlo estimators from primary rays:
    # V ≈ (4*pi/3) * mean(r^3), S ≈ 4*pi * mean(r^2)
    var inv_h = Float64(1.0) / Float64(primary_hits)
    var vol64 = (4.0 * Float64(_ACOUSTIC_PI) / 3.0) * (r3_sum * inv_h) * Float64(out.enclosure_factor)
    var area64 = (4.0 * Float64(_ACOUSTIC_PI)) * (r2_sum * inv_h) * Float64(out.enclosure_factor)
    out.estimated_volume_m3 = Float32(max(1.0, min(1.0e7, vol64)))
    out.estimated_surface_area_m2 = Float32(max(1.0, min(1.0e6, area64)))

    out.mean_absorption_low = Float32(max(0.01, min(0.99, abs_lo_sum / weight_sum)))
    out.mean_absorption_mid = Float32(max(0.01, min(0.99, abs_mid_sum / weight_sum)))
    out.mean_absorption_high = Float32(max(0.01, min(0.99, abs_hi_sum / weight_sum)))
    out.mean_scattering = Float32(max(0.0, min(1.0, scat_sum / max(1.0, Float64(bounce_hits)))))

    out.rt60_low = _eyring_rt60(out.mean_free_path_m, out.mean_absorption_low, out.enclosure_factor)
    out.rt60_mid = _eyring_rt60(out.mean_free_path_m, out.mean_absorption_mid, out.enclosure_factor)
    out.rt60_high = _eyring_rt60(out.mean_free_path_m, out.mean_absorption_high, out.enclosure_factor)

    var tau_mean = Float32(0.0432)
    out.fdn_feedback_low = max(Float32(0.22), min(Float32(0.95), exp(Float32(-6.907755) * tau_mean / out.rt60_low)))
    out.fdn_feedback_mid = max(Float32(0.22), min(Float32(0.95), exp(Float32(-6.907755) * tau_mean / out.rt60_mid)))
    out.fdn_feedback_high = max(Float32(0.20), min(Float32(0.94), exp(Float32(-6.907755) * tau_mean / out.rt60_high)))
    out.wet_send = Float32(0.05) + out.enclosure_factor * (Float32(0.22) + out.mean_scattering * Float32(0.10))

    _sort_early_reflections_by_delay(out.early_reflections)
    return out^


def trace_emitter_early_reflections(
    bvh: Bvh8MeshCollider,
    materials: AcousticMaterialTable,
    listener_pos: Vec3,
    emitter_pos: Vec3,
    num_rays: Int = 12,
    max_ray_dist: Float32 = 40.0,
    max_taps: Int = 8,
) -> List[AcousticEarlyReflection]:
    """Traces per-emitter 1st-order BVH8-validated specular image-source early-reflection taps
    (`S' = S - 2(n.(S-P))n`) from `emitter_pos` to `listener_pos` over `Bvh8MeshCollider` (`#056`),
    returning delay-sorted directional 3-band taps."""
    var taps = List[AcousticEarlyReflection]()
    if (
        len(bvh.nodes) == 0
        or bvh.root_node < 0
        or not isfinite(listener_pos.x)
        or not isfinite(emitter_pos.x)
    ):
        return taps^
    var rays = max(6, min(64, num_rays))
    var cap = max(1, min(24, max_taps))
    var safe_max = max(Float32(0.5), min(Float32(120.0), max_ray_dist)) if isfinite(max_ray_dist) else Float32(40.0)
    var eps = Float32(0.025)

    # Deduplicated candidate reflecting planes (unit normal n, plane offset d = n.P)
    var plane_normals = List[Vec3](capacity=rays * 2)
    var plane_offsets = List[Float32](capacity=rays * 2)
    var plane_pts = List[Vec3](capacity=rays * 2)
    var plane_mats = List[UInt16](capacity=rays * 2)

    # Discover candidate wall/floor/ceiling planes around emitter & listener via Fibonacci rays
    for pass_i in range(2):
        var probe_orig = emitter_pos if pass_i == 0 else listener_pos
        for ri in range(rays):
            var rdir = _fibonacci_sphere_dir(ri, rays)
            var orig = probe_orig + rdir * eps
            var hit = bvh.raycast(orig, rdir, safe_max)
            if not hit.hit or not isfinite(hit.t):
                continue
            var d_hit = max(Float32(0.05), min(safe_max, hit.t))
            var hit_pt = orig + rdir * d_hit
            var nrm = hit.normal.normalized()
            if nrm.length_squared() < Float32(0.5):
                continue
            if nrm.dot(rdir) > Float32(0.0):
                nrm = nrm * Float32(-1.0)
            var plane_d = nrm.dot(hit_pt)
            # Deduplicate coplanar surfaces so the same wall/floor isn't mirrored multiple times
            var dup = False
            for pi in range(len(plane_normals)):
                if plane_normals[pi].dot(nrm) > Float32(0.985) and abs(plane_offsets[pi] - plane_d) < Float32(0.15):
                    dup = True
                    break
            if not dup:
                plane_normals.append(nrm)
                plane_offsets.append(plane_d)
                plane_pts.append(hit_pt)
                plane_mats.append(hit.material_id)

    # Exact 1st-order image-source projection S' = S - 2(n.(S - P))n + BVH8 visibility validation
    for pi in range(len(plane_normals)):
        if len(taps) >= cap:
            break
        var nrm = plane_normals[pi]
        var p_ref = plane_pts[pi]
        var d_s = (emitter_pos - p_ref).dot(nrm)
        var d_l = (listener_pos - p_ref).dot(nrm)
        if d_s <= Float32(0.05) or d_l <= Float32(0.05):
            continue
        # Mirror image source across plane (P, n): S' = S - 2(n.(S - P))n
        var img_s = emitter_pos - nrm * (Float32(2.0) * d_s)
        var s_prime_to_l = listener_pos - img_s
        var total_d = s_prime_to_l.length()
        if total_d <= Float32(0.2) or total_d > safe_max * Float32(2.0):
            continue
        var delay_s = total_d / SPEED_OF_SOUND_MPS
        if delay_s < Float32(0.0015) or delay_s > Float32(0.16):
            continue

        # Exact specular reflection point R = S' + t * (L - S') where t = d_s / (d_s + d_l)
        var t_spec = d_s / (d_s + d_l)
        var refl_pt = img_s + s_prime_to_l * t_spec
        var to_r = refl_pt - listener_pos
        var d_lr = to_r.length()
        if d_lr <= Float32(0.08):
            continue
        var ray_lr = to_r * (Float32(1.0) / d_lr)

        # Validate listener -> specular point R actually strikes the finite reflecting polygon without occlusion
        var spec_hit = bvh.raycast(listener_pos + ray_lr * eps, ray_lr, d_lr + Float32(0.12))
        if not spec_hit.hit or not isfinite(spec_hit.t):
            continue
        var actual_d_lr = spec_hit.t + eps
        if abs(actual_d_lr - d_lr) > Float32(0.18):
            continue
        var hit_n = spec_hit.normal.normalized()
        if hit_n.dot(ray_lr) > Float32(0.0):
            hit_n = hit_n * Float32(-1.0)
        if hit_n.dot(nrm) < Float32(0.85):
            continue
        var validated_pt = listener_pos + ray_lr * actual_d_lr

        # Validate specular point R -> emitter S is unobstructed
        if not _bvh_segment_clear(bvh, True, validated_pt + nrm * eps, emitter_pos, eps):
            continue

        var mat = materials.get(spec_hit.material_id if spec_hit.material_id != 0 else plane_mats[pi])
        var a_lo = max(Float32(0.01), min(Float32(0.99), mat.absorption_low))
        var a_mid = max(Float32(0.01), min(Float32(0.99), mat.absorption_mid))
        var a_hi = max(Float32(0.01), min(Float32(0.99), mat.absorption_high))
        var scat = max(Float32(0.0), min(Float32(1.0), mat.scattering))
        var dist_att = Float32(1.0) / max(Float32(1.0), total_d * Float32(0.65))
        var air_hi = exp(-total_d * Float32(0.008))
        # Specular arrival direction at listener points toward the mirror image source S'
        var arrival_dir = ray_lr
        taps.append(
            AcousticEarlyReflection(
                delay_s,
                arrival_dir,
                sqrt(Float32(1.0) - a_lo) * dist_att,
                sqrt(Float32(1.0) - a_mid) * dist_att,
                sqrt(Float32(1.0) - a_hi) * dist_att * air_hi,
                1,
                scat,
            )
        )
    _sort_early_reflections_by_delay(taps)
    return taps^
