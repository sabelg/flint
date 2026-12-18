"""Flint BIM Studio v5.0 — Wave 3 Multiphysics & Whole-Life Sustainability Engine.

100% Pure Mojo 1.2 Freestanding WASM32 module (zero heap allocations, zero libc/C deps,
strictly compatible with `-O3 --fp-mode contract=off --Werror` and 64 KiB WASM stack):

  - R10 (`solve_fea`): Direct-stiffness multi-storey structural FEA solver with ASCE 7
    load combinations (1.2D+1.6L, Wind, Seismic), material-aware Young's modulus
    (Steel 200 GPa / RC 32 GPa / Hybrid Mass Timber CLT 12 GPa), Euler-Bernoulli
    beam deflection, P-M column buckling interaction, and damped Gauss-Seidel frame
    equilibrium with P-Delta softening.
  - R11 (`solve_acoustics`): Architectural room acoustics (6-octave Sabine & Eyring RT60
    across 125..4000 Hz, Houtgast-Steeneken MTF Speech Transmission Index, ANSI S12.60
    compliance) + 512-ray 3D stochastic acoustic ray tracer (up to 4 bounces against
    storey envelope & interior obstacles, recording 128 3D segments for WebGPU overlay).
  - R12 (`init_egress`, `step_egress`): Fire & Crowd Egress IBC 2021 compliance engine
    simulating up to 256 (default 160) occupants across 4 storeys from office zones
    through the central stair core to ground-floor muster exits (`z = +/-9.5`) using
    pairwise ORCA velocity-obstacle collision avoidance, static wall/column avoidance,
    and live `fire_block_exit` smoke-rerouting.
  - R13 (`solve_thermal_lca`): EN 15978 60-year Whole-Life 6D Carbon (`A1-A3`, `A4-A5`,
    `B4`, `B6`, `C1-C4`, Module `D` circularity/biogenic credit) + dynamic ASHRAE
    clear-sky solar & conductive thermal envelope heat-flux solver (`W/m^2`).
"""

from std.math import abs, cos, exp, floor, log, log10, max, min, pow, sin, sqrt

comptime PI: Float32 = 3.14159265
comptime TWO_PI: Float32 = 6.28318531
comptime MAX_ELEMS: Int = 4096
comptime MAX_STOREYS: Int = 16
comptime MAX_ACOUST_RAYS: Int = 128
comptime MAX_ACOUST_BOXES: Int = 96
comptime MAX_EGRESS_AGENTS: Int = 256
comptime DEFAULT_EGRESS_AGENTS: Int = 160
comptime MAX_EGRESS_OBS: Int = 64

# Disciplines (matching flint_bim_wasm.mojo)
comptime DISC_ARCH: Int32 = 0
comptime DISC_STRUCT: Int32 = 1
comptime DISC_HVAC: Int32 = 2
comptime DISC_PLUMB: Int32 = 3
comptime DISC_ELEC: Int32 = 4

# IFC Classes (matching flint_bim_wasm.mojo)
comptime CLS_WALL: Int32 = 0
comptime CLS_SLAB: Int32 = 1
comptime CLS_COLUMN: Int32 = 2
comptime CLS_BEAM: Int32 = 3
comptime CLS_CURTAIN: Int32 = 4
comptime CLS_DOOR: Int32 = 5
comptime CLS_WINDOW: Int32 = 6
comptime CLS_STAIR: Int32 = 7
comptime CLS_DUCT: Int32 = 8
comptime CLS_PIPE: Int32 = 9
comptime CLS_CABLE: Int32 = 10
comptime CLS_FOOTING: Int32 = 11
comptime CLS_ROOF: Int32 = 12
comptime CLS_EQUIP: Int32 = 13

# Element Shapes (matching flint_bim_wasm.mojo)
comptime SHAPE_BOX: Int32 = 0
comptime SHAPE_CYL_Y: Int32 = 1
comptime SHAPE_CYL_X: Int32 = 2
comptime SHAPE_CYL_Z: Int32 = 3
comptime SHAPE_IBEAM_X: Int32 = 4
comptime SHAPE_IBEAM_Z: Int32 = 5
comptime SHAPE_STAIR_Z: Int32 = 6


@always_inline
def _clamp_f32(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@always_inline
def _clamp_i(v: Int, lo: Int, hi: Int) -> Int:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@always_inline
def _hash01(idx: Int, salt: UInt32) -> Float32:
    var h = (UInt32(idx) * UInt32(2654435761)) ^ salt
    h = (h ^ (h >> UInt32(13))) * UInt32(1274126177)
    h = h ^ (h >> UInt32(16))
    return Float32(h & UInt32(0x00FFFFFF)) * Float32(1.0 / 16777216.0)


@always_inline
def _ray_aabb_hit(
    ox: Float32, oy: Float32, oz: Float32,
    dx: Float32, dy: Float32, dz: Float32,
    bminx: Float32, bminy: Float32, bminz: Float32,
    bmaxx: Float32, bmaxy: Float32, bmaxz: Float32,
    t_max: Float32,
    mut hit_t: Float32,
    mut hit_nx: Float32, mut hit_ny: Float32, mut hit_nz: Float32,
) -> Bool:
    """Exact slab Ray-AABB intersection returning entry hit distance & outward normal."""
    var tmin = Float32(0.015)
    var tmax = t_max
    var nx = Float32(0.0)
    var ny = Float32(0.0)
    var nz = Float32(0.0)

    if abs(dx) < Float32(1e-6):
        if ox < bminx or ox > bmaxx:
            return False
    else:
        var inv_x = Float32(1.0) / dx
        var t1 = (bminx - ox) * inv_x
        var t2 = (bmaxx - ox) * inv_x
        var n_sgn = Float32(-1.0)
        if t1 > t2:
            var tmp = t1
            t1 = t2
            t2 = tmp
            n_sgn = Float32(1.0)
        if t1 > tmin:
            tmin = t1
            nx = n_sgn
            ny = Float32(0.0)
            nz = Float32(0.0)
        if t2 < tmax:
            tmax = t2
        if tmin > tmax:
            return False

    if abs(dy) < Float32(1e-6):
        if oy < bminy or oy > bmaxy:
            return False
    else:
        var inv_y = Float32(1.0) / dy
        var t1 = (bminy - oy) * inv_y
        var t2 = (bmaxy - oy) * inv_y
        var n_sgn = Float32(-1.0)
        if t1 > t2:
            var tmp = t1
            t1 = t2
            t2 = tmp
            n_sgn = Float32(1.0)
        if t1 > tmin:
            tmin = t1
            nx = Float32(0.0)
            ny = n_sgn
            nz = Float32(0.0)
        if t2 < tmax:
            tmax = t2
        if tmin > tmax:
            return False

    if abs(dz) < Float32(1e-6):
        if oz < bminz or oz > bmaxz:
            return False
    else:
        var inv_z = Float32(1.0) / dz
        var t1 = (bminz - oz) * inv_z
        var t2 = (bmaxz - oz) * inv_z
        var n_sgn = Float32(-1.0)
        if t1 > t2:
            var tmp = t1
            t1 = t2
            t2 = tmp
            n_sgn = Float32(1.0)
        if t1 > tmin:
            tmin = t1
            nx = Float32(0.0)
            ny = Float32(0.0)
            nz = n_sgn
        if t2 < tmax:
            tmax = t2
        if tmin > tmax:
            return False

    if tmin >= t_max or (nx == Float32(0.0) and ny == Float32(0.0) and nz == Float32(0.0)):
        return False
    hit_t = tmin
    hit_nx = nx
    hit_ny = ny
    hit_nz = nz
    return True


struct BimSimState(Copyable, Movable):
    """Freestanding zero-heap multiphysics & whole-life LCA state slab (~84 KiB)."""

    # R10 — Structural FEA Outputs (zero-copy readable from JS/WebGPU)
    var fea_util: Array[Float32, MAX_ELEMS]
    var fea_disp_y: Array[Float32, MAX_ELEMS]
    var fea_disp_x: Array[Float32, MAX_ELEMS]
    # [maxUtil, maxDeflMm, maxDriftRatio, passCount, failCount, totalGravityKN,
    #  baseShearKN, avgUtil, maxSwayMm, structElemCount, youngsGPa, driftPass,
    #  driftS1, driftS2, driftS3, driftS4]
    var fea_summary: Array[Float32, 16]

    # R11 — Architectural Acoustics & 3D Ray Tracer Outputs
    # 128 segments x 8 floats: [x0, y0, z0, x1, y1, z1, energy, bounceIdx]
    var acoust_rays: Array[Float32, MAX_ACOUST_RAYS * 8]
    # [rt60_500hz, eyring_500hz, sti, ansi_pass, room_vol_m3, avg_alpha, ray_seg_count,
    #  rt125, rt250, rt500, rt1000, rt2000, rt4000, surf_area_m2, mean_free_path_m, baffles]
    var acoust_summary: Array[Float32, 16]

    # R12 — Fire & Crowd Egress Outputs
    # 256 agents x 8 floats: [x, y, z, vx, vz, storey, dist_m, state] (state: 0=floor,1=stair,2=evacuated)
    var egress_agents: Array[Float32, MAX_EGRESS_AGENTS * 8]
    # [totalAgents, evacuatedCount, simTimeSec, maxTravelM, ibcPass, bottleneckDensity,
    #  stairQueueCount, pctEvacuated, activeFloorCount, avgTravelM, fireBlockExit,
    #  flowRatePerSec, remS1, remS2, remS3, remS4]
    var egress_summary: Array[Float32, 16]

    # R13 — Whole-Life 6D Carbon & Dynamic Thermal Envelope Outputs
    var thermal_flux: Array[Float32, MAX_ELEMS]
    # [a1_a3_t, a4_a5_t, b4_t, b6_t, c1_c4_t, d_credit_t, net_60yr_t, kg_per_m2_yr,
    #  peak_cooling_kw, avg_u_value, solar_gain_kw, eui_kwh_m2, gfa_m2, gross_60yr_t,
    #  embodied_total_t, op_share_pct]
    var lca_summary: Array[Float32, 16]

    # Internal zero-heap scratch buffers (stored in linear memory to keep WASM stack < 2 KiB)
    var egress_count: Int32
    var egress_time: Float32
    var egress_fire_block: Int32
    var egress_min_x: Float32
    var egress_max_x: Float32
    var egress_min_z: Float32
    var egress_max_z: Float32
    var egress_storey_h: Float32
    var egress_max_storey: Int32
    var egress_obs_count: Int32
    var egress_obs: Array[Float32, MAX_EGRESS_OBS * 5]
    var egress_new_v: Array[Float32, MAX_EGRESS_AGENTS * 2]

    var acoust_box_count: Int32
    var acoust_boxes: Array[Float32, MAX_ACOUST_BOXES * 7]

    var fea_s_area: Array[Float32, MAX_STOREYS]
    var fea_s_dead: Array[Float32, MAX_STOREYS]
    var fea_s_live: Array[Float32, MAX_STOREYS]
    var fea_s_klat: Array[Float32, MAX_STOREYS]
    var fea_s_h: Array[Float32, MAX_STOREYS]
    var fea_s_elev: Array[Float32, MAX_STOREYS]
    var fea_s_pcum: Array[Float32, MAX_STOREYS]
    var fea_s_vcum: Array[Float32, MAX_STOREYS]
    var fea_s_flat: Array[Float32, MAX_STOREYS]
    var fea_s_ux: Array[Float32, MAX_STOREYS]
    var fea_s_col_w: Array[Float32, MAX_STOREYS]
    var fea_s_beam_len: Array[Float32, MAX_STOREYS]
    var fea_s_wall_k: Array[Float32, MAX_STOREYS]
    var fea_s_col_cnt: Array[Int32, MAX_STOREYS]
    var fea_s_beam_cnt: Array[Int32, MAX_STOREYS]

    def init(mut self):
        """Zero-initializes all simulation summary tables and runtime counters."""
        self.egress_count = 0
        self.egress_time = Float32(0.0)
        self.egress_fire_block = 0
        self.egress_min_x = Float32(-10.0)
        self.egress_max_x = Float32(10.0)
        self.egress_min_z = Float32(-7.0)
        self.egress_max_z = Float32(7.0)
        self.egress_storey_h = Float32(4.0)
        self.egress_max_storey = 4
        self.egress_obs_count = 0
        self.acoust_box_count = 0
        for i in range(16):
            self.fea_summary[i] = Float32(0.0)
            self.acoust_summary[i] = Float32(0.0)
            self.egress_summary[i] = Float32(0.0)
            self.lca_summary[i] = Float32(0.0)
        for i in range(MAX_ELEMS):
            self.fea_util[i] = Float32(0.0)
            self.fea_disp_y[i] = Float32(0.0)
            self.fea_disp_x[i] = Float32(0.0)
            self.thermal_flux[i] = Float32(0.0)

    # ==========================================================================
    # R10 — In-Browser Direct-Stiffness Structural FEA Solver
    # ==========================================================================
    def solve_fea[o_m: Origin, o_d: Origin](
        mut self,
        elem_meta: Pointer[Int32, o_m],
        elem_data: Pointer[Float32, o_d],
        elem_count: Int32,
        load_combo: Int32,
        carbon_scenario: Int32,
    ) -> Int32:
        """Runs multi-storey gravity load-path, Euler-Bernoulli deflection,
        P-M column interaction, and damped Gauss-Seidel lateral frame equilibrium."""
        var n = _clamp_i(Int(elem_count), 0, MAX_ELEMS)
        for i in range(16):
            self.fea_summary[i] = Float32(0.0)
        if n <= 0:
            return Int32(0)

        # Material elastic moduli (Pa) & allowable stresses (Pa) per carbon scenario
        # 0 = Baseline Steel/RC, 1 = Low-Carbon EAF/SCM, 2 = Hybrid Mass Timber CLT
        var e_frame = Float32(200.0e9)
        var sig_frame = Float32(250.0e6)
        var rho_frame = Float32(7850.0)
        var e_slab = Float32(32.0e9)
        var sig_slab = Float32(24.0e6)
        var rho_slab = Float32(2400.0)
        var e_core = Float32(32.0e9)
        var sig_core = Float32(24.0e6)
        var rho_core = Float32(2400.0)
        var frame_is_steel = True
        var primary_e_gpa = Float32(200.0)

        if carbon_scenario == 1:
            e_frame = Float32(200.0e9)
            sig_frame = Float32(265.0e6)
            rho_frame = Float32(7850.0)
            e_slab = Float32(33.5e9)
            sig_slab = Float32(26.0e6)
            rho_slab = Float32(2380.0)
            e_core = Float32(33.5e9)
            sig_core = Float32(26.0e6)
            primary_e_gpa = Float32(200.0)
        elif carbon_scenario == 2:
            e_frame = Float32(12.0e9)
            sig_frame = Float32(22.0e6)
            rho_frame = Float32(500.0)
            e_slab = Float32(12.0e9)
            sig_slab = Float32(18.0e6)
            rho_slab = Float32(500.0)
            e_core = Float32(32.0e9)
            sig_core = Float32(24.0e6)
            rho_core = Float32(2400.0)
            frame_is_steel = False
            primary_e_gpa = Float32(12.0)

        # ASCE 7 LRFD Load Combination factors
        # 0 = 1.2D + 1.6L Gravity, 1 = 1.2D + 1.0W + 0.5L Wind, 2 = 1.2D + 1.0E + 0.2L Seismic
        var f_d = Float32(1.2)
        var f_l = Float32(1.6)
        var f_w = Float32(0.0)
        var f_e = Float32(0.0)
        if load_combo == 1:
            f_d = Float32(1.2)
            f_l = Float32(0.5)
            f_w = Float32(1.0)
        elif load_combo == 2:
            f_d = Float32(1.2)
            f_l = Float32(0.2)
            f_e = Float32(1.0)

        var q_live = Float32(3.5)   # kN/m^2 commercial office live load
        var q_sdl = Float32(1.5)    # kN/m^2 superimposed dead (MEP + partitions + finishes)

        for s in range(MAX_STOREYS):
            self.fea_s_area[s] = Float32(0.0)
            self.fea_s_dead[s] = Float32(0.0)
            self.fea_s_live[s] = Float32(0.0)
            self.fea_s_klat[s] = Float32(0.0)
            self.fea_s_h[s] = Float32(4.0)
            self.fea_s_elev[s] = Float32(s) * Float32(4.0)
            self.fea_s_pcum[s] = Float32(0.0)
            self.fea_s_vcum[s] = Float32(0.0)
            self.fea_s_flat[s] = Float32(0.0)
            self.fea_s_ux[s] = Float32(0.0)
            self.fea_s_col_w[s] = Float32(0.0)
            self.fea_s_beam_len[s] = Float32(0.0)
            self.fea_s_wall_k[s] = Float32(0.0)
            self.fea_s_col_cnt[s] = 0
            self.fea_s_beam_cnt[s] = 0

        # Pass 1: Discover building geometry, storey dead/live mass & lateral stiffness
        var bminx = Float32(1e9)
        var bmaxx = Float32(-1e9)
        var bminz = Float32(1e9)
        var bmaxz = Float32(-1e9)
        var top_s = 1

        for i in range(n):
            self.fea_util[i] = Float32(0.0)
            self.fea_disp_y[i] = Float32(0.0)
            self.fea_disp_x[i] = Float32(0.0)

            var mo = i * 12
            var fo = i * 16
            var st_i = _clamp_i(Int(elem_meta[unsafe_offset=mo + 1]), 0, MAX_STOREYS - 1)
            var disc = elem_meta[unsafe_offset=mo + 2]
            var cls = elem_meta[unsafe_offset=mo + 3]
            var load_b = elem_meta[unsafe_offset=mo + 7]

            var x0 = elem_data[unsafe_offset=fo + 0]
            var y0 = elem_data[unsafe_offset=fo + 1]
            var z0 = elem_data[unsafe_offset=fo + 2]
            var x1 = elem_data[unsafe_offset=fo + 3]
            var y1 = elem_data[unsafe_offset=fo + 4]
            var z1 = elem_data[unsafe_offset=fo + 5]
            var vol = max(Float32(0.001), elem_data[unsafe_offset=fo + 6])
            var area = max(Float32(0.01), elem_data[unsafe_offset=fo + 7])

            var dx = max(Float32(0.02), x1 - x0)
            var dy = max(Float32(0.02), y1 - y0)
            var dz = max(Float32(0.02), z1 - z0)

            if x0 < bminx:
                bminx = x0
            if x1 > bmaxx:
                bmaxx = x1
            if z0 < bminz:
                bminz = z0
            if z1 > bmaxz:
                bmaxz = z1
            if st_i > top_s and (cls == CLS_SLAB or cls == CLS_COLUMN or cls == CLS_BEAM or cls == CLS_ROOF):
                top_s = st_i

            # Dead weight contribution (kN)
            var rho = rho_core
            var wt_vol = vol
            if cls == CLS_BEAM or cls == CLS_COLUMN:
                rho = rho_frame
                if frame_is_steel and cls == CLS_COLUMN:
                    wt_vol = vol * Float32(0.32)  # Wide-flange W-shape steel section factor
            elif cls == CLS_SLAB or cls == CLS_ROOF:
                rho = rho_slab
            elif cls == CLS_CURTAIN or cls == CLS_WINDOW:
                rho = Float32(420.0)
            elif cls == CLS_DUCT or cls == CLS_PIPE or cls == CLS_CABLE or cls == CLS_EQUIP:
                rho = Float32(650.0)
            var self_wt_kn = wt_vol * rho * Float32(9.81e-3)
            self.fea_s_dead[st_i] += self_wt_kn

            if cls == CLS_SLAB and st_i >= 1:
                self.fea_s_area[st_i] += area
                self.fea_s_dead[st_i] += area * q_sdl
                self.fea_s_live[st_i] += area * q_live
                if y1 > self.fea_s_elev[st_i]:
                    self.fea_s_elev[st_i] = y1
            elif cls == CLS_ROOF and st_i >= 1:
                self.fea_s_live[st_i] += area * Float32(1.2)
                if y1 > self.fea_s_elev[st_i]:
                    self.fea_s_elev[st_i] = y1
            elif cls == CLS_COLUMN and st_i >= 1:
                self.fea_s_col_cnt[st_i] += 1
                var lc = max(Float32(1.5), dy)
                self.fea_s_h[st_i] = lc + Float32(0.28)
                var sec_f = Float32(0.38) if frame_is_steel else Float32(1.0)
                var ix_col = sec_f * dz * dx * dx * dx / Float32(12.0)
                # Portal moment-frame column stiffness (kN/m) with joint flexibility 0.65
                var k_col = Float32(0.65) * Float32(12.0) * e_frame * ix_col / (lc * lc * lc) * Float32(1e-3)
                self.fea_s_klat[st_i] += k_col
            elif cls == CLS_BEAM and st_i >= 1:
                self.fea_s_beam_cnt[st_i] += 1
                self.fea_s_beam_len[st_i] += max(dx, dz)
            elif cls == CLS_WALL and (disc == DISC_STRUCT or load_b != 0) and st_i >= 1:
                # Shear core wall flexural + shear stiffness (kN/m)
                var lw = max(dx, dz)
                var tw = min(dx, dz)
                var hw = max(Float32(1.5), dy)
                var iw = tw * lw * lw * lw / Float32(12.0)
                var aw = tw * lw
                var g_mod = e_core * Float32(0.4)
                var flex_c = (hw * hw * hw) / max(Float32(1.0), Float32(3.0) * e_core * iw)
                var shear_c = (Float32(1.2) * hw) / max(Float32(1.0), g_mod * aw)
                var k_wall = (Float32(1.0) / max(Float32(1e-12), flex_c + shear_c)) * Float32(1e-3)
                # Core walls coupled with moment frames take reduced cracked-section stiffness (0.35 I_g)
                var k_eff_w = k_wall * Float32(0.35)
                self.fea_s_wall_k[st_i] += k_eff_w
                self.fea_s_klat[st_i] += k_eff_w

        if bminx > bmaxx:
            bminx = Float32(-10.0)
            bmaxx = Float32(10.0)
            bminz = Float32(-7.0)
            bmaxz = Float32(7.0)
        var b_mid_x = Float32(0.5) * (bminx + bmaxx)
        var b_mid_z = Float32(0.5) * (bminz + bmaxz)
        var b_span_z = max(Float32(4.0), bmaxz - bminz)
        var b_half_diag = max(Float32(2.0), sqrt((bmaxx - b_mid_x) * (bmaxx - b_mid_x) + (bmaxz - b_mid_z) * (bmaxz - b_mid_z)))

        # Compute column tributary weights so interior columns carry ~1.25x perimeter columns
        for i in range(n):
            var mo = i * 12
            var fo = i * 16
            var cls = elem_meta[unsafe_offset=mo + 3]
            if cls == CLS_COLUMN:
                var st_i = _clamp_i(Int(elem_meta[unsafe_offset=mo + 1]), 0, MAX_STOREYS - 1)
                var cx = Float32(0.5) * (elem_data[unsafe_offset=fo + 0] + elem_data[unsafe_offset=fo + 3])
                var cz = Float32(0.5) * (elem_data[unsafe_offset=fo + 2] + elem_data[unsafe_offset=fo + 5])
                var r_norm = sqrt((cx - b_mid_x) * (cx - b_mid_x) + (cz - b_mid_z) * (cz - b_mid_z)) / b_half_diag
                var w_col = Float32(1.30) - Float32(0.45) * _clamp_f32(r_norm, Float32(0.0), Float32(1.0))
                self.fea_s_col_w[st_i] += w_col

        # Pass 2: Top-down cumulative gravity loads & lateral Wind/Seismic forces
        var total_seis_w = Float32(0.0)
        var sum_wh = Float32(0.0)
        for s in range(1, top_s + 1):
            var w_s = self.fea_s_dead[s] + Float32(0.25) * self.fea_s_live[s]
            total_seis_w += w_s
            sum_wh += w_s * max(Float32(2.0), self.fea_s_elev[s])
            if self.fea_s_klat[s] < Float32(500.0):
                # Fallback stiffness for penthouse/roof level without full column grid
                self.fea_s_klat[s] = Float32(18000.0)

        var cs_seismic = Float32(0.14)  # ASCE 7 Seismic Response Coefficient (SDC D)
        var v_seismic_base = cs_seismic * total_seis_w

        var run_p = Float32(0.0)
        var run_v = Float32(0.0)
        for rev in range(top_s):
            var s = top_s - rev
            run_p += f_d * self.fea_s_dead[s] + f_l * self.fea_s_live[s]
            self.fea_s_pcum[s] = run_p

            # Wind pressure profile (kN/m^2) on windward + leeward facade
            var p_wind = Float32(1.35) * (Float32(1.0) + Float32(0.04) * self.fea_s_elev[s])
            var f_wind_s = f_w * p_wind * b_span_z * self.fea_s_h[s]
            var w_s = self.fea_s_dead[s] + Float32(0.25) * self.fea_s_live[s]
            var f_seis_s = Float32(0.0)
            if sum_wh > Float32(1.0):
                f_seis_s = f_e * v_seismic_base * (w_s * max(Float32(2.0), self.fea_s_elev[s])) / sum_wh
            var f_lat = f_wind_s + f_seis_s
            self.fea_s_flat[s] = f_lat
            run_v += f_lat
            self.fea_s_vcum[s] = run_v

        # Pass 3: Iterative Direct-Stiffness Tridiagonal Frame Equilibrium (Damped Gauss-Seidel)
        # Solves [K_eff] {u_x} = {F_lat} with P-Delta geometric stiffness softening
        for _ in range(48):
            var max_res = Float32(0.0)
            for s in range(1, top_s + 1):
                var h_s = max(Float32(2.0), self.fea_s_h[s])
                var k_below = max(Float32(0.25) * self.fea_s_klat[s], self.fea_s_klat[s] - self.fea_s_pcum[s] / h_s)
                var k_above = Float32(0.0)
                var u_above = Float32(0.0)
                if s < top_s:
                    var h_a = max(Float32(2.0), self.fea_s_h[s + 1])
                    k_above = max(Float32(0.25) * self.fea_s_klat[s + 1], self.fea_s_klat[s + 1] - self.fea_s_pcum[s + 1] / h_a)
                    u_above = self.fea_s_ux[s + 1]
                var u_below = self.fea_s_ux[s - 1]
                var diag = max(Float32(1.0), k_below + k_above)
                var u_target = (self.fea_s_flat[s] + k_below * u_below + k_above * u_above) / diag
                var u_next = self.fea_s_ux[s] + Float32(0.85) * (u_target - self.fea_s_ux[s])
                var diff = abs(u_next - self.fea_s_ux[s])
                if diff > max_res:
                    max_res = diff
                self.fea_s_ux[s] = u_next
            if max_res < Float32(1e-7):
                break

        # Compute storey inter-storey drift ratios
        var max_drift_ratio = Float32(0.0)
        var max_sway_mm = Float32(0.0)
        for s in range(1, top_s + 1):
            var h_s = max(Float32(2.0), self.fea_s_h[s])
            var drift = abs(self.fea_s_ux[s] - self.fea_s_ux[s - 1])
            var ratio = drift / h_s
            if ratio > max_drift_ratio:
                max_drift_ratio = ratio
            var sway_mm = abs(self.fea_s_ux[s]) * Float32(1000.0)
            if sway_mm > max_sway_mm:
                max_sway_mm = sway_mm
            if s >= 1 and s <= 4:
                self.fea_summary[11 + s] = ratio

        # Pass 4: Per-Element Stress, Bending, Axial, Euler-Bernoulli Deflection & Unity Ratio
        var max_util = Float32(0.0)
        var max_defl_mm = Float32(0.0)
        var sum_util = Float32(0.0)
        var struct_cnt = 0
        var pass_cnt = 0
        var fail_cnt = 0

        for i in range(n):
            var mo = i * 12
            var fo = i * 16
            var st_i = _clamp_i(Int(elem_meta[unsafe_offset=mo + 1]), 0, MAX_STOREYS - 1)
            var disc = elem_meta[unsafe_offset=mo + 2]
            var cls = elem_meta[unsafe_offset=mo + 3]
            var shape = elem_meta[unsafe_offset=mo + 4]
            var load_b = elem_meta[unsafe_offset=mo + 7]

            var x0 = elem_data[unsafe_offset=fo + 0]
            var y0 = elem_data[unsafe_offset=fo + 1]
            var z0 = elem_data[unsafe_offset=fo + 2]
            var x1 = elem_data[unsafe_offset=fo + 3]
            var y1 = elem_data[unsafe_offset=fo + 4]
            var z1 = elem_data[unsafe_offset=fo + 5]
            var area = max(Float32(0.01), elem_data[unsafe_offset=fo + 7])

            var dx = max(Float32(0.02), x1 - x0)
            var dy = max(Float32(0.02), y1 - y0)
            var dz = max(Float32(0.02), z1 - z0)

            var sway_mm = self.fea_s_ux[st_i] * Float32(1000.0)
            var drift_m = abs(self.fea_s_ux[st_i] - self.fea_s_ux[max(0, st_i - 1)])
            var util = Float32(0.0)
            var defl_mm = Float32(0.0)
            var is_struct = False

            if cls == CLS_BEAM:
                is_struct = True
                var span = max(Float32(1.0), max(dx, dz))
                var h_b = max(Float32(0.15), dy)
                var b_b = max(Float32(0.10), min(dx, dz))
                var i_factor = Float32(0.42) if (frame_is_steel and (shape == SHAPE_IBEAM_X or shape == SHAPE_IBEAM_Z)) else Float32(1.0)
                var ix = i_factor * b_b * h_b * h_b * h_b / Float32(12.0)
                var sx_mod = Float32(2.0) * ix / h_b

                # Tributary slab load per meter of beam (2-way bay tributary width ~3.6..5.2m)
                var b_len_tot = max(Float32(12.0), self.fea_s_beam_len[st_i])
                var s_area_eff = self.fea_s_area[st_i] if self.fea_s_area[st_i] > Float32(10.0) else Float32(220.0)
                var w_trib = _clamp_f32((s_area_eff / b_len_tot) * Float32(1.45), Float32(2.6), Float32(5.4))
                var q_d_slab = Float32(0.28) * rho_slab * Float32(9.81e-3) + q_sdl
                var w_fact = (f_d * q_d_slab + f_l * q_live) * w_trib * Float32(1000.0)   # N/m
                var w_serv = (q_d_slab + q_live) * w_trib * Float32(1000.0)                # N/m

                # Gravity moment + moment-frame lateral end moment
                var m_grav = w_fact * span * span / Float32(8.0)
                var n_bm = max(Float32(1.0), Float32(self.fea_s_beam_cnt[st_i]))
                var h_s = max(Float32(2.0), self.fea_s_h[st_i])
                var m_lat = (self.fea_s_vcum[st_i] * Float32(1000.0) * h_s) / (Float32(2.0) * n_bm)
                var sig_b = (m_grav + m_lat) / max(Float32(1e-6), sx_mod)

                # Euler-Bernoulli mid-span vertical deflection: delta = 5 w L^4 / (384 E I)
                var span4 = span * span * span * span
                defl_mm = (Float32(5.0) * w_serv * span4) / max(Float32(1.0), Float32(384.0) * e_frame * ix) * Float32(1000.0)
                var limit_mm = (span * Float32(1000.0)) / Float32(360.0)
                util = max(sig_b / sig_frame, defl_mm / max(Float32(1.0), limit_mm))

            elif cls == CLS_COLUMN:
                is_struct = True
                var lc = max(Float32(1.5), dy)
                var sec_a = (Float32(0.32) if frame_is_steel else Float32(1.0)) * dx * dz
                var sec_i = (Float32(0.38) if frame_is_steel else Float32(1.0)) * dz * dx * dx * dx / Float32(12.0)
                var sx_c = Float32(2.0) * sec_i / max(Float32(0.10), dx)

                var cx = Float32(0.5) * (x0 + x1)
                var cz = Float32(0.5) * (z0 + z1)
                var r_norm = sqrt((cx - b_mid_x) * (cx - b_mid_x) + (cz - b_mid_z) * (cz - b_mid_z)) / b_half_diag
                var w_col = Float32(1.30) - Float32(0.45) * _clamp_f32(r_norm, Float32(0.0), Float32(1.0))
                var w_sum = max(Float32(1.0), self.fea_s_col_w[st_i])
                var p_col_n = (self.fea_s_pcum[st_i] * Float32(1000.0)) * (w_col / w_sum)

                # Euler critical buckling stress & P-M interaction unity check
                var k_eff_l = Float32(0.85) * lc
                var sig_cr = (PI * PI * e_frame * sec_i) / max(Float32(1e-6), k_eff_l * k_eff_l * sec_a)
                var sig_c_allow = min(sig_frame, Float32(0.85) * sig_cr)
                var sig_axial = p_col_n / max(Float32(1e-5), sec_a)

                # Portal bending moment induced by inter-storey drift
                var m_col = Float32(6.0) * e_frame * sec_i * drift_m / (lc * lc)
                var sig_bend = m_col / max(Float32(1e-6), sx_c)
                util = (sig_axial / max(Float32(1e5), sig_c_allow)) + (sig_bend / sig_frame)
                defl_mm = (p_col_n * lc) / max(Float32(1.0), e_frame * sec_a) * Float32(1000.0)

            elif cls == CLS_SLAB or cls == CLS_ROOF:
                if st_i >= 1:
                    is_struct = True
                    var l_eff = _clamp_f32(min(dx, dz), Float32(2.4), Float32(6.0))
                    var thick = max(Float32(0.12), dy)
                    var i_strip = thick * thick * thick / Float32(12.0)
                    var q_d_s = thick * rho_slab * Float32(9.81e-3) + q_sdl
                    var q_l_s = q_live if cls == CLS_SLAB else Float32(1.2)
                    var q_serv = (q_d_s + q_l_s) * Float32(1000.0)
                    var q_fact = (f_d * q_d_s + f_l * q_l_s) * Float32(1000.0)

                    var l4 = l_eff * l_eff * l_eff * l_eff
                    defl_mm = (Float32(0.015) * q_serv * l4) / max(Float32(1.0), e_slab * i_strip) * Float32(1000.0)
                    var m_plate = Float32(0.055) * q_fact * l_eff * l_eff
                    var sig_plate = m_plate / max(Float32(1e-5), thick * thick / Float32(6.0))
                    util = max(sig_plate / sig_slab, defl_mm / max(Float32(1.0), l_eff * Float32(1000.0) / Float32(360.0)))
                else:
                    # Foundation mat slab bearing utilization
                    is_struct = True
                    var p_tot_kn = self.fea_s_pcum[1]
                    var q_soil = p_tot_kn / max(Float32(10.0), area)
                    util = q_soil / Float32(250.0)
                    defl_mm = util * Float32(8.0)

            elif cls == CLS_WALL and (disc == DISC_STRUCT or load_b != 0):
                is_struct = True
                var lw = max(dx, dz)
                var tw = max(Float32(0.12), min(dx, dz))
                var aw = lw * tw
                var v_share = Float32(0.0)
                if self.fea_s_klat[st_i] > Float32(1.0):
                    v_share = self.fea_s_vcum[st_i] * (self.fea_s_wall_k[st_i] / self.fea_s_klat[st_i]) * Float32(0.5)
                var tau = (v_share * Float32(1000.0)) / max(Float32(0.05), aw)
                var m_ot = v_share * Float32(1000.0) * max(Float32(2.0), self.fea_s_h[st_i])
                var sig_w = m_ot / max(Float32(1e-4), tw * lw * lw / Float32(6.0)) + (self.fea_s_pcum[st_i] * Float32(180.0)) / max(Float32(0.05), aw)
                var u_sig = sig_w / sig_core
                var u_tau = tau / (Float32(0.45) * sig_core)
                util = sqrt(u_sig * u_sig + Float32(3.0) * u_tau * u_tau)
                defl_mm = abs(self.fea_s_ux[st_i]) * Float32(150.0)

            elif cls == CLS_FOOTING:
                is_struct = True
                var n_cols = max(Float32(1.0), Float32(self.fea_s_col_cnt[1]))
                # Geotechnical service-level bearing check (68% carried by pad footings, 32% by mat/core)
                var p_serv_kn = (self.fea_s_pcum[1] / Float32(1.32)) * Float32(0.68)
                var p_foot_kn = p_serv_kn / n_cols
                var q_brg = p_foot_kn / max(Float32(0.25), area)
                util = q_brg / Float32(450.0)  # 450 kPa engineered dense gravel/mat allowable bearing
                defl_mm = util * Float32(9.0)

            elif cls == CLS_CURTAIN or cls == CLS_WINDOW:
                # Cladding lateral drift + wind-pressure serviceability check
                var u_drift = (drift_m / max(Float32(2.0), self.fea_s_h[st_i])) / Float32(0.015)
                var u_wind = f_w * Float32(0.28)
                util = max(u_drift, u_wind)

            util = _clamp_f32(util, Float32(0.0), Float32(1.5))
            self.fea_util[i] = util
            self.fea_disp_y[i] = defl_mm
            self.fea_disp_x[i] = sway_mm

            if is_struct:
                struct_cnt += 1
                sum_util += util
                if util > max_util:
                    max_util = util
                if defl_mm > max_defl_mm:
                    max_defl_mm = defl_mm
                if util <= Float32(1.0):
                    pass_cnt += 1
                else:
                    fail_cnt += 1

        var avg_util = sum_util / Float32(max(1, struct_cnt))
        var drift_pass = Float32(1.0) if max_drift_ratio <= Float32(0.020) else Float32(0.0)

        self.fea_summary[0] = max_util
        self.fea_summary[1] = max_defl_mm
        self.fea_summary[2] = max_drift_ratio
        self.fea_summary[3] = Float32(pass_cnt)
        self.fea_summary[4] = Float32(fail_cnt)
        self.fea_summary[5] = self.fea_s_pcum[1]
        self.fea_summary[6] = self.fea_s_vcum[1]
        self.fea_summary[7] = avg_util
        self.fea_summary[8] = max_sway_mm
        self.fea_summary[9] = Float32(struct_cnt)
        self.fea_summary[10] = primary_e_gpa
        self.fea_summary[11] = drift_pass
        return Int32(struct_cnt)

    # ==========================================================================
    # R11 — Architectural Room Acoustics & 512-Ray 3D Stochastic Ray Tracer
    # ==========================================================================
    def solve_acoustics[o_m: Origin, o_d: Origin](
        mut self,
        elem_meta: Pointer[Int32, o_m],
        elem_data: Pointer[Float32, o_d],
        elem_count: Int32,
        storey: Int32,
        acoustic_baffles: Int32,
        sx: Float32,
        sy: Float32,
        sz: Float32,
    ) -> Int32:
        """Computes 6-octave Sabine/Eyring RT60, STI, ANSI S12.60 compliance, and
        casts 512 stochastic 3D acoustic rays (up to 4 bounces, recording 128 segments)."""
        var n = _clamp_i(Int(elem_count), 0, MAX_ELEMS)
        for i in range(16):
            self.acoust_summary[i] = Float32(0.0)
        for i in range(MAX_ACOUST_RAYS * 8):
            self.acoust_rays[i] = Float32(0.0)
        self.acoust_box_count = 0

        var tgt_st = storey if storey > 0 else Int32(1)
        var rx0 = Float32(1e9)
        var ry0 = Float32(1e9)
        var rz0 = Float32(1e9)
        var rx1 = Float32(-1e9)
        var ry1 = Float32(-1e9)
        var rz1 = Float32(-1e9)

        var area_glass = Float32(0.0)
        var area_concrete = Float32(0.0)
        var area_timber_drywall = Float32(0.0)
        var solid_vol_inside = Float32(0.0)

        for i in range(n):
            var mo = i * 12
            var fo = i * 16
            var st_i = elem_meta[unsafe_offset=mo + 1]
            if storey > 0 and st_i != tgt_st:
                continue
            var disc = elem_meta[unsafe_offset=mo + 2]
            var cls = elem_meta[unsafe_offset=mo + 3]

            var x0 = elem_data[unsafe_offset=fo + 0]
            var y0 = elem_data[unsafe_offset=fo + 1]
            var z0 = elem_data[unsafe_offset=fo + 2]
            var x1 = elem_data[unsafe_offset=fo + 3]
            var y1 = elem_data[unsafe_offset=fo + 4]
            var z1 = elem_data[unsafe_offset=fo + 5]
            var vol = max(Float32(0.0), elem_data[unsafe_offset=fo + 6])
            var area = max(Float32(0.01), elem_data[unsafe_offset=fo + 7])

            if cls == CLS_SLAB or cls == CLS_CURTAIN or cls == CLS_WALL or cls == CLS_COLUMN:
                if x0 < rx0:
                    rx0 = x0
                if x1 > rx1:
                    rx1 = x1
                if y0 < ry0:
                    ry0 = y0
                if y1 > ry1:
                    ry1 = y1
                if z0 < rz0:
                    rz0 = z0
                if z1 > rz1:
                    rz1 = z1

            var mat_alpha_500 = Float32(0.04)
            var is_obstacle = False
            if cls == CLS_CURTAIN or cls == CLS_WINDOW:
                area_glass += area
                mat_alpha_500 = Float32(0.04)
            elif cls == CLS_WALL:
                if disc == DISC_STRUCT:
                    area_concrete += area * Float32(2.0)
                    mat_alpha_500 = Float32(0.02)
                else:
                    area_timber_drywall += area * Float32(2.0)
                    mat_alpha_500 = Float32(0.12)
                is_obstacle = True
                solid_vol_inside += vol
            elif cls == CLS_COLUMN:
                var dx = max(Float32(0.05), x1 - x0)
                var dy = max(Float32(0.05), y1 - y0)
                var dz = max(Float32(0.05), z1 - z0)
                area_concrete += Float32(2.0) * (dx + dz) * dy
                mat_alpha_500 = Float32(0.02)
                is_obstacle = True
                solid_vol_inside += vol
            elif cls == CLS_STAIR or cls == CLS_DOOR:
                area_timber_drywall += area
                mat_alpha_500 = Float32(0.12)
                is_obstacle = True

            if is_obstacle and Int(self.acoust_box_count) < MAX_ACOUST_BOXES:
                var bi = Int(self.acoust_box_count) * 7
                self.acoust_boxes[bi + 0] = x0
                self.acoust_boxes[bi + 1] = y0
                self.acoust_boxes[bi + 2] = z0
                self.acoust_boxes[bi + 3] = x1
                self.acoust_boxes[bi + 4] = y1
                self.acoust_boxes[bi + 5] = z1
                self.acoust_boxes[bi + 6] = mat_alpha_500
                self.acoust_box_count += 1

        if rx0 >= rx1 or ry0 >= ry1 or rz0 >= rz1:
            var y_base = Float32(max(0, Int(tgt_st) - 1)) * Float32(4.0)
            rx0 = Float32(-10.0)
            rx1 = Float32(10.0)
            ry0 = y_base
            ry1 = y_base + Float32(3.72)
            rz0 = Float32(-7.0)
            rz1 = Float32(7.0)

        var room_w = max(Float32(3.0), rx1 - rx0)
        var room_h = max(Float32(2.4), min(Float32(4.2), ry1 - ry0))
        var room_d = max(Float32(3.0), rz1 - rz0)
        var ceil_y = ry0 + room_h
        var room_vol = max(Float32(40.0), room_w * room_h * room_d - min(Float32(0.25) * room_w * room_h * room_d, solid_vol_inside))

        var area_floor = room_w * room_d
        var area_ceil = room_w * room_d
        if area_glass < Float32(1.0):
            area_glass = Float32(0.6) * Float32(2.0) * (room_w + room_d) * room_h
        if area_concrete < Float32(1.0):
            area_concrete = Float32(0.25) * Float32(2.0) * (room_w + room_d) * room_h
        if area_timber_drywall < Float32(1.0):
            area_timber_drywall = Float32(0.15) * Float32(2.0) * (room_w + room_d) * room_h

        var total_surf = max(Float32(20.0), area_glass + area_concrete + area_timber_drywall + area_floor + area_ceil)

        # 6 Octave Bands: 125, 250, 500, 1000, 2000, 4000 Hz
        var a_glass: Array[Float32, 6] = [Float32(0.18), Float32(0.06), Float32(0.04), Float32(0.03), Float32(0.02), Float32(0.02)]
        var a_conc: Array[Float32, 6] = [Float32(0.01), Float32(0.01), Float32(0.02), Float32(0.02), Float32(0.03), Float32(0.04)]
        var a_timb: Array[Float32, 6] = [Float32(0.15), Float32(0.11), Float32(0.12), Float32(0.10), Float32(0.09), Float32(0.08)]
        var a_floor: Array[Float32, 6] = [Float32(0.03), Float32(0.05), Float32(0.07), Float32(0.09), Float32(0.11), Float32(0.12)]
        var a_baffle: Array[Float32, 6] = [Float32(0.52), Float32(0.78), Float32(0.85), Float32(0.92), Float32(0.90), Float32(0.86)]
        var air_4m: Array[Float32, 6] = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.001), Float32(0.003), Float32(0.009)]

        var sabine_500 = Float32(1.0)
        var eyring_500 = Float32(1.0)
        var avg_alpha_500 = Float32(0.05)
        var eyring_bands = Array[Float32, 6](fill=Float32(1.0))

        for b in range(6):
            var a_ceil_b = a_baffle[b] if acoustic_baffles != 0 else a_conc[b]
            var eq_abs = (
                area_glass * a_glass[b]
                + area_concrete * a_conc[b]
                + area_timber_drywall * a_timb[b]
                + area_floor * a_floor[b]
                + area_ceil * a_ceil_b
            )
            var air_abs = air_4m[b] * room_vol
            var alpha_bar = _clamp_f32(eq_abs / total_surf, Float32(0.01), Float32(0.96))
            var rt_sab = (Float32(0.161) * room_vol) / max(Float32(1.0), eq_abs + air_abs)
            var denom_eyr = -total_surf * log(Float32(1.0) - alpha_bar) + air_abs
            var rt_eyr = (Float32(0.161) * room_vol) / max(Float32(1.0), denom_eyr)
            eyring_bands[b] = rt_eyr
            if b == 2:
                sabine_500 = rt_sab
                eyring_500 = rt_eyr
                avg_alpha_500 = alpha_bar

        # Speech Transmission Index (STI 0..1) via Houtgast-Steeneken MTF model
        var t_eff = Float32(0.35) * eyring_bands[2] + Float32(0.40) * eyring_bands[3] + Float32(0.25) * eyring_bands[4]
        var mod_freqs: Array[Float32, 5] = [Float32(0.63), Float32(1.25), Float32(2.50), Float32(5.00), Float32(10.0)]
        var snr_factor = Float32(1.0) / (Float32(1.0) + pow(Float32(10.0), Float32(-1.8)))  # 18 dB office SNR
        var ti_sum = Float32(0.0)
        for m in range(5):
            var ratio = (TWO_PI * mod_freqs[m] * max(Float32(0.05), t_eff)) / Float32(13.8)
            var mtf = (Float32(1.0) / sqrt(Float32(1.0) + ratio * ratio)) * snr_factor
            var m_clamped = _clamp_f32(mtf, Float32(0.001), Float32(0.999))
            var snr_app = Float32(10.0) * log10(m_clamped / (Float32(1.0) - m_clamped))
            var ti = (_clamp_f32(snr_app, Float32(-15.0), Float32(15.0)) + Float32(15.0)) / Float32(30.0)
            ti_sum += ti
        var sti = _clamp_f32(ti_sum * Float32(0.2), Float32(0.0), Float32(1.0))
        var ansi_pass = Float32(1.0) if eyring_500 <= Float32(0.65) else Float32(0.0)

        # 512-Ray 3D Stochastic Acoustic Ray Tracer (up to 4 bounces)
        var src_x = _clamp_f32(sx, rx0 + Float32(0.45), rx1 - Float32(0.45))
        var src_y = _clamp_f32(sy, ry0 + Float32(0.45), ceil_y - Float32(0.45))
        var src_z = _clamp_f32(sz, rz0 + Float32(0.45), rz1 - Float32(0.45))

        var ceil_alpha = Float32(0.85) if acoustic_baffles != 0 else Float32(0.02)
        var floor_alpha = Float32(0.07)
        var wall_alpha = Float32(0.04)

        var seg_written = 0
        var mfp_dist_sum = Float32(0.0)
        var mfp_hits = 0
        var n_boxes = Int(self.acoust_box_count)
        var golden = Float32(2.39996323)

        for r in range(512):
            # Fibonacci sphere + deterministic micro-jitter
            var u_f = (Float32(r) + Float32(0.5)) / Float32(512.0)
            var dy_r = Float32(1.0) - Float32(2.0) * u_f
            var rad_r = sqrt(max(Float32(0.0), Float32(1.0) - dy_r * dy_r))
            var phi = Float32(r) * golden + (_hash01(r, UInt32(0xA11CE)) - Float32(0.5)) * Float32(0.18)
            var dx_r = cos(phi) * rad_r
            var dz_r = sin(phi) * rad_r

            var ox = src_x
            var oy = src_y
            var oz = src_z
            var energy = Float32(1.0)
            var record_this_ray = (r % 16 == 0)

            for bounce in range(4):
                # 1. Intersect against 6 interior faces of the storey room envelope
                var best_t = Float32(1e6)
                var best_nx = Float32(0.0)
                var best_ny = Float32(1.0)
                var best_nz = Float32(0.0)
                var hit_alpha = wall_alpha

                if dx_r > Float32(1e-5):
                    var tx = (rx1 - ox) / dx_r
                    if tx > Float32(0.02) and tx < best_t:
                        best_t = tx; best_nx = Float32(-1.0); best_ny = Float32(0.0); best_nz = Float32(0.0); hit_alpha = wall_alpha
                elif dx_r < Float32(-1e-5):
                    var tx = (rx0 - ox) / dx_r
                    if tx > Float32(0.02) and tx < best_t:
                        best_t = tx; best_nx = Float32(1.0); best_ny = Float32(0.0); best_nz = Float32(0.0); hit_alpha = wall_alpha

                if dy_r > Float32(1e-5):
                    var ty = (ceil_y - oy) / dy_r
                    if ty > Float32(0.02) and ty < best_t:
                        best_t = ty; best_nx = Float32(0.0); best_ny = Float32(-1.0); best_nz = Float32(0.0); hit_alpha = ceil_alpha
                elif dy_r < Float32(-1e-5):
                    var ty = (ry0 - oy) / dy_r
                    if ty > Float32(0.02) and ty < best_t:
                        best_t = ty; best_nx = Float32(0.0); best_ny = Float32(1.0); best_nz = Float32(0.0); hit_alpha = floor_alpha

                if dz_r > Float32(1e-5):
                    var tz = (rz1 - oz) / dz_r
                    if tz > Float32(0.02) and tz < best_t:
                        best_t = tz; best_nx = Float32(0.0); best_ny = Float32(0.0); best_nz = Float32(-1.0); hit_alpha = wall_alpha
                elif dz_r < Float32(-1e-5):
                    var tz = (rz0 - oz) / dz_r
                    if tz > Float32(0.02) and tz < best_t:
                        best_t = tz; best_nx = Float32(0.0); best_ny = Float32(0.0); best_nz = Float32(1.0); hit_alpha = wall_alpha

                # 2. Intersect against interior columns, shear core walls & office partitions
                for bi_idx in range(n_boxes):
                    var bi = bi_idx * 7
                    var ht = Float32(0.0)
                    var hnx = Float32(0.0)
                    var hny = Float32(0.0)
                    var hnz = Float32(0.0)
                    if _ray_aabb_hit(
                        ox, oy, oz, dx_r, dy_r, dz_r,
                        self.acoust_boxes[bi + 0], self.acoust_boxes[bi + 1], self.acoust_boxes[bi + 2],
                        self.acoust_boxes[bi + 3], self.acoust_boxes[bi + 4], self.acoust_boxes[bi + 5],
                        best_t, ht, hnx, hny, hnz,
                    ):
                        best_t = ht
                        best_nx = hnx
                        best_ny = hny
                        best_nz = hnz
                        hit_alpha = self.acoust_boxes[bi + 6]

                if best_t > Float32(1e5):
                    break

                var hx = ox + dx_r * best_t
                var hy = oy + dy_r * best_t
                var hz = oz + dz_r * best_t
                mfp_dist_sum += best_t
                mfp_hits += 1

                if record_this_ray and seg_written < MAX_ACOUST_RAYS:
                    var so = seg_written * 8
                    self.acoust_rays[so + 0] = ox
                    self.acoust_rays[so + 1] = oy
                    self.acoust_rays[so + 2] = oz
                    self.acoust_rays[so + 3] = hx
                    self.acoust_rays[so + 4] = hy
                    self.acoust_rays[so + 5] = hz
                    self.acoust_rays[so + 6] = energy
                    self.acoust_rays[so + 7] = Float32(bounce)
                    seg_written += 1

                # Attenuate energy & compute specular + diffuse scattered reflection
                energy = energy * (Float32(1.0) - hit_alpha) * exp(Float32(-0.004) * best_t)
                if energy < Float32(0.015):
                    break

                var d_dot_n = dx_r * best_nx + dy_r * best_ny + dz_r * best_nz
                var rx = dx_r - Float32(2.0) * d_dot_n * best_nx
                var ry = dy_r - Float32(2.0) * d_dot_n * best_ny
                var rz = dz_r - Float32(2.0) * d_dot_n * best_nz

                # Small deterministic scattering perturbation (15% diffuse scattering)
                var seed_b = UInt32(0x5CA7 + bounce * 977)
                var jx = (_hash01(r * 4 + bounce, seed_b) - Float32(0.5)) * Float32(0.24)
                var jy = (_hash01(r * 4 + bounce, seed_b ^ UInt32(0x31F)) - Float32(0.5)) * Float32(0.24)
                var jz = (_hash01(r * 4 + bounce, seed_b ^ UInt32(0x7A3)) - Float32(0.5)) * Float32(0.24)
                rx += jx
                ry += jy
                rz += jz
                if rx * best_nx + ry * best_ny + rz * best_nz < Float32(0.05):
                    rx += best_nx * Float32(0.35)
                    ry += best_ny * Float32(0.35)
                    rz += best_nz * Float32(0.35)
                var rlen = sqrt(rx * rx + ry * ry + rz * rz)
                if rlen < Float32(1e-5):
                    break
                var inv_rl = Float32(1.0) / rlen
                dx_r = rx * inv_rl
                dy_r = ry * inv_rl
                dz_r = rz * inv_rl
                ox = hx + best_nx * Float32(0.025)
                oy = hy + best_ny * Float32(0.025)
                oz = hz + best_nz * Float32(0.025)

        var mean_free_path = mfp_dist_sum / Float32(max(1, mfp_hits))

        self.acoust_summary[0] = sabine_500
        self.acoust_summary[1] = eyring_500
        self.acoust_summary[2] = sti
        self.acoust_summary[3] = ansi_pass
        self.acoust_summary[4] = room_vol
        self.acoust_summary[5] = avg_alpha_500
        self.acoust_summary[6] = Float32(seg_written)
        self.acoust_summary[7] = eyring_bands[0]
        self.acoust_summary[8] = eyring_bands[1]
        self.acoust_summary[9] = eyring_bands[2]
        self.acoust_summary[10] = eyring_bands[3]
        self.acoust_summary[11] = eyring_bands[4]
        self.acoust_summary[12] = eyring_bands[5]
        self.acoust_summary[13] = total_surf
        self.acoust_summary[14] = mean_free_path
        self.acoust_summary[15] = Float32(1.0) if acoustic_baffles != 0 else Float32(0.0)
        return Int32(seg_written)

    # ==========================================================================
    # R12 — Fire & Crowd Egress IBC 2021 Simulator (ORCA + Obstacle Avoidance)
    # ==========================================================================
    def init_egress[o_m: Origin, o_d: Origin](
        mut self,
        elem_meta: Pointer[Int32, o_m],
        elem_data: Pointer[Float32, o_d],
        elem_count: Int32,
        agent_count: Int32,
        fire_block_exit: Int32,
    ) -> Int32:
        """Seeds N (default 160) occupants across 4 storeys and extracts static
        wall/column collision AABBs from the active BIM model."""
        var n_elem = _clamp_i(Int(elem_count), 0, MAX_ELEMS)
        var n_agents = DEFAULT_EGRESS_AGENTS if agent_count <= 0 else _clamp_i(Int(agent_count), 1, MAX_EGRESS_AGENTS)
        self.egress_count = Int32(n_agents)
        self.egress_time = Float32(0.0)
        self.egress_fire_block = fire_block_exit
        self.egress_obs_count = 0

        var bminx = Float32(1e9)
        var bmaxx = Float32(-1e9)
        var bminz = Float32(1e9)
        var bmaxz = Float32(-1e9)
        var max_st = 1

        for i in range(n_elem):
            var mo = i * 12
            var fo = i * 16
            var st_i = elem_meta[unsafe_offset=mo + 1]
            var cls = elem_meta[unsafe_offset=mo + 3]
            var x0 = elem_data[unsafe_offset=fo + 0]
            var z0 = elem_data[unsafe_offset=fo + 2]
            var x1 = elem_data[unsafe_offset=fo + 3]
            var z1 = elem_data[unsafe_offset=fo + 5]

            if st_i >= 1 and (cls == CLS_SLAB or cls == CLS_CURTAIN or cls == CLS_ROOF):
                if x0 < bminx:
                    bminx = x0
                if x1 > bmaxx:
                    bmaxx = x1
                if z0 < bminz:
                    bminz = z0
                if z1 > bmaxz:
                    bmaxz = z1
                if Int(st_i) > max_st and Int(st_i) <= 4:
                    max_st = Int(st_i)

            # Collect interior columns & solid walls as 2D static obstacles (excluding thin exterior curtain walls)
            if st_i >= 1 and st_i <= 4 and (cls == CLS_COLUMN or cls == CLS_WALL):
                var cx = Float32(0.5) * (x0 + x1)
                var cz = Float32(0.5) * (z0 + z1)
                var hx = Float32(0.5) * max(Float32(0.10), x1 - x0)
                var hz = Float32(0.5) * max(Float32(0.10), z1 - z0)
                # Keep interior columns/partitions/core walls (skip exterior sun-shade fins beyond +/-6.8)
                if abs(cx) < Float32(9.4) and abs(cz) < Float32(6.85):
                    if Int(self.egress_obs_count) < MAX_EGRESS_OBS:
                        var oi = Int(self.egress_obs_count) * 5
                        self.egress_obs[oi + 0] = cx
                        self.egress_obs[oi + 1] = cz
                        self.egress_obs[oi + 2] = hx
                        self.egress_obs[oi + 3] = hz
                        self.egress_obs[oi + 4] = Float32(st_i)
                        self.egress_obs_count += 1

        if bminx >= bmaxx or bminz >= bmaxz:
            bminx = Float32(-10.0)
            bmaxx = Float32(10.0)
            bminz = Float32(-7.0)
            bmaxz = Float32(7.0)
        if max_st < 4:
            max_st = 4

        self.egress_min_x = bminx
        self.egress_max_x = bmaxx
        self.egress_min_z = bminz
        self.egress_max_z = bmaxz
        self.egress_storey_h = Float32(4.0)
        self.egress_max_storey = Int32(max_st)

        # Distribute agents deterministically across all 4 storeys in valid office zones
        var span_x = max(Float32(4.0), (bmaxx - bminx) - Float32(2.0))
        var span_z = max(Float32(4.0), (bmaxz - bminz) - Float32(2.0))

        for a in range(MAX_EGRESS_AGENTS):
            var ao = a * 8
            if a >= n_agents:
                for k in range(8):
                    self.egress_agents[ao + k] = Float32(0.0)
                continue

            # Weighted storey distribution: ~28% L1, ~28% L2, ~28% L3, ~16% L4 penthouse
            var st_a: Int
            var frac = Float32(a) / Float32(n_agents)
            if frac < Float32(0.28):
                st_a = 1
            elif frac < Float32(0.56):
                st_a = 2
            elif frac < Float32(0.84):
                st_a = 3
            else:
                st_a = 4

            var ax = bminx + Float32(1.0) + _hash01(a, UInt32(0xE9E51)) * span_x
            var az = bminz + Float32(1.0) + _hash01(a, UInt32(0xE9E52)) * span_z

            # Keep spawn positions outside the central stair core [-2.8, 2.8] x [-2.6, 2.0]
            if abs(ax) < Float32(2.8) and az > Float32(-2.6) and az < Float32(2.1):
                ax = Float32(4.2) if ax >= Float32(0.0) else Float32(-4.2)
            # Push clear of static obstacles on this storey
            for oi_idx in range(Int(self.egress_obs_count)):
                var oi = oi_idx * 5
                if Int(self.egress_obs[oi + 4]) != st_a:
                    continue
                var ocx = self.egress_obs[oi + 0]
                var ocz = self.egress_obs[oi + 1]
                var ohx = self.egress_obs[oi + 2] + Float32(0.45)
                var ohz = self.egress_obs[oi + 3] + Float32(0.45)
                if abs(ax - ocx) < ohx and abs(az - ocz) < ohz:
                    if (ohx - abs(ax - ocx)) < (ohz - abs(az - ocz)):
                        ax = ocx + (ohx if ax >= ocx else -ohx)
                    else:
                        az = ocz + (ohz if az >= ocz else -ohz)

            var ay = Float32(st_a - 1) * self.egress_storey_h
            self.egress_agents[ao + 0] = ax
            self.egress_agents[ao + 1] = ay
            self.egress_agents[ao + 2] = az
            self.egress_agents[ao + 3] = Float32(0.0)
            self.egress_agents[ao + 4] = Float32(0.0)
            self.egress_agents[ao + 5] = Float32(st_a)
            self.egress_agents[ao + 6] = Float32(0.0)
            self.egress_agents[ao + 7] = Float32(0.0)  # 0 = floor

        self._update_egress_summary(Float32(0.0))
        return Int32(n_agents)

    def _update_egress_summary(mut self, peak_density: Float32):
        var n_agents = Int(self.egress_count)
        var evac = 0
        var stair_q = 0
        var active_floor = 0
        var max_travel = Float32(0.0)
        var sum_travel = Float32(0.0)
        var rem1 = 0
        var rem2 = 0
        var rem3 = 0
        var rem4 = 0

        for a in range(n_agents):
            var ao = a * 8
            var ax = self.egress_agents[ao + 0]
            var az = self.egress_agents[ao + 2]
            var st_a = Int(self.egress_agents[ao + 5] + Float32(0.5))
            var dist_m = self.egress_agents[ao + 6]
            var state = Int(self.egress_agents[ao + 7] + Float32(0.5))
            if dist_m > max_travel:
                max_travel = dist_m
            sum_travel += dist_m
            if state == 2:
                evac += 1
            elif state == 1:
                stair_q += 1
            else:
                active_floor += 1
                if st_a > 1 and abs(ax) < Float32(4.5) and abs(az) < Float32(4.5):
                    stair_q += 1
            if state != 2:
                if st_a <= 1:
                    rem1 += 1
                elif st_a == 2:
                    rem2 += 1
                elif st_a == 3:
                    rem3 += 1
                else:
                    rem4 += 1

        var pct = (Float32(evac) * Float32(100.0)) / Float32(max(1, n_agents))
        var ibc_pass = Float32(1.0) if (max_travel <= Float32(76.0) and peak_density <= Float32(3.8)) else Float32(0.0)
        var avg_travel = sum_travel / Float32(max(1, n_agents))
        var flow_rate = Float32(evac) / max(Float32(1.0), self.egress_time)

        self.egress_summary[0] = Float32(n_agents)
        self.egress_summary[1] = Float32(evac)
        self.egress_summary[2] = self.egress_time
        self.egress_summary[3] = max_travel
        self.egress_summary[4] = ibc_pass
        self.egress_summary[5] = peak_density
        self.egress_summary[6] = Float32(stair_q)
        self.egress_summary[7] = pct
        self.egress_summary[8] = Float32(active_floor)
        self.egress_summary[9] = avg_travel
        self.egress_summary[10] = Float32(self.egress_fire_block)
        self.egress_summary[11] = flow_rate
        self.egress_summary[12] = Float32(rem1)
        self.egress_summary[13] = Float32(rem2)
        self.egress_summary[14] = Float32(rem3)
        self.egress_summary[15] = Float32(rem4)

    def step_egress(mut self, dt_in: Float32, fire_block_exit: Int32) -> Int32:
        """Advances crowd evacuation by `dt_in` seconds with pairwise ORCA velocity-obstacle
        avoidance, static wall/column avoidance, stair descent, and live exit blocking."""
        var n_agents = Int(self.egress_count)
        if n_agents <= 0:
            return Int32(0)

        var dt = _clamp_f32(dt_in, Float32(0.005), Float32(0.10))
        self.egress_fire_block = fire_block_exit

        var any_active = False
        for a in range(n_agents):
            if Int(self.egress_agents[a * 8 + 7] + Float32(0.5)) != 2:
                any_active = True
                break
        if any_active:
            self.egress_time += dt

        var r_agent = Float32(0.34)
        var comb_r = Float32(2.0) * r_agent
        var tau = Float32(1.8)
        var inv_tau = Float32(1.0) / tau
        var peak_density = Float32(0.0)
        var n_obs = Int(self.egress_obs_count)

        # Pass 1: Compute preferred velocity + pairwise ORCA velocity adjustment
        for i in range(n_agents):
            var io = i * 8
            var state_i = Int(self.egress_agents[io + 7] + Float32(0.5))
            if state_i == 2:
                self.egress_new_v[i * 2 + 0] = Float32(0.0)
                self.egress_new_v[i * 2 + 1] = Float32(0.0)
                continue

            var xi = self.egress_agents[io + 0]
            var yi = self.egress_agents[io + 1]
            var zi = self.egress_agents[io + 2]
            var vxi = self.egress_agents[io + 3]
            var vzi = self.egress_agents[io + 4]
            var st_i = Int(self.egress_agents[io + 5] + Float32(0.5))

            var gx: Float32
            var gz: Float32
            var vmax: Float32

            if state_i == 1:
                # Descending switchback stair inside core x in [0.35, 1.95], z in [-1.5, 1.3]
                var frac_y = (yi / max(Float32(1.0), self.egress_storey_h)) - floor(yi / max(Float32(1.0), self.egress_storey_h))
                gx = Float32(1.45) if frac_y > Float32(0.5) else Float32(0.65)
                gz = Float32(-1.2) + Float32(2.5) * abs(Float32(2.0) * frac_y - Float32(1.0))
                vmax = Float32(0.78)
            elif st_i > 1:
                # Navigate from office zones -> wide open corridors -> stair core entry (1.1, 1.4)
                if xi > Float32(3.15) and zi < Float32(0.55):
                    # Exit East-North office bay around South end of partition + column (3,0)
                    gx = Float32(4.4)
                    gz = Float32(1.45)
                elif xi < Float32(-5.20) and zi > Float32(-0.25):
                    # Exit West-South office bay around North end of partition (x=-5.52, z=0.2..6.75)
                    gx = Float32(-4.2)
                    gz = Float32(-1.4)
                elif zi < Float32(-1.3) and xi > Float32(-2.7) and xi < Float32(3.15):
                    # Route around West-North open corridor around shear core
                    gx = Float32(-3.8)
                    gz = Float32(0.2)
                elif xi < Float32(-1.5) and zi > Float32(-2.2) and zi < Float32(2.0):
                    # Walk South down clear West corridor (x=-4.1, clear of column at x=-3.0)
                    gx = Float32(-4.1)
                    gz = Float32(2.7)
                else:
                    gx = Float32(1.10)
                    gz = Float32(1.40)
                vmax = Float32(1.40)
            else:
                # Ground floor (storey == 1): steer to unblocked lobby exit (z = +9.5 or z = -9.5)
                var exit_z: Float32
                if fire_block_exit == 1:
                    exit_z = Float32(-9.5)   # South lobby blocked by fire/smoke -> reroute North!
                elif fire_block_exit == 2:
                    exit_z = Float32(9.5)    # North exit blocked -> reroute South!
                else:
                    exit_z = Float32(9.5) if zi >= Float32(-0.8) else Float32(-9.5)

                # Clear interior partitions & L-shaped central shear core using wide-open NW & SE corridors
                if xi > Float32(-2.35) and xi < Float32(2.45) and zi > Float32(-2.15) and zi < Float32(2.10):
                    # Always step South out of the concave L-shaped shear-core atrium pocket first!
                    gx = Float32(0.8)
                    gz = Float32(2.85)
                elif xi > Float32(3.15) and zi < Float32(0.55):
                    gx = Float32(4.4)
                    gz = Float32(1.45)
                elif xi < Float32(-5.20) and zi > Float32(-0.25):
                    gx = Float32(-4.2)
                    gz = Float32(-1.4)
                elif exit_z > Float32(0.0) and zi < Float32(-1.5) and abs(xi) < Float32(3.1):
                    gx = Float32(-3.8)
                    gz = Float32(2.4)
                elif exit_z < Float32(0.0) and zi > Float32(-2.2) and xi > Float32(-3.2):
                    # Wide open West-North corridor around shear core & East partition!
                    if zi > Float32(1.9):
                        gx = Float32(-3.8)
                        gz = Float32(2.6)
                    else:
                        gx = Float32(4.4)
                        gz = Float32(2.6)
                elif exit_z < Float32(0.0) and zi > Float32(-2.2) and xi <= Float32(-3.2):
                    gx = Float32(-3.8)
                    gz = Float32(-3.6)
                elif abs(zi) < Float32(6.5):
                    # Aim smoothly for portal doorway (0.0, +/-7.2) first
                    gx = Float32(0.0)
                    gz = Float32(7.2) if exit_z > Float32(0.0) else Float32(-7.2)
                else:
                    gx = Float32(0.0)
                    gz = exit_z
                vmax = Float32(1.44)

            var dx_g = gx - xi
            var dz_g = gz - zi
            var dist_g = sqrt(dx_g * dx_g + dz_g * dz_g)
            var vpx = Float32(0.0)
            var vpz = Float32(0.0)
            if dist_g > Float32(0.05):
                var sp = min(vmax, dist_g / max(dt, Float32(0.15)))
                vpx = (dx_g / dist_g) * sp
                vpz = (dz_g / dist_g) * sp

            # Pairwise ORCA Velocity-Obstacle Avoidance + local bottleneck density probe
            var nvx = vpx
            var nvz = vpz
            var close_neighbors = 0

            for j in range(n_agents):
                if i == j:
                    continue
                var jo = j * 8
                var state_j = Int(self.egress_agents[jo + 7] + Float32(0.5))
                if state_j == 2:
                    continue
                var yj = self.egress_agents[jo + 1]
                if abs(yi - yj) > Float32(1.4):
                    continue
                var px = self.egress_agents[jo + 0] - xi
                var pz = self.egress_agents[jo + 2] - zi
                var d2 = px * px + pz * pz
                if d2 > Float32(6.76):  # 2.6m interaction radius
                    continue
                var d = sqrt(max(Float32(1e-5), d2))
                if d < Float32(1.5):
                    close_neighbors += 1

                var vxj = self.egress_agents[jo + 3]
                var vzj = self.egress_agents[jo + 4]
                var rvx = vxi - vxj
                var rvz = vzi - vzj

                if d < comb_r:
                    # Direct physical separation + reciprocal ORCA push
                    var nx = -px / d
                    var nz = -pz / d
                    var push = (comb_r - d) / max(dt, Float32(0.06))
                    nvx += nx * min(Float32(1.4), push * Float32(0.55))
                    nvz += nz * min(Float32(1.4), push * Float32(0.55))
                else:
                    # Truncated ORCA disk at p / tau with radius comb_r / tau
                    var wx = rvx - px * inv_tau
                    var wz = rvz - pz * inv_tau
                    var wlen = sqrt(wx * wx + wz * wz)
                    var cut_r = comb_r * inv_tau
                    if wlen < cut_r and wlen > Float32(1e-5):
                        var ux = (wx / wlen) * (cut_r - wlen)
                        var uz = (wz / wlen) * (cut_r - wlen)
                        # Half-plane reciprocal responsibility (0.5 each)
                        nvx += Float32(0.5) * ux
                        nvz += Float32(0.5) * uz
                    else:
                        # Velocity-obstacle cone check for approaching agents
                        var approach = (rvx * px + rvz * pz) / d
                        if approach > Float32(0.0):
                            var cross_v = (px * rvz - pz * rvx) / d
                            var side_clear = comb_r + Float32(0.08)
                            if abs(cross_v) < side_clear:
                                var ttc = (d - comb_r) / max(Float32(0.15), approach)
                                if ttc < tau:
                                    var sgn = Float32(1.0) if cross_v >= Float32(0.0) else Float32(-1.0)
                                    # Steer tangentially around oncoming/slower occupant
                                    var tx = (-pz / d) * sgn
                                    var tz = (px / d) * sgn
                                    var strength = ((tau - ttc) / tau) * Float32(0.55)
                                    nvx += tx * strength
                                    nvz += tz * strength

            # Local density (persons / m^2) inside 1.5m radius circle (area = pi * 1.5^2 = 7.07 m^2)
            var loc_dens = Float32(close_neighbors + 1) / Float32(7.0686)
            if loc_dens > peak_density:
                peak_density = loc_dens

            # Fruin crowd speed-density throttling
            var dens_mult = _clamp_f32(Float32(1.0) - Float32(0.16) * max(Float32(0.0), loc_dens - Float32(0.8)), Float32(0.32), Float32(1.0))

            # Static Wall / Column Obstacle Avoidance (for floor state)
            if state_i == 0:
                for oi_idx in range(n_obs):
                    var oi = oi_idx * 5
                    if Int(self.egress_obs[oi + 4]) != st_i:
                        continue
                    var ocx = self.egress_obs[oi + 0]
                    var ocz = self.egress_obs[oi + 1]
                    var ohx = self.egress_obs[oi + 2]
                    var ohz = self.egress_obs[oi + 3]
                    var clx = _clamp_f32(xi, ocx - ohx, ocx + ohx)
                    var clz = _clamp_f32(zi, ocz - ohz, ocz + ohz)
                    var ox = xi - clx
                    var oz = zi - clz
                    var od2 = ox * ox + oz * oz
                    var margin = r_agent + Float32(0.18)
                    if od2 < margin * margin:
                        var od = sqrt(max(Float32(1e-5), od2))
                        var onx = ox / od
                        var onz = oz / od
                        var rep = ((margin - od) / margin) * Float32(1.6)
                        nvx += onx * rep
                        nvz += onz * rep
                        # Smooth tangent slide around wall/column so agents never deadlock
                        var tx = -onz
                        var tz = onx
                        if tx * dx_g + tz * dz_g < Float32(0.0):
                            tx = -tx
                            tz = -tz
                        var slide = ((margin - od) / margin) * Float32(0.85)
                        nvx += tx * slide
                        nvz += tz * slide

            # Clamp final velocity magnitude
            var sp_max = vmax * dens_mult
            var nv_len = sqrt(nvx * nvx + nvz * nvz)
            if nv_len > sp_max and nv_len > Float32(1e-5):
                var sc = sp_max / nv_len
                nvx *= sc
                nvz *= sc

            self.egress_new_v[i * 2 + 0] = nvx
            self.egress_new_v[i * 2 + 1] = nvz

        # Pass 2: Integrate positions, enforce bounds, handle stair transitions & exits
        var evac_count = 0
        for i in range(n_agents):
            var io = i * 8
            var state_i = Int(self.egress_agents[io + 7] + Float32(0.5))
            if state_i == 2:
                evac_count += 1
                continue

            var xi = self.egress_agents[io + 0]
            var yi = self.egress_agents[io + 1]
            var zi = self.egress_agents[io + 2]
            var st_i = Int(self.egress_agents[io + 5] + Float32(0.5))
            var nvx = self.egress_new_v[i * 2 + 0]
            var nvz = self.egress_new_v[i * 2 + 1]

            var nx = xi + nvx * dt
            var nz = zi + nvz * dt
            var ny = yi
            var step_dist = sqrt(nvx * nvx + nvz * nvz) * dt

            if state_i == 1:
                # Stair core vertical descent (Fruin ~0.72 m/s equivalent vertical drop)
                var dy_desc = Float32(0.72) * dt
                ny = max(Float32(0.0), yi - dy_desc)
                step_dist += dy_desc * Float32(1.45)  # Diagonal flight travel length
                nx = _clamp_f32(nx, Float32(0.25), Float32(2.05))
                nz = _clamp_f32(nz, Float32(-1.60), Float32(1.45))
                st_i = max(1, Int(floor(ny / max(Float32(1.0), self.egress_storey_h))) + 1)
                if ny <= Float32(0.06):
                    ny = Float32(0.0)
                    st_i = 1
                    state_i = 0
                    nz = Float32(1.85)  # Step out into Level 1 lobby atrium
            else:
                # Floor navigation: hard push-out from solid obstacles
                for oi_idx in range(n_obs):
                    var oi = oi_idx * 5
                    if Int(self.egress_obs[oi + 4]) != st_i:
                        continue
                    var ocx = self.egress_obs[oi + 0]
                    var ocz = self.egress_obs[oi + 1]
                    var ohx = self.egress_obs[oi + 2] + r_agent
                    var ohz = self.egress_obs[oi + 3] + r_agent
                    if abs(nx - ocx) < ohx and abs(nz - ocz) < ohz:
                        if (ohx - abs(nx - ocx)) < (ohz - abs(nz - ocz)):
                            nx = ocx + (ohx if nx >= ocx else -ohx)
                        else:
                            nz = ocz + (ohz if nz >= ocz else -ohz)

                # Building envelope clamp (except ground-floor exit doorways at |x| < 1.9)
                nx = _clamp_f32(nx, self.egress_min_x + Float32(0.35), self.egress_max_x - Float32(0.35))
                if st_i > 1:
                    nz = _clamp_f32(nz, self.egress_min_z + Float32(0.35), self.egress_max_z - Float32(0.35))
                    # Enter central stair core
                    if abs(nx - Float32(1.10)) < Float32(1.35) and abs(nz - Float32(1.35)) < Float32(1.35):
                        state_i = 1
                else:
                    var in_doorway = abs(nx) < Float32(1.90)
                    if not in_doorway:
                        nz = _clamp_f32(nz, self.egress_min_z + Float32(0.35), self.egress_max_z - Float32(0.35))
                    else:
                        if fire_block_exit == 1 and nz > self.egress_max_z - Float32(0.4):
                            nz = self.egress_max_z - Float32(0.4)
                        elif fire_block_exit == 2 and nz < self.egress_min_z + Float32(0.4):
                            nz = self.egress_min_z + Float32(0.4)
                    # Check ground-floor muster exit line at z = +/-9.5
                    if abs(nz) >= Float32(9.2):
                        state_i = 2
                        evac_count += 1
                        nvx = Float32(0.0)
                        nvz = Float32(0.0)

            self.egress_agents[io + 0] = nx
            self.egress_agents[io + 1] = ny
            self.egress_agents[io + 2] = nz
            self.egress_agents[io + 3] = nvx
            self.egress_agents[io + 4] = nvz
            self.egress_agents[io + 5] = Float32(st_i)
            self.egress_agents[io + 6] += step_dist
            self.egress_agents[io + 7] = Float32(state_i)

        self._update_egress_summary(peak_density)
        return Int32(evac_count)

    # ==========================================================================
    # R13 — Whole-Life 6D Carbon (EN 15978 A1-C4/D) & Dynamic Thermal Envelope
    # ==========================================================================
    def solve_thermal_lca[o_m: Origin, o_d: Origin, o_c: Origin](
        mut self,
        elem_meta: Pointer[Int32, o_m],
        elem_data: Pointer[Float32, o_d],
        elem_carbon: Pointer[Float32, o_c],
        elem_count: Int32,
        carbon_scenario: Int32,
        sun_x: Float32,
        sun_y: Float32,
        sun_z: Float32,
        glazing_tier: Int32,
        grid_co2_g_kwh: Float32,
    ) -> Float32:
        """Computes 60-year EN 15978 lifecycle stages (A1-A3, A4-A5, B4, B6, C1-C4, D)
        and per-element dynamic solar/conductive thermal envelope heat flux (W/m^2)."""
        var n = _clamp_i(Int(elem_count), 0, MAX_ELEMS)
        for i in range(16):
            self.lca_summary[i] = Float32(0.0)
        if n <= 0:
            return Float32(0.0)

        # Normalize solar direction vector
        var slen = sqrt(sun_x * sun_x + sun_y * sun_y + sun_z * sun_z)
        var sx = sun_x
        var sy = sun_y
        var sz = sun_z
        if slen > Float32(1e-5):
            var inv_s = Float32(1.0) / slen
            sx *= inv_s
            sy *= inv_s
            sz *= inv_s
        else:
            sx = Float32(0.45)
            sy = Float32(0.75)
            sz = Float32(0.48)

        # Glazing & Envelope Thermal Tiers
        # 0 = Double Clear (U=2.60, SHGC=0.62), 1 = Triple Low-E + Shading Louvers (U=0.95, SHGC=0.28)
        var u_glass = Float32(2.60)
        var shgc = Float32(0.62)
        var shade_f = Float32(1.00)
        var u_wall = Float32(0.42)
        var u_roof = Float32(0.28)
        var glaz_emb_mult = Float32(1.00)
        if glazing_tier != 0:
            u_glass = Float32(0.95)
            shgc = Float32(0.28)
            shade_f = Float32(0.68)
            u_wall = Float32(0.22)
            u_roof = Float32(0.16)
            glaz_emb_mult = Float32(1.085)  # +8.5% upfront glass carbon for triple glazing + louvers

        # Clear-sky solar irradiance (Meinel airmass model, W/m^2)
        var dni = Float32(0.0)
        var diff_sky = Float32(0.0)
        if sy > Float32(0.02):
            var airmass = Float32(1.0) / max(Float32(0.12), sy)
            dni = Float32(920.0) * pow(Float32(0.72), min(Float32(6.0), airmass))
            diff_sky = Float32(95.0) * sy
        var delta_t = Float32(12.0)  # Design peak summer delta-T (34.5C out - 22.5C in)

        # Building bounds for outward facade normal classification
        var bminx = Float32(1e9)
        var bmaxx = Float32(-1e9)
        var bminz = Float32(1e9)
        var bmaxz = Float32(-1e9)
        var bmaxy = Float32(-1e9)
        for i in range(n):
            var fo = i * 16
            var x0 = elem_data[unsafe_offset=fo + 0]
            var y1 = elem_data[unsafe_offset=fo + 4]
            var z0 = elem_data[unsafe_offset=fo + 2]
            var x1 = elem_data[unsafe_offset=fo + 3]
            var z1 = elem_data[unsafe_offset=fo + 5]
            if x0 < bminx:
                bminx = x0
            if x1 > bmaxx:
                bmaxx = x1
            if z0 < bminz:
                bminz = z0
            if z1 > bmaxz:
                bmaxz = z1
            if y1 > bmaxy:
                bmaxy = y1
        var mid_x = Float32(0.5) * (bminx + bmaxx)
        var mid_z = Float32(0.5) * (bminz + bmaxz)
        var ext_hx = max(Float32(2.0), Float32(0.5) * (bmaxx - bminx))
        var ext_hz = max(Float32(2.0), Float32(0.5) * (bmaxz - bminz))

        var a1_a3_kg = Float32(0.0)
        var b4_kg = Float32(0.0)
        var d_credit_kg = Float32(0.0)
        var gfa_m2 = Float32(0.0)
        var env_area = Float32(0.0)
        var ua_sum = Float32(0.0)
        var solar_gain_kw = Float32(0.0)
        var cond_gain_kw = Float32(0.0)
        var glass_area_tot = Float32(0.0)

        for i in range(n):
            var mo = i * 12
            var fo = i * 16
            var st_i = elem_meta[unsafe_offset=mo + 1]
            var cls = elem_meta[unsafe_offset=mo + 3]

            var x0 = elem_data[unsafe_offset=fo + 0]
            var y0 = elem_data[unsafe_offset=fo + 1]
            var z0 = elem_data[unsafe_offset=fo + 2]
            var x1 = elem_data[unsafe_offset=fo + 3]
            var y1 = elem_data[unsafe_offset=fo + 4]
            var z1 = elem_data[unsafe_offset=fo + 5]
            var vol = max(Float32(0.001), elem_data[unsafe_offset=fo + 6])
            var area = max(Float32(0.01), elem_data[unsafe_offset=fo + 7])
            var dx = max(Float32(0.02), x1 - x0)
            var dz = max(Float32(0.02), z1 - z0)
            var cx = Float32(0.5) * (x0 + x1)
            var cz = Float32(0.5) * (z0 + z1)

            var c_kg = max(Float32(0.0), elem_carbon[unsafe_offset=i])
            if cls == CLS_CURTAIN or cls == CLS_WINDOW:
                c_kg *= glaz_emb_mult
            a1_a3_kg += c_kg

            # EN 15978 Module B4: 60-year component replacement cycles
            if cls == CLS_CURTAIN or cls == CLS_WINDOW or cls == CLS_DOOR:
                b4_kg += c_kg * Float32(1.0)    # 30-year facade glazing & door life -> 1x replacement
            elif cls == CLS_EQUIP:
                b4_kg += c_kg * Float32(2.0)    # 20-year mechanical AHU life -> 2x replacements
            elif cls == CLS_DUCT or cls == CLS_PIPE or cls == CLS_CABLE:
                b4_kg += c_kg * Float32(1.0)    # 30-year MEP distribution life -> 1x replacement

            # EN 15978 Module D: Beyond-lifecycle recycling, reuse & biogenic credit (negative kgCO2e)
            if carbon_scenario == 2 and (cls == CLS_BEAM or cls == CLS_COLUMN or cls == CLS_SLAB or cls == CLS_ROOF):
                # Biogenic carbon storage + timber reuse/recovery credit (-680 kgCO2e/m^3 CLT)
                d_credit_kg -= vol * Float32(680.0)
            elif cls == CLS_BEAM or cls == CLS_COLUMN:
                var steel_rec = Float32(0.18) if carbon_scenario == 1 else Float32(0.14)
                d_credit_kg -= c_kg * steel_rec
            elif cls == CLS_CURTAIN or cls == CLS_WINDOW or cls == CLS_DUCT or cls == CLS_PIPE:
                d_credit_kg -= c_kg * Float32(0.16)
            elif cls == CLS_SLAB or cls == CLS_FOOTING or cls == CLS_WALL:
                d_credit_kg -= c_kg * Float32(0.04)

            if cls == CLS_SLAB and st_i >= 1:
                gfa_m2 += area

            # Per-Element Dynamic Thermal Heat Flux (W/m^2)
            var flux: Float32
            if cls == CLS_CURTAIN or cls == CLS_WINDOW:
                var nx = Float32(0.0)
                var ny = Float32(0.0)
                var nz = Float32(0.0)
                if y0 >= bmaxy - Float32(2.8) and dx > Float32(2.0) and dz > Float32(2.0):
                    # Rooftop skylight crown
                    ny = Float32(1.0)
                elif dx < dz:
                    nx = Float32(1.0) if cx >= mid_x else Float32(-1.0)
                else:
                    nz = Float32(1.0) if cz >= mid_z else Float32(-1.0)
                var cos_inc = max(Float32(0.0), nx * sx + ny * sy + nz * sz)
                var i_inc = dni * cos_inc * shade_f + diff_sky
                var q_sol = i_inc * shgc
                var q_cond = u_glass * delta_t
                flux = q_sol + q_cond
                solar_gain_kw += (q_sol * area) * Float32(1e-3)
                cond_gain_kw += (q_cond * area) * Float32(1e-3)
                ua_sum += u_glass * area
                env_area += area
                glass_area_tot += area
            elif cls == CLS_ROOF or (cls == CLS_SLAB and y1 >= bmaxy - Float32(3.0)):
                var cos_inc = max(Float32(0.0), sy)
                var sol_air_dt = delta_t + (Float32(0.60) * (dni * cos_inc + diff_sky)) / Float32(22.7)
                flux = u_roof * sol_air_dt
                cond_gain_kw += (flux * area) * Float32(1e-3)
                ua_sum += u_roof * area
                env_area += area
            elif cls == CLS_WALL:
                var is_ext = (abs(cx - mid_x) > ext_hx * Float32(0.82)) or (abs(cz - mid_z) > ext_hz * Float32(0.82))
                if is_ext:
                    var nx = Float32(0.0)
                    var nz = Float32(0.0)
                    if dx < dz:
                        nx = Float32(1.0) if cx >= mid_x else Float32(-1.0)
                    else:
                        nz = Float32(1.0) if cz >= mid_z else Float32(-1.0)
                    var cos_inc = max(Float32(0.0), nx * sx + nz * sz)
                    var sol_air_dt = delta_t + (Float32(0.55) * (dni * cos_inc + diff_sky)) / Float32(22.7)
                    flux = u_wall * sol_air_dt
                    cond_gain_kw += (flux * area) * Float32(1e-3)
                    ua_sum += u_wall * area
                    env_area += area
                else:
                    flux = Float32(4.5)
            elif cls == CLS_EQUIP:
                flux = Float32(38.0)
            elif cls == CLS_DUCT or cls == CLS_PIPE:
                flux = Float32(12.0)
            else:
                flux = Float32(3.0)

            self.thermal_flux[i] = flux

        if gfa_m2 < Float32(50.0):
            gfa_m2 = Float32(840.0)
        var avg_u = ua_sum / max(Float32(1.0), env_area)
        var wwr = _clamp_f32(glass_area_tot / max(Float32(1.0), env_area), Float32(0.15), Float32(0.85))

        # Peak cooling load (kW) = Envelope (solar + conduction) + Internal (24 W/m^2) + Ventilation (6 W/m^2)
        var internal_kw = gfa_m2 * Float32(30.0e-3)
        var peak_cooling_kw = solar_gain_kw + cond_gain_kw + internal_kw

        # Annual Energy Use Intensity (kWh/m^2/yr) driven by envelope U-value, SHGC & glazing tier
        var base_plug_light = Float32(46.0)
        var hvac_eui = (avg_u * Float32(26.0)) + (shgc * shade_f * wwr * Float32(92.0)) + Float32(18.0)
        var eui_kwh_m2 = base_plug_light + hvac_eui

        # EN 15978 60-Year Whole-Life Carbon Stage Rollup (metric tonnes CO2e)
        var a1_a3_t = a1_a3_kg * Float32(1e-3)
        var a4_a5_frac = Float32(0.080) if carbon_scenario == 2 else Float32(0.110)
        var a4_a5_t = a1_a3_t * a4_a5_frac
        var b4_t = b4_kg * Float32(1e-3)

        var grid_kg_kwh = _clamp_f32(grid_co2_g_kwh, Float32(5.0), Float32(1200.0)) * Float32(1e-3)
        var b6_t = (eui_kwh_m2 * gfa_m2 * grid_kg_kwh * Float32(60.0)) * Float32(1e-3)

        var c_frac = Float32(0.032) if carbon_scenario == 2 else Float32(0.040)
        var c1_c4_t = (gfa_m2 * Float32(3.4) * Float32(1e-3)) + a1_a3_t * c_frac
        var d_credit_t = d_credit_kg * Float32(1e-3)

        var gross_60yr_t = a1_a3_t + a4_a5_t + b4_t + b6_t + c1_c4_t
        var net_60yr_t = gross_60yr_t + d_credit_t
        var kg_per_m2_yr = (net_60yr_t * Float32(1000.0)) / (gfa_m2 * Float32(60.0))
        var embodied_total_t = a1_a3_t + a4_a5_t + b4_t + c1_c4_t
        var op_share_pct = (b6_t * Float32(100.0)) / max(Float32(1.0), gross_60yr_t)

        self.lca_summary[0] = a1_a3_t
        self.lca_summary[1] = a4_a5_t
        self.lca_summary[2] = b4_t
        self.lca_summary[3] = b6_t
        self.lca_summary[4] = c1_c4_t
        self.lca_summary[5] = d_credit_t
        self.lca_summary[6] = net_60yr_t
        self.lca_summary[7] = kg_per_m2_yr
        self.lca_summary[8] = peak_cooling_kw
        self.lca_summary[9] = avg_u
        self.lca_summary[10] = solar_gain_kw
        self.lca_summary[11] = eui_kwh_m2
        self.lca_summary[12] = gfa_m2
        self.lca_summary[13] = gross_60yr_t
        self.lca_summary[14] = embodied_total_t
        self.lca_summary[15] = op_share_pct
        return net_60yr_t
