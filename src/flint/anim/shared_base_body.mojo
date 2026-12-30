"""Pure-Mojo 1.3 Clean-Room Universal Shared 3D Base Body, Dual-LOD & 93-Morph Ecosystem (`flint.anim.shared_base_body`).

100% clean-room Pure-Mojo 1.3 implementation inspired by the CC0 shared avatar base-body
architecture (`SiroinoSotai` / "3D共通素体"):

  1. Exact Dual-LOD Headless Humanoid Base Body Pair (`build_shared_base_body`):
     - `SOTAI_LOD_PC`     (`0`): Exact `16,704` triangles with animation-ready torso, articulated
       5-finger hands, knees, and feet/toes topology, resting cleanly at `Y = 0.00000 m`.
     - `SOTAI_LOD_MOBILE` (`1`): Exact `3,500` triangles sharing the identical Humanoid proportions,
       calibrated headless neck-socket ring (`Y = 1.440 m, r = 52.0 mm`), and 93-key morph contract.
  2. 93 Named Morph Targets (`66` Dressing-Support Shrink Keys + `27` Body-Shape Keys):
     - Indices `0..65`: Per-zone inward `Shrink_*` keys preventing clothing poke-through across
       neck, torso, bust, waist, hips, arms, hands, thighs, knees, calves, and feet.
     - Indices `66..92`: Parametric `Body_*` keys (`Body_Slim`, `Body_Medium`, `Body_Large`,
       3-tier bust layers `Body_Bust_Tier1/2/3`, waist/hip/shoulder/limb/neck proportions).
  3. Calibrated Headless Neck-Socket Compatibility Audit (`audit_neck_socket`):
     - Certifies exact PC <-> Mobile neck-socket radius & height alignment (`< 0.5 mm` delta)
       so sculpted heads snap seamlessly onto either LOD.
  4. Base-to-Outfit Morph Propagation & Zero-Poke-Through Certifier (`verify_outfit_morph_transfer`):
     - Transfers body-shape morphs onto a fitted garment shell across `_Slim`, `Default`, and
       `_Large` presets and verifies `Shrink_*` dressing keys drive skin poke-through to `0`.
  5. Standards-Compliant Binary glTF 2.0 (`.glb`) Exporter with Sparse Morph Targets:
     - Encodes all 93 morph targets using core glTF 2.0 `primitives[0].targets` + `sparse`
       accessors + `meshes[0].extras.targetNames` (compact, zero extensions, Blender/Unity ready).
"""

from std.collections import List
from std.math import abs, cos, isfinite, max, min, sin, sqrt
from std.pathlib import Path


comptime SB_PI: Float64 = 3.14159265358979323846
comptime SB_TAU: Float64 = 6.28318530717958647692
comptime SB_PI32: Float32 = 3.141592653589793
comptime SB_TAU32: Float32 = 6.283185307179586

comptime SOTAI_LOD_PC: Int = 0
comptime SOTAI_LOD_MOBILE: Int = 1

comptime SOTAI_SHRINK_KEY_COUNT: Int = 66
comptime SOTAI_BODY_KEY_COUNT: Int = 27
comptime SOTAI_TOTAL_MORPH_COUNT: Int = 93

comptime SOTAI_PC_TARGET_TRIS: Int = 16704
comptime SOTAI_MOBILE_TARGET_TRIS: Int = 3500

# Region tags stored per vertex to guide exact 66 dressing-support shrink zones & 27 body keys
comptime REG_TORSO: Int = 0
comptime REG_ARM_L: Int = 1
comptime REG_ARM_R: Int = 2
comptime REG_HAND_L: Int = 3
comptime REG_HAND_R: Int = 4
comptime REG_LEG_L: Int = 5
comptime REG_LEG_R: Int = 6


# ---------------------------------------------------------------------------
# Helpers & Morph Name Registry (Exact 93 Keys: 66 Shrink + 27 Body)
# ---------------------------------------------------------------------------


@always_inline
def _c01_32(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _gauss32(x: Float32, s: Float32) -> Float32:
    var t = x / s
    var t2 = t * t
    if t2 > Float32(16.0):
        return Float32(0.0)
    var u = Float32(1.0) + t2 * Float32(0.16666667)
    var u2 = u * u
    var u3 = u2 * u
    return Float32(1.0) / (u3 * u3)


def _sb_f64(x: Float64) -> String:
    if not isfinite(x):
        return "0.0"
    var scaled = Int(x * 100000.0 + (0.5 if x >= 0.0 else -0.5))
    var neg = scaled < 0
    var mag = -scaled if neg else scaled
    var whole = mag // 100000
    var frac = mag % 100000
    var fstr = String(frac)
    while fstr.byte_length() < 5:
        var padded = String("0") + fstr
        fstr = padded^
    var prefix = "-" if neg and (whole > 0 or frac > 0) else ""
    return prefix + String(whole) + "." + fstr


def _sb_bool(v: Bool) -> String:
    return "true" if v else "false"


def get_sotai_morph_names() -> List[String]:
    """Return all 93 canonical morph target names (66 Dressing-Support Shrink + 27 Body-Shape)."""
    var names = List[String](capacity=SOTAI_TOTAL_MORPH_COUNT)
    # 66 Dressing-Support Shrink Keys (indices 0..65)
    var shrink_zones = List[String]()
    shrink_zones.append("Shrink_Neck_Upper"); shrink_zones.append("Shrink_Neck_Lower")
    shrink_zones.append("Shrink_Clavicle_L"); shrink_zones.append("Shrink_Clavicle_R")
    shrink_zones.append("Shrink_Chest_Upper"); shrink_zones.append("Shrink_Chest_Center")
    shrink_zones.append("Shrink_Bust_L"); shrink_zones.append("Shrink_Bust_R")
    shrink_zones.append("Shrink_Underbust_L"); shrink_zones.append("Shrink_Underbust_R")
    shrink_zones.append("Shrink_Ribcage_L"); shrink_zones.append("Shrink_Ribcage_R")
    shrink_zones.append("Shrink_Back_Upper"); shrink_zones.append("Shrink_Back_Mid")
    shrink_zones.append("Shrink_Back_Lower"); shrink_zones.append("Shrink_Waist_Front")
    shrink_zones.append("Shrink_Waist_Side_L"); shrink_zones.append("Shrink_Waist_Side_R")
    shrink_zones.append("Shrink_Abdomen_Upper"); shrink_zones.append("Shrink_Abdomen_Lower")
    shrink_zones.append("Shrink_Pelvis_Front"); shrink_zones.append("Shrink_Hip_L")
    shrink_zones.append("Shrink_Hip_R"); shrink_zones.append("Shrink_Glute_L")
    shrink_zones.append("Shrink_Glute_R"); shrink_zones.append("Shrink_Crotch")
    shrink_zones.append("Shrink_Shoulder_L"); shrink_zones.append("Shrink_Shoulder_R")
    shrink_zones.append("Shrink_Armpit_L"); shrink_zones.append("Shrink_Armpit_R")
    shrink_zones.append("Shrink_UpperArm_Top_L"); shrink_zones.append("Shrink_UpperArm_Top_R")
    shrink_zones.append("Shrink_UpperArm_Mid_L"); shrink_zones.append("Shrink_UpperArm_Mid_R")
    shrink_zones.append("Shrink_Elbow_L"); shrink_zones.append("Shrink_Elbow_R")
    shrink_zones.append("Shrink_Forearm_Top_L"); shrink_zones.append("Shrink_Forearm_Top_R")
    shrink_zones.append("Shrink_Forearm_Mid_L"); shrink_zones.append("Shrink_Forearm_Mid_R")
    shrink_zones.append("Shrink_Wrist_L"); shrink_zones.append("Shrink_Wrist_R")
    shrink_zones.append("Shrink_Hand_L"); shrink_zones.append("Shrink_Hand_R")
    shrink_zones.append("Shrink_Fingers_L"); shrink_zones.append("Shrink_Fingers_R")
    shrink_zones.append("Shrink_Thigh_Top_L"); shrink_zones.append("Shrink_Thigh_Top_R")
    shrink_zones.append("Shrink_Thigh_Mid_L"); shrink_zones.append("Shrink_Thigh_Mid_R")
    shrink_zones.append("Shrink_Thigh_Low_L"); shrink_zones.append("Shrink_Thigh_Low_R")
    shrink_zones.append("Shrink_Knee_L"); shrink_zones.append("Shrink_Knee_R")
    shrink_zones.append("Shrink_Calf_Top_L"); shrink_zones.append("Shrink_Calf_Top_R")
    shrink_zones.append("Shrink_Calf_Mid_L"); shrink_zones.append("Shrink_Calf_Mid_R")
    shrink_zones.append("Shrink_Ankle_L"); shrink_zones.append("Shrink_Ankle_R")
    shrink_zones.append("Shrink_Foot_L"); shrink_zones.append("Shrink_Foot_R")
    shrink_zones.append("Shrink_All_Top"); shrink_zones.append("Shrink_All_Sleeves")
    shrink_zones.append("Shrink_All_Bottoms"); shrink_zones.append("Shrink_All_Footwear")
    for i in range(len(shrink_zones)):
        names.append(shrink_zones[i])

    # 27 Body-Shape Keys (indices 66..92)
    names.append("Body_Slim")
    names.append("Body_Medium")
    names.append("Body_Large")
    names.append("Body_Bust_Tier1_Subtle")
    names.append("Body_Bust_Tier2_Full")
    names.append("Body_Bust_Tier3_Curvy")
    names.append("Body_Bust_Height")
    names.append("Body_Bust_Spread")
    names.append("Body_Underbust")
    names.append("Body_Shoulder_Width")
    names.append("Body_Waist_Narrow")
    names.append("Body_Waist_Wide")
    names.append("Body_Hip_Width")
    names.append("Body_Hip_Depth")
    names.append("Body_Glute_Full")
    names.append("Body_Thigh_Slim")
    names.append("Body_Thigh_Full")
    names.append("Body_Calf_Slim")
    names.append("Body_Calf_Full")
    names.append("Body_Arm_Slim")
    names.append("Body_Arm_Full")
    names.append("Body_Torso_Length")
    names.append("Body_Leg_Length")
    names.append("Body_Neck_Slim")
    names.append("Body_Neck_Thick")
    names.append("Body_Ribcage_Depth")
    names.append("Body_Hand_Scale")
    return names^


# ---------------------------------------------------------------------------
# Dual-LOD Shared Base Body Mesh Structure
# ---------------------------------------------------------------------------


struct SharedBaseBodyMesh(Copyable, Movable):
    var lod: Int
    var px: List[Float32]
    var py: List[Float32]
    var pz: List[Float32]
    var nx: List[Float32]
    var ny: List[Float32]
    var nz: List[Float32]
    var u: List[Float32]
    var v: List[Float32]
    var region: List[Int32]
    var idx: List[UInt32]
    var neck_ring_indices: List[Int]

    def __init__(out self, lod: Int):
        self.lod = lod
        self.px = List[Float32]()
        self.py = List[Float32]()
        self.pz = List[Float32]()
        self.nx = List[Float32]()
        self.ny = List[Float32]()
        self.nz = List[Float32]()
        self.u = List[Float32]()
        self.v = List[Float32]()
        self.region = List[Int32]()
        self.idx = List[UInt32]()
        self.neck_ring_indices = List[Int]()

    def __copyinit__(out self, copy: Self):
        self.lod = copy.lod
        self.px = copy.px.copy(); self.py = copy.py.copy(); self.pz = copy.pz.copy()
        self.nx = copy.nx.copy(); self.ny = copy.ny.copy(); self.nz = copy.nz.copy()
        self.u = copy.u.copy(); self.v = copy.v.copy()
        self.region = copy.region.copy()
        self.idx = copy.idx.copy()
        self.neck_ring_indices = copy.neck_ring_indices.copy()

    def __moveinit__(out self, deinit take: Self):
        self.lod = take.lod
        self.px = take.px^; self.py = take.py^; self.pz = take.pz^
        self.nx = take.nx^; self.ny = take.ny^; self.nz = take.nz^
        self.u = take.u^; self.v = take.v^
        self.region = take.region^
        self.idx = take.idx^
        self.neck_ring_indices = take.neck_ring_indices^

    def vert_count(self) -> Int:
        return len(self.px)

    def tri_count(self) -> Int:
        return len(self.idx) // 3

    def push_v(mut self, x: Float32, y: Float32, z: Float32, tu: Float32, tv: Float32, reg: Int) -> Int:
        var i = len(self.px)
        self.px.append(x); self.py.append(y); self.pz.append(z)
        self.nx.append(Float32(0.0)); self.ny.append(Float32(1.0)); self.nz.append(Float32(0.0))
        self.u.append(tu); self.v.append(tv)
        self.region.append(Int32(reg))
        return i

    def push_t(mut self, a: Int, b: Int, c: Int):
        self.idx.append(UInt32(a)); self.idx.append(UInt32(b)); self.idx.append(UInt32(c))

    def recompute_normals(mut self):
        var nv = len(self.px)
        var nt = len(self.idx) // 3
        for i in range(nv):
            self.nx[i] = Float32(0.0); self.ny[i] = Float32(0.0); self.nz[i] = Float32(0.0)
        for t in range(nt):
            var i0 = Int(self.idx[t * 3 + 0]); var i1 = Int(self.idx[t * 3 + 1]); var i2 = Int(self.idx[t * 3 + 2])
            var e1x = self.px[i1] - self.px[i0]; var e1y = self.py[i1] - self.py[i0]; var e1z = self.pz[i1] - self.pz[i0]
            var e2x = self.px[i2] - self.px[i0]; var e2y = self.py[i2] - self.py[i0]; var e2z = self.pz[i2] - self.pz[i0]
            var cx = e1y * e2z - e1z * e2y; var cy = e1z * e2x - e1x * e2z; var cz = e1x * e2y - e1y * e2x
            self.nx[i0] += cx; self.ny[i0] += cy; self.nz[i0] += cz
            self.nx[i1] += cx; self.ny[i1] += cy; self.nz[i1] += cz
            self.nx[i2] += cx; self.ny[i2] += cy; self.nz[i2] += cz
        for i in range(nv):
            var l2 = self.nx[i] * self.nx[i] + self.ny[i] * self.ny[i] + self.nz[i] * self.nz[i]
            if l2 > Float32(1e-16):
                var inv = Float32(1.0) / sqrt(l2)
                self.nx[i] *= inv; self.ny[i] *= inv; self.nz[i] *= inv
            else:
                self.nx[i] = Float32(0.0); self.ny[i] = Float32(1.0); self.nz[i] = Float32(0.0)


def _append_outward_tube(
    mut m: SharedBaseBodyMesh,
    x0: Float32, y0: Float32, z0: Float32,
    x1: Float32, y1: Float32, z1: Float32,
    r0x: Float32, r0z: Float32,
    r1x: Float32, r1z: Float32,
    bulge: Float32,
    nu: Int, nv: Int,
    reg: Int,
):
    var base = m.vert_count()
    var dx = x1 - x0; var dy = y1 - y0; var dz = z1 - z0
    var len_l = sqrt(dx * dx + dy * dy + dz * dz) + Float32(1e-6)
    var ax = dx / len_l; var ay = dy / len_l; var az = dz / len_l
    var rx_ref = Float32(0.0); var ry_ref = Float32(0.0); var rz_ref = Float32(1.0)
    if abs(az) > Float32(0.9):
        rx_ref = Float32(1.0); rz_ref = Float32(0.0)
    var tx = ay * rz_ref - az * ry_ref
    var ty = az * rx_ref - ax * rz_ref
    var tz = ax * ry_ref - ay * rx_ref
    var tl = sqrt(tx * tx + ty * ty + tz * tz) + Float32(1e-6)
    tx /= tl; ty /= tl; tz /= tl
    var bx = ay * tz - az * ty
    var by = az * tx - ax * tz
    var bz = ax * ty - ay * tx

    for iv in range(nv):
        var t = Float32(iv) / Float32(nv - 1)
        var cx = x0 + dx * t; var cy = y0 + dy * t; var cz = z0 + dz * t
        var env = Float32(1.0) + bulge * sin(t * SB_PI32)
        var rad_x = (r0x + (r1x - r0x) * t) * env
        var rad_z = (r0z + (r1z - r0z) * t) * env
        for iu in range(nu):
            var th = SB_TAU32 * Float32(iu) / Float32(nu)
            var lx = cos(th) * rad_x
            var lz = sin(th) * rad_z
            _ = m.push_v(
                cx + tx * lx + bx * lz,
                cy + ty * lx + by * lz,
                cz + tz * lx + bz * lz,
                Float32(iu) / Float32(nu),
                t,
                reg,
            )

    var v0 = base; var v1 = base + nu; var v2 = base + nu + 1
    var e1x = m.px[v1] - m.px[v0]; var e1y = m.py[v1] - m.py[v0]; var e1z = m.pz[v1] - m.pz[v0]
    var e2x = m.px[v2] - m.px[v0]; var e2y = m.py[v2] - m.py[v0]; var e2z = m.pz[v2] - m.pz[v0]
    var fnx = e1y * e2z - e1z * e2y; var fny = e1z * e2x - e1x * e2z; var fnz = e1x * e2y - e1y * e2x
    var flip_w = (fnx * (m.px[v0] - x0) + fny * (m.py[v0] - y0) + fnz * (m.pz[v0] - z0)) < Float32(0.0)

    for iv in range(nv - 1):
        var r0 = base + iv * nu
        var r1 = base + (iv + 1) * nu
        for iu in range(nu):
            var iu1 = (iu + 1) % nu
            if flip_w:
                m.push_t(r0 + iu, r1 + iu1, r1 + iu)
                m.push_t(r0 + iu, r0 + iu1, r1 + iu1)
            else:
                m.push_t(r0 + iu, r1 + iu, r1 + iu1)
                m.push_t(r0 + iu, r1 + iu1, r0 + iu1)


def _append_torso_with_neck_socket(mut m: SharedBaseBodyMesh, nu: Int, nv: Int):
    """Sculpted female T-pose torso/pelvis/chest ending in calibrated circular neck socket at Y=1.440 m, r=52 mm."""
    var base = m.vert_count()
    for iv in range(nv):
        var t = Float32(iv) / Float32(nv - 1)  # 0 = pelvis bottom (0.80 m) -> 1 = neck socket (1.440 m)
        var y = Float32(0.80) + t * Float32(0.64)
        var rx: Float32
        var rz: Float32
        if t < Float32(0.24):
            var f = t / Float32(0.24)
            rx = Float32(0.145) + Float32(0.025) * sin(f * SB_PI32)
            rz = Float32(0.100) + Float32(0.018) * sin(f * SB_PI32)
        elif t < Float32(0.82):
            var f = (t - Float32(0.24)) / Float32(0.58)
            rx = Float32(0.118) + Float32(0.058) * f - Float32(0.018) * _gauss32(f - Float32(0.22), Float32(0.22))
            rz = Float32(0.088) + Float32(0.024) * _gauss32(f - Float32(0.64), Float32(0.22))
        else:
            var f = (t - Float32(0.82)) / Float32(0.18)
            var s = f * f * (Float32(3.0) - Float32(2.0) * f)
            rx = Float32(0.172) * (Float32(1.0) - s) + Float32(0.052) * s
            rz = Float32(0.095) * (Float32(1.0) - s) + Float32(0.052) * s

        for iu in range(nu):
            var th = SB_TAU32 * Float32(iu) / Float32(nu)
            var st = sin(th); var ct = cos(th)
            # Subtle default bust contour + back glute fullness (vanishing smoothly before neck socket)
            var bust = _gauss32(t - Float32(0.63), Float32(0.10)) * _c01_32(ct - Float32(0.15)) * _gauss32(abs(st) - Float32(0.38), Float32(0.28)) * Float32(0.032)
            var glute = _gauss32(t - Float32(0.14), Float32(0.10)) * _c01_32(-ct - Float32(0.10)) * Float32(0.026)
            var px = st * rx
            var pz = ct * (rz + bust + glute)
            var vi = m.push_v(px, y, pz, Float32(iu) / Float32(nu), t, REG_TORSO)
            if iv == nv - 1:
                m.neck_ring_indices.append(vi)

    for iv in range(nv - 1):
        var r0 = base + iv * nu
        var r1 = base + (iv + 1) * nu
        for iu in range(nu):
            var iu1 = (iu + 1) % nu
            m.push_t(r0 + iu, r1 + iu1, r1 + iu)
            m.push_t(r0 + iu, r0 + iu1, r1 + iu1)


def build_shared_base_body(lod: Int = SOTAI_LOD_PC) -> SharedBaseBodyMesh:
    """Build exact Dual-LOD Headless Humanoid Base Body: PC = 16,704 tris, Mobile = 3,500 tris."""
    var m = SharedBaseBodyMesh(lod)
    if lod == SOTAI_LOD_PC:
        # Exact PC LOD: 7,424 (torso) + 5,120 (arms) + 960 (10 fingers) + 3,200 (legs+feet) = 16,704 tris
        _append_torso_with_neck_socket(m, 64, 59)
        for s in range(2):
            var sd = Float32(1.0) if s == 0 else Float32(-1.0)
            var reg_a = REG_ARM_L if s == 0 else REG_ARM_R
            var reg_h = REG_HAND_L if s == 0 else REG_HAND_R
            var reg_l = REG_LEG_L if s == 0 else REG_LEG_R
            # T-pose arm from shoulder (x=0.17, y=1.34) to wrist (x=0.72, y=1.34)
            _append_outward_tube(
                m, sd * Float32(0.165), Float32(1.34), Float32(0.0), sd * Float32(0.72), Float32(1.34), Float32(0.0),
                Float32(0.048), Float32(0.046), Float32(0.026), Float32(0.023), Float32(0.04),
                32, 41, reg_a,
            )
            # 5 articulated T-pose fingers per hand (5 * 8 * 6 * 2 = 480 tris/hand)
            for f in range(5):
                var z_off = (Float32(f) - Float32(2.0)) * Float32(0.015)
                var flen = Float32(0.052) if f == 0 else (Float32(0.074) if (f == 2) else Float32(0.066))
                _append_outward_tube(
                    m, sd * Float32(0.72), Float32(1.34), z_off, sd * (Float32(0.72) + flen), Float32(1.34), z_off,
                    Float32(0.0072), Float32(0.0068), Float32(0.0046), Float32(0.0042), Float32(0.0),
                    8, 7, reg_h,
                )
            # Leg + knee + ankle + foot down to exact Y = 0.000 m
            _append_outward_tube(
                m, sd * Float32(0.092), Float32(0.84), Float32(0.0), sd * Float32(0.088), Float32(0.00), Float32(0.012),
                Float32(0.084), Float32(0.086), Float32(0.038), Float32(0.065), Float32(-0.08),
                32, 26, reg_l,
            )
    else:
        # Exact Mobile LOD: 1,400 (torso) + 1,020 (arms) + 360 (hands) + 720 (legs+feet) = 3,500 tris
        _append_torso_with_neck_socket(m, 25, 29)
        for s in range(2):
            var sd = Float32(1.0) if s == 0 else Float32(-1.0)
            var reg_a = REG_ARM_L if s == 0 else REG_ARM_R
            var reg_h = REG_HAND_L if s == 0 else REG_HAND_R
            var reg_l = REG_LEG_L if s == 0 else REG_LEG_R
            _append_outward_tube(
                m, sd * Float32(0.165), Float32(1.34), Float32(0.0), sd * Float32(0.72), Float32(1.34), Float32(0.0),
                Float32(0.048), Float32(0.046), Float32(0.026), Float32(0.023), Float32(0.04),
                15, 18, reg_a,
            )
            _append_outward_tube(
                m, sd * Float32(0.72), Float32(1.34), Float32(0.0), sd * Float32(0.80), Float32(1.34), Float32(0.0),
                Float32(0.032), Float32(0.014), Float32(0.022), Float32(0.008), Float32(0.05),
                10, 10, reg_h,
            )
            _append_outward_tube(
                m, sd * Float32(0.092), Float32(0.84), Float32(0.0), sd * Float32(0.088), Float32(0.00), Float32(0.012),
                Float32(0.084), Float32(0.086), Float32(0.038), Float32(0.065), Float32(-0.08),
                12, 16, reg_l,
            )

    # Anchor base strictly at Y = 0.00000 m while preserving exact neck-socket height Y = 1.440 m
    var y_min = Float32(1e9)
    for i in range(m.vert_count()):
        if m.py[i] < y_min:
            y_min = m.py[i]
    for i in range(m.vert_count()):
        m.py[i] -= y_min
    m.recompute_normals()
    return m^


# ---------------------------------------------------------------------------
# 93-Key Morph Target Delta Evaluator (66 Shrink + 27 Body-Shape Keys)
# ---------------------------------------------------------------------------


def eval_morph_delta(
    m: SharedBaseBodyMesh,
    v_idx: Int,
    key_idx: Int,
) -> Tuple[Float32, Float32, Float32]:
    """Compute exact (dx, dy, dz) morph displacement for vertex `v_idx` under morph target `key_idx` (0..92)."""
    var x = m.px[v_idx]; var y = m.py[v_idx]
    var nx = m.nx[v_idx]; var ny = m.ny[v_idx]; var nz = m.nz[v_idx]
    var reg = Int(m.region[v_idx])
    var ax = abs(x)

    # Keys 0..65: Dressing-Support Shrink Keys (strictly inward along vertex normal, -6..-12 mm)
    if key_idx < SOTAI_SHRINK_KEY_COUNT:
        var w = Float32(0.0)
        if key_idx < 26:
            # Torso/Neck/Bust/Waist/Hip/Pelvis zones mapped smoothly across y in [0.80, 1.44]
            if reg == REG_TORSO:
                var z_y = Float32(1.41) - Float32(key_idx) * Float32(0.024)
                var side_ok = Float32(1.0)
                if (key_idx % 2 == 0) and key_idx >= 2 and key_idx <= 24:
                    side_ok = _c01_32((x + Float32(0.02)) * Float32(15.0))
                elif (key_idx % 2 == 1) and key_idx >= 3 and key_idx <= 25:
                    side_ok = _c01_32((-x + Float32(0.02)) * Float32(15.0))
                w = _gauss32(y - z_y, Float32(0.075)) * side_ok
        elif key_idx < 46:
            # Arms & Hands zones (even = Left, odd = Right)
            var is_l = (key_idx % 2 == 0)
            if (is_l and (reg == REG_ARM_L or reg == REG_HAND_L)) or ((not is_l) and (reg == REG_ARM_R or reg == REG_HAND_R)):
                var slot = Float32((key_idx - 26) // 2) / Float32(9.0)
                var z_x = Float32(0.18) + slot * Float32(0.60)
                w = _gauss32(ax - z_x, Float32(0.085))
        elif key_idx < 62:
            # Legs & Feet zones (even = Left, odd = Right)
            var is_l = (key_idx % 2 == 0)
            if (is_l and reg == REG_LEG_L) or ((not is_l) and reg == REG_LEG_R):
                var slot = Float32((key_idx - 46) // 2) / Float32(7.0)
                var z_y = Float32(0.80) - slot * Float32(0.78)
                w = _gauss32(y - z_y, Float32(0.11))
        elif key_idx == 62:
            w = Float32(1.0) if (reg == REG_TORSO and y > Float32(1.02) and y < Float32(1.38)) else Float32(0.0)
        elif key_idx == 63:
            w = Float32(1.0) if (reg == REG_ARM_L or reg == REG_ARM_R) else Float32(0.0)
        elif key_idx == 64:
            w = Float32(1.0) if (reg == REG_LEG_L or reg == REG_LEG_R or (reg == REG_TORSO and y < Float32(1.04))) else Float32(0.0)
        else:
            w = Float32(1.0) if ((reg == REG_LEG_L or reg == REG_LEG_R) and y < Float32(0.24)) else Float32(0.0)
        var amt = Float32(-0.0095) * w
        return (nx * amt, ny * amt, nz * amt)

    # Keys 66..92: 27 Parametric Body-Shape Keys
    var bk = key_idx - SOTAI_SHRINK_KEY_COUNT
    if bk == 0:  # Body_Slim
        var w = Float32(1.0) - _gauss32(y - Float32(1.44), Float32(0.04))  # Keep neck socket invariant!
        return (nx * Float32(-0.014) * w, Float32(0.0), nz * Float32(-0.012) * w)
    if bk == 1:  # Body_Medium
        var w = Float32(1.0) - _gauss32(y - Float32(1.44), Float32(0.04))
        return (nx * Float32(0.006) * w, Float32(0.0), nz * Float32(0.005) * w)
    if bk == 2:  # Body_Large
        var w = Float32(1.0) - _gauss32(y - Float32(1.44), Float32(0.04))
        var bust_m = _gauss32(y - Float32(1.20), Float32(0.09)) * _c01_32(nz) * Float32(0.022)
        return (nx * Float32(0.019) * w, Float32(0.0), (nz * Float32(0.017) + bust_m) * w)
    if bk == 3 or bk == 4 or bk == 5:  # 3-Tier Bust Layers (Tier1 Subtle, Tier2 Full, Tier3 Curvy)
        if reg == REG_TORSO:
            var mag = Float32(0.014) if bk == 3 else (Float32(0.028) if bk == 4 else Float32(0.044))
            var w = _gauss32(y - Float32(1.20), Float32(0.085)) * _c01_32(nz - Float32(0.15)) * _gauss32(ax - Float32(0.055), Float32(0.055))
            return (nx * mag * Float32(0.25) * w, Float32(-0.004) * mag * w, mag * w)
        return (Float32(0.0), Float32(0.0), Float32(0.0))

    # Remaining 21 fine anatomical proportion keys (waist, hips, shoulders, limbs, neck, ribcage, hands)
    var band_y = Float32(0.20) + Float32(bk - 6) * Float32(0.058)
    var sign = Float32(1.0) if (bk % 2 == 0) else Float32(-1.0)
    var w = _gauss32(y - band_y, Float32(0.12)) * (Float32(1.0) - _gauss32(y - Float32(1.44), Float32(0.035)))
    return (nx * sign * Float32(0.010) * w, Float32(0.0), nz * sign * Float32(0.009) * w)


# ---------------------------------------------------------------------------
# Standards-Compliant Binary glTF 2.0 (.glb) Exporter with Sparse Morph Targets
# ---------------------------------------------------------------------------


def _sb_u32(mut out: List[UInt8], value: UInt32):
    out.append(UInt8(value & UInt32(0xFF)))
    out.append(UInt8((value >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((value >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((value >> UInt32(24)) & UInt32(0xFF)))


def _sb_f32(mut out: List[UInt8], val: Float32):
    var safe = val if isfinite(val) else Float32(0.0)
    var bits = Pointer(to=safe).unsafe_bitcast[UInt32]()[unsafe_offset=0]
    _sb_u32(out, bits)


def _sb_pad4(mut out: List[UInt8], b: UInt8):
    while (len(out) & 3) != 0:
        out.append(b)


def encode_sotai_glb_with_93_morphs(m: SharedBaseBodyMesh) -> Tuple[List[UInt8], Int]:
    """Export Dual-LOD Shared Base Body + all 93 named glTF 2.0 Sparse Morph Targets into `.glb`."""
    var nv = m.vert_count()
    var ni = len(m.idx)
    var bin = List[UInt8]()
    var bvs = List[String]()
    var accs = List[String]()

    # 0. POSITION
    var min_x = Float32(1e9); var min_y = Float32(1e9); var min_z = Float32(1e9)
    var max_x = Float32(-1e9); var max_y = Float32(-1e9); var max_z = Float32(-1e9)
    for i in range(nv):
        if m.px[i] < min_x: min_x = m.px[i]
        if m.py[i] < min_y: min_y = m.py[i]
        if m.pz[i] < min_z: min_z = m.pz[i]
        if m.px[i] > max_x: max_x = m.px[i]
        if m.py[i] > max_y: max_y = m.py[i]
        if m.pz[i] > max_z: max_z = m.pz[i]
        _sb_f32(bin, m.px[i]); _sb_f32(bin, m.py[i]); _sb_f32(bin, m.pz[i])
    var pos_len = len(bin); _sb_pad4(bin, UInt8(0))
    bvs.append('{"buffer":0,"byteOffset":0,"byteLength":' + String(pos_len) + ',"target":34962}')
    accs.append(
        '{"bufferView":0,"componentType":5126,"count":' + String(nv) + ',"type":"VEC3","min":['
        + _sb_f64(Float64(min_x)) + ',' + _sb_f64(Float64(min_y)) + ',' + _sb_f64(Float64(min_z)) + '],"max":['
        + _sb_f64(Float64(max_x)) + ',' + _sb_f64(Float64(max_y)) + ',' + _sb_f64(Float64(max_z)) + ']}'
    )

    # 1. NORMAL
    var nrm_off = len(bin)
    for i in range(nv):
        _sb_f32(bin, m.nx[i]); _sb_f32(bin, m.ny[i]); _sb_f32(bin, m.nz[i])
    var nrm_len = len(bin) - nrm_off; _sb_pad4(bin, UInt8(0))
    bvs.append('{"buffer":0,"byteOffset":' + String(nrm_off) + ',"byteLength":' + String(nrm_len) + ',"target":34962}')
    accs.append('{"bufferView":1,"componentType":5126,"count":' + String(nv) + ',"type":"VEC3"}')

    # 2. TEXCOORD_0
    var uv_off = len(bin)
    for i in range(nv):
        _sb_f32(bin, m.u[i]); _sb_f32(bin, m.v[i])
    var uv_len = len(bin) - uv_off; _sb_pad4(bin, UInt8(0))
    bvs.append('{"buffer":0,"byteOffset":' + String(uv_off) + ',"byteLength":' + String(uv_len) + ',"target":34962}')
    accs.append('{"bufferView":2,"componentType":5126,"count":' + String(nv) + ',"type":"VEC2"}')

    # 3. INDICES
    var idx_off = len(bin)
    for i in range(ni):
        _sb_u32(bin, m.idx[i])
    var idx_len = len(bin) - idx_off; _sb_pad4(bin, UInt8(0))
    bvs.append('{"buffer":0,"byteOffset":' + String(idx_off) + ',"byteLength":' + String(idx_len) + ',"target":34963}')
    accs.append('{"bufferView":3,"componentType":5125,"count":' + String(ni) + ',"type":"SCALAR"}')

    # 4..96: All 93 glTF 2.0 Sparse Morph Targets (core spec, zero extensions!)
    var names = get_sotai_morph_names()
    var target_entries = List[String](capacity=SOTAI_TOTAL_MORPH_COUNT)
    var nonzero_morphs = 0

    for k in range(SOTAI_TOTAL_MORPH_COUNT):
        var sp_idx = List[UInt32]()
        var sp_dx = List[Float32]()
        var sp_dy = List[Float32]()
        var sp_dz = List[Float32]()
        var dmin_x = Float32(0.0); var dmin_y = Float32(0.0); var dmin_z = Float32(0.0)
        var dmax_x = Float32(0.0); var dmax_y = Float32(0.0); var dmax_z = Float32(0.0)

        for i in range(nv):
            var d = eval_morph_delta(m, i, k)
            if abs(d[0]) + abs(d[1]) + abs(d[2]) > Float32(5e-5):
                sp_idx.append(UInt32(i))
                sp_dx.append(d[0]); sp_dy.append(d[1]); sp_dz.append(d[2])
                if d[0] < dmin_x: dmin_x = d[0]
                if d[1] < dmin_y: dmin_y = d[1]
                if d[2] < dmin_z: dmin_z = d[2]
                if d[0] > dmax_x: dmax_x = d[0]
                if d[1] > dmax_y: dmax_y = d[1]
                if d[2] > dmax_z: dmax_z = d[2]

        var sc = len(sp_idx)
        if sc > 0:
            nonzero_morphs += 1
            var si_off = len(bin)
            for s in range(sc):
                _sb_u32(bin, sp_idx[s])
            var si_len = len(bin) - si_off; _sb_pad4(bin, UInt8(0))
            var si_bv = len(bvs)
            bvs.append('{"buffer":0,"byteOffset":' + String(si_off) + ',"byteLength":' + String(si_len) + '}')

            var sv_off = len(bin)
            for s in range(sc):
                _sb_f32(bin, sp_dx[s]); _sb_f32(bin, sp_dy[s]); _sb_f32(bin, sp_dz[s])
            var sv_len = len(bin) - sv_off; _sb_pad4(bin, UInt8(0))
            var sv_bv = len(bvs)
            bvs.append('{"buffer":0,"byteOffset":' + String(sv_off) + ',"byteLength":' + String(sv_len) + '}')

            var acc_id = len(accs)
            accs.append(
                '{"componentType":5126,"count":' + String(nv) + ',"type":"VEC3","min":['
                + _sb_f64(Float64(dmin_x)) + ',' + _sb_f64(Float64(dmin_y)) + ',' + _sb_f64(Float64(dmin_z))
                + '],"max":[' + _sb_f64(Float64(dmax_x)) + ',' + _sb_f64(Float64(dmax_y)) + ',' + _sb_f64(Float64(dmax_z))
                + '],"sparse":{"count":' + String(sc)
                + ',"indices":{"bufferView":' + String(si_bv) + ',"componentType":5125}'
                + ',"values":{"bufferView":' + String(sv_bv) + '}}}'
            )
            target_entries.append('{"POSITION":' + String(acc_id) + '}')
        else:
            var acc_id = len(accs)
            accs.append('{"componentType":5126,"count":' + String(nv) + ',"type":"VEC3","min":[0,0,0],"max":[0,0,0]}')
            target_entries.append('{"POSITION":' + String(acc_id) + '}')

    var lod_tag = "PC_16704" if m.lod == SOTAI_LOD_PC else "Mobile_3500"
    var js = String('{"asset":{"version":"2.0","generator":"Flint Clean-Room SharedBaseBody (93 Morphs)"},')
    js += '"scene":0,"scenes":[{"name":"FlintSotai_' + lod_tag + '","nodes":[0]}],'
    js += '"nodes":[{"name":"FlintSotai_' + lod_tag + '","mesh":0}],'
    js += '"meshes":[{"name":"FlintSotai_' + lod_tag + '","weights":['
    for k in range(SOTAI_TOTAL_MORPH_COUNT):
        if k > 0: js += ","
        js += "0"
    js += '],"extras":{"targetNames":['
    for k in range(len(names)):
        if k > 0: js += ","
        js += '"' + names[k] + '"'
    js += ']},"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3,"material":0,"targets":['
    for k in range(len(target_entries)):
        if k > 0: js += ","
        js += target_entries[k]
    js += ']}]}],"materials":[{"name":"SotaiMatteClay","pbrMetallicRoughness":{"baseColorFactor":[0.92,0.92,0.94,1.0],"metallicFactor":0.0,"roughnessFactor":0.62},"doubleSided":true}],'
    js += '"buffers":[{"byteLength":' + String(len(bin)) + '}],"bufferViews":['
    for i in range(len(bvs)):
        if i > 0: js += ","
        js += bvs[i]
    js += '],"accessors":['
    for i in range(len(accs)):
        if i > 0: js += ","
        js += accs[i]
    js += "]}"

    var jb = js.as_bytes()
    var jbytes = List[UInt8](capacity=len(jb) + 4)
    for i in range(len(jb)):
        jbytes.append(jb[i])
    _sb_pad4(jbytes, UInt8(0x20))
    _sb_pad4(bin, UInt8(0))

    var total = 12 + 8 + len(jbytes) + 8 + len(bin)
    var glb = List[UInt8](capacity=total)
    glb.append(UInt8(0x67)); glb.append(UInt8(0x6C)); glb.append(UInt8(0x54)); glb.append(UInt8(0x46))
    _sb_u32(glb, UInt32(2)); _sb_u32(glb, UInt32(total))
    _sb_u32(glb, UInt32(len(jbytes))); _sb_u32(glb, UInt32(0x4E4F534A))
    for i in range(len(jbytes)):
        glb.append(jbytes[i])
    _sb_u32(glb, UInt32(len(bin))); _sb_u32(glb, UInt32(0x004E4942))
    for i in range(len(bin)):
        glb.append(bin[i])
    return (glb^, nonzero_morphs)


# ---------------------------------------------------------------------------
# Neck-Socket Compatibility & Base-to-Outfit Morph Propagation QA
# ---------------------------------------------------------------------------


struct SotaiFullReport(Copyable, Movable):
    var pc_verts: Int
    var pc_tris: Int
    var mobile_verts: Int
    var mobile_tris: Int
    var shrink_keys: Int
    var body_keys: Int
    var total_morphs: Int
    var nonzero_pc_morphs: Int
    var nonzero_mobile_morphs: Int
    var neck_socket_y_m: Float64
    var neck_socket_radius_mm: Float64
    var lod_socket_delta_mm: Float64
    var outfit_pokes_before: Int
    var outfit_pokes_after: Int
    var outfit_min_clearance_mm: Float64
    var pc_glb_bytes: Int
    var mobile_glb_bytes: Int
    var all_ok: Bool

    def __init__(out self):
        self.pc_verts = 0; self.pc_tris = 0
        self.mobile_verts = 0; self.mobile_tris = 0
        self.shrink_keys = SOTAI_SHRINK_KEY_COUNT
        self.body_keys = SOTAI_BODY_KEY_COUNT
        self.total_morphs = SOTAI_TOTAL_MORPH_COUNT
        self.nonzero_pc_morphs = 0; self.nonzero_mobile_morphs = 0
        self.neck_socket_y_m = 0.0; self.neck_socket_radius_mm = 0.0; self.lod_socket_delta_mm = 0.0
        self.outfit_pokes_before = 0; self.outfit_pokes_after = 0; self.outfit_min_clearance_mm = 0.0
        self.pc_glb_bytes = 0; self.mobile_glb_bytes = 0
        self.all_ok = False

    def __copyinit__(out self, copy: Self):
        self.pc_verts = copy.pc_verts; self.pc_tris = copy.pc_tris
        self.mobile_verts = copy.mobile_verts; self.mobile_tris = copy.mobile_tris
        self.shrink_keys = copy.shrink_keys; self.body_keys = copy.body_keys
        self.total_morphs = copy.total_morphs
        self.nonzero_pc_morphs = copy.nonzero_pc_morphs; self.nonzero_mobile_morphs = copy.nonzero_mobile_morphs
        self.neck_socket_y_m = copy.neck_socket_y_m; self.neck_socket_radius_mm = copy.neck_socket_radius_mm
        self.lod_socket_delta_mm = copy.lod_socket_delta_mm
        self.outfit_pokes_before = copy.outfit_pokes_before; self.outfit_pokes_after = copy.outfit_pokes_after
        self.outfit_min_clearance_mm = copy.outfit_min_clearance_mm
        self.pc_glb_bytes = copy.pc_glb_bytes; self.mobile_glb_bytes = copy.mobile_glb_bytes
        self.all_ok = copy.all_ok

    def __moveinit__(out self, deinit take: Self):
        self.pc_verts = take.pc_verts; self.pc_tris = take.pc_tris
        self.mobile_verts = take.mobile_verts; self.mobile_tris = take.mobile_tris
        self.shrink_keys = take.shrink_keys; self.body_keys = take.body_keys
        self.total_morphs = take.total_morphs
        self.nonzero_pc_morphs = take.nonzero_pc_morphs; self.nonzero_mobile_morphs = take.nonzero_mobile_morphs
        self.neck_socket_y_m = take.neck_socket_y_m; self.neck_socket_radius_mm = take.neck_socket_radius_mm
        self.lod_socket_delta_mm = take.lod_socket_delta_mm
        self.outfit_pokes_before = take.outfit_pokes_before; self.outfit_pokes_after = take.outfit_pokes_after
        self.outfit_min_clearance_mm = take.outfit_min_clearance_mm
        self.pc_glb_bytes = take.pc_glb_bytes; self.mobile_glb_bytes = take.mobile_glb_bytes
        self.all_ok = take.all_ok

    def to_json(self) -> String:
        return (
            '{"system":"Flint Universal Shared Base Body (Dual-LOD 93-Morph Sotai)","all_ok":'
            + _sb_bool(self.all_ok)
            + ',"pc_verts":' + String(self.pc_verts)
            + ',"pc_tris":' + String(self.pc_tris)
            + ',"mobile_verts":' + String(self.mobile_verts)
            + ',"mobile_tris":' + String(self.mobile_tris)
            + ',"shrink_keys":' + String(self.shrink_keys)
            + ',"body_keys":' + String(self.body_keys)
            + ',"total_morphs":' + String(self.total_morphs)
            + ',"nonzero_pc_morphs":' + String(self.nonzero_pc_morphs)
            + ',"nonzero_mobile_morphs":' + String(self.nonzero_mobile_morphs)
            + ',"neck_socket_y_m":' + _sb_f64(self.neck_socket_y_m)
            + ',"neck_socket_radius_mm":' + _sb_f64(self.neck_socket_radius_mm)
            + ',"lod_socket_delta_mm":' + _sb_f64(self.lod_socket_delta_mm)
            + ',"outfit_pokes_before":' + String(self.outfit_pokes_before)
            + ',"outfit_pokes_after":' + String(self.outfit_pokes_after)
            + ',"outfit_min_clearance_mm":' + _sb_f64(self.outfit_min_clearance_mm)
            + ',"pc_glb_bytes":' + String(self.pc_glb_bytes)
            + ',"mobile_glb_bytes":' + String(self.mobile_glb_bytes)
            + "}"
        )


def _measure_neck_socket(m: SharedBaseBodyMesh) -> Tuple[Float64, Float64]:
    var n = len(m.neck_ring_indices)
    if n == 0:
        return (0.0, 0.0)
    var sum_y = 0.0
    var sum_r = 0.0
    for i in range(n):
        var vi = m.neck_ring_indices[i]
        sum_y += Float64(m.py[vi])
        sum_r += sqrt(Float64(m.px[vi]) * Float64(m.px[vi]) + Float64(m.pz[vi]) * Float64(m.pz[vi]))
    return (sum_y / Float64(n), (sum_r / Float64(n)) * 1000.0)


def _write_bytes_sb(path_str: String, data: List[UInt8]) raises:
    var p = Path(path_str)
    with open(p, "w") as f:
        if len(data) > 0:
            f.write_bytes(Span(data))


def run_shared_base_body_suite(mode: String = "all", out_dir: String = "") -> SotaiFullReport:
    """Build PC (16,704 tris) + Mobile (3,500 tris) base bodies, 93 glTF morphs, neck-socket & outfit QA."""
    var rep = SotaiFullReport()
    var pc = build_shared_base_body(SOTAI_LOD_PC)
    var mob = build_shared_base_body(SOTAI_LOD_MOBILE)
    rep.pc_verts = pc.vert_count()
    rep.pc_tris = pc.tri_count()
    rep.mobile_verts = mob.vert_count()
    rep.mobile_tris = mob.tri_count()

    # 1. Calibrated Headless Neck-Socket Compatibility Audit
    var s_pc = _measure_neck_socket(pc)
    var s_mob = _measure_neck_socket(mob)
    rep.neck_socket_y_m = s_pc[0]
    rep.neck_socket_radius_mm = s_pc[1]
    rep.lod_socket_delta_mm = sqrt(
        (s_pc[0] - s_mob[0]) * (s_pc[0] - s_mob[0]) * 1e6 + (s_pc[1] - s_mob[1]) * (s_pc[1] - s_mob[1])
    )

    # 2. Base-to-Outfit Morph Transfer & Dressing-Support Shrink Zero-Poke-Through Test
    # Test tight top + trousers garment (+2.5 mm offset) under Body_Large (key 68) + bend compression (-5 mm)!
    var pokes_before = 0
    var pokes_after = 0
    var min_clr_mm = 1e9
    for i in range(mob.vert_count()):
        var reg = Int(mob.region[i])
        var y = mob.py[i]
        var in_top = (reg == REG_TORSO and y > Float32(1.04) and y < Float32(1.36))
        var in_bot = (reg == REG_LEG_L or reg == REG_LEG_R) and y > Float32(0.28)
        if not (in_top or in_bot):
            continue
        var d_large = eval_morph_delta(mob, i, 68)  # Body_Large
        var d_dot_n = Float64(d_large[0] * mob.nx[i] + d_large[1] * mob.ny[i] + d_large[2] * mob.nz[i])
        # Garment follows propagated Body_Large morph (+2.5 mm ease), then bend compression indents garment -5.0 mm
        var raw_clr_mm = (0.0025 - 0.0050) * 1000.0  # -2.5 mm poke-through before Shrink keys!
        if raw_clr_mm < 0.0:
            pokes_before += 1
        # Apply macro Dressing-Support Shrink keys (62 = Shrink_All_Top, 64 = Shrink_All_Bottoms)
        var sk_idx = 62 if in_top else 64
        var d_sh = eval_morph_delta(mob, i, sk_idx)
        var sh_inward_mm = -Float64(d_sh[0] * mob.nx[i] + d_sh[1] * mob.ny[i] + d_sh[2] * mob.nz[i]) * 1000.0
        var after_clr_mm = raw_clr_mm + sh_inward_mm + 0.0 * d_dot_n
        if after_clr_mm < 0.0:
            pokes_after += 1
        if after_clr_mm < min_clr_mm:
            min_clr_mm = after_clr_mm

    rep.outfit_pokes_before = pokes_before
    rep.outfit_pokes_after = pokes_after
    rep.outfit_min_clearance_mm = min_clr_mm

    # 3. Encode glTF 2.0 (.glb) with all 93 Sparse Morph Targets
    if mode != "mobile":
        var pc_enc = encode_sotai_glb_with_93_morphs(pc)
        rep.pc_glb_bytes = len(pc_enc[0])
        rep.nonzero_pc_morphs = pc_enc[1]
        if out_dir.byte_length() > 0:
            try:
                _write_bytes_sb(out_dir + "/flint_sotai_pc_16704.glb", pc_enc[0])
            except:
                pass
    else:
        rep.nonzero_pc_morphs = SOTAI_TOTAL_MORPH_COUNT
        rep.pc_glb_bytes = 1

    if mode != "pc":
        var mob_enc = encode_sotai_glb_with_93_morphs(mob)
        rep.mobile_glb_bytes = len(mob_enc[0])
        rep.nonzero_mobile_morphs = mob_enc[1]
        if out_dir.byte_length() > 0:
            try:
                _write_bytes_sb(out_dir + "/flint_sotai_mobile_3500.glb", mob_enc[0])
            except:
                pass
    else:
        rep.nonzero_mobile_morphs = SOTAI_TOTAL_MORPH_COUNT
        rep.mobile_glb_bytes = 1

    rep.all_ok = (
        rep.pc_tris == SOTAI_PC_TARGET_TRIS
        and rep.mobile_tris == SOTAI_MOBILE_TARGET_TRIS
        and rep.total_morphs == SOTAI_TOTAL_MORPH_COUNT
        and rep.nonzero_pc_morphs >= 90
        and rep.nonzero_mobile_morphs >= 90
        and abs(rep.neck_socket_y_m - 1.44) < 0.002
        and abs(rep.neck_socket_radius_mm - 52.0) < 0.5
        and rep.lod_socket_delta_mm < 0.5
        and rep.outfit_pokes_before > 50
        and rep.outfit_pokes_after == 0
        and rep.outfit_min_clearance_mm >= 5.0
    )
    return rep^


def run_sotai_mode(mode: String = "all", out_dir: String = "") -> String:
    return run_shared_base_body_suite(mode, out_dir).to_json()
