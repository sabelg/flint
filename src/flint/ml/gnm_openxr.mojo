"""GNM <-> OpenXR-68 <-> Flint ARKit-52 / Audio2Face conversion (`flint.ml.gnm_openxr`).

Clean-room 100% Pure Mojo 1.2 port of `gnm/shape/conversion/openxr/` (Apache-2.0):
  - Canonical 68 OpenXR / Android XR face blendshape table (`OPENXR_COUNT = 68`).
  - `EyeLookConverter`: Exact extrinsic XYZ eye-joint rotation -> `eyes_look_*` +
    `eyes_closed_*` damping (`up=15 deg`, `down=30 deg`, `in=30 deg`, `out=35 deg`,
    `eye_close_cutoff=0.5`).
  - `OpenXRPostprocessor`: Selective temporal EMA smoothing, eye-wink refinement, and
    tongue articulation enhancement.
  - `OpenXRConversion`: Symmetric `pca_to_openxr` (learned MLP/ONNX mapper or linear
    projection) & `openxr_to_pca` (Tikhonov-regularized least squares over GNM PCA &
    OpenXR vertex bases).
  - Bidirectional `openxr68_to_arkit52` & `arkit52_to_openxr68` bridge into Flint's
    `flint.anim.facial` (`FacialRigComponent`) and `flint.ml.audio2face` (`A2fClip`).
"""

from std.collections import List
from std.math import abs, max, min
from flint.anim.facial import (
    ARKIT_BROW_DOWN_LEFT,
    ARKIT_BROW_DOWN_RIGHT,
    ARKIT_BROW_INNER_UP,
    ARKIT_BROW_OUTER_UP_LEFT,
    ARKIT_BROW_OUTER_UP_RIGHT,
    ARKIT_CHEEK_PUFF,
    ARKIT_CHEEK_SQUINT_LEFT,
    ARKIT_CHEEK_SQUINT_RIGHT,
    ARKIT_EYE_BLINK_LEFT,
    ARKIT_EYE_BLINK_RIGHT,
    ARKIT_EYE_LOOK_DOWN_LEFT,
    ARKIT_EYE_LOOK_DOWN_RIGHT,
    ARKIT_EYE_LOOK_IN_LEFT,
    ARKIT_EYE_LOOK_IN_RIGHT,
    ARKIT_EYE_LOOK_OUT_LEFT,
    ARKIT_EYE_LOOK_OUT_RIGHT,
    ARKIT_EYE_LOOK_UP_LEFT,
    ARKIT_EYE_LOOK_UP_RIGHT,
    ARKIT_EYE_SQUINT_LEFT,
    ARKIT_EYE_SQUINT_RIGHT,
    ARKIT_EYE_WIDE_LEFT,
    ARKIT_EYE_WIDE_RIGHT,
    ARKIT_JAW_FORWARD,
    ARKIT_JAW_LEFT,
    ARKIT_JAW_OPEN,
    ARKIT_JAW_RIGHT,
    ARKIT_MOUTH_CLOSE,
    ARKIT_MOUTH_DIMPLE_LEFT,
    ARKIT_MOUTH_DIMPLE_RIGHT,
    ARKIT_MOUTH_FROWN_LEFT,
    ARKIT_MOUTH_FROWN_RIGHT,
    ARKIT_MOUTH_FUNNEL,
    ARKIT_MOUTH_LEFT,
    ARKIT_MOUTH_LOWER_DOWN_LEFT,
    ARKIT_MOUTH_LOWER_DOWN_RIGHT,
    ARKIT_MOUTH_PRESS_LEFT,
    ARKIT_MOUTH_PRESS_RIGHT,
    ARKIT_MOUTH_PUCKER,
    ARKIT_MOUTH_RIGHT,
    ARKIT_MOUTH_ROLL_LOWER,
    ARKIT_MOUTH_ROLL_UPPER,
    ARKIT_MOUTH_SHRUG_LOWER,
    ARKIT_MOUTH_SHRUG_UPPER,
    ARKIT_MOUTH_SMILE_LEFT,
    ARKIT_MOUTH_SMILE_RIGHT,
    ARKIT_MOUTH_STRETCH_LEFT,
    ARKIT_MOUTH_STRETCH_RIGHT,
    ARKIT_MOUTH_UPPER_UP_LEFT,
    ARKIT_MOUTH_UPPER_UP_RIGHT,
    ARKIT_NOSE_SNEER_LEFT,
    ARKIT_NOSE_SNEER_RIGHT,
    ARKIT_TONGUE_OUT,
)
from flint.ml.gnm_math import (
    axis_angle_to_rotmat,
    rotmat_to_extrinsic_xyz_euler,
    solve_regularized_least_squares,
)
from flint.ml.gnm_shape import CvaeMlpDecoder, GnmHeadModel
from flint.ml.onnx import OnnxModel
from flint.ml.tensor import Tensor, fptr_at

comptime OPENXR_COUNT: Int = 68
comptime ARKIT_COUNT: Int = 52

# Canonical 68 OpenXR / Android XR Face Blendshape indices
comptime XR_BROW_LOWERER_L: Int = 0
comptime XR_BROW_LOWERER_R: Int = 1
comptime XR_CHEEK_PUFF_L: Int = 2
comptime XR_CHEEK_PUFF_R: Int = 3
comptime XR_CHEEK_RAISER_L: Int = 4
comptime XR_CHEEK_RAISER_R: Int = 5
comptime XR_CHEEK_SUCK_L: Int = 6
comptime XR_CHEEK_SUCK_R: Int = 7
comptime XR_CHIN_RAISER_B: Int = 8
comptime XR_CHIN_RAISER_T: Int = 9
comptime XR_DIMPLER_L: Int = 10
comptime XR_DIMPLER_R: Int = 11
comptime XR_EYES_CLOSED_L: Int = 12
comptime XR_EYES_CLOSED_R: Int = 13
comptime XR_EYES_LOOK_DOWN_L: Int = 14
comptime XR_EYES_LOOK_DOWN_R: Int = 15
comptime XR_EYES_LOOK_LEFT_L: Int = 16
comptime XR_EYES_LOOK_LEFT_R: Int = 17
comptime XR_EYES_LOOK_RIGHT_L: Int = 18
comptime XR_EYES_LOOK_RIGHT_R: Int = 19
comptime XR_EYES_LOOK_UP_L: Int = 20
comptime XR_EYES_LOOK_UP_R: Int = 21
comptime XR_INNER_BROW_RAISER_L: Int = 22
comptime XR_INNER_BROW_RAISER_R: Int = 23
comptime XR_JAW_DROP: Int = 24
comptime XR_JAW_SIDEWAYS_LEFT: Int = 25
comptime XR_JAW_SIDEWAYS_RIGHT: Int = 26
comptime XR_JAW_THRUST: Int = 27
comptime XR_LID_TIGHTENER_L: Int = 28
comptime XR_LID_TIGHTENER_R: Int = 29
comptime XR_LIP_CORNER_DEPRESSOR_L: Int = 30
comptime XR_LIP_CORNER_DEPRESSOR_R: Int = 31
comptime XR_LIP_CORNER_PULLER_L: Int = 32
comptime XR_LIP_CORNER_PULLER_R: Int = 33
comptime XR_LIP_FUNNELER_LB: Int = 34
comptime XR_LIP_FUNNELER_LT: Int = 35
comptime XR_LIP_FUNNELER_RB: Int = 36
comptime XR_LIP_FUNNELER_RT: Int = 37
comptime XR_LIP_PRESSOR_L: Int = 38
comptime XR_LIP_PRESSOR_R: Int = 39
comptime XR_LIP_PUCKER_L: Int = 40
comptime XR_LIP_PUCKER_R: Int = 41
comptime XR_LIP_STRETCHER_L: Int = 42
comptime XR_LIP_STRETCHER_R: Int = 43
comptime XR_LIP_SUCK_LB: Int = 44
comptime XR_LIP_SUCK_LT: Int = 45
comptime XR_LIP_SUCK_RB: Int = 46
comptime XR_LIP_SUCK_RT: Int = 47
comptime XR_LIP_TIGHTENER_L: Int = 48
comptime XR_LIP_TIGHTENER_R: Int = 49
comptime XR_LIPS_TOWARD: Int = 50
comptime XR_LOWER_LIP_DEPRESSOR_L: Int = 51
comptime XR_LOWER_LIP_DEPRESSOR_R: Int = 52
comptime XR_MOUTH_LEFT: Int = 53
comptime XR_MOUTH_RIGHT: Int = 54
comptime XR_NOSE_WRINKLER_L: Int = 55
comptime XR_NOSE_WRINKLER_R: Int = 56
comptime XR_OUTER_BROW_RAISER_L: Int = 57
comptime XR_OUTER_BROW_RAISER_R: Int = 58
comptime XR_UPPER_LID_RAISER_L: Int = 59
comptime XR_UPPER_LID_RAISER_R: Int = 60
comptime XR_UPPER_LIP_RAISER_L: Int = 61
comptime XR_UPPER_LIP_RAISER_R: Int = 62
comptime XR_TONGUE_OUT: Int = 63
comptime XR_TONGUE_LEFT: Int = 64
comptime XR_TONGUE_RIGHT: Int = 65
comptime XR_TONGUE_UP: Int = 66
comptime XR_TONGUE_DOWN: Int = 67


def openxr_blendshape_names() -> List[String]:
    """Return all 68 canonical OpenXR face blendshape names in index order."""
    var n = List[String](capacity=OPENXR_COUNT)
    n.append("brow_lowerer_l"); n.append("brow_lowerer_r")
    n.append("cheek_puff_l"); n.append("cheek_puff_r")
    n.append("cheek_raiser_l"); n.append("cheek_raiser_r")
    n.append("cheek_suck_l"); n.append("cheek_suck_r")
    n.append("chin_raiser_b"); n.append("chin_raiser_t")
    n.append("dimpler_l"); n.append("dimpler_r")
    n.append("eyes_closed_l"); n.append("eyes_closed_r")
    n.append("eyes_look_down_l"); n.append("eyes_look_down_r")
    n.append("eyes_look_left_l"); n.append("eyes_look_left_r")
    n.append("eyes_look_right_l"); n.append("eyes_look_right_r")
    n.append("eyes_look_up_l"); n.append("eyes_look_up_r")
    n.append("inner_brow_raiser_l"); n.append("inner_brow_raiser_r")
    n.append("jaw_drop"); n.append("jaw_sideways_left")
    n.append("jaw_sideways_right"); n.append("jaw_thrust")
    n.append("lid_tightener_l"); n.append("lid_tightener_r")
    n.append("lip_corner_depressor_l"); n.append("lip_corner_depressor_r")
    n.append("lip_corner_puller_l"); n.append("lip_corner_puller_r")
    n.append("lip_funneler_lb"); n.append("lip_funneler_lt")
    n.append("lip_funneler_rb"); n.append("lip_funneler_rt")
    n.append("lip_pressor_l"); n.append("lip_pressor_r")
    n.append("lip_pucker_l"); n.append("lip_pucker_r")
    n.append("lip_stretcher_l"); n.append("lip_stretcher_r")
    n.append("lip_suck_lb"); n.append("lip_suck_lt")
    n.append("lip_suck_rb"); n.append("lip_suck_rt")
    n.append("lip_tightener_l"); n.append("lip_tightener_r")
    n.append("lips_toward"); n.append("lower_lip_depressor_l")
    n.append("lower_lip_depressor_r"); n.append("mouth_left")
    n.append("mouth_right"); n.append("nose_wrinkler_l")
    n.append("nose_wrinkler_r"); n.append("outer_brow_raiser_l")
    n.append("outer_brow_raiser_r"); n.append("upper_lid_raiser_l")
    n.append("upper_lid_raiser_r"); n.append("upper_lip_raiser_l")
    n.append("upper_lip_raiser_r"); n.append("tongue_out")
    n.append("tongue_left"); n.append("tongue_right")
    n.append("tongue_up"); n.append("tongue_down")
    return n^


@always_inline
def _clamp01(v: Float32) -> Float32:
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


struct EyeLookConverter(Copyable, Movable):
    """Exact port of `gnm/shape/conversion/openxr/pca_to_openxr/eye_look_converter.py`."""

    var up_rad: Float32
    var down_rad: Float32
    var in_rad: Float32
    var out_rad: Float32
    var eye_close_cutoff: Float32

    def __init__(
        out self,
        up_angle_max_deg: Float32 = 15.0,
        down_angle_max_deg: Float32 = 30.0,
        in_angle_max_deg: Float32 = 30.0,
        out_angle_max_deg: Float32 = 35.0,
        eye_close_cutoff: Float32 = 0.5,
    ):
        var d2r = Float32(3.1415926535 / 180.0)
        self.up_rad = up_angle_max_deg * d2r
        self.down_rad = down_angle_max_deg * d2r
        self.in_rad = in_angle_max_deg * d2r
        self.out_rad = out_angle_max_deg * d2r
        self.eye_close_cutoff = eye_close_cutoff

    def apply_in_place(
        self,
        mut xr68: List[Float32],
        left_eye_aa: Tuple[Float32, Float32, Float32],
        right_eye_aa: Tuple[Float32, Float32, Float32],
    ):
        """Update `eyes_look_*` and damp `eyes_closed_*` from left/right eyeball axis-angle rotations."""
        var l_euler = rotmat_to_extrinsic_xyz_euler(
            axis_angle_to_rotmat(left_eye_aa[0], left_eye_aa[1], left_eye_aa[2])
        )
        var r_euler = rotmat_to_extrinsic_xyz_euler(
            axis_angle_to_rotmat(right_eye_aa[0], right_eye_aa[1], right_eye_aa[2])
        )

        # Left eye: +x = down, -x = up, +y = left (outward), -y = right (inward)
        var damp_l = Float32(1.0)
        if xr68[XR_EYES_CLOSED_L] > self.eye_close_cutoff:
            damp_l = max(
                Float32(0.0),
                Float32(1.0)
                - (xr68[XR_EYES_CLOSED_L] - self.eye_close_cutoff)
                / max(Float32(1.0) - self.eye_close_cutoff, Float32(1e-5)),
            )
        var l_down = _clamp01((max(l_euler[0], Float32(0.0)) / self.down_rad) * damp_l)
        var l_up = _clamp01((max(-l_euler[0], Float32(0.0)) / self.up_rad) * damp_l)
        var l_left = _clamp01((max(l_euler[1], Float32(0.0)) / self.out_rad) * damp_l)
        var l_right = _clamp01((max(-l_euler[1], Float32(0.0)) / self.in_rad) * damp_l)
        xr68[XR_EYES_LOOK_DOWN_L] = l_down
        xr68[XR_EYES_LOOK_UP_L] = l_up
        xr68[XR_EYES_LOOK_LEFT_L] = l_left
        xr68[XR_EYES_LOOK_RIGHT_L] = l_right
        xr68[XR_EYES_CLOSED_L] = _clamp01(xr68[XR_EYES_CLOSED_L] - self.eye_close_cutoff * l_down)

        # Right eye: +x = down, -x = up, +y = left (inward), -y = right (outward)
        var damp_r = Float32(1.0)
        if xr68[XR_EYES_CLOSED_R] > self.eye_close_cutoff:
            damp_r = max(
                Float32(0.0),
                Float32(1.0)
                - (xr68[XR_EYES_CLOSED_R] - self.eye_close_cutoff)
                / max(Float32(1.0) - self.eye_close_cutoff, Float32(1e-5)),
            )
        var r_down = _clamp01((max(r_euler[0], Float32(0.0)) / self.down_rad) * damp_r)
        var r_up = _clamp01((max(-r_euler[0], Float32(0.0)) / self.up_rad) * damp_r)
        var r_left = _clamp01((max(r_euler[1], Float32(0.0)) / self.in_rad) * damp_r)
        var r_right = _clamp01((max(-r_euler[1], Float32(0.0)) / self.out_rad) * damp_r)
        xr68[XR_EYES_LOOK_DOWN_R] = r_down
        xr68[XR_EYES_LOOK_UP_R] = r_up
        xr68[XR_EYES_LOOK_LEFT_R] = r_left
        xr68[XR_EYES_LOOK_RIGHT_R] = r_right
        xr68[XR_EYES_CLOSED_R] = _clamp01(xr68[XR_EYES_CLOSED_R] - self.eye_close_cutoff * r_down)


struct OpenXRPostprocessor(Copyable, Movable):
    """Selective temporal EMA smoothing, eye-wink refinement & tongue articulation."""

    var ema_alpha: Float32
    var wink_asym_threshold: Float32
    var tongue_gain: Float32
    var has_prev: Bool
    var prev_xr68: List[Float32]

    def __init__(
        out self,
        ema_alpha: Float32 = 0.65,
        wink_asym_threshold: Float32 = 0.28,
        tongue_gain: Float32 = 1.15,
    ):
        self.ema_alpha = ema_alpha
        self.wink_asym_threshold = wink_asym_threshold
        self.tongue_gain = tongue_gain
        self.has_prev = False
        self.prev_xr68 = List[Float32]()

    def reset(mut self):
        self.has_prev = False
        self.prev_xr68 = List[Float32]()

    def process(mut self, xr68_in: List[Float32]) -> List[Float32]:
        var out = List[Float32](capacity=OPENXR_COUNT)
        for i in range(OPENXR_COUNT):
            out.append(_clamp01(xr68_in[i] if i < len(xr68_in) else Float32(0.0)))

        # Eye-wink refinement: suppress contralateral blink leak during intentional wink
        var cl = out[XR_EYES_CLOSED_L]
        var cr = out[XR_EYES_CLOSED_R]
        if cl - cr > self.wink_asym_threshold and cr < 0.35:
            out[XR_EYES_CLOSED_R] = cr * Float32(0.4)
        elif cr - cl > self.wink_asym_threshold and cl < 0.35:
            out[XR_EYES_CLOSED_L] = cl * Float32(0.4)

        # Tongue articulation gain (gated by tongue_out)
        var t_out = _clamp01(out[XR_TONGUE_OUT] * self.tongue_gain)
        out[XR_TONGUE_OUT] = t_out
        for idx in range(XR_TONGUE_LEFT, XR_TONGUE_DOWN + 1):
            out[idx] = _clamp01(out[idx] * (Float32(0.25) + Float32(0.75) * t_out))

        # Selective temporal EMA (fast response on blink/jaw, smooth on brow/cheek)
        if self.has_prev:
            for i in range(OPENXR_COUNT):
                var a = self.ema_alpha
                if i == XR_EYES_CLOSED_L or i == XR_EYES_CLOSED_R or i == XR_JAW_DROP:
                    a = max(a, Float32(0.85))
                out[i] = a * out[i] + (Float32(1.0) - a) * self.prev_xr68[i]
        self.prev_xr68 = out.copy()
        self.has_prev = True
        return out^


struct OpenXRConversion(Movable):
    """Symmetric GNM PCA <-> OpenXR-68 converter (MLP/ONNX + Tikhonov RLS)."""

    var pca_dim: Int
    var mlp_mapper: Optional[CvaeMlpDecoder]
    var onnx_mapper: Optional[OnnxModel]
    var pca_to_xr_mat: List[Float32]  # [68 * pca_dim] linear fallback / analytical map
    var xr_to_pca_mat: List[Float32]  # [pca_dim * 68] regularized least-squares map
    var eye_look: EyeLookConverter
    var post: OpenXRPostprocessor

    def __init__(
        out self,
        pca_dim: Int,
        var pca_to_xr_mat: List[Float32],
        var xr_to_pca_mat: List[Float32],
    ):
        self.pca_dim = pca_dim
        self.mlp_mapper = None
        self.onnx_mapper = None
        self.pca_to_xr_mat = pca_to_xr_mat^
        self.xr_to_pca_mat = xr_to_pca_mat^
        self.eye_look = EyeLookConverter()
        self.post = OpenXRPostprocessor()

    @staticmethod
    def from_bases(
        pca_basis: List[Float32],
        openxr_basis: List[Float32],
        num_vertices: Int,
        pca_dim: Int,
        regularization: Float32 = 1e-3,
    ) -> OpenXRConversion:
        """Compute exact Tikhonov RLS bidirectional maps between PCA `[E, V*3]` & OpenXR `[68, V*3]`."""
        var v3 = num_vertices * 3
        # Build transposed A_pca [v3, pca_dim] and B_xr [v3, 68]
        var a_pca = List[Float32](capacity=v3 * pca_dim)
        for r in range(v3):
            for c in range(pca_dim):
                a_pca.append(pca_basis[c * v3 + r])
        var b_xr = List[Float32](capacity=v3 * OPENXR_COUNT)
        for r in range(v3):
            for c in range(OPENXR_COUNT):
                b_xr.append(openxr_basis[c * v3 + r])

        # xr_to_pca: [pca_dim, 68] minimizes ||A_pca X - B_xr||_F^2 + gamma ||X||_F^2
        var xr_to_pca = solve_regularized_least_squares(
            a_pca, b_xr, v3, pca_dim, OPENXR_COUNT, regularization
        )
        # pca_to_xr: [68, pca_dim] minimizes ||B_xr Y - A_pca||_F^2 + gamma ||Y||_F^2
        var pca_to_xr = solve_regularized_least_squares(
            b_xr, a_pca, v3, OPENXR_COUNT, pca_dim, regularization
        )
        return OpenXRConversion(pca_dim, pca_to_xr^, xr_to_pca^)

    @staticmethod
    def create_synthetic(pca_dim: Int = 32) -> OpenXRConversion:
        """Build a well-conditioned synthetic GNM PCA <-> OpenXR-68 converter for tests/demos."""
        var p2x = List[Float32](capacity=OPENXR_COUNT * pca_dim)
        var x2p = List[Float32](capacity=pca_dim * OPENXR_COUNT)
        for xr in range(OPENXR_COUNT):
            for p in range(pca_dim):
                var v = Float32(0.5) if (xr % pca_dim == p) else Float32(0.0)
                p2x.append(v)
        for p in range(pca_dim):
            for xr in range(OPENXR_COUNT):
                var v = Float32(0.5) if (xr % pca_dim == p) else Float32(0.0)
                x2p.append(v)
        return OpenXRConversion(pca_dim, p2x^, x2p^)

    def attach_onnx_mapper(mut self, path: String, enable_gpu: Bool = True) raises:
        """Attach an ONNX-exported Google GNM `ExpressionMapper` (runs on MAX GPU when available)."""
        var m = OnnxModel.load(path)
        if enable_gpu:
            _ = m.use_gpu()
        self.onnx_mapper = m^

    def pca_to_openxr(
        mut self,
        pca_expr: List[Float32],
        left_eye_aa: Tuple[Float32, Float32, Float32] = (0.0, 0.0, 0.0),
        right_eye_aa: Tuple[Float32, Float32, Float32] = (0.0, 0.0, 0.0),
        apply_postprocess: Bool = True,
    ) raises -> List[Float32]:
        """Convert GNM PCA expression vector -> 68 OpenXR blendshapes in `[0, 1]`."""
        var xr = List[Float32](capacity=OPENXR_COUNT)
        if self.onnx_mapper:
            var inp_data = List[Float32](capacity=self.pca_dim)
            for i in range(self.pca_dim):
                inp_data.append(pca_expr[i] if i < len(pca_expr) else Float32(0.0))
            var sh = List[Int]()
            sh.append(1)
            sh.append(self.pca_dim)
            var t_in = Tensor.floats(sh^, inp_data^)
            var in_names = self.onnx_mapper.value().input_names()
            var out_names = self.onnx_mapper.value().output_names()
            self.onnx_mapper.value().set_input(in_names[0], t_in^)
            self.onnx_mapper.value().run()
            var outs = self.onnx_mapper.value().output(out_names[0])
            var p = fptr_at(outs.fptr())
            for i in range(OPENXR_COUNT):
                xr.append(_clamp01(p.unsafe_offset(i).unsafe_load()))
        else:
            for i in range(OPENXR_COUNT):
                var acc: Float32 = 0.0
                var row = i * self.pca_dim
                var lim = min(len(pca_expr), self.pca_dim)
                for p in range(lim):
                    acc += self.pca_to_xr_mat[row + p] * pca_expr[p]
                xr.append(_clamp01(acc))

        self.eye_look.apply_in_place(xr, left_eye_aa, right_eye_aa)
        if apply_postprocess:
            return self.post.process(xr)
        return xr^

    def openxr_to_pca(self, xr68: List[Float32]) -> List[Float32]:
        """Convert 68 OpenXR blendshapes -> GNM PCA expression coefficients."""
        var out = List[Float32](capacity=self.pca_dim)
        var lim = min(len(xr68), OPENXR_COUNT)
        for p in range(self.pca_dim):
            var acc: Float32 = 0.0
            var row = p * OPENXR_COUNT
            for i in range(lim):
                acc += self.xr_to_pca_mat[row + i] * xr68[i]
            out.append(acc)
        return out^


def openxr68_to_arkit52(xr68: List[Float32]) -> List[Float32]:
    """Map 68 OpenXR face blendshapes -> Flint's canonical 52 ARKit blendshapes."""
    var ar = List[Float32](capacity=ARKIT_COUNT)
    for _ in range(ARKIT_COUNT):
        ar.append(0.0)
    if len(xr68) < OPENXR_COUNT:
        return ar^

    ar[ARKIT_BROW_DOWN_LEFT] = xr68[XR_BROW_LOWERER_L]
    ar[ARKIT_BROW_DOWN_RIGHT] = xr68[XR_BROW_LOWERER_R]
    ar[ARKIT_BROW_INNER_UP] = Float32(0.5) * (xr68[XR_INNER_BROW_RAISER_L] + xr68[XR_INNER_BROW_RAISER_R])
    ar[ARKIT_BROW_OUTER_UP_LEFT] = xr68[XR_OUTER_BROW_RAISER_L]
    ar[ARKIT_BROW_OUTER_UP_RIGHT] = xr68[XR_OUTER_BROW_RAISER_R]
    ar[ARKIT_CHEEK_PUFF] = Float32(0.5) * (xr68[XR_CHEEK_PUFF_L] + xr68[XR_CHEEK_PUFF_R])
    ar[ARKIT_CHEEK_SQUINT_LEFT] = xr68[XR_CHEEK_RAISER_L]
    ar[ARKIT_CHEEK_SQUINT_RIGHT] = xr68[XR_CHEEK_RAISER_R]
    ar[ARKIT_EYE_BLINK_LEFT] = xr68[XR_EYES_CLOSED_L]
    ar[ARKIT_EYE_BLINK_RIGHT] = xr68[XR_EYES_CLOSED_R]
    ar[ARKIT_EYE_LOOK_DOWN_LEFT] = xr68[XR_EYES_LOOK_DOWN_L]
    ar[ARKIT_EYE_LOOK_DOWN_RIGHT] = xr68[XR_EYES_LOOK_DOWN_R]
    ar[ARKIT_EYE_LOOK_IN_LEFT] = xr68[XR_EYES_LOOK_RIGHT_L]
    ar[ARKIT_EYE_LOOK_IN_RIGHT] = xr68[XR_EYES_LOOK_LEFT_R]
    ar[ARKIT_EYE_LOOK_OUT_LEFT] = xr68[XR_EYES_LOOK_LEFT_L]
    ar[ARKIT_EYE_LOOK_OUT_RIGHT] = xr68[XR_EYES_LOOK_RIGHT_R]
    ar[ARKIT_EYE_LOOK_UP_LEFT] = xr68[XR_EYES_LOOK_UP_L]
    ar[ARKIT_EYE_LOOK_UP_RIGHT] = xr68[XR_EYES_LOOK_UP_R]
    ar[ARKIT_EYE_SQUINT_LEFT] = xr68[XR_LID_TIGHTENER_L]
    ar[ARKIT_EYE_SQUINT_RIGHT] = xr68[XR_LID_TIGHTENER_R]
    ar[ARKIT_EYE_WIDE_LEFT] = xr68[XR_UPPER_LID_RAISER_L]
    ar[ARKIT_EYE_WIDE_RIGHT] = xr68[XR_UPPER_LID_RAISER_R]
    ar[ARKIT_JAW_FORWARD] = xr68[XR_JAW_THRUST]
    ar[ARKIT_JAW_LEFT] = xr68[XR_JAW_SIDEWAYS_LEFT]
    ar[ARKIT_JAW_OPEN] = xr68[XR_JAW_DROP]
    ar[ARKIT_JAW_RIGHT] = xr68[XR_JAW_SIDEWAYS_RIGHT]
    ar[ARKIT_MOUTH_CLOSE] = xr68[XR_LIPS_TOWARD]
    ar[ARKIT_MOUTH_DIMPLE_LEFT] = xr68[XR_DIMPLER_L]
    ar[ARKIT_MOUTH_DIMPLE_RIGHT] = xr68[XR_DIMPLER_R]
    ar[ARKIT_MOUTH_FROWN_LEFT] = xr68[XR_LIP_CORNER_DEPRESSOR_L]
    ar[ARKIT_MOUTH_FROWN_RIGHT] = xr68[XR_LIP_CORNER_DEPRESSOR_R]
    ar[ARKIT_MOUTH_FUNNEL] = Float32(0.25) * (
        xr68[XR_LIP_FUNNELER_LB] + xr68[XR_LIP_FUNNELER_LT] + xr68[XR_LIP_FUNNELER_RB] + xr68[XR_LIP_FUNNELER_RT]
    )
    ar[ARKIT_MOUTH_LEFT] = xr68[XR_MOUTH_LEFT]
    ar[ARKIT_MOUTH_LOWER_DOWN_LEFT] = xr68[XR_LOWER_LIP_DEPRESSOR_L]
    ar[ARKIT_MOUTH_LOWER_DOWN_RIGHT] = xr68[XR_LOWER_LIP_DEPRESSOR_R]
    ar[ARKIT_MOUTH_PRESS_LEFT] = xr68[XR_LIP_PRESSOR_L]
    ar[ARKIT_MOUTH_PRESS_RIGHT] = xr68[XR_LIP_PRESSOR_R]
    ar[ARKIT_MOUTH_PUCKER] = Float32(0.5) * (xr68[XR_LIP_PUCKER_L] + xr68[XR_LIP_PUCKER_R])
    ar[ARKIT_MOUTH_RIGHT] = xr68[XR_MOUTH_RIGHT]
    ar[ARKIT_MOUTH_ROLL_LOWER] = Float32(0.5) * (xr68[XR_LIP_SUCK_LB] + xr68[XR_LIP_SUCK_RB])
    ar[ARKIT_MOUTH_ROLL_UPPER] = Float32(0.5) * (xr68[XR_LIP_SUCK_LT] + xr68[XR_LIP_SUCK_RT])
    ar[ARKIT_MOUTH_SHRUG_LOWER] = xr68[XR_CHIN_RAISER_B]
    ar[ARKIT_MOUTH_SHRUG_UPPER] = xr68[XR_CHIN_RAISER_T]
    ar[ARKIT_MOUTH_SMILE_LEFT] = xr68[XR_LIP_CORNER_PULLER_L]
    ar[ARKIT_MOUTH_SMILE_RIGHT] = xr68[XR_LIP_CORNER_PULLER_R]
    ar[ARKIT_MOUTH_STRETCH_LEFT] = xr68[XR_LIP_STRETCHER_L]
    ar[ARKIT_MOUTH_STRETCH_RIGHT] = xr68[XR_LIP_STRETCHER_R]
    ar[ARKIT_MOUTH_UPPER_UP_LEFT] = xr68[XR_UPPER_LIP_RAISER_L]
    ar[ARKIT_MOUTH_UPPER_UP_RIGHT] = xr68[XR_UPPER_LIP_RAISER_R]
    ar[ARKIT_NOSE_SNEER_LEFT] = xr68[XR_NOSE_WRINKLER_L]
    ar[ARKIT_NOSE_SNEER_RIGHT] = xr68[XR_NOSE_WRINKLER_R]
    ar[ARKIT_TONGUE_OUT] = xr68[XR_TONGUE_OUT]
    return ar^


def arkit52_to_openxr68(ar52: List[Float32]) -> List[Float32]:
    """Map Flint 52 ARKit / Audio2Face weights -> 68 OpenXR blendshapes."""
    var xr = List[Float32](capacity=OPENXR_COUNT)
    for _ in range(OPENXR_COUNT):
        xr.append(0.0)
    if len(ar52) < ARKIT_COUNT:
        return xr^

    xr[XR_BROW_LOWERER_L] = ar52[ARKIT_BROW_DOWN_LEFT]
    xr[XR_BROW_LOWERER_R] = ar52[ARKIT_BROW_DOWN_RIGHT]
    xr[XR_INNER_BROW_RAISER_L] = ar52[ARKIT_BROW_INNER_UP]
    xr[XR_INNER_BROW_RAISER_R] = ar52[ARKIT_BROW_INNER_UP]
    xr[XR_OUTER_BROW_RAISER_L] = ar52[ARKIT_BROW_OUTER_UP_LEFT]
    xr[XR_OUTER_BROW_RAISER_R] = ar52[ARKIT_BROW_OUTER_UP_RIGHT]
    xr[XR_CHEEK_PUFF_L] = ar52[ARKIT_CHEEK_PUFF]
    xr[XR_CHEEK_PUFF_R] = ar52[ARKIT_CHEEK_PUFF]
    xr[XR_CHEEK_RAISER_L] = ar52[ARKIT_CHEEK_SQUINT_LEFT]
    xr[XR_CHEEK_RAISER_R] = ar52[ARKIT_CHEEK_SQUINT_RIGHT]
    xr[XR_EYES_CLOSED_L] = ar52[ARKIT_EYE_BLINK_LEFT]
    xr[XR_EYES_CLOSED_R] = ar52[ARKIT_EYE_BLINK_RIGHT]
    xr[XR_EYES_LOOK_DOWN_L] = ar52[ARKIT_EYE_LOOK_DOWN_LEFT]
    xr[XR_EYES_LOOK_DOWN_R] = ar52[ARKIT_EYE_LOOK_DOWN_RIGHT]
    xr[XR_EYES_LOOK_RIGHT_L] = ar52[ARKIT_EYE_LOOK_IN_LEFT]
    xr[XR_EYES_LOOK_LEFT_R] = ar52[ARKIT_EYE_LOOK_IN_RIGHT]
    xr[XR_EYES_LOOK_LEFT_L] = ar52[ARKIT_EYE_LOOK_OUT_LEFT]
    xr[XR_EYES_LOOK_RIGHT_R] = ar52[ARKIT_EYE_LOOK_OUT_RIGHT]
    xr[XR_EYES_LOOK_UP_L] = ar52[ARKIT_EYE_LOOK_UP_LEFT]
    xr[XR_EYES_LOOK_UP_R] = ar52[ARKIT_EYE_LOOK_UP_RIGHT]
    xr[XR_LID_TIGHTENER_L] = ar52[ARKIT_EYE_SQUINT_LEFT]
    xr[XR_LID_TIGHTENER_R] = ar52[ARKIT_EYE_SQUINT_RIGHT]
    xr[XR_UPPER_LID_RAISER_L] = ar52[ARKIT_EYE_WIDE_LEFT]
    xr[XR_UPPER_LID_RAISER_R] = ar52[ARKIT_EYE_WIDE_RIGHT]
    xr[XR_JAW_THRUST] = ar52[ARKIT_JAW_FORWARD]
    xr[XR_JAW_SIDEWAYS_LEFT] = ar52[ARKIT_JAW_LEFT]
    xr[XR_JAW_DROP] = ar52[ARKIT_JAW_OPEN]
    xr[XR_JAW_SIDEWAYS_RIGHT] = ar52[ARKIT_JAW_RIGHT]
    xr[XR_LIPS_TOWARD] = ar52[ARKIT_MOUTH_CLOSE]
    xr[XR_DIMPLER_L] = ar52[ARKIT_MOUTH_DIMPLE_LEFT]
    xr[XR_DIMPLER_R] = ar52[ARKIT_MOUTH_DIMPLE_RIGHT]
    xr[XR_LIP_CORNER_DEPRESSOR_L] = ar52[ARKIT_MOUTH_FROWN_LEFT]
    xr[XR_LIP_CORNER_DEPRESSOR_R] = ar52[ARKIT_MOUTH_FROWN_RIGHT]
    var fnl = ar52[ARKIT_MOUTH_FUNNEL]
    xr[XR_LIP_FUNNELER_LB] = fnl; xr[XR_LIP_FUNNELER_LT] = fnl
    xr[XR_LIP_FUNNELER_RB] = fnl; xr[XR_LIP_FUNNELER_RT] = fnl
    xr[XR_MOUTH_LEFT] = ar52[ARKIT_MOUTH_LEFT]
    xr[XR_LOWER_LIP_DEPRESSOR_L] = ar52[ARKIT_MOUTH_LOWER_DOWN_LEFT]
    xr[XR_LOWER_LIP_DEPRESSOR_R] = ar52[ARKIT_MOUTH_LOWER_DOWN_RIGHT]
    xr[XR_LIP_PRESSOR_L] = ar52[ARKIT_MOUTH_PRESS_LEFT]
    xr[XR_LIP_PRESSOR_R] = ar52[ARKIT_MOUTH_PRESS_RIGHT]
    var pk = ar52[ARKIT_MOUTH_PUCKER]
    xr[XR_LIP_PUCKER_L] = pk; xr[XR_LIP_PUCKER_R] = pk
    xr[XR_MOUTH_RIGHT] = ar52[ARKIT_MOUTH_RIGHT]
    var rl = ar52[ARKIT_MOUTH_ROLL_LOWER]
    var ru = ar52[ARKIT_MOUTH_ROLL_UPPER]
    xr[XR_LIP_SUCK_LB] = rl; xr[XR_LIP_SUCK_RB] = rl
    xr[XR_LIP_SUCK_LT] = ru; xr[XR_LIP_SUCK_RT] = ru
    xr[XR_CHIN_RAISER_B] = ar52[ARKIT_MOUTH_SHRUG_LOWER]
    xr[XR_CHIN_RAISER_T] = ar52[ARKIT_MOUTH_SHRUG_UPPER]
    xr[XR_LIP_CORNER_PULLER_L] = ar52[ARKIT_MOUTH_SMILE_LEFT]
    xr[XR_LIP_CORNER_PULLER_R] = ar52[ARKIT_MOUTH_SMILE_RIGHT]
    xr[XR_LIP_STRETCHER_L] = ar52[ARKIT_MOUTH_STRETCH_LEFT]
    xr[XR_LIP_STRETCHER_R] = ar52[ARKIT_MOUTH_STRETCH_RIGHT]
    xr[XR_UPPER_LIP_RAISER_L] = ar52[ARKIT_MOUTH_UPPER_UP_LEFT]
    xr[XR_UPPER_LIP_RAISER_R] = ar52[ARKIT_MOUTH_UPPER_UP_RIGHT]
    xr[XR_NOSE_WRINKLER_L] = ar52[ARKIT_NOSE_SNEER_LEFT]
    xr[XR_NOSE_WRINKLER_R] = ar52[ARKIT_NOSE_SNEER_RIGHT]
    xr[XR_TONGUE_OUT] = ar52[ARKIT_TONGUE_OUT]
    return xr^
