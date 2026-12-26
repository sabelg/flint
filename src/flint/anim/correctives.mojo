"""Corrective morphs & Gaussian RBF Pose-Space Deformation (`flint.anim.correctives`).

Upgrades in Flint v4:
- Deterministic `flint.core.detmath` (`det_asin`, `det_atan2`, `det_sin`, `det_cos`, `det_exp`).
- `RbfPoseDriver`: Gaussian Radial Basis Function pose-space solver precomputing
  `Phi^-1` (`inv_phi`) and `W = Phi^-1 * Y` at bind/finalize time via Gauss-Jordan
  partial pivoting so sculpted cardinal poses hit exact Kronecker delta weights
  (`w_m = 1, others = 0`), rest pose hits `0`, and diagonal poses interpolate
  cleanly near `sum(w_m) ~ 1.0` without `2x` additive linear bulge.
- Non-mutating `apply_to_pose` helpers alongside `NativeModel.set_morph_weight`.
"""
from std.math import sqrt
from flint.core.detmath import det_asin, det_atan2, det_sin, det_cos, det_exp
from flint.core.serial import BlobReader, BlobWriter
from flint.core.transform import Quat
from flint.assets.model import NativeModel
from flint.assets.manifest import AssetManifest, ManifestCorrective, ManifestRbfDriver
from flint.anim.helper_joints import HelperJoints
from flint.anim.pose import Pose, SkeletonInstance


struct Swing(Copyable, ImplicitlyCopyable, Movable):
    var x: Float32
    var z: Float32
    var twist: Float32

    def __init__(out self, x: Float32, z: Float32, twist: Float32):
        self.x = x
        self.z = z
        self.twist = twist


def swing_twist_y(rotation: Quat, rest: Quat) -> Swing:
    """Splits a bone's turn from rest into axial Y twist and swing `(x, z)`."""
    var turn = rest.conjugate().multiply(rotation).normalized().shortest()
    var half = det_atan2(turn.y, turn.w)
    var swing = turn.multiply(Quat(0, -det_sin(half), 0, det_cos(half)))
    var x = max(Float32(-1), min(Float32(1), swing.x))
    var z = max(Float32(-1), min(Float32(1), swing.z))
    return Swing(Float32(2.0) * det_asin(x), Float32(2.0) * det_asin(z), Float32(2.0) * half)


def corrective_weight(x: Float32, z: Float32, rotation: Quat, rest: Quat) -> Float32:
    var swing = swing_twist_y(rotation, rest)
    return max(Float32(0), min(Float32(1), x * swing.x + z * swing.z))


def corrective_weight_swing_twist(
    x: Float32, z: Float32, twist: Float32, rotation: Quat, rest: Quat
) -> Float32:
    var swing = swing_twist_y(rotation, rest)
    return max(Float32(0), min(Float32(1), x * swing.x + z * swing.z + twist * swing.twist))


struct Corrective(Copyable, ImplicitlyCopyable, Movable):
    var node: Int
    var morph: Int
    var x: Float32
    var z: Float32
    var twist: Float32

    def __init__(out self):
        self.node = -1
        self.morph = -1
        self.x = 0
        self.z = 0
        self.twist = 0


struct Correctives(Copyable, Movable):
    var handle: Int
    var rows: List[Corrective]
    var weights: List[Float32]

    def __init__(out self):
        self.handle = -1
        self.rows = List[Corrective]()
        self.weights = List[Float32]()

    def count(self) -> Int:
        return len(self.rows)

    def add_row(mut self, node: Int, morph: Int, x: Float32, z: Float32, twist: Float32 = Float32(0.0)):
        var row = Corrective()
        row.node = node
        row.morph = morph
        row.x = x
        row.z = z
        row.twist = twist
        self.rows.append(row)
        self.weights.append(Float32(0.0))

    def bind(mut self, model: NativeModel, handle: Int, table: List[ManifestCorrective]):
        if handle == self.handle:
            return
        self.handle = handle
        self.rows.clear()
        self.weights.clear()
        for entry in table:
            var row = Corrective()
            row.node = model.find_node(entry.bone)
            for index in range(len(model.morph_names)):
                if model.morph_names[index] == entry.morph:
                    row.morph = index
            if row.node < 0 or row.morph < 0:
                continue
            row.x = entry.x
            row.z = entry.z
            row.twist = Float32(0.0)
            self.rows.append(row)
            self.weights.append(0)

    def apply(mut self, mut model: NativeModel):
        for index in range(len(self.rows)):
            var row = self.rows[index]
            if row.node < 0 or row.node >= len(model.nodes):
                continue
            var weight = corrective_weight_swing_twist(
                row.x, row.z, row.twist, model.nodes[row.node].rotation, model.nodes[row.node].base_rotation
            )
            self.weights[index] = weight
            model.set_morph_weight(row.morph, weight)

    def apply_to_pose(mut self, pose: Pose, model: NativeModel, mut out_morph_weights: List[Float32]):
        var req_len = len(model.morph_names)
        for index in range(len(self.rows)):
            if self.rows[index].morph + 1 > req_len:
                req_len = self.rows[index].morph + 1
        if len(out_morph_weights) < req_len:
            out_morph_weights.resize(req_len, Float32(0.0))
        for index in range(len(self.rows)):
            var row = self.rows[index]
            if row.node < 0 or row.node >= pose.count() or row.node >= len(model.nodes):
                continue
            var weight = corrective_weight_swing_twist(
                row.x, row.z, row.twist, pose.r[row.node], model.nodes[row.node].base_rotation
            )
            self.weights[index] = weight
            if row.morph >= 0 and row.morph < len(out_morph_weights):
                out_morph_weights[row.morph] = max(out_morph_weights[row.morph], weight)


# ---------------------------------------------------------------------------
# Gaussian Radial Basis Function (RBF) Pose-Space Solver (`RbfPoseDriver`)
# ---------------------------------------------------------------------------

def _invert_square_matrix_f64(mat: List[Float32], n: Int) -> List[Float32]:
    """Gauss-Jordan elimination with partial pivoting in `Float64`, returning `mat^-1`."""
    var aug = List[Float64](length=n * n * 2, fill=0.0)
    for r in range(n):
        for c in range(n):
            aug[r * (2 * n) + c] = Float64(mat[r * n + c])
        aug[r * (2 * n) + n + r] = Float64(1.0)

    for col in range(n):
        var piv = col
        var best_abs = abs(aug[col * (2 * n) + col])
        for row in range(col + 1, n):
            var v = abs(aug[row * (2 * n) + col])
            if v > best_abs:
                best_abs = v
                piv = row
        if best_abs < Float64(1.0e-12):
            var ident = List[Float32](length=n * n, fill=0.0)
            for d in range(n):
                ident[d * n + d] = Float32(1.0)
            return ident^
        if piv != col:
            for k in range(2 * n):
                var tmp = aug[col * (2 * n) + k]
                aug[col * (2 * n) + k] = aug[piv * (2 * n) + k]
                aug[piv * (2 * n) + k] = tmp

        var diag = aug[col * (2 * n) + col]
        var inv_diag = Float64(1.0) / diag
        for k in range(2 * n):
            aug[col * (2 * n) + k] *= inv_diag

        for row in range(n):
            if row == col:
                continue
            var factor = aug[row * (2 * n) + col]
            if abs(factor) > Float64(0.0):
                for k in range(2 * n):
                    aug[row * (2 * n) + k] -= factor * aug[col * (2 * n) + k]

    var inv_out = List[Float32](length=n * n, fill=0.0)
    for r in range(n):
        for c in range(n):
            inv_out[r * n + c] = Float32(aug[r * (2 * n) + n + c])
    return inv_out^


struct RbfPoseCenter(Copyable, Movable):
    var swing_x: Float32
    var swing_z: Float32
    var twist: Float32
    var channels: List[Float32]  # multi-bone concatenated (sx, sz[, tw]) channels when len > 0
    var target_weights: List[Float32]

    def __init__(out self, sx: Float32, sz: Float32, twist: Float32, var weights: List[Float32]):
        self.swing_x = sx
        self.swing_z = sz
        self.twist = twist
        self.channels = List[Float32]()
        self.target_weights = weights^

    @staticmethod
    def multi(var channels: List[Float32], var weights: List[Float32]) -> Self:
        var sx = channels[0] if len(channels) > 0 else Float32(0.0)
        var sz = channels[1] if len(channels) > 1 else Float32(0.0)
        var tw = channels[2] if len(channels) > 2 else Float32(0.0)
        var c = Self(sx, sz, tw, weights^)
        c.channels = channels^
        return c^


struct RbfPoseDriver(Copyable, Movable):
    """Zero-allocation multi-bone Gaussian RBF pose-space deformer driving `morph_targets`
    from one (`node`) or multiple (`driver_nodes`) bones' `(swing_x, swing_z, twist)` channels.

    Precomputes `inv_phi = Phi^-1`, `coeff_matrix = Phi^-1 * Y`, and scratch buffers
    (`_scratch_k`, `_scratch_query`) at `finalize()` time so runtime `evaluate_into()`
    and `apply_to_pose()` perform ZERO heap allocations."""
    var node: Int
    var driver_nodes: List[Int]
    var morph_targets: List[Int]
    var use_twist: Bool
    var sigma: Float32
    var centers: List[RbfPoseCenter]
    var inv_phi: List[Float32]
    var coeff_matrix: List[Float32]
    var weights: List[Float32]
    var _scratch_k: List[Float32]
    var _scratch_query: List[Float32]
    var is_bound: Bool

    def __init__(out self, node: Int = -1, use_twist: Bool = False):
        self.node = node
        self.driver_nodes = List[Int]()
        if node >= 0:
            self.driver_nodes.append(node)
        self.morph_targets = List[Int]()
        self.use_twist = use_twist
        self.sigma = 0.0
        self.centers = List[RbfPoseCenter]()
        self.inv_phi = List[Float32]()
        self.coeff_matrix = List[Float32]()
        self.weights = List[Float32]()
        self._scratch_k = List[Float32]()
        self._scratch_query = List[Float32]()
        self.is_bound = False

    def set_driver_nodes(mut self, nodes: List[Int]):
        self.driver_nodes = nodes.copy()
        self.node = nodes[0] if len(nodes) > 0 else -1
        self.is_bound = False

    def _channel_dim(self) -> Int:
        var nb = max(1, len(self.driver_nodes))
        return nb * (3 if self.use_twist else 2)

    def _center_dist_sq(self, a: RbfPoseCenter, b: RbfPoseCenter) -> Float32:
        if len(a.channels) > 0 and len(a.channels) == len(b.channels):
            var acc = Float32(0.0)
            for k in range(len(a.channels)):
                var d = a.channels[k] - b.channels[k]
                acc += d * d
            return acc
        var dx = a.swing_x - b.swing_x
        var dz = a.swing_z - b.swing_z
        var dt = (a.twist - b.twist) if self.use_twist else Float32(0.0)
        return dx * dx + dz * dz + dt * dt

    def add_sculpted_pose(
        mut self,
        swing_x: Float32,
        swing_z: Float32,
        morph_target: Int,
        twist: Float32 = 0.0,
    ):
        """Registers a sculpted single-bone pose activating `morph_target` at weight `1.0`."""
        var slot = -1
        for i in range(len(self.morph_targets)):
            if self.morph_targets[i] == morph_target:
                slot = i
                break
        if slot < 0:
            slot = len(self.morph_targets)
            self.morph_targets.append(morph_target)
            for c in range(len(self.centers)):
                self.centers[c].target_weights.append(Float32(0.0))

        var w = List[Float32](length=len(self.morph_targets), fill=0.0)
        w[slot] = Float32(1.0)
        self.centers.append(RbfPoseCenter(swing_x, swing_z, twist, w^))
        self.is_bound = False

    def add_multi_bone_pose(mut self, channels: List[Float32], morph_target: Int):
        """Registers a multi-bone sculpted pose activating `morph_target` at weight `1.0`."""
        var slot = -1
        for i in range(len(self.morph_targets)):
            if self.morph_targets[i] == morph_target:
                slot = i
                break
        if slot < 0:
            slot = len(self.morph_targets)
            self.morph_targets.append(morph_target)
            for c in range(len(self.centers)):
                self.centers[c].target_weights.append(Float32(0.0))

        var w = List[Float32](length=len(self.morph_targets), fill=0.0)
        w[slot] = Float32(1.0)
        self.centers.append(RbfPoseCenter.multi(channels.copy(), w^))
        self.is_bound = False

    def finalize(mut self, sigma_override: Float32 = 0.0):
        """Inserts neutral rest pose if absent, estimates Gaussian width `sigma`,
        precomputes `inv_phi = Phi^-1` and `coeff_matrix = Phi^-1 * Y`, and allocates scratch."""
        var k_morphs = len(self.morph_targets)
        if len(self.centers) == 0 or k_morphs == 0:
            self.is_bound = False
            return

        if len(self.driver_nodes) == 0 and self.node >= 0:
            self.driver_nodes.append(self.node)
        var is_multi = len(self.centers[0].channels) > 0
        var dim = len(self.centers[0].channels) if is_multi else self._channel_dim()

        # Ensure rest pose (all zeros) is anchored at zero morph weights
        var has_rest = False
        for c in range(len(self.centers)):
            var d2 = Float32(0.0)
            if len(self.centers[c].channels) > 0:
                for k in range(len(self.centers[c].channels)):
                    d2 += self.centers[c].channels[k] * self.centers[c].channels[k]
            else:
                d2 = self.centers[c].swing_x * self.centers[c].swing_x + self.centers[c].swing_z * self.centers[c].swing_z
                if self.use_twist:
                    d2 += self.centers[c].twist * self.centers[c].twist
            if d2 < Float32(1.0e-6):
                has_rest = True
                break
        if not has_rest:
            var zero_w = List[Float32](length=k_morphs, fill=0.0)
            if is_multi:
                var zero_c = List[Float32](length=dim, fill=Float32(0.0))
                self.centers.insert(0, RbfPoseCenter.multi(zero_c^, zero_w^))
            else:
                self.centers.insert(0, RbfPoseCenter(0.0, 0.0, 0.0, zero_w^))

        var n = len(self.centers)
        if sigma_override > Float32(1.0e-4):
            self.sigma = sigma_override
        else:
            var sum_nn = Float32(0.0)
            var count_nn = 0
            for i in range(n):
                var best_d2 = Float32(1.0e30)
                for j in range(n):
                    if i == j:
                        continue
                    var d2 = self._center_dist_sq(self.centers[i], self.centers[j])
                    if d2 > Float32(1.0e-8) and d2 < best_d2:
                        best_d2 = d2
                if best_d2 < Float32(1.0e20):
                    sum_nn += sqrt(best_d2)
                    count_nn += 1
            var mean_nn = (sum_nn / Float32(count_nn)) if count_nn > 0 else Float32(1.0)
            self.sigma = max(Float32(0.15), mean_nn * Float32(0.70710678))

        var inv_2sig2 = Float32(1.0) / (Float32(2.0) * self.sigma * self.sigma)
        var phi = List[Float32](length=n * n, fill=0.0)
        for i in range(n):
            for j in range(n):
                var d2 = self._center_dist_sq(self.centers[i], self.centers[j])
                var val = det_exp(-d2 * inv_2sig2)
                if i == j:
                    val += Float32(1.0e-5)
                phi[i * n + j] = val

        self.inv_phi = _invert_square_matrix_f64(phi, n)
        self.coeff_matrix = List[Float32](length=n * k_morphs, fill=0.0)
        for i in range(n):
            for m in range(k_morphs):
                var acc = Float32(0.0)
                for j in range(n):
                    var y_jm = self.centers[j].target_weights[m] if m < len(self.centers[j].target_weights) else Float32(0.0)
                    acc += self.inv_phi[i * n + j] * y_jm
                self.coeff_matrix[i * k_morphs + m] = acc

        self.weights = List[Float32](length=k_morphs, fill=0.0)
        self._scratch_k = List[Float32](length=n, fill=0.0)
        self._scratch_query = List[Float32](length=max(3, dim), fill=0.0)
        self.is_bound = True

    def evaluate_into(mut self, swing_x: Float32, swing_z: Float32, twist: Float32 = 0.0):
        """Zero-allocation in-place RBF evaluation writing clamped `[0, 1]` weights to `self.weights`."""
        if not self.is_bound:
            self.finalize()
        var k_morphs = len(self.morph_targets)
        var n = len(self.centers)
        if not self.is_bound or k_morphs == 0 or n == 0:
            return
        if len(self._scratch_k) != n:
            self._scratch_k = List[Float32](length=n, fill=0.0)
        var inv_2sig2 = Float32(1.0) / (Float32(2.0) * self.sigma * self.sigma)
        for i in range(n):
            var dx = swing_x - self.centers[i].swing_x
            var dz = swing_z - self.centers[i].swing_z
            var dt = (twist - self.centers[i].twist) if self.use_twist else Float32(0.0)
            self._scratch_k[i] = det_exp(-(dx * dx + dz * dz + dt * dt) * inv_2sig2)

        for m in range(k_morphs):
            var w = Float32(0.0)
            for i in range(n):
                w += self._scratch_k[i] * self.coeff_matrix[i * k_morphs + m]
            self.weights[m] = max(Float32(0.0), min(Float32(1.0), w))

    def evaluate_multi_into(mut self, query_channels: List[Float32]):
        """Zero-allocation multi-bone RBF evaluation writing clamped `[0, 1]` weights to `self.weights`."""
        if not self.is_bound:
            self.finalize()
        var k_morphs = len(self.morph_targets)
        var n = len(self.centers)
        if not self.is_bound or k_morphs == 0 or n == 0:
            return
        if len(self._scratch_k) != n:
            self._scratch_k = List[Float32](length=n, fill=0.0)
        var inv_2sig2 = Float32(1.0) / (Float32(2.0) * self.sigma * self.sigma)
        var qn = len(query_channels)
        for i in range(n):
            var d2 = Float32(0.0)
            ref cc = self.centers[i].channels
            var dim = min(qn, len(cc))
            for k in range(dim):
                var d = query_channels[k] - cc[k]
                d2 += d * d
            self._scratch_k[i] = det_exp(-d2 * inv_2sig2)
        for m in range(k_morphs):
            var w = Float32(0.0)
            for i in range(n):
                w += self._scratch_k[i] * self.coeff_matrix[i * k_morphs + m]
            self.weights[m] = max(Float32(0.0), min(Float32(1.0), w))

    def _evaluate_scratch_query(mut self):
        """Zero-allocation multi-bone RBF evaluation reading from `self._scratch_query`."""
        if not self.is_bound:
            self.finalize()
        var k_morphs = len(self.morph_targets)
        var n = len(self.centers)
        if not self.is_bound or k_morphs == 0 or n == 0:
            return
        if len(self._scratch_k) != n:
            self._scratch_k = List[Float32](length=n, fill=0.0)
        var inv_2sig2 = Float32(1.0) / (Float32(2.0) * self.sigma * self.sigma)
        var qn = len(self._scratch_query)
        for i in range(n):
            var d2 = Float32(0.0)
            ref cc = self.centers[i].channels
            var dim = min(qn, len(cc))
            for k in range(dim):
                var d = self._scratch_query[k] - cc[k]
                d2 += d * d
            self._scratch_k[i] = det_exp(-d2 * inv_2sig2)
        for m in range(k_morphs):
            var w = Float32(0.0)
            for i in range(n):
                w += self._scratch_k[i] * self.coeff_matrix[i * k_morphs + m]
            self.weights[m] = max(Float32(0.0), min(Float32(1.0), w))

    def evaluate(mut self, swing_x: Float32, swing_z: Float32, twist: Float32 = 0.0) -> List[Float32]:
        """Evaluates clamped `[0, 1]` morph weights at `(swing_x, swing_z, twist)`."""
        self.evaluate_into(swing_x, swing_z, twist)
        return self.weights.copy()

    def apply(mut self, mut model: NativeModel):
        if len(self.driver_nodes) > 1:
            if not self.is_bound:
                self.finalize()
            var step = 3 if self.use_twist else 2
            var dim = len(self.driver_nodes) * step
            if len(self._scratch_query) != dim:
                self._scratch_query = List[Float32](length=dim, fill=0.0)
            for di in range(len(self.driver_nodes)):
                var dn = self.driver_nodes[di]
                if dn >= 0 and dn < len(model.nodes):
                    var sw = swing_twist_y(model.nodes[dn].rotation, model.nodes[dn].base_rotation)
                    self._scratch_query[di * step + 0] = sw.x
                    self._scratch_query[di * step + 1] = sw.z
                    if self.use_twist:
                        self._scratch_query[di * step + 2] = sw.twist
            self._evaluate_scratch_query()
            for m in range(len(self.morph_targets)):
                model.set_morph_weight(self.morph_targets[m], self.weights[m])
            return
        if self.node < 0 or self.node >= len(model.nodes):
            return
        var sw = swing_twist_y(model.nodes[self.node].rotation, model.nodes[self.node].base_rotation)
        self.evaluate_into(sw.x, sw.z, sw.twist)
        for m in range(len(self.morph_targets)):
            model.set_morph_weight(self.morph_targets[m], self.weights[m])

    def apply_to_pose(mut self, pose: Pose, model: NativeModel, mut out_morph_weights: List[Float32]):
        var req_len = len(model.morph_names)
        for m in range(len(self.morph_targets)):
            if self.morph_targets[m] + 1 > req_len:
                req_len = self.morph_targets[m] + 1
        if len(out_morph_weights) < req_len:
            out_morph_weights.resize(req_len, Float32(0.0))
        if len(self.driver_nodes) > 1:
            if not self.is_bound:
                self.finalize()
            var step = 3 if self.use_twist else 2
            var dim = len(self.driver_nodes) * step
            if len(self._scratch_query) != dim:
                self._scratch_query = List[Float32](length=dim, fill=0.0)
            for di in range(len(self.driver_nodes)):
                var dn = self.driver_nodes[di]
                if dn >= 0 and dn < pose.count() and dn < len(model.nodes):
                    var sw = swing_twist_y(pose.r[dn], model.nodes[dn].base_rotation)
                    self._scratch_query[di * step + 0] = sw.x
                    self._scratch_query[di * step + 1] = sw.z
                    if self.use_twist:
                        self._scratch_query[di * step + 2] = sw.twist
            self._evaluate_scratch_query()
            for m in range(len(self.morph_targets)):
                var idx = self.morph_targets[m]
                if idx >= 0 and idx < len(out_morph_weights):
                    out_morph_weights[idx] = max(out_morph_weights[idx], self.weights[m])
            return
        if self.node < 0 or self.node >= pose.count() or self.node >= len(model.nodes):
            return
        var sw = swing_twist_y(pose.r[self.node], model.nodes[self.node].base_rotation)
        self.evaluate_into(sw.x, sw.z, sw.twist)
        for m in range(len(self.morph_targets)):
            var idx = self.morph_targets[m]
            if idx >= 0 and idx < len(out_morph_weights):
                out_morph_weights[idx] = max(out_morph_weights[idx], self.weights[m])

    def write_bin(self, mut out: BlobWriter):
        out.integer(self.node)
        out.boolean(self.use_twist)
        out.f32(self.sigma)
        out.u32(UInt32(len(self.driver_nodes)))
        for i in range(len(self.driver_nodes)):
            out.integer(self.driver_nodes[i])
        out.u32(UInt32(len(self.morph_targets)))
        for i in range(len(self.morph_targets)):
            out.integer(self.morph_targets[i])
        out.u32(UInt32(len(self.centers)))
        for i in range(len(self.centers)):
            ref c = self.centers[i]
            out.f32(c.swing_x)
            out.f32(c.swing_z)
            out.f32(c.twist)
            out.u32(UInt32(len(c.channels)))
            for k in range(len(c.channels)):
                out.f32(c.channels[k])
            out.u32(UInt32(len(c.target_weights)))
            for k in range(len(c.target_weights)):
                out.f32(c.target_weights[k])

    @staticmethod
    def read_bin(mut reader: BlobReader) raises -> Self:
        var node = reader.integer()
        var use_tw = reader.boolean()
        var sig = reader.f32()
        var drv = Self(node, use_tw)
        drv.driver_nodes.clear()
        var n_dn = Int(reader.u32())
        for _ in range(n_dn):
            drv.driver_nodes.append(reader.integer())
        var n_mt = Int(reader.u32())
        for _ in range(n_mt):
            drv.morph_targets.append(reader.integer())
        var n_c = Int(reader.u32())
        for _ in range(n_c):
            var sx = reader.f32()
            var sz = reader.f32()
            var tw = reader.f32()
            var n_ch = Int(reader.u32())
            var chs = List[Float32](capacity=n_ch)
            for _ in range(n_ch):
                chs.append(reader.f32())
            var n_tw = Int(reader.u32())
            var tws = List[Float32](capacity=n_tw)
            for _ in range(n_tw):
                tws.append(reader.f32())
            var c = RbfPoseCenter(sx, sz, tw, tws^)
            c.channels = chs^
            drv.centers.append(c^)
        if reader.failed:
            raise Error("RbfPoseDriver: truncated binary payload")
        drv.finalize(sig)
        return drv^


def bind_manifest_rbf_driver(model: NativeModel, spec: ManifestRbfDriver) -> RbfPoseDriver:
    """Binds a `ManifestRbfDriver` specification onto `model`'s node and morph-target indices
    and precomputes `Phi^-1` / `W = Phi^-1 * Y` for zero-allocation corrective evaluation."""
    var drv = RbfPoseDriver(-1, spec.use_twist)
    var d_nodes = List[Int]()
    for i in range(len(spec.driver_bones)):
        var ni = model.find_node(spec.driver_bones[i])
        if ni >= 0:
            d_nodes.append(ni)
    if len(d_nodes) == 0 and spec.bone.byte_length() > 0:
        var ni = model.find_node(spec.bone)
        if ni >= 0:
            d_nodes.append(ni)
    if len(d_nodes) == 0:
        return drv^
    drv.set_driver_nodes(d_nodes)

    var m_targets = List[Int]()
    for i in range(len(spec.morphs)):
        var m_idx = -1
        for k in range(len(model.morph_names)):
            if model.morph_names[k] == spec.morphs[i]:
                m_idx = k
                break
        if m_idx >= 0:
            m_targets.append(m_idx)
    if len(m_targets) == 0:
        return drv^
    drv.morph_targets = m_targets.copy()

    var k_morphs = len(m_targets)
    for ci in range(len(spec.centers)):
        ref c = spec.centers[ci]
        var w = List[Float32](length=k_morphs, fill=Float32(0.0))
        for mi in range(min(k_morphs, len(c.target_weights))):
            w[mi] = c.target_weights[mi]
        if len(c.channels) > 0:
            drv.centers.append(RbfPoseCenter.multi(c.channels.copy(), w^))
        else:
            drv.centers.append(RbfPoseCenter(c.swing_x, c.swing_z, c.twist, w^))
    drv.finalize(spec.sigma)
    return drv^


def bind_manifest_rbf_drivers(model: NativeModel, specs: List[ManifestRbfDriver]) -> List[RbfPoseDriver]:
    """Binds every `ManifestRbfDriver` from a manifest onto `model`."""
    var out = List[RbfPoseDriver](capacity=len(specs))
    for i in range(len(specs)):
        var drv = bind_manifest_rbf_driver(model, specs[i])
        if drv.is_bound:
            out.append(drv^)
    return out^


def _node_morph_count(model: NativeModel, node_idx: Int) -> Int:
    """Returns the maximum morph target count across a node's `base_morph_weights`,
    primary `mesh`, and all multi-primitive `mesh_indices`."""
    if node_idx < 0 or node_idx >= len(model.nodes):
        return 0
    ref nd = model.nodes[node_idx]
    var mc = len(nd.base_morph_weights)
    if nd.mesh >= 0 and nd.mesh < len(model.meshes):
        mc = max(mc, model.meshes[nd.mesh].morph_count)
    for k in range(len(nd.mesh_indices)):
        var mi = nd.mesh_indices[k]
        if mi >= 0 and mi < len(model.meshes):
            mc = max(mc, model.meshes[mi].morph_count)
    return mc


def _node_matches_driven_morphs(
    model: NativeModel, node_idx: Int, driven_names: List[String]
) -> Bool:
    """Returns True when `node_idx` carries morph targets sharing any driven channel name
    (or when mesh-level `morph_names` are unset and the node carries morph targets)."""
    if _node_morph_count(model, node_idx) <= 0:
        return False
    if len(driven_names) == 0:
        return True
    ref nd = model.nodes[node_idx]
    var any_mesh_named = False
    if nd.mesh >= 0 and nd.mesh < len(model.meshes):
        ref m = model.meshes[nd.mesh]
        if len(m.morph_names) > 0:
            any_mesh_named = True
            for mn in m.morph_names:
                for dn in driven_names:
                    if mn == dn:
                        return True
    for k in range(len(nd.mesh_indices)):
        var mi = nd.mesh_indices[k]
        if mi >= 0 and mi < len(model.meshes):
            ref m = model.meshes[mi]
            if len(m.morph_names) > 0:
                any_mesh_named = True
                for mn in m.morph_names:
                    for dn in driven_names:
                        if mn == dn:
                            return True
    # Procedural/shared-channel models often populate `model.morph_names` with empty per-mesh `morph_names`
    return not any_mesh_named


struct PostIkDeformationStack(Copyable, Movable):
    """Unified multi-channel post-IK deformation stage executing:
    `HelperJoints.apply_to_pose` -> multi-bone zero-alloc `RbfPoseDriver`s -> swing/twist `Correctives`,
    emitting per-channel corrective arrays (`morph_channel_indices`, `morph_channel_weights`,
    `morph_weight_by_channel`) plus backwards-compatible scalar `morph_weight`, and writing ALL
    active corrective morph channels into `skel.pose.morphs[morph_node]` and every node in
    `extra_morph_nodes`."""
    var helpers: HelperJoints
    var rbf_drivers: List[RbfPoseDriver]
    var correctives: Correctives
    var morph_node: Int
    var extra_morph_nodes: List[Int]
    var morph_buffer: List[Float32]
    var morph_channel_indices: List[Int]
    var morph_channel_weights: List[Float32]
    var morph_weight: Float32
    var _driver_buffer: List[Float32]
    var _driven_mask: List[Bool]
    var evaluations: Int

    def __init__(out self, morph_node: Int = 0):
        self.helpers = HelperJoints()
        self.rbf_drivers = List[RbfPoseDriver]()
        self.correctives = Correctives()
        self.morph_node = morph_node
        self.extra_morph_nodes = List[Int]()
        self.morph_buffer = List[Float32]()
        self.morph_channel_indices = List[Int]()
        self.morph_channel_weights = List[Float32]()
        self.morph_weight = Float32(0.0)
        self._driver_buffer = List[Float32]()
        self._driven_mask = List[Bool]()
        self.evaluations = 0

    def add_extra_morph_node(mut self, node_idx: Int):
        """Registers an additional morph-bearing primitive node (deduplicated against `morph_node`)."""
        if node_idx < 0 or node_idx == self.morph_node:
            return
        for i in range(len(self.extra_morph_nodes)):
            if self.extra_morph_nodes[i] == node_idx:
                return
        self.extra_morph_nodes.append(node_idx)

    def add_rbf_driver(mut self, var driver: RbfPoseDriver):
        """Registers a finalized (or auto-finalized) Gaussian RBF corrective driver."""
        self.rbf_drivers.append(driver^)

    def add_swing_twist_corrective(
        mut self,
        node: Int,
        morph: Int,
        x: Float32,
        z: Float32,
        twist: Float32 = Float32(0.0),
    ):
        """Registers a per-bone swing/twist corrective targeting morph channel `morph`."""
        self.correctives.add_row(node, morph, x, z, twist)

    def active_channel_count(self) -> Int:
        return len(self.morph_channel_indices)

    def morph_weight_by_channel(self, channel: Int) -> Float32:
        """Returns the last evaluated corrective weight for morph `channel` (0.0 if inactive)."""
        for i in range(len(self.morph_channel_indices)):
            if self.morph_channel_indices[i] == channel:
                return self.morph_channel_weights[i]
        if channel >= 0 and channel < len(self._driver_buffer):
            return self._driver_buffer[channel]
        return Float32(0.0)

    def _required_morph_count(self, model: NativeModel) -> Int:
        var n_morphs = len(model.morph_names)
        n_morphs = max(n_morphs, _node_morph_count(model, self.morph_node))
        for ei in range(len(self.extra_morph_nodes)):
            n_morphs = max(n_morphs, _node_morph_count(model, self.extra_morph_nodes[ei]))
        for di in range(len(self.rbf_drivers)):
            ref drv = self.rbf_drivers[di]
            for m in range(len(drv.morph_targets)):
                if drv.morph_targets[m] + 1 > n_morphs:
                    n_morphs = drv.morph_targets[m] + 1
        for ri in range(len(self.correctives.rows)):
            if self.correctives.rows[ri].morph + 1 > n_morphs:
                n_morphs = self.correctives.rows[ri].morph + 1
        return n_morphs

    def _prepare_channel_buffers(mut self, n_morphs: Int):
        if len(self.morph_buffer) < n_morphs:
            self.morph_buffer.resize(n_morphs, Float32(0.0))
        if len(self._driver_buffer) < n_morphs:
            self._driver_buffer.resize(n_morphs, Float32(0.0))
        if len(self._driven_mask) < n_morphs:
            self._driven_mask.resize(n_morphs, False)
        for i in range(n_morphs):
            self._driver_buffer[i] = Float32(0.0)
            self._driven_mask[i] = False
        for di in range(len(self.rbf_drivers)):
            ref drv = self.rbf_drivers[di]
            for m in range(len(drv.morph_targets)):
                var ch = drv.morph_targets[m]
                if ch >= 0 and ch < n_morphs:
                    self._driven_mask[ch] = True
        for ri in range(len(self.correctives.rows)):
            var ch = self.correctives.rows[ri].morph
            if ch >= 0 and ch < n_morphs:
                self._driven_mask[ch] = True

    def _emit_active_channels(mut self, n_morphs: Int):
        self.morph_channel_indices.clear()
        self.morph_channel_weights.clear()
        var max_w = Float32(0.0)
        for ch in range(n_morphs):
            var w = max(Float32(0.0), min(Float32(1.0), self._driver_buffer[ch]))
            self._driver_buffer[ch] = w
            if self._driven_mask[ch]:
                self.morph_buffer[ch] = w
            elif w > self.morph_buffer[ch]:
                self.morph_buffer[ch] = w
            if w > Float32(1.0e-6):
                self.morph_channel_indices.append(ch)
                self.morph_channel_weights.append(w)
                if w > max_w:
                    max_w = w
        self.morph_weight = max_w

    def bind_manifest(mut self, model: NativeModel, handle: Int, manifest: AssetManifest) -> Int:
        """Auto-binds `manifest.skeleton` helper joints, `manifest.rbf_drivers`, and
        `manifest.correctives` onto `model`, resolving `morph_node` and populating
        `extra_morph_nodes` for every additional mesh primitive node sharing morph target
        channels. Returns total bound deformation items."""
        if len(manifest.skeleton) > 0:
            self.helpers.bind(model, handle, manifest.skeleton)
        if len(manifest.rbf_drivers) > 0:
            self.rbf_drivers = bind_manifest_rbf_drivers(model, manifest.rbf_drivers)
        if len(manifest.correctives) > 0:
            self.correctives.bind(model, handle, manifest.correctives)

        # Collect driven morph target names to match all primitive nodes sharing corrective channels
        var driven_names = List[String]()
        for di in range(len(self.rbf_drivers)):
            ref drv = self.rbf_drivers[di]
            for mi in range(len(drv.morph_targets)):
                var ch = drv.morph_targets[mi]
                if ch >= 0 and ch < len(model.morph_names):
                    driven_names.append(model.morph_names[ch])
        for ri in range(len(self.correctives.rows)):
            var ch = self.correctives.rows[ri].morph
            if ch >= 0 and ch < len(model.morph_names):
                driven_names.append(model.morph_names[ch])

        var morph_candidates = List[Int]()
        for ni in range(len(model.nodes)):
            if _node_matches_driven_morphs(model, ni, driven_names):
                morph_candidates.append(ni)

        # Auto-resolve primary morph_node when unset/default or when current morph_node has no morphs
        if len(morph_candidates) > 0:
            if self.morph_node <= 0 or _node_morph_count(model, self.morph_node) == 0:
                self.morph_node = morph_candidates[0]
            self.extra_morph_nodes.clear()
            for ci in range(len(morph_candidates)):
                var cand = morph_candidates[ci]
                if cand != self.morph_node:
                    self.add_extra_morph_node(cand)
        else:
            self.extra_morph_nodes.clear()
        return self.helpers.count() + len(self.rbf_drivers) + self.correctives.count()

    def _write_node_morphs_preserving_undriven(
        self, mut skel: SkeletonInstance, model: NativeModel, node_idx: Int, n_morphs: Int
    ):
        if node_idx < 0 or node_idx >= skel.node_count:
            return
        var out_w = List[Float32](length=n_morphs, fill=Float32(0.0))
        if node_idx in skel.pose.morphs:
            try:
                ref cur = skel.pose.morphs[node_idx]
                var total_len = max(n_morphs, len(cur))
                if total_len > n_morphs:
                    out_w.resize(total_len, Float32(0.0))
                for i in range(len(cur)):
                    out_w[i] = cur[i]
            except:
                pass
        elif node_idx < len(model.nodes) and len(model.nodes[node_idx].base_morph_weights) > 0:
            ref bm = model.nodes[node_idx].base_morph_weights
            var total_len = max(n_morphs, len(bm))
            if total_len > n_morphs:
                out_w.resize(total_len, Float32(0.0))
            for i in range(len(bm)):
                out_w[i] = bm[i]
        for ch in range(n_morphs):
            var w = self._driver_buffer[ch]
            if self._driven_mask[ch]:
                out_w[ch] = w
            elif w > out_w[ch]:
                out_w[ch] = w
        skel.pose.morphs[node_idx] = out_w^

    def apply_to_skeleton(mut self, mut skel: SkeletonInstance, model: NativeModel):
        """Runs HelperJoints -> multi-driver RbfPoseDrivers -> swing/twist Correctives into `skel`,
        emitting per-channel `morph_channel_indices`/`morph_channel_weights` and writing ALL active
        morph channels into `skel.pose.morphs[morph_node]` and every node in `extra_morph_nodes`."""
        skel.ensure_topology(model)
        if self.helpers.count() > 0:
            self.helpers.apply_to_pose(skel.pose, model)
            skel.update_matrices(model)

        var n_morphs = self._required_morph_count(model)
        self.morph_channel_indices.clear()
        self.morph_channel_weights.clear()
        self.morph_weight = Float32(0.0)
        if n_morphs > 0:
            self._prepare_channel_buffers(n_morphs)
            if self.morph_node in skel.pose.morphs:
                try:
                    ref cur_m = skel.pose.morphs[self.morph_node]
                    for i in range(n_morphs):
                        self.morph_buffer[i] = cur_m[i] if i < len(cur_m) else Float32(0.0)
                except:
                    for i in range(n_morphs):
                        self.morph_buffer[i] = Float32(0.0)
            else:
                for i in range(n_morphs):
                    self.morph_buffer[i] = Float32(0.0)

            for di in range(len(self.rbf_drivers)):
                self.rbf_drivers[di].apply_to_pose(skel.pose, model, self._driver_buffer)
            if self.correctives.count() > 0:
                self.correctives.apply_to_pose(skel.pose, model, self._driver_buffer)

            self._emit_active_channels(n_morphs)

            if self.morph_node >= 0 and self.morph_node < skel.node_count:
                skel.pose.morphs[self.morph_node] = self.morph_buffer.copy()
            for ei in range(len(self.extra_morph_nodes)):
                var en = self.extra_morph_nodes[ei]
                if en >= 0 and en < skel.node_count and en != self.morph_node:
                    self._write_node_morphs_preserving_undriven(skel, model, en, n_morphs)
        self.evaluations += 1

    def _sync_model_node_morphs(self, mut model: NativeModel, node_idx: Int, n_morphs: Int):
        if node_idx < 0 or node_idx >= len(model.nodes):
            return
        ref nd = model.nodes[node_idx]
        if len(nd.morph_weights) < n_morphs:
            nd.morph_weights.resize(n_morphs, Float32(0.0))
        for ch in range(n_morphs):
            if self._driven_mask[ch]:
                nd.morph_weights[ch] = self._driver_buffer[ch]

    def apply_to_model(mut self, mut model: NativeModel):
        """Evaluates all helper joints, RBF drivers, and swing/twist correctives directly onto
        `model`, writing every driven morph channel via `model.set_morph_weight` and syncing
        `morph_node` plus all `extra_morph_nodes`."""
        if self.helpers.count() > 0:
            self.helpers.apply(model)
        var n_morphs = self._required_morph_count(model)
        self.morph_channel_indices.clear()
        self.morph_channel_weights.clear()
        self.morph_weight = Float32(0.0)
        if n_morphs > 0:
            self._prepare_channel_buffers(n_morphs)
            for i in range(n_morphs):
                self.morph_buffer[i] = model.morph_weights[i] if i < len(model.morph_weights) else Float32(0.0)
            var tmp_pose = Pose(len(model.nodes))
            for ni in range(len(model.nodes)):
                tmp_pose.t[ni] = model.nodes[ni].translation
                tmp_pose.r[ni] = model.nodes[ni].rotation
                tmp_pose.s[ni] = model.nodes[ni].scale
            for di in range(len(self.rbf_drivers)):
                self.rbf_drivers[di].apply_to_pose(tmp_pose, model, self._driver_buffer)
            if self.correctives.count() > 0:
                self.correctives.apply_to_pose(tmp_pose, model, self._driver_buffer)
            self._emit_active_channels(n_morphs)
            for ch in range(n_morphs):
                if self._driven_mask[ch]:
                    model.set_morph_weight(ch, self.morph_buffer[ch])
            self._sync_model_node_morphs(model, self.morph_node, n_morphs)
            for ei in range(len(self.extra_morph_nodes)):
                var en = self.extra_morph_nodes[ei]
                if en != self.morph_node:
                    self._sync_model_node_morphs(model, en, n_morphs)
        self.evaluations += 1
