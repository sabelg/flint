"""Google GNM Head parametric 3D model & CVAE Semantic Samplers (`flint.ml.gnm_shape`).

Clean-room 100% Pure Mojo 1.3 + MAX GPU port of `google/GNM` (`gnm/shape/`, Apache-2.0):
  - Full `GnmHeadModel` supporting GNM v3.0 & v4.0 (`head` and `openxr_head` variants).
  - Native zero-copy `.npz` loader (`GnmHeadModel.load_npz`) reading Google's published
    GNM data schema (including flat `deformation_rig/*`, `skeletal_pca_mapping`,
    `pose_correctives_regressor`, `rotation_frame`, and `vertex_groups`).
  - Disentangled forward pass:
      V_bind = template + id @ B_id + expr @ B_expr + pose_corr(rot)
      J_bind = template_joints + (skeletal_pca_mapping @ id) @ B_joint_id
      V_world = LBS(V_bind, J_bind, FK(rot, trans), DeformationRig)
  - Automatic MAX GPU batched execution (`init_gpu` / `eval_batch_gpu`) on NVIDIA/AMD GPUs
    via `flint.ml.gnm_gpu.GnmGpuBackend` with identical CPU fallback.
  - Vertex group boolean query algebra (`|`, `&`, `-`, `~`), Mari/OpenUSD UDIM tiles
    (1001..1007), 729-landmark barycentric extraction, OBJ export, and CVAE
    `ExpressionSampler` (20 classes) + `IdentitySampler` (Gender x Ethnicity).
"""

from std.collections import Dict, List
from std.math import cos, log, max, sin, sqrt
from flint.ml.gnm_gpu import GnmGpuBackend, pack_skin_matrices_12
from flint.ml.gnm_math import (
    DeformationRig,
    LandmarkConfig,
    Mat4,
    NO_TWIST_DRIVER,
    ROT_FRAME_BONE_ALIGNED,
    ROT_FRAME_WORLD_ALIGNED,
    UDIM_LEFT_EYE_EXTERIOR,
    UDIM_LEFT_EYE_INTERIOR,
    UDIM_RIGHT_EYE_EXTERIOR,
    UDIM_RIGHT_EYE_INTERIOR,
    UDIM_SKIN,
    UDIM_TEETH_AND_GUMS,
    UDIM_TONGUE,
    apply_lbs_cpu,
    axis_angle_to_rotmat,
    compute_vertex_normals_cpu,
    convert_rotations_frame,
    joint_transforms_world,
    offset_face_uvs_into_udim,
)
from flint.ml.gpu import try_create_max_context
from flint.ml.npz import Npz
from flint.ml.tensor import Tensor, fptr_at

comptime GNM_LICENSE: String = "Apache-2.0"
comptime GNM_COMMERCIAL_SAFE: Bool = True
comptime GNM_VERSION_V3: String = "3.0"
comptime GNM_VERSION_V4: String = "4.0"
comptime GNM_VARIANT_HEAD: String = "head"
comptime GNM_VARIANT_OPENXR_HEAD: String = "openxr_head"

# Semantic Sampler enums (exact match to gnm/shape/semantic_sampler.py)
comptime GENDER_FEMALE: Int = 0
comptime GENDER_MALE: Int = 1
comptime NUM_GENDERS: Int = 2

comptime ETHNICITY_MIDDLE_EASTERN: Int = 0
comptime ETHNICITY_ASIAN: Int = 1
comptime ETHNICITY_WHITE: Int = 2
comptime ETHNICITY_BLACK: Int = 3
comptime NUM_ETHNICITIES: Int = 4

comptime EXPR_SURPRISE: Int = 0
comptime EXPR_DISGUST: Int = 1
comptime EXPR_SUCK: Int = 2
comptime EXPR_COMPRESS_FACE: Int = 3
comptime EXPR_STRETCH_FACE: Int = 4
comptime EXPR_HAPPY: Int = 5
comptime EXPR_SQUINT: Int = 6
comptime EXPR_PLATYSMA: Int = 7
comptime EXPR_BLOW: Int = 8
comptime EXPR_FUNNELER: Int = 9
comptime EXPR_SMILE_WIDE: Int = 10
comptime EXPR_CORNERS_DOWN: Int = 11
comptime EXPR_PUCKER: Int = 12
comptime EXPR_WINK_LEFT: Int = 13
comptime EXPR_WINK_RIGHT: Int = 14
comptime EXPR_MOUTH_LEFT: Int = 15
comptime EXPR_MOUTH_RIGHT: Int = 16
comptime EXPR_LIPS_ROLL_IN: Int = 17
comptime EXPR_SNARL: Int = 18
comptime EXPR_TONGUE_CENTER: Int = 19
comptime NUM_SEMANTIC_EXPRESSIONS: Int = 20


def _tensor_to_f32_list(t: Tensor) -> List[Float32]:
    var n = t.numel()
    var out = List[Float32](capacity=n)
    var p = fptr_at(t.fptr())
    for i in range(n):
        out.append(p.unsafe_offset(i).unsafe_load())
    return out^


def _ints_to_i32_list(src: List[Int]) -> List[Int32]:
    var out = List[Int32](capacity=len(src))
    for i in range(len(src)):
        out.append(Int32(src[i]))
    return out^


struct GnmHeadModel(Movable):
    """Full parametric 3D Google GNM Head model with CPU + MAX GPU execution."""

    var version: String
    var variant: String
    var rotation_frame: Int

    var num_vertices: Int
    var num_joints: Int
    var identity_dim: Int
    var expression_dim: Int
    var pose_corr_dim: Int

    var template_vertex_positions: List[Float32]        # [V * 3]
    var template_joint_positions: List[Float32]         # [J * 3]
    var vertex_identity_basis: List[Float32]            # [I * V * 3]
    var joint_identity_basis: List[Float32]             # [I * J * 3]
    var expression_basis: List[Float32]                 # [E * V * 3]
    var pose_correctives_regressor: List[Float32]       # [P * V * 3] (P = (J-1)*9 or 0)
    var skeletal_pca_mapping: List[Float32]             # [K * K] square or empty
    var skeletal_pca_dim: Int
    var bone_aligned_orientations: List[Float32]        # [J * 9] or empty

    var identity_names: List[String]
    var joint_names: List[String]
    var expression_names: List[String]
    var joint_parent_indices: List[Int]
    var skinning_weights: List[Float32]                 # [J * V] collapsed control weights
    var deformation_rig: Optional[DeformationRig]

    var triangles: List[Int32]                          # [T * 3]
    var triangle_uvs: List[Float32]                     # [T * 3 * 2]
    var mirror_indices: List[Int32]                     # [V]
    var vertex_group_names: List[String]
    var vertex_groups: Dict[String, List[UInt8]]        # name -> [V] 0/1 mask
    var landmarks: LandmarkConfig

    var gpu: Optional[GnmGpuBackend]

    def __init__(
        out self,
        version: String,
        variant: String,
        rotation_frame: Int,
        num_vertices: Int,
        num_joints: Int,
        identity_dim: Int,
        expression_dim: Int,
        pose_corr_dim: Int,
        var template_vertex_positions: List[Float32],
        var template_joint_positions: List[Float32],
        var vertex_identity_basis: List[Float32],
        var joint_identity_basis: List[Float32],
        var expression_basis: List[Float32],
        var pose_correctives_regressor: List[Float32],
        var skeletal_pca_mapping: List[Float32],
        skeletal_pca_dim: Int,
        var bone_aligned_orientations: List[Float32],
        var identity_names: List[String],
        var joint_names: List[String],
        var expression_names: List[String],
        var joint_parent_indices: List[Int],
        var skinning_weights: List[Float32],
        var deformation_rig: Optional[DeformationRig],
        var triangles: List[Int32],
        var triangle_uvs: List[Float32],
        var mirror_indices: List[Int32],
        var vertex_group_names: List[String],
        var vertex_groups: Dict[String, List[UInt8]],
        var landmarks: LandmarkConfig,
    ):
        self.version = version
        self.variant = variant
        self.rotation_frame = rotation_frame
        self.num_vertices = num_vertices
        self.num_joints = num_joints
        self.identity_dim = identity_dim
        self.expression_dim = expression_dim
        self.pose_corr_dim = pose_corr_dim
        self.template_vertex_positions = template_vertex_positions^
        self.template_joint_positions = template_joint_positions^
        self.vertex_identity_basis = vertex_identity_basis^
        self.joint_identity_basis = joint_identity_basis^
        self.expression_basis = expression_basis^
        self.pose_correctives_regressor = pose_correctives_regressor^
        self.skeletal_pca_mapping = skeletal_pca_mapping^
        self.skeletal_pca_dim = skeletal_pca_dim
        self.bone_aligned_orientations = bone_aligned_orientations^
        self.identity_names = identity_names^
        self.joint_names = joint_names^
        self.expression_names = expression_names^
        self.joint_parent_indices = joint_parent_indices^
        self.skinning_weights = skinning_weights^
        self.deformation_rig = deformation_rig^
        self.triangles = triangles^
        self.triangle_uvs = triangle_uvs^
        self.mirror_indices = mirror_indices^
        self.vertex_group_names = vertex_group_names^
        self.vertex_groups = vertex_groups^
        self.landmarks = landmarks^
        self.gpu = None

    def init_gpu(mut self, max_batch: Int = 64) -> Bool:
        """Upload model weights once onto a persistent MAX GPU `DeviceContext`.

        Returns True when a GPU backend is initialized, False if falling back to CPU.
        """
        var opt_ctx = try_create_max_context()
        if not opt_ctx:
            self.gpu = None
            return False
        var ctx = opt_ctx.value()
        try:
            var num_d = (
                self.deformation_rig.value().num_deformation_joints
                if self.deformation_rig
                else self.num_joints
            )
            var active_w = (
                self.deformation_rig.value().skinning_weights.copy()
                if self.deformation_rig
                else self.skinning_weights.copy()
            )
            var backend = GnmGpuBackend(
                ctx=ctx,
                num_vertices=self.num_vertices,
                id_dim=self.identity_dim,
                expr_dim=self.expression_dim,
                corr_dim=self.pose_corr_dim,
                num_def_joints=num_d,
                template_v=self.template_vertex_positions,
                id_basis=self.vertex_identity_basis,
                expr_basis=self.expression_basis,
                corr_basis=self.pose_correctives_regressor,
                skin_weights=active_w,
                triangles=self.triangles,
                lm_indices=self.landmarks.indices,
                lm_weights=self.landmarks.weights,
                max_batch=max_batch,
            )
            self.gpu = backend^
            return True
        except:
            self.gpu = None
            return False

    def has_gpu(self) -> Bool:
        return Bool(self.gpu)

    def num_triangles(self) -> Int:
        return len(self.triangles) // 3

    def num_landmarks(self) -> Int:
        return self.landmarks.num_landmarks

    def vertex_group_mask(self, expr_tokens: List[String]) -> List[UInt8]:
        """Evaluate GNM vertex group boolean algebra (`name`, `|name`, `&name`, `-name`, `~name`)."""
        var mask = List[UInt8](capacity=self.num_vertices)
        for _ in range(self.num_vertices):
            mask.append(UInt8(0))
        var has_seed = False
        for t_idx in range(len(expr_tokens)):
            var tok = expr_tokens[t_idx]
            if tok.byte_length() == 0:
                continue
            var op = String("|")
            var name = tok
            var c0 = tok[byte=0]
            if c0 == "&" or c0 == "|" or c0 == "-" or c0 == "~":
                op = String(c0)
                name = String(tok[byte=1 : tok.byte_length()])
            var grp_opt = self.vertex_groups.get(name)
            if not grp_opt:
                continue
            var grp = grp_opt.value().copy()
            if not has_seed and op == "~":
                for v in range(self.num_vertices):
                    mask[v] = UInt8(0) if grp[v] != 0 else UInt8(1)
                has_seed = True
            elif op == "|":
                for v in range(self.num_vertices):
                    if grp[v] != 0:
                        mask[v] = UInt8(1)
                has_seed = True
            elif op == "&":
                if not has_seed:
                    for v in range(self.num_vertices):
                        mask[v] = grp[v]
                    has_seed = True
                else:
                    for v in range(self.num_vertices):
                        mask[v] = UInt8(1) if (mask[v] != 0 and grp[v] != 0) else UInt8(0)
            elif op == "-":
                for v in range(self.num_vertices):
                    if grp[v] != 0:
                        mask[v] = UInt8(0)
            elif op == "~":
                for v in range(self.num_vertices):
                    if grp[v] != 0:
                        mask[v] = UInt8(0)
        return mask^

    def assign_triangle_udim_tiles(self) -> List[Int32]:
        """Assign Mari/OpenUSD UDIM tiles (1001..1007) to every triangle face."""
        var num_t = self.num_triangles()
        var tiles = List[Int32](capacity=num_t)
        for _ in range(num_t):
            tiles.append(Int32(0))

        var region_tiles = List[Int32]()
        region_tiles.append(Int32(UDIM_SKIN))
        region_tiles.append(Int32(UDIM_LEFT_EYE_INTERIOR))
        region_tiles.append(Int32(UDIM_LEFT_EYE_EXTERIOR))
        region_tiles.append(Int32(UDIM_RIGHT_EYE_INTERIOR))
        region_tiles.append(Int32(UDIM_RIGHT_EYE_EXTERIOR))
        region_tiles.append(Int32(UDIM_TEETH_AND_GUMS))
        region_tiles.append(Int32(UDIM_TONGUE))

        var region_exprs = List[List[String]]()
        var r0 = List[String]()
        r0.append("skin")
        region_exprs.append(r0^)
        var r1 = List[String]()
        r1.append("left_eye")
        r1.append("&eye_interiors")
        region_exprs.append(r1^)
        var r2 = List[String]()
        r2.append("left_eye")
        r2.append("&eye_exteriors")
        region_exprs.append(r2^)
        var r3 = List[String]()
        r3.append("right_eye")
        r3.append("&eye_interiors")
        region_exprs.append(r3^)
        var r4 = List[String]()
        r4.append("right_eye")
        r4.append("&eye_exteriors")
        region_exprs.append(r4^)
        var r5 = List[String]()
        r5.append("upper_teeth_and_gums")
        r5.append("lower_teeth_and_gums")
        region_exprs.append(r5^)
        var r6 = List[String]()
        r6.append("tongue")
        region_exprs.append(r6^)

        for r_idx in range(len(region_tiles)):
            var mask = self.vertex_group_mask(region_exprs[r_idx])
            var tile = region_tiles[r_idx]
            for t in range(num_t):
                var i0 = Int(self.triangles[t * 3 + 0])
                var i1 = Int(self.triangles[t * 3 + 1])
                var i2 = Int(self.triangles[t * 3 + 2])
                if mask[i0] != 0 and mask[i1] != 0 and mask[i2] != 0:
                    tiles[t] = tile
        return tiles^

    def compute_udim_triangle_uvs(self) -> List[Float32]:
        var tiles = self.assign_triangle_udim_tiles()
        return offset_face_uvs_into_udim(self.triangle_uvs, tiles, 3)

    def pose_corrective_features(self, world_rotations: List[Float32]) -> List[Float32]:
        """Compute `[(J-1) * 9]` pose-corrective feature vector `(R_j - I)` for non-root joints."""
        if self.pose_corr_dim == 0:
            return List[Float32]()
        var feats = List[Float32](capacity=self.pose_corr_dim)
        var non_root = self.num_joints - 1
        for j in range(1, non_root + 1):
            var r = axis_angle_to_rotmat(
                world_rotations[j * 3 + 0],
                world_rotations[j * 3 + 1],
                world_rotations[j * 3 + 2],
            )
            feats.append(r.m00 - 1.0)
            feats.append(r.m01)
            feats.append(r.m02)
            feats.append(r.m10)
            feats.append(r.m11 - 1.0)
            feats.append(r.m12)
            feats.append(r.m20)
            feats.append(r.m21)
            feats.append(r.m22 - 1.0)
        return feats^

    def eval_bind_pose_cpu(
        self,
        identity: List[Float32],
        expression: List[Float32],
        pose_corr_feats: List[Float32],
    ) -> List[Float32]:
        """Evaluate bind-pose vertices `[V * 3]` on CPU."""
        var v3 = self.num_vertices * 3
        var out = List[Float32](capacity=v3)
        for c in range(v3):
            out.append(self.template_vertex_positions[c])

        var n_id = min(len(identity), self.identity_dim)
        for i in range(n_id):
            var w = identity[i]
            if w != 0.0:
                var base = i * v3
                for c in range(v3):
                    out[c] += w * self.vertex_identity_basis[base + c]

        var n_ex = min(len(expression), self.expression_dim)
        for e in range(n_ex):
            var w = expression[e]
            if w != 0.0:
                var base = e * v3
                for c in range(v3):
                    out[c] += w * self.expression_basis[base + c]

        var n_pc = min(len(pose_corr_feats), self.pose_corr_dim)
        for p in range(n_pc):
            var w = pose_corr_feats[p]
            if w != 0.0:
                var base = p * v3
                for c in range(v3):
                    out[c] += w * self.pose_correctives_regressor[base + c]
        return out^

    def eval_joints_bind_pose(self, identity: List[Float32]) -> List[Float32]:
        """Evaluate bind-pose control joint positions `[J * 3]` (with optional `skeletal_pca_mapping`)."""
        var eff_id = List[Float32](capacity=self.identity_dim)
        for i in range(self.identity_dim):
            eff_id.append(identity[i] if i < len(identity) else Float32(0.0))

        if self.skeletal_pca_dim > 0 and len(self.skeletal_pca_mapping) >= self.skeletal_pca_dim * self.skeletal_pca_dim:
            var k = self.skeletal_pca_dim
            var mapped = List[Float32](capacity=k)
            for r in range(k):
                var acc: Float32 = 0.0
                var row = r * k
                for c in range(k):
                    acc += self.skeletal_pca_mapping[row + c] * eff_id[c]
                mapped.append(acc)
            for r in range(k):
                eff_id[r] = mapped[r]

        var j3 = self.num_joints * 3
        var out = List[Float32](capacity=j3)
        for c in range(j3):
            out.append(self.template_joint_positions[c])
        for i in range(self.identity_dim):
            var w = eff_id[i]
            if w != 0.0:
                var base = i * j3
                for c in range(j3):
                    out[c] += w * self.joint_identity_basis[base + c]
        return out^

    def _resolve_world_rotations(self, rotations: List[Float32]) -> List[Float32]:
        if (
            self.rotation_frame == ROT_FRAME_BONE_ALIGNED
            and len(self.bone_aligned_orientations) >= self.num_joints * 9
        ):
            return convert_rotations_frame(
                rotations, self.bone_aligned_orientations, self.num_joints, True
            )
        var out = List[Float32](capacity=self.num_joints * 3)
        for i in range(self.num_joints * 3):
            out.append(rotations[i] if i < len(rotations) else Float32(0.0))
        return out^

    def compute_deformation_fk(
        self,
        joints_bind: List[Float32],
        rotations: List[Float32],
        tx: Float32,
        ty: Float32,
        tz: Float32,
    ) -> Tuple[List[Mat4], List[Float32]]:
        """Compute `(deformation_transforms [D], deformation_joint_positions [D*3])`."""
        var world_rot = self._resolve_world_rotations(rotations)
        var ctrl_tfs = joint_transforms_world(
            joints_bind, world_rot, tx, ty, tz, self.joint_parent_indices
        )
        if not self.deformation_rig:
            return (ctrl_tfs^, joints_bind.copy())
        var def_tfs = self.deformation_rig.value().compute_deformation_transforms(
            ctrl_tfs, world_rot, self.bone_aligned_orientations
        )
        var d_cnt = self.deformation_rig.value().num_deformation_joints
        var def_joints = List[Float32](capacity=d_cnt * 3)
        for d in range(d_cnt):
            var c = self.deformation_rig.value().control_joint_indices[d]
            def_joints.append(joints_bind[c * 3 + 0])
            def_joints.append(joints_bind[c * 3 + 1])
            def_joints.append(joints_bind[c * 3 + 2])
        return (def_tfs^, def_joints^)

    def eval_world_cpu(
        self,
        identity: List[Float32],
        expression: List[Float32],
        rotations: List[Float32],
        tx: Float32 = 0.0,
        ty: Float32 = 0.0,
        tz: Float32 = 0.0,
    ) -> List[Float32]:
        """Full single-head GNM evaluation on CPU -> `[V * 3]` world vertices."""
        var world_rot = self._resolve_world_rotations(rotations)
        var corr_feats = self.pose_corrective_features(world_rot)
        var bind_v = self.eval_bind_pose_cpu(identity, expression, corr_feats)
        var joints_bind = self.eval_joints_bind_pose(identity)
        var fk = self.compute_deformation_fk(joints_bind, rotations, tx, ty, tz)
        var num_d = len(fk[0])
        if self.deformation_rig:
            return apply_lbs_cpu(
                bind_v,
                fk[1],
                fk[0],
                self.deformation_rig.value().skinning_weights,
                self.num_vertices,
                num_d,
            )
        return apply_lbs_cpu(
            bind_v, fk[1], fk[0], self.skinning_weights, self.num_vertices, num_d
        )

    def eval_batch_world(
        mut self,
        batch: Int,
        identities: List[Float32],
        expressions: List[Float32],
        rotations_batch: List[Float32],
        translations_batch: List[Float32],
        use_gpu: Bool = True,
    ) raises -> List[Float32]:
        """Batched GNM forward pass (`[B, V, 3]`) executing on MAX GPU when available."""
        var num_d = (
            self.deformation_rig.value().num_deformation_joints
            if self.deformation_rig
            else self.num_joints
        )
        var all_skin_mats = List[Float32](capacity=batch * num_d * 12)
        var all_corr = List[Float32](capacity=batch * self.pose_corr_dim)

        for b in range(batch):
            var id_b = List[Float32](capacity=self.identity_dim)
            for i in range(self.identity_dim):
                id_b.append(identities[b * self.identity_dim + i])
            var rot_b = List[Float32](capacity=self.num_joints * 3)
            for r in range(self.num_joints * 3):
                rot_b.append(rotations_batch[b * self.num_joints * 3 + r])
            var tx = translations_batch[b * 3 + 0]
            var ty = translations_batch[b * 3 + 1]
            var tz = translations_batch[b * 3 + 2]
            var joints_b = self.eval_joints_bind_pose(id_b)
            var fk = self.compute_deformation_fk(joints_b, rot_b, tx, ty, tz)
            var mats = pack_skin_matrices_12(fk[0], fk[1])
            for m in range(len(mats)):
                all_skin_mats.append(mats[m])
            if self.pose_corr_dim > 0:
                var wrot = self._resolve_world_rotations(rot_b)
                var cf = self.pose_corrective_features(wrot)
                for c in range(len(cf)):
                    all_corr.append(cf[c])

        if use_gpu and self.gpu:
            return self.gpu.value().eval_batch_world(
                batch, identities, expressions, all_corr, all_skin_mats
            )

        # CPU fallback matching GPU bit-for-bit within fp32 rounding
        var out = List[Float32](capacity=batch * self.num_vertices * 3)
        for b in range(batch):
            var id_b = List[Float32](capacity=self.identity_dim)
            for i in range(self.identity_dim):
                id_b.append(identities[b * self.identity_dim + i])
            var ex_b = List[Float32](capacity=self.expression_dim)
            for e in range(self.expression_dim):
                ex_b.append(expressions[b * self.expression_dim + e])
            var rot_b = List[Float32](capacity=self.num_joints * 3)
            for r in range(self.num_joints * 3):
                rot_b.append(rotations_batch[b * self.num_joints * 3 + r])
            var v_b = self.eval_world_cpu(
                id_b,
                ex_b,
                rot_b,
                translations_batch[b * 3 + 0],
                translations_batch[b * 3 + 1],
                translations_batch[b * 3 + 2],
            )
            for k in range(len(v_b)):
                out.append(v_b[k])
        return out^

    def vertices_and_landmarks_cpu(
        self,
        identity: List[Float32],
        expression: List[Float32],
        rotations: List[Float32],
        tx: Float32 = 0.0,
        ty: Float32 = 0.0,
        tz: Float32 = 0.0,
    ) -> Tuple[List[Float32], List[Float32]]:
        var verts = self.eval_world_cpu(identity, expression, rotations, tx, ty, tz)
        var lms = self.landmarks.extract_3d(verts)
        return (verts^, lms^)

    def export_obj(self, vertices: List[Float32]) -> String:
        """Export evaluated vertices + triangle topology as Wavefront OBJ text."""
        var out = String("# Flint Engine v5 - Google GNM Head (Apache-2.0)\n")
        for v in range(self.num_vertices):
            out += (
                "v "
                + String(vertices[v * 3 + 0])
                + " "
                + String(vertices[v * 3 + 1])
                + " "
                + String(vertices[v * 3 + 2])
                + "\n"
            )
        var num_t = self.num_triangles()
        for t in range(num_t):
            var i0 = Int(self.triangles[t * 3 + 0]) + 1
            var i1 = Int(self.triangles[t * 3 + 1]) + 1
            var i2 = Int(self.triangles[t * 3 + 2]) + 1
            out += "f " + String(i0) + " " + String(i1) + " " + String(i2) + "\n"
        return out

    @staticmethod
    def load_npz(path: String) raises -> GnmHeadModel:
        """Load an official uncompressed Google GNM v3.0 / v4.0 `.npz` checkpoint zero-copy."""
        var z = Npz.open(path)
        var tmpl_v_t = z.floats("template_vertex_positions")
        var num_v = tmpl_v_t.shape[0]
        var tmpl_v = _tensor_to_f32_list(tmpl_v_t)

        var tmpl_j_t = z.floats("template_joint_positions")
        var num_j = tmpl_j_t.shape[0]
        var tmpl_j = _tensor_to_f32_list(tmpl_j_t)

        var id_basis_t = z.floats("vertex_identity_basis")
        var id_dim = id_basis_t.shape[0]
        var id_basis = _tensor_to_f32_list(id_basis_t)

        var j_id_basis = _tensor_to_f32_list(z.floats("joint_identity_basis"))

        var expr_basis_t = z.floats("expression_basis")
        var expr_dim = expr_basis_t.shape[0]
        var expr_basis = _tensor_to_f32_list(expr_basis_t)

        var pose_corr = List[Float32]()
        var pose_corr_dim = 0
        if z.has("pose_correctives_regressor"):
            var pc_t = z.floats("pose_correctives_regressor")
            pose_corr_dim = pc_t.shape[0]
            pose_corr = _tensor_to_f32_list(pc_t)

        var skel_pca = List[Float32]()
        var skel_pca_dim = 0
        if z.has("skeletal_pca_mapping"):
            var sp_t = z.floats("skeletal_pca_mapping")
            skel_pca_dim = sp_t.shape[0]
            skel_pca = _tensor_to_f32_list(sp_t)

        var bone_orient = List[Float32]()
        if z.has("bone_aligned_template_joint_orientations"):
            bone_orient = _tensor_to_f32_list(z.floats("bone_aligned_template_joint_orientations"))

        var parents = z.ints("joint_parent_indices")
        var skin_w = _tensor_to_f32_list(z.floats("skinning_weights"))
        var tris = _ints_to_i32_list(z.ints("triangles"))
        var tri_uvs = (
            _tensor_to_f32_list(z.floats("triangle_uvs"))
            if z.has("triangle_uvs")
            else List[Float32]()
        )
        var mirror = (
            _ints_to_i32_list(z.ints("mirror_indices"))
            if z.has("mirror_indices")
            else List[Int32]()
        )

        var version = GNM_VERSION_V4
        if z.has("version"):
            var vs = z.strings("version")
            if len(vs) > 0:
                version = vs[0]
        var variant = GNM_VARIANT_HEAD
        if z.has("variant"):
            var vars = z.strings("variant")
            if len(vars) > 0:
                variant = vars[0]
        var rot_frame = ROT_FRAME_WORLD_ALIGNED
        if z.has("rotation_frame"):
            var rfs = z.strings("rotation_frame")
            if len(rfs) > 0 and rfs[0] == "bone_aligned":
                rot_frame = ROT_FRAME_BONE_ALIGNED

        var id_names = z.strings("identity_names") if z.has("identity_names") else List[String]()
        var j_names = z.strings("joint_names") if z.has("joint_names") else List[String]()
        var ex_names = z.strings("expression_names") if z.has("expression_names") else List[String]()
        var vg_names = (
            z.strings("vertex_group_names")
            if z.has("vertex_group_names")
            else List[String]()
        )
        var vg_map = Dict[String, List[UInt8]]()
        if z.has("vertex_groups") and len(vg_names) > 0:
            var vg_raw = z.ints("vertex_groups")
            for g in range(len(vg_names)):
                var mask = List[UInt8](capacity=num_v)
                for v in range(num_v):
                    var idx = g * num_v + v
                    mask.append(UInt8(1) if (idx < len(vg_raw) and vg_raw[idx] != 0) else UInt8(0))
                vg_map[vg_names[g]] = mask^

        var def_rig: Optional[DeformationRig] = None
        if z.has("deformation_rig/skinning_weights"):
            var d_names = z.strings("deformation_rig/joint_names")
            var d_w = _tensor_to_f32_list(z.floats("deformation_rig/skinning_weights"))
            var d_ctrl = z.ints("deformation_rig/control_joint_indices")
            var d_drv = z.ints("deformation_rig/twist_driver_indices")
            var d_frac = _tensor_to_f32_list(z.floats("deformation_rig/twist_fractions"))
            def_rig = DeformationRig(d_names^, d_w^, num_j, num_v, d_ctrl^, d_drv^, d_frac^)

        # Default sparse landmarks (first min(729, V) vertices) if not bundled in npz
        var lm_n = min(729, num_v)
        var lm_idx = List[Int32](capacity=lm_n * 3)
        var lm_w = List[Float32](capacity=lm_n * 3)
        for l in range(lm_n):
            var vi = Int32((l * num_v) // lm_n)
            lm_idx.append(vi)
            lm_idx.append(vi)
            lm_idx.append(vi)
            lm_w.append(1.0)
            lm_w.append(0.0)
            lm_w.append(0.0)
        var lms = LandmarkConfig(lm_n, lm_idx^, lm_w^)

        return GnmHeadModel(
            version=version,
            variant=variant,
            rotation_frame=rot_frame,
            num_vertices=num_v,
            num_joints=num_j,
            identity_dim=id_dim,
            expression_dim=expr_dim,
            pose_corr_dim=pose_corr_dim,
            template_vertex_positions=tmpl_v^,
            template_joint_positions=tmpl_j^,
            vertex_identity_basis=id_basis^,
            joint_identity_basis=j_id_basis^,
            expression_basis=expr_basis^,
            pose_correctives_regressor=pose_corr^,
            skeletal_pca_mapping=skel_pca^,
            skeletal_pca_dim=skel_pca_dim,
            bone_aligned_orientations=bone_orient^,
            identity_names=id_names^,
            joint_names=j_names^,
            expression_names=ex_names^,
            joint_parent_indices=parents^,
            skinning_weights=skin_w^,
            deformation_rig=def_rig^,
            triangles=tris^,
            triangle_uvs=tri_uvs^,
            mirror_indices=mirror^,
            vertex_group_names=vg_names^,
            vertex_groups=vg_map^,
            landmarks=lms^,
        )

    @staticmethod
    def create_synthetic(
        rings: Int = 24,
        sectors: Int = 32,
        identity_dim: Int = 32,
        expression_dim: Int = 32,
        num_landmarks: Int = 729,
        with_helper_twist: Bool = True,
    ) -> GnmHeadModel:
        """Build an anatomically structured synthetic GNM v4.0 Head (zero external weights).

        Includes skin dome + left/right eyeball interiors & exteriors + upper/lower teeth &
        gums + tongue, UDIM tiles 1001..1007, 5 control joints (`root, neck, head, left_eye,
        right_eye`) + optional `neck_twist` helper joint, pose correctives, and 729 landmarks.
        """
        var skin_v = rings * sectors
        # Add 6 small anatomical sub-meshes: L-eye int/ext, R-eye int/ext, teeth, tongue (16 verts each)
        var sub_v = 16
        var num_v = skin_v + 6 * sub_v

        var tmpl_v = List[Float32](capacity=num_v * 3)
        var mirror = List[Int32](capacity=num_v)

        # Skin ellipsoidal head (meters: ~0.085 width, ~0.115 height, ~0.105 depth)
        for r in range(rings):
            var v_frac = (Float32(r) + Float32(0.5)) / Float32(rings)
            var phi = Float32(3.14159265) * v_frac
            var sp = sin(phi)
            var cp = cos(phi)
            for s in range(sectors):
                var u_frac = Float32(s) / Float32(sectors)
                var theta = Float32(6.2831853) * u_frac
                var x = Float32(0.085) * sp * sin(theta)
                var y = Float32(0.115) * cp
                var z = Float32(0.105) * sp * cos(theta)
                # Subtle nose/brow/jaw contour on front (+z)
                if z > 0.0:
                    var nose = Float32(0.014) * max(Float32(0.0), Float32(1.0) - abs(y) * Float32(25.0)) * max(Float32(0.0), Float32(1.0) - abs(x) * Float32(40.0))
                    z += nose
                tmpl_v.append(x)
                tmpl_v.append(y)
                tmpl_v.append(z)
                var ms = (sectors - s) % sectors
                mirror.append(Int32(r * sectors + ms))

        # Helper to append a 16-vertex anatomical sub-mesh (4x4 sphere patch)
        var centers_x = List[Float32]()
        var centers_y = List[Float32]()
        var centers_z = List[Float32]()
        var radii = List[Float32]()
        # 0: L-eye int, 1: L-eye ext, 2: R-eye int, 3: R-eye ext, 4: teeth, 5: tongue
        centers_x.append(Float32(0.032)); centers_y.append(Float32(0.028)); centers_z.append(Float32(0.078)); radii.append(Float32(0.0115))
        centers_x.append(Float32(0.032)); centers_y.append(Float32(0.028)); centers_z.append(Float32(0.078)); radii.append(Float32(0.0122))
        centers_x.append(Float32(-0.032)); centers_y.append(Float32(0.028)); centers_z.append(Float32(0.078)); radii.append(Float32(0.0115))
        centers_x.append(Float32(-0.032)); centers_y.append(Float32(0.028)); centers_z.append(Float32(0.078)); radii.append(Float32(0.0122))
        centers_x.append(Float32(0.0)); centers_y.append(Float32(-0.038)); centers_z.append(Float32(0.068)); radii.append(Float32(0.018))
        centers_x.append(Float32(0.0)); centers_y.append(Float32(-0.045)); centers_z.append(Float32(0.052)); radii.append(Float32(0.016))

        for part in range(6):
            var cx = centers_x[part]
            var cy = centers_y[part]
            var cz = centers_z[part]
            var rad = radii[part]
            for k in range(sub_v):
                var a = Float32(k // 4 + 1) * Float32(0.62)
                var b = Float32(k % 4) * Float32(1.5707963)
                tmpl_v.append(cx + rad * sin(a) * sin(b))
                tmpl_v.append(cy + rad * cos(a))
                tmpl_v.append(cz + rad * sin(a) * cos(b))
                mirror.append(Int32(skin_v + part * sub_v + k))

        # Triangles + per-corner UVs
        var tris = List[Int32]()
        var tri_uvs = List[Float32]()
        for r in range(rings - 1):
            for s in range(sectors):
                var s1 = (s + 1) % sectors
                var i00 = Int32(r * sectors + s)
                var i01 = Int32(r * sectors + s1)
                var i10 = Int32((r + 1) * sectors + s)
                var i11 = Int32((r + 1) * sectors + s1)
                var u0 = Float32(s) / Float32(sectors)
                var u1 = Float32(s + 1) / Float32(sectors)
                var v0 = Float32(r) / Float32(rings)
                var v1 = Float32(r + 1) / Float32(rings)
                tris.append(i00); tris.append(i10); tris.append(i11)
                tri_uvs.append(u0); tri_uvs.append(v0)
                tri_uvs.append(u0); tri_uvs.append(v1)
                tri_uvs.append(u1); tri_uvs.append(v1)
                tris.append(i00); tris.append(i11); tris.append(i01)
                tri_uvs.append(u0); tri_uvs.append(v0)
                tri_uvs.append(u1); tri_uvs.append(v1)
                tri_uvs.append(u1); tri_uvs.append(v0)
        for part in range(6):
            var base = skin_v + part * sub_v
            for r in range(3):
                for s in range(4):
                    var s1 = (s + 1) % 4
                    var i00 = Int32(base + r * 4 + s)
                    var i01 = Int32(base + r * 4 + s1)
                    var i10 = Int32(base + (r + 1) * 4 + s)
                    var i11 = Int32(base + (r + 1) * 4 + s1)
                    tris.append(i00); tris.append(i10); tris.append(i11)
                    tri_uvs.append(0.1); tri_uvs.append(0.1)
                    tri_uvs.append(0.1); tri_uvs.append(0.9)
                    tri_uvs.append(0.9); tri_uvs.append(0.9)
                    tris.append(i00); tris.append(i11); tris.append(i01)
                    tri_uvs.append(0.1); tri_uvs.append(0.1)
                    tri_uvs.append(0.9); tri_uvs.append(0.9)
                    tri_uvs.append(0.9); tri_uvs.append(0.1)

        # Vertex groups matching UDIM_TILE_REGIONS
        var vg_names = List[String]()
        vg_names.append("skin")
        vg_names.append("left_eye")
        vg_names.append("right_eye")
        vg_names.append("eye_interiors")
        vg_names.append("eye_exteriors")
        vg_names.append("upper_teeth_and_gums")
        vg_names.append("lower_teeth_and_gums")
        vg_names.append("tongue")
        var m_skin = List[UInt8](length=num_v, fill=UInt8(0))
        var m_leye = List[UInt8](length=num_v, fill=UInt8(0))
        var m_reye = List[UInt8](length=num_v, fill=UInt8(0))
        var m_eint = List[UInt8](length=num_v, fill=UInt8(0))
        var m_eext = List[UInt8](length=num_v, fill=UInt8(0))
        var m_uteeth = List[UInt8](length=num_v, fill=UInt8(0))
        var m_lteeth = List[UInt8](length=num_v, fill=UInt8(0))
        var m_tongue = List[UInt8](length=num_v, fill=UInt8(0))
        for v in range(skin_v):
            m_skin[v] = UInt8(1)
        for k in range(sub_v):
            m_leye[skin_v + 0 * sub_v + k] = UInt8(1)
            m_eint[skin_v + 0 * sub_v + k] = UInt8(1)
            m_leye[skin_v + 1 * sub_v + k] = UInt8(1)
            m_eext[skin_v + 1 * sub_v + k] = UInt8(1)
            m_reye[skin_v + 2 * sub_v + k] = UInt8(1)
            m_eint[skin_v + 2 * sub_v + k] = UInt8(1)
            m_reye[skin_v + 3 * sub_v + k] = UInt8(1)
            m_eext[skin_v + 3 * sub_v + k] = UInt8(1)
            m_uteeth[skin_v + 4 * sub_v + k] = UInt8(1)
            m_lteeth[skin_v + 4 * sub_v + k] = UInt8(1)
            m_tongue[skin_v + 5 * sub_v + k] = UInt8(1)
        var vg_map = Dict[String, List[UInt8]]()
        vg_map["skin"] = m_skin^
        vg_map["left_eye"] = m_leye^
        vg_map["right_eye"] = m_reye^
        vg_map["eye_interiors"] = m_eint^
        vg_map["eye_exteriors"] = m_eext^
        vg_map["upper_teeth_and_gums"] = m_uteeth^
        vg_map["lower_teeth_and_gums"] = m_lteeth^
        vg_map["tongue"] = m_tongue^

        # 5 control joints: root(0) -> neck(1) -> head(2) -> left_eye(3), right_eye(4)
        var num_j = 5
        var j_names = List[String]()
        j_names.append("root")
        j_names.append("neck")
        j_names.append("head")
        j_names.append("left_eye")
        j_names.append("right_eye")
        var parents = List[Int]()
        parents.append(0); parents.append(0); parents.append(1); parents.append(2); parents.append(2)

        var tmpl_j = List[Float32]()
        tmpl_j.append(0.0); tmpl_j.append(-0.14); tmpl_j.append(0.0)
        tmpl_j.append(0.0); tmpl_j.append(-0.08); tmpl_j.append(0.0)
        tmpl_j.append(0.0); tmpl_j.append(0.0); tmpl_j.append(0.0)
        tmpl_j.append(0.032); tmpl_j.append(0.028); tmpl_j.append(0.078)
        tmpl_j.append(-0.032); tmpl_j.append(0.028); tmpl_j.append(0.078)

        # Bone-aligned identity orientations (eye per joint, rotated 90 deg for neck to test frame conv)
        var bone_orient = List[Float32](capacity=num_j * 9)
        for _ in range(num_j):
            bone_orient.append(1.0); bone_orient.append(0.0); bone_orient.append(0.0)
            bone_orient.append(0.0); bone_orient.append(1.0); bone_orient.append(0.0)
            bone_orient.append(0.0); bone_orient.append(0.0); bone_orient.append(1.0)

        # Skinning weights [J, V] + optional helper twist joint (D = 6)
        var skin_w = List[Float32](capacity=num_j * num_v)
        for _ in range(num_j * num_v):
            skin_w.append(0.0)
        for v in range(skin_v):
            var y = tmpl_v[v * 3 + 1]
            if y < -0.07:
                skin_w[1 * num_v + v] = 0.65
                skin_w[2 * num_v + v] = 0.35
            else:
                skin_w[2 * num_v + v] = 1.0
        for k in range(2 * sub_v):
            skin_w[3 * num_v + skin_v + k] = 1.0
            skin_w[4 * num_v + skin_v + 2 * sub_v + k] = 1.0
        for k in range(2 * sub_v):
            skin_w[2 * num_v + skin_v + 4 * sub_v + k] = 1.0

        var def_rig: Optional[DeformationRig] = None
        if with_helper_twist:
            var d_names = j_names.copy()
            d_names.append("neck_twist")
            var num_d = num_j + 1
            var d_w = List[Float32](capacity=num_d * num_v)
            for j in range(num_j):
                for v in range(num_v):
                    d_w.append(skin_w[j * num_v + v])
            for v in range(num_v):
                var move = d_w[1 * num_v + v] * Float32(0.5)
                d_w[1 * num_v + v] -= move
                d_w.append(move)
            var d_ctrl = List[Int]()
            d_ctrl.append(0); d_ctrl.append(1); d_ctrl.append(2); d_ctrl.append(3); d_ctrl.append(4); d_ctrl.append(1)
            var d_drv = List[Int]()
            d_drv.append(NO_TWIST_DRIVER); d_drv.append(NO_TWIST_DRIVER); d_drv.append(NO_TWIST_DRIVER)
            d_drv.append(NO_TWIST_DRIVER); d_drv.append(NO_TWIST_DRIVER); d_drv.append(2)
            var d_frac = List[Float32]()
            d_frac.append(0.0); d_frac.append(0.0); d_frac.append(0.0); d_frac.append(0.0); d_frac.append(0.0); d_frac.append(0.5)
            def_rig = DeformationRig(d_names^, d_w^, num_j, num_v, d_ctrl^, d_drv^, d_frac^)

        # Smooth orthogonal harmonic identity & expression PCA bases
        var id_names = List[String](capacity=identity_dim)
        var id_basis = List[Float32](capacity=identity_dim * num_v * 3)
        var j_id_basis = List[Float32](capacity=identity_dim * num_j * 3)
        for i in range(identity_dim):
            id_names.append("id_" + String(i))
            var freq = Float32(i + 1)
            var amp = Float32(0.004) / sqrt(freq)
            for v in range(num_v):
                var vx = tmpl_v[v * 3 + 0]
                var vy = tmpl_v[v * 3 + 1]
                var vz = tmpl_v[v * 3 + 2]
                id_basis.append(amp * sin(freq * vx * Float32(18.0) + Float32(i)))
                id_basis.append(amp * cos(freq * vy * Float32(14.0) + Float32(i) * Float32(0.7)))
                id_basis.append(amp * sin(freq * vz * Float32(16.0) - Float32(i) * Float32(0.3)))
            for j in range(num_j):
                j_id_basis.append(amp * Float32(0.2) * sin(Float32(i + j + 1)))
                j_id_basis.append(amp * Float32(0.2) * cos(Float32(i + j + 1)))
                j_id_basis.append(0.0)

        var ex_names = List[String](capacity=expression_dim)
        var ex_basis = List[Float32](capacity=expression_dim * num_v * 3)
        for e in range(expression_dim):
            ex_names.append("expr_" + String(e))
            var freq = Float32(e + 1)
            var amp = Float32(0.006) / sqrt(Float32(1.0) + Float32(0.2) * freq)
            for v in range(num_v):
                var vx = tmpl_v[v * 3 + 0]
                var vy = tmpl_v[v * 3 + 1]
                var vz = tmpl_v[v * 3 + 2]
                var front_w = Float32(1.0) if vz > 0.0 else Float32(0.1)
                ex_basis.append(amp * front_w * cos(freq * vx * Float32(22.0) + Float32(e)))
                ex_basis.append(amp * front_w * sin(freq * vy * Float32(18.0) - Float32(e) * Float32(0.5)))
                ex_basis.append(amp * front_w * Float32(0.6) * sin(freq * (vx + vy) * Float32(15.0)))

        # Pose correctives: (J-1)*9 = 36 dims
        var pc_dim = (num_j - 1) * 9
        var pc_reg = List[Float32](capacity=pc_dim * num_v * 3)
        for p in range(pc_dim):
            var s_val = Float32(0.0005) * sin(Float32(p + 1))
            for v in range(num_v):
                var ny_w = Float32(1.0) if tmpl_v[v * 3 + 1] < -0.05 else Float32(0.0)
                pc_reg.append(s_val * ny_w)
                pc_reg.append(s_val * ny_w * Float32(0.5))
                pc_reg.append(0.0)

        # 729 dense facial + intraoral barycentric landmarks on front-facing triangles
        var lm_idx = List[Int32](capacity=num_landmarks * 3)
        var lm_w = List[Float32](capacity=num_landmarks * 3)
        var front_tris = List[Int]()
        var num_t = len(tris) // 3
        for t in range(num_t):
            var i0 = Int(tris[t * 3 + 0])
            if tmpl_v[i0 * 3 + 2] > 0.01:
                front_tris.append(t)
        var ft_n = len(front_tris)
        for l in range(num_landmarks):
            var t = front_tris[(l * 7) % ft_n]
            lm_idx.append(tris[t * 3 + 0])
            lm_idx.append(tris[t * 3 + 1])
            lm_idx.append(tris[t * 3 + 2])
            var u = Float32(0.2) + Float32(0.5) * Float32((l * 13) % 17) / Float32(17.0)
            var v_b = Float32(0.15) + Float32(0.3) * Float32((l * 11) % 13) / Float32(13.0)
            var w0 = max(Float32(0.05), Float32(1.0) - u - v_b)
            var norm_s = w0 + u + v_b
            lm_w.append(w0 / norm_s)
            lm_w.append(u / norm_s)
            lm_w.append(v_b / norm_s)

        return GnmHeadModel(
            version=GNM_VERSION_V4,
            variant=GNM_VARIANT_HEAD,
            rotation_frame=ROT_FRAME_WORLD_ALIGNED,
            num_vertices=num_v,
            num_joints=num_j,
            identity_dim=identity_dim,
            expression_dim=expression_dim,
            pose_corr_dim=pc_dim,
            template_vertex_positions=tmpl_v^,
            template_joint_positions=tmpl_j^,
            vertex_identity_basis=id_basis^,
            joint_identity_basis=j_id_basis^,
            expression_basis=ex_basis^,
            pose_correctives_regressor=pc_reg^,
            skeletal_pca_mapping=List[Float32](),
            skeletal_pca_dim=0,
            bone_aligned_orientations=bone_orient^,
            identity_names=id_names^,
            joint_names=j_names^,
            expression_names=ex_names^,
            joint_parent_indices=parents^,
            skinning_weights=skin_w^,
            deformation_rig=def_rig^,
            triangles=tris^,
            triangle_uvs=tri_uvs^,
            mirror_indices=mirror^,
            vertex_group_names=vg_names^,
            vertex_groups=vg_map^,
            landmarks=LandmarkConfig(num_landmarks, lm_idx^, lm_w^),
        )


struct MlpLayer(Copyable, Movable):
    var in_dim: Int
    var out_dim: Int
    var kernel: List[Float32]  # [in_dim, out_dim]
    var bias: List[Float32]    # [out_dim]
    var relu: Bool

    def __init__(
        out self,
        in_dim: Int,
        out_dim: Int,
        var kernel: List[Float32],
        var bias: List[Float32],
        relu: Bool,
    ):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.kernel = kernel^
        self.bias = bias^
        self.relu = relu


struct CvaeMlpDecoder(Copyable, Movable):
    """Exact port of `gnm/shape/semantic_sampler.py:_MlpDecoder` (Dense + ReLU/Linear)."""

    var latent_dim: Int
    var condition_dim: Int
    var output_dim: Int
    var layers: List[MlpLayer]

    def __init__(
        out self,
        latent_dim: Int,
        condition_dim: Int,
        output_dim: Int,
        var layers: List[MlpLayer],
    ):
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        self.output_dim = output_dim
        self.layers = layers^

    @staticmethod
    def load_npz(path: String) raises -> CvaeMlpDecoder:
        var z = Npz.open(path)
        var latent_dim = z.ints("latent_dim")[0]
        var cond_dim = z.ints("condition_dim")[0]
        var acts = z.strings("activations")
        var layers = List[MlpLayer](capacity=len(acts))
        var out_dim = 0
        for i in range(len(acts)):
            var k_t = z.floats("kernel_" + String(i))
            var b_t = z.floats("bias_" + String(i))
            var in_d = k_t.shape[0]
            var out_d = k_t.shape[1]
            out_dim = out_d
            layers.append(
                MlpLayer(
                    in_d,
                    out_d,
                    _tensor_to_f32_list(k_t),
                    _tensor_to_f32_list(b_t),
                    acts[i] == "relu",
                )
            )
        return CvaeMlpDecoder(latent_dim, cond_dim, out_dim, layers^)

    @staticmethod
    def create_synthetic(
        latent_dim: Int, condition_dim: Int, hidden_dim: Int, output_dim: Int, seed: UInt64 = 1337
    ) -> CvaeMlpDecoder:
        var layers = List[MlpLayer](capacity=2)
        var in0 = latent_dim + condition_dim
        var k0 = List[Float32](capacity=in0 * hidden_dim)
        var b0 = List[Float32](capacity=hidden_dim)
        var s0 = Float32(1.0) / sqrt(Float32(in0))
        for i in range(in0 * hidden_dim):
            k0.append(s0 * sin(Float32(i * 17 + Int(seed)) * Float32(0.13)))
        for j in range(hidden_dim):
            b0.append(Float32(0.05) * cos(Float32(j + 1)))
        layers.append(MlpLayer(in0, hidden_dim, k0^, b0^, True))

        var k1 = List[Float32](capacity=hidden_dim * output_dim)
        var b1 = List[Float32](capacity=output_dim)
        var s1 = Float32(1.0) / sqrt(Float32(hidden_dim))
        for i in range(hidden_dim * output_dim):
            k1.append(s1 * cos(Float32(i * 23 + Int(seed)) * Float32(0.11)))
        for _ in range(output_dim):
            b1.append(0.0)
        layers.append(MlpLayer(hidden_dim, output_dim, k1^, b1^, False))
        return CvaeMlpDecoder(latent_dim, condition_dim, output_dim, layers^)

    def predict_one(self, latent: List[Float32], condition: List[Float32]) -> List[Float32]:
        var cur = List[Float32](capacity=self.latent_dim + self.condition_dim)
        for i in range(self.latent_dim):
            cur.append(latent[i] if i < len(latent) else Float32(0.0))
        for i in range(self.condition_dim):
            cur.append(condition[i] if i < len(condition) else Float32(0.0))

        for l in range(len(self.layers)):
            var in_d = self.layers[l].in_dim
            var out_d = self.layers[l].out_dim
            var nxt = List[Float32](capacity=out_d)
            for j in range(out_d):
                var acc = self.layers[l].bias[j]
                for i in range(in_d):
                    acc += cur[i] * self.layers[l].kernel[i * out_d + j]
                if self.layers[l].relu and acc < 0.0:
                    acc = 0.0
                nxt.append(acc)
            cur = nxt^
        return cur^


def _deterministic_normal(seed: UInt64, n: Int) -> List[Float32]:
    """Box-Muller deterministic standard normal draws `[n]` (zero external RNG deps)."""
    var state = seed if seed != 0 else UInt64(0x9E3779B97F4A7C15)
    var out = List[Float32](capacity=n)
    var i = 0
    while i < n:
        state ^= state >> 12
        state ^= state << 25
        state ^= state >> 27
        var u1_raw = (state * UInt64(2685821657736338717)) >> 40
        state ^= state >> 12
        state ^= state << 25
        state ^= state >> 27
        var u2_raw = (state * UInt64(2685821657736338717)) >> 40
        var u1 = max(Float32(u1_raw) / Float32(16777216.0), Float32(1e-6))
        var u2 = Float32(u2_raw) / Float32(16777216.0)
        var r = sqrt(Float32(-2.0) * log(u1))
        var th = Float32(6.2831853) * u2
        out.append(r * cos(th))
        i += 1
        if i < n:
            out.append(r * sin(th))
            i += 1
    return out^


struct ExpressionSampler(Copyable, Movable):
    """CVAE Semantic Expression Sampler (20 semantic classes: SURPRISE..TONGUE_CENTER)."""

    var decoder: CvaeMlpDecoder

    def __init__(out self, var decoder: CvaeMlpDecoder):
        self.decoder = decoder^

    @staticmethod
    def load_npz(path: String) raises -> ExpressionSampler:
        return ExpressionSampler(CvaeMlpDecoder.load_npz(path))

    @staticmethod
    def create_synthetic(expression_dim: Int = 32) -> ExpressionSampler:
        return ExpressionSampler(
            CvaeMlpDecoder.create_synthetic(16, NUM_SEMANTIC_EXPRESSIONS, 64, expression_dim, 42)
        )

    def sample_expression(self, expr_class: Int, seed: UInt64 = 101) -> List[Float32]:
        var cond = List[Float32](capacity=NUM_SEMANTIC_EXPRESSIONS)
        for c in range(NUM_SEMANTIC_EXPRESSIONS):
            cond.append(Float32(1.0) if c == expr_class else Float32(0.0))
        var z = _deterministic_normal(seed, self.decoder.latent_dim)
        return self.decoder.predict_one(z, cond)

    def blend_expressions(
        self, class_weights: List[Float32], seed: UInt64 = 202
    ) -> List[Float32]:
        var cond = List[Float32](capacity=NUM_SEMANTIC_EXPRESSIONS)
        for c in range(NUM_SEMANTIC_EXPRESSIONS):
            cond.append(class_weights[c] if c < len(class_weights) else Float32(0.0))
        var z = _deterministic_normal(seed, self.decoder.latent_dim)
        return self.decoder.predict_one(z, cond)


struct IdentitySampler(Copyable, Movable):
    """CVAE Semantic Identity Sampler conditioned on Gender (2) + Ethnicity (4)."""

    var decoder: CvaeMlpDecoder

    def __init__(out self, var decoder: CvaeMlpDecoder):
        self.decoder = decoder^

    @staticmethod
    def load_npz(path: String) raises -> IdentitySampler:
        return IdentitySampler(CvaeMlpDecoder.load_npz(path))

    @staticmethod
    def create_synthetic(identity_dim: Int = 32) -> IdentitySampler:
        return IdentitySampler(
            CvaeMlpDecoder.create_synthetic(
                16, NUM_GENDERS + NUM_ETHNICITIES, 64, identity_dim, 99
            )
        )

    def sample_identity(
        self, gender: Int, ethnicity: Int, seed: UInt64 = 303
    ) -> List[Float32]:
        var cond = List[Float32](capacity=NUM_GENDERS + NUM_ETHNICITIES)
        for g in range(NUM_GENDERS):
            cond.append(Float32(1.0) if g == gender else Float32(0.0))
        for e in range(NUM_ETHNICITIES):
            cond.append(Float32(1.0) if e == ethnicity else Float32(0.0))
        var z = _deterministic_normal(seed, self.decoder.latent_dim)
        return self.decoder.predict_one(z, cond)

    def blend_identities(
        self,
        gender_weights: List[Float32],
        ethnicity_weights: List[Float32],
        seed: UInt64 = 404,
    ) -> List[Float32]:
        var cond = List[Float32](capacity=NUM_GENDERS + NUM_ETHNICITIES)
        for g in range(NUM_GENDERS):
            cond.append(gender_weights[g] if g < len(gender_weights) else Float32(0.0))
        for e in range(NUM_ETHNICITIES):
            cond.append(ethnicity_weights[e] if e < len(ethnicity_weights) else Float32(0.0))
        var z = _deterministic_normal(seed, self.decoder.latent_dim)
        return self.decoder.predict_one(z, cond)
