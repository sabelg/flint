# SOMA representation and DDIM adapted from NVIDIA Kimodo, Apache-2.0.
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Kimodo SOMA RP v1.1 text-conditioned generation in native Mojo, at 30 Hz."""
from std.math import atan2, cos, sin, sqrt, log, isfinite
from flint.ml.motionbricks import (
    MbClip,
    MbXform,
    MbVec3,
    MbQuat,
    soma_joint_names,
    quat_from_basis,
)
from flint.ml.kimodo_text import KimodoTextEncoder, KimodoTokenizer
from flint.ml.onnx import OnnxModel
from flint.ml.tensor import Tensor, DT_BOOL, DT_I64
from flint.platform.os import read_bytes

comptime KIMODO_FEATURES = 369
comptime KIMODO_MAX_TOKENS = 50
comptime KIMODO_TOKEN_DIM = 4096
comptime KIMODO_WINDOW_MAX_FRAMES = 300
comptime KIMODO_MAX_CHAINED_FRAMES = 600
comptime KIMODO_CHAIN_OVERLAP = 15
comptime _PI = 3.141592653589793


@fieldwise_init
struct KimodoSpatialConstraint(Copyable, ImplicitlyCopyable, Movable):
    """Per-frame root waypoint and/or SOMA-30 joint spatial constraint for Kimodo denoising."""

    var frame: Int
    var has_root_pos: Bool
    var root_pos: MbVec3
    var has_heading: Bool
    var heading_rad: Float32
    var joint_index: Int
    var joint_pos: MbVec3
    var has_joint_rot: Bool
    var joint_rot: MbQuat

    def __init__(out self, frame: Int = 0):
        self.frame = frame
        self.has_root_pos = False
        self.root_pos = MbVec3(0.0, 0.0, 0.0)
        self.has_heading = False
        self.heading_rad = Float32(0.0)
        self.joint_index = -1
        self.joint_pos = MbVec3(0.0, 0.0, 0.0)
        self.has_joint_rot = False
        self.joint_rot = MbQuat.identity()


struct KimodoConditioningBatch(Movable):
    """Materialized ONNX input tensors for 3-branch CFG conditioned Kimodo sampling."""

    var text_embedding: Tensor
    var first_heading_angle: Tensor
    var constraint_mask: Tensor
    var observed_motion: Tensor
    var active_tokens: Int
    var constrained_entries: Int

    def __init__(
        out self,
        var text_embedding: Tensor,
        var first_heading_angle: Tensor,
        var constraint_mask: Tensor,
        var observed_motion: Tensor,
        active_tokens: Int,
        constrained_entries: Int,
    ):
        self.text_embedding = text_embedding^
        self.first_heading_angle = first_heading_angle^
        self.constraint_mask = constraint_mask^
        self.observed_motion = observed_motion^
        self.active_tokens = active_tokens
        self.constrained_entries = constrained_entries

    def bind_into(deinit self, mut denoiser: OnnxModel) raises:
        """Consumes the conditioning batch and binds all 4 loop-invariant tensors with zero copies."""
        denoiser.set_input("text_embedding", self.text_embedding^)
        denoiser.set_input("first_heading_angle", self.first_heading_angle^)
        denoiser.set_input("constraint_mask", self.constraint_mask^)
        denoiser.set_input("observed_motion", self.observed_motion^)


def _split_prompt_tokens(prompt: String) -> List[String]:
    var out = List[String]()
    var b = prompt.as_bytes()
    var start = -1
    for i in range(len(b)):
        var c = b[i]
        var sep = c == 32 or c == 9 or c == 10 or c == 13 or c == 44 or c == 46
        if not sep:
            if start < 0:
                start = i
        elif start >= 0:
            out.append(String(prompt[byte=start:i]))
            start = -1
    if start >= 0:
        out.append(String(prompt[byte=start:len(b)]))
    return out^


def _fnv1a_u64(s: String, salt: UInt64) -> UInt64:
    var h: UInt64 = UInt64(14695981039346656037) ^ salt
    var b = s.as_bytes()
    for i in range(len(b)):
        var c = b[i]
        if c >= 65 and c <= 90:
            c += 32  # ASCII lowercase
        h ^= UInt64(c)
        h *= UInt64(1099511628211)
    return h


struct KimodoConditioner(Copyable, Movable):
    """Full multi-token (`[3, 50, 4096]`) text & spatial constraint conditioner for Kimodo SOMA RP v1.1.

    Supports external LLM token embeddings (`set_token_embeddings`), deterministic Pure-Mojo
    multi-token prompt encoding (`encode_prompt`), initial heading orientation (`first_heading_angle`),
    spatial root/joint keyframes (`add_root_waypoint`, `add_joint_keyframe`), and motion prefix
    conditioning (`set_prefix_features`).
    """

    var token_embeddings: List[Float32]
    var num_tokens: Int
    var used_neural_encoder: Bool
    var pending_prompt: String
    var first_heading_angle: Float32
    var spatial_constraints: List[KimodoSpatialConstraint]
    var prefix_frames: List[List[Float32]]
    var steps: Int
    var text_guidance: Float32
    var spatial_guidance: Float32
    var seed: Int

    def __init__(
        out self,
        steps: Int = 20,
        text_guidance: Float32 = Float32(3.5),
        spatial_guidance: Float32 = Float32(2.0),
        seed: Int = 0,
    ):
        self.token_embeddings = List[Float32]()
        self.num_tokens = 0
        self.used_neural_encoder = False
        self.pending_prompt = String()
        self.first_heading_angle = Float32(0.0)
        self.spatial_constraints = List[KimodoSpatialConstraint]()
        self.prefix_frames = List[List[Float32]]()
        self.steps = max(2, min(1000, steps))
        self.text_guidance = text_guidance if isfinite(text_guidance) else Float32(3.5)
        self.spatial_guidance = spatial_guidance if isfinite(spatial_guidance) else Float32(2.0)
        self.seed = seed

    def set_sampling_params(
        mut self,
        steps: Int = 20,
        text_guidance: Float32 = Float32(3.5),
        spatial_guidance: Float32 = Float32(2.0),
        seed: Int = 0,
    ):
        """Configures DDIM step count, CFG guidance weights, and deterministic RNG seed."""
        self.steps = max(2, min(1000, steps))
        self.text_guidance = text_guidance if isfinite(text_guidance) else Float32(3.5)
        self.spatial_guidance = spatial_guidance if isfinite(spatial_guidance) else Float32(2.0)
        self.seed = seed

    def window_slice(self, start_frame: Int, window_frames: Int) -> KimodoConditioner:
        """Creates a per-window copy of this conditioner for sliding-window generation over
        `[start_frame, start_frame + window_frames)` with spatial constraints shifted to window-local frames."""
        var out = KimodoConditioner(
            steps=self.steps,
            text_guidance=self.text_guidance,
            spatial_guidance=self.spatial_guidance,
            seed=self.seed,
        )
        out.token_embeddings = self.token_embeddings.copy()
        out.num_tokens = self.num_tokens
        out.used_neural_encoder = self.used_neural_encoder
        out.pending_prompt = self.pending_prompt
        out.first_heading_angle = self.first_heading_angle
        for ci in range(len(self.spatial_constraints)):
            var c = self.spatial_constraints[ci]
            var local_f = c.frame - start_frame
            if local_f >= 0 and local_f < window_frames:
                c.frame = local_f
                out.spatial_constraints.append(c)
        return out^

    def set_pending_prompt(mut self, prompt: String):
        """Stages `prompt` for deferred off-thread encoding inside `KimodoWorker.submit_async`."""
        self.pending_prompt = prompt

    def set_token_embeddings(mut self, embeddings: List[Float32]) raises:
        """Load precomputed token embeddings of shape `[T * 4096]` (`1 <= T <= 50`)."""
        var total = len(embeddings)
        if total == 0 or (total % KIMODO_TOKEN_DIM) != 0:
            raise Error("KimodoConditioner: token embeddings must be a positive multiple of 4096")
        var nt = min(KIMODO_MAX_TOKENS, total // KIMODO_TOKEN_DIM)
        var keep = nt * KIMODO_TOKEN_DIM
        self.token_embeddings = List[Float32](capacity=keep)
        for i in range(keep):
            if not isfinite(embeddings[i]):
                raise Error("KimodoConditioner: nonfinite token embedding value")
            self.token_embeddings.append(embeddings[i])
        self.num_tokens = nt
        self.used_neural_encoder = False
        self.pending_prompt = String()

    def encode_prompt_with_encoder(
        mut self,
        prompt: String,
        tokenizer: KimodoTokenizer,
        mut encoder: KimodoTextEncoder,
    ) raises:
        """Encodes `prompt` using the real `KimodoTextEncoder.encode_sequence` LLM2Vec weights
        when `encoder.is_loaded()` is True; falls back to deterministic `encode_prompt` otherwise."""
        if encoder.is_loaded():
            var ids = tokenizer.encode(prompt)
            if len(ids) > KIMODO_MAX_TOKENS + 1:
                var trimmed = List[Int](capacity=KIMODO_MAX_TOKENS + 1)
                for i in range(KIMODO_MAX_TOKENS + 1):
                    trimmed.append(ids[i])
                ids = trimmed^
            var seq = encoder.encode_sequence(ids)
            self.set_token_embeddings(seq)
            self.used_neural_encoder = True
            return
        self.encode_prompt(prompt)
        self.used_neural_encoder = False

    def encode_prompt_ids_with_encoder(
        mut self,
        ids: List[Int],
        mut encoder: KimodoTextEncoder,
        fallback_prompt: String = "",
    ) raises:
        """Encodes pre-tokenized LLM2Vec IDs using `KimodoTextEncoder.encode_sequence` when loaded."""
        if encoder.is_loaded():
            var seq = encoder.encode_sequence(ids)
            self.set_token_embeddings(seq)
            self.used_neural_encoder = True
            return
        self.encode_prompt(fallback_prompt)
        self.used_neural_encoder = False

    def encode_prompt(mut self, prompt: String):
        """Deterministically encode a text prompt into multi-token `[T, 4096]` embeddings (`T <= 50`).

        Populates one normalized 4096-dim token vector per word + sinusoidal positional phase
        (plus character trigram projections) so every token slot up to `len(tokens)` carries
        distinct, non-zero conditioning signal.
        """
        self.used_neural_encoder = False
        self.pending_prompt = String()
        var words = _split_prompt_tokens(prompt)
        var nt = min(KIMODO_MAX_TOKENS, len(words))
        if nt == 0:
            self.token_embeddings.clear()
            self.num_tokens = 0
            return
        self.token_embeddings = List[Float32](length=nt * KIMODO_TOKEN_DIM, fill=Float32(0.0))
        self.num_tokens = nt
        for ti in range(nt):
            var w = words[ti]
            var h0 = _fnv1a_u64(w, UInt64(0x9E3779B97F4A7C15))
            var h1 = _fnv1a_u64(w, UInt64(0xBF58476D1CE4E5B9))
            var state = h0 ^ (UInt64(ti + 1) * UInt64(0x94D049BB133111EB))
            var base = ti * KIMODO_TOKEN_DIM
            var norm2 = Float32(0.0)
            for d in range(KIMODO_TOKEN_DIM):
                state ^= state >> UInt64(12)
                state ^= state << UInt64(25)
                state ^= state >> UInt64(27)
                var mixed = (state * UInt64(2685821657736338717)) ^ (h1 + UInt64(d * 131))
                var u = Float32(Int(mixed & UInt64(0xFFFF))) / Float32(32768.0) - Float32(1.0)
                var pos_phase = Float32(ti + 1) / Float32(1 + (d & 63))
                var pos_enc = Float32(cos(Float64(pos_phase))) if ((d & 1) == 0) else Float32(sin(Float64(pos_phase)))
                var val = u * Float32(0.85) + pos_enc * Float32(0.15)
                self.token_embeddings[base + d] = val
                norm2 += val * val
            var inv_n = Float32(1.0) / max(Float32(1.0e-6), sqrt(norm2))
            for d in range(KIMODO_TOKEN_DIM):
                self.token_embeddings[base + d] *= inv_n

    def set_heading(mut self, heading_rad: Float32):
        self.first_heading_angle = heading_rad if isfinite(heading_rad) else Float32(0.0)

    def add_root_waypoint(
        mut self,
        frame: Int,
        root_pos: MbVec3,
        heading_rad: Float32 = Float32(0.0),
        constrain_heading: Bool = True,
    ):
        var c = KimodoSpatialConstraint(frame)
        c.has_root_pos = True
        c.root_pos = root_pos
        c.has_heading = constrain_heading
        c.heading_rad = heading_rad
        self.spatial_constraints.append(c)

    def add_joint_keyframe(
        mut self,
        frame: Int,
        joint_index: Int,
        joint_pos: MbVec3,
        joint_rot: MbQuat = MbQuat.identity(),
        constrain_rot: Bool = False,
    ):
        var c = KimodoSpatialConstraint(frame)
        c.joint_index = joint_index
        c.joint_pos = joint_pos
        c.has_joint_rot = constrain_rot
        c.joint_rot = joint_rot.normalized()
        self.spatial_constraints.append(c)

    def set_prefix_features(mut self, prefix: List[List[Float32]]) raises:
        """Condition the leading frames of generation on observed raw 369-dim SOMA feature frames."""
        self.prefix_frames.clear()
        for f in range(len(prefix)):
            if len(prefix[f]) != KIMODO_FEATURES:
                raise Error("KimodoConditioner: each prefix frame must have 369 features")
            self.prefix_frames.append(prefix[f].copy())

    def build_conditioning_tensors(
        self,
        frames: Int,
        mean: List[Float32],
        scale: List[Float32],
    ) raises -> KimodoConditioningBatch:
        """Build `[3, 50, 4096]` text, `[3]` heading, and `[3, frames, 369]` mask/observed tensors."""
        if frames < 1 or frames > 300:
            raise Error("KimodoConditioner: frames must be in 1..300")
        var has_stats = len(mean) == KIMODO_FEATURES and len(scale) == KIMODO_FEATURES

        # 1. Multi-token text embedding tensor [3, 50, 4096]: branch 0 = conditioned, branches 1/2 = uncond text
        var text = Tensor.zeros([3, KIMODO_MAX_TOKENS, KIMODO_TOKEN_DIM])
        var nt = min(KIMODO_MAX_TOKENS, self.num_tokens)
        if nt > 0 and len(self.token_embeddings) >= nt * KIMODO_TOKEN_DIM:
            var count = nt * KIMODO_TOKEN_DIM
            for i in range(count):
                text.f[i] = self.token_embeddings[i]

        # 2. First heading angle [3]
        var heading_vals: List[Float32] = [
            self.first_heading_angle,
            self.first_heading_angle,
            self.first_heading_angle,
        ]
        var heading = Tensor.floats([3], heading_vals^)

        # 3. Spatial constraint_mask & observed_motion [3, frames, 369]
        # Branch 0 = text + spatial, Branch 1 = spatial only, Branch 2 = unconditional
        var n = frames * KIMODO_FEATURES
        var mask_i = List[Int](length=3 * n, fill=0)
        var obs = Tensor.zeros([3, frames, KIMODO_FEATURES])
        var constrained = 0

        # Apply prefix frames (autoregressive motion continuation)
        var n_pre = min(frames, len(self.prefix_frames))
        for f in range(n_pre):
            var fbase = f * KIMODO_FEATURES
            for k in range(KIMODO_FEATURES):
                var raw = self.prefix_frames[f][k]
                var norm_v = (raw - mean[k]) / max(Float32(1.0e-5), scale[k]) if has_stats else raw
                mask_i[fbase + k] = 1
                mask_i[n + fbase + k] = 1
                obs.f[fbase + k] = norm_v
                obs.f[n + fbase + k] = norm_v
                constrained += 1

        # Apply explicit spatial keyframes
        for ci in range(len(self.spatial_constraints)):
            var c = self.spatial_constraints[ci]
            if c.frame < 0 or c.frame >= frames:
                continue
            var fbase = c.frame * KIMODO_FEATURES
            if c.has_root_pos:
                # Global root XYZ (channels 0, 1, 2) + root pelvis offset (5, 6, 7)
                var rv: List[Float32] = [c.root_pos.x, c.root_pos.y, c.root_pos.z]
                for ax in range(3):
                    var k0 = ax
                    var v0 = (rv[ax] - mean[k0]) / max(Float32(1.0e-5), scale[k0]) if has_stats else rv[ax]
                    mask_i[fbase + k0] = 1
                    mask_i[n + fbase + k0] = 1
                    obs.f[fbase + k0] = v0
                    obs.f[n + fbase + k0] = v0
                    constrained += 1
                # Pelvis Y channel 6
                var vy6 = (c.root_pos.y - mean[6]) / max(Float32(1.0e-5), scale[6]) if has_stats else c.root_pos.y
                mask_i[fbase + 6] = 1
                mask_i[n + fbase + 6] = 1
                obs.f[fbase + 6] = vy6
                obs.f[n + fbase + 6] = vy6
                constrained += 1
            if c.has_heading:
                var hc = Float32(cos(Float64(c.heading_rad)))
                var hs = Float32(sin(Float64(c.heading_rad)))
                var v3 = (hc - mean[3]) / max(Float32(1.0e-5), scale[3]) if has_stats else hc
                var v4 = (hs - mean[4]) / max(Float32(1.0e-5), scale[4]) if has_stats else hs
                mask_i[fbase + 3] = 1; mask_i[n + fbase + 3] = 1
                mask_i[fbase + 4] = 1; mask_i[n + fbase + 4] = 1
                obs.f[fbase + 3] = v3; obs.f[n + fbase + 3] = v3
                obs.f[fbase + 4] = v4; obs.f[n + fbase + 4] = v4
                constrained += 2
            if c.joint_index >= 0 and c.joint_index < 30:
                var j_off = 5 + c.joint_index * 3
                var jv: List[Float32] = [c.joint_pos.x, c.joint_pos.y, c.joint_pos.z]
                for ax in range(3):
                    var kj = j_off + ax
                    var vj = (jv[ax] - mean[kj]) / max(Float32(1.0e-5), scale[kj]) if has_stats else jv[ax]
                    mask_i[fbase + kj] = 1
                    mask_i[n + fbase + kj] = 1
                    obs.f[fbase + kj] = vj
                    obs.f[n + fbase + kj] = vj
                    constrained += 1
                if c.has_joint_rot:
                    var roff = 95 + c.joint_index * 6
                    var xa = c.joint_rot.rotate(MbVec3(1.0, 0.0, 0.0))
                    var ya = c.joint_rot.rotate(MbVec3(0.0, 1.0, 0.0))
                    var r6: List[Float32] = [xa.x, xa.y, xa.z, ya.x, ya.y, ya.z]
                    for ax in range(6):
                        var kr = roff + ax
                        var vr = (r6[ax] - mean[kr]) / max(Float32(1.0e-5), scale[kr]) if has_stats else r6[ax]
                        mask_i[fbase + kr] = 1
                        mask_i[n + fbase + kr] = 1
                        obs.f[fbase + kr] = vr
                        obs.f[n + fbase + kr] = vr
                        constrained += 1

        var mask_t = Tensor.ints(DT_BOOL, [3, frames, KIMODO_FEATURES], mask_i^)
        return KimodoConditioningBatch(text^, heading^, mask_t^, obs^, nt, constrained)


def _normal_noise(seed: UInt32, count: Int) -> List[Float32]:
    var state = seed
    var noise = List[Float32](capacity=count + 1)
    while len(noise) < count:
        state = state * 1664525 + 1013904223
        var radius = sqrt(-2 * log((Float64(state) + 0.5) / 4294967296.0))
        state = state * 1664525 + 1013904223
        var phase = 2 * _PI * (Float64(state) + 0.5) / 4294967296.0
        noise.append(Float32(radius * cos(phase)))
        if len(noise) < count:
            noise.append(Float32(radius * sin(phase)))
    return noise^


def _time(step: Int, steps: Int) -> Int:
    var numerator = 999 * step
    var stride = steps - 1
    var q = numerator // stride
    var r = 2 * (numerator % stride)
    return q + Int(r > stride or (r == stride and q % 2 == 1))


def _alphas() -> List[Float32]:
    var a = List[Float32](capacity=1000)
    var product = Float64(1)
    for i in range(1000):
        var p = cos((Float64(i) / 1000 + 0.008) / 1.008 * _PI / 2)
        var q = cos((Float64(i + 1) / 1000 + 0.008) / 1.008 * _PI / 2)
        var beta = Float32(min(Float64(0.999), 1 - (q * q) / (p * p)))
        product *= Float64(Float32(1) - beta)
        a.append(Float32(product))
    return a^


def _numbers(path: String, count: Int, npy: Bool) raises -> List[Float32]:
    var data = read_bytes(path)
    var off = 0
    if npy:
        if (
            len(data) < 10
            or data[0] != 147
            or String(unsafe_from_utf8=data[1:6]) != "NUMPY"
            or data[6] != 1
        ):
            raise Error("Invalid NumPy statistics: " + path)
        off = 10 + Int(data[8]) + 256 * Int(data[9])
        if off > len(data):
            raise Error("Truncated statistics: " + path)
        var header = String(unsafe_from_utf8=data[10:off])
        if "'<f8'" not in header or "(" + String(count) + ",)" not in header:
            raise Error("Expected little-endian float64 vector: " + path)
    if len(data) - off != count * 8:
        raise Error("Incorrect SOMA asset size: " + path)
    var out = List[Float32](capacity=count)
    for i in range(count):
        var p = (
            data.unsafe_ptr()
            .unsafe_offset(off + i * 8)
            .unsafe_bitcast[Float64]()
        )
        var v = Float32(p.unsafe_load[alignment=1]())
        if not isfinite(v):
            raise Error("Invalid SOMA asset value: " + path)
        out.append(v)
    return out^


def _vec(data: List[Float32], i: Int) -> MbVec3:
    return MbVec3(data[i], data[i + 1], data[i + 2])


def _cross(a: MbVec3, b: MbVec3) -> MbVec3:
    return MbVec3(
        a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x
    )


struct Kimodo(Movable):
    var denoiser: OnnxModel
    var mean: List[Float32]
    var scale: List[Float32]
    var rest: List[Float32]
    var last_windows_chained: Int

    def __init__(out self, dir: String, gpu: Bool = True) raises:
        self.mean = List[Float32]()
        self.scale = List[Float32]()
        for group in ["global_root", "body"]:
            var count = 5 if group == "global_root" else 364
            self.mean.extend(
                _numbers(dir + "/" + group + "-mean.npy", count, True)
            )
            var std = _numbers(dir + "/" + group + "-std.npy", count, True)
            for s in std:
                self.scale.append(sqrt(s * s + Float32(1e-5)))
        self.rest = _numbers(dir + "/joints.f64", 90, False)
        self.denoiser = OnnxModel.load(dir + "/denoiser.onnx")
        if gpu:
            _ = self.denoiser.use_gpu()
        self.last_windows_chained = 0

    def __init__(
        out self,
        var denoiser: OnnxModel,
        var mean: List[Float32],
        var scale: List[Float32],
        var rest: List[Float32],
    ):
        self.denoiser = denoiser^
        self.mean = mean^
        self.scale = scale^
        self.rest = rest^
        self.last_windows_chained = 0

    def sample_conditioned_window_features(
        mut self,
        conditioner: KimodoConditioner,
        frames: Int,
        steps: Int = 20,
        seed: UInt32 = 0,
        text_guidance: Float32 = 3.5,
        spatial_guidance: Float32 = 2.0,
    ) raises -> List[Float32]:
        """Single-window (`2..300` frames) 3-branch CFG conditioned DDIM denoising returning
        denormalized `[frames * KIMODO_FEATURES]` raw SOMA-30 feature frames."""
        if (
            frames < 2
            or frames > KIMODO_WINDOW_MAX_FRAMES
            or steps < 2
            or steps > 1000
            or not isfinite(text_guidance)
            or not isfinite(spatial_guidance)
        ):
            raise Error("Kimodo window needs 2-300 frames, 2-1000 steps and finite guidance weights")
        var cond = conditioner.build_conditioning_tensors(frames, self.mean, self.scale)
        var n = frames * KIMODO_FEATURES
        var noise = _normal_noise(seed, n)
        var alphas = _alphas()
        var shape: List[Int] = [3, frames, KIMODO_FEATURES]
        var has_spatial = cond.constrained_entries > 0
        # Hoist all 5 loop-invariant conditioning tensors above the DDIM denoising loop (#054)
        self.denoiser.set_input(
            "motion_valid",
            Tensor.ints(
                DT_BOOL, [3, frames], List[Int](length=3 * frames, fill=1)
            ),
        )
        cond^.bind_into(self.denoiser)
        # Pin hoisted inputs across all DDIM iterations so `OnnxModel.run()` does not clear
        # their buffers or steal them in-place at `last_use[v] == k`, then restore afterwards.
        var hoisted_names: List[String] = [
            "motion_valid",
            "text_embedding",
            "first_heading_angle",
            "constraint_mask",
            "observed_motion",
        ]
        var pinned_ids = List[Int](capacity=5)
        var saved_last_use = List[Int](capacity=5)
        var sentinel_use = len(self.denoiser.nodes)
        for hi in range(len(hoisted_names)):
            var found = self.denoiser.ids.get(hoisted_names[hi])
            if found:
                var vid = found.value()
                if vid >= 0 and vid < len(self.denoiser.last_use):
                    pinned_ids.append(vid)
                    saved_last_use.append(self.denoiser.last_use[vid])
                    self.denoiser.last_use[vid] = sentinel_use
        try:
            for idx in range(steps - 1, -1, -1):
                var t = _time(idx, steps)
                var batch = Tensor.zeros(shape.copy())
                for branch in range(3):
                    for i in range(n):
                        batch.f[branch * n + i] = noise[i]
                self.denoiser.set_input("motion", batch^)
                self.denoiser.set_input(
                    "timestep", Tensor.ints(DT_I64, [3], [t, t, t])
                )
                self.denoiser.run()
                var pred = self.denoiser.output("predicted_clean_motion")
                if pred.shape != shape or pred.dtype != 1:
                    raise Error("Incompatible Kimodo denoiser output")
                var prev = alphas[_time(idx - 1, steps)] if idx > 0 else Float32(1)
                var a = alphas[t]
                var gain = sqrt((1 - prev) / (1 - a))
                for i in range(n):
                    var full = pred.fget(i)
                    var spatial = pred.fget(n + i)
                    var uncond = pred.fget(2 * n + i)
                    var clean: Float32
                    if has_spatial:
                        clean = uncond + spatial_guidance * (spatial - uncond) + text_guidance * (full - spatial)
                    else:
                        clean = uncond + text_guidance * (full - uncond)
                    noise[i] = sqrt(prev) * clean + gain * (
                        noise[i] - sqrt(a) * clean
                    )
        finally:
            for pi in range(len(pinned_ids)):
                var vid = pinned_ids[pi]
                self.denoiser.last_use[vid] = saved_last_use[pi]
            for hi in range(len(hoisted_names)):
                try:
                    self.denoiser.set_input(hoisted_names[hi], Tensor())
                except:
                    pass
        for i in range(n):
            var k = i % KIMODO_FEATURES
            noise[i] = noise[i] * self.scale[k] + self.mean[k]
            if not isfinite(noise[i]):
                raise Error("Nonfinite Kimodo motion")
        return noise^

    def sample_conditioned_multi_window(
        mut self,
        conditioner: KimodoConditioner,
        frames: Int,
        steps: Int = 20,
        seed: UInt32 = 0,
        text_guidance: Float32 = 3.5,
        spatial_guidance: Float32 = 2.0,
        overlap_frames: Int = KIMODO_CHAIN_OVERLAP,
    ) raises -> MbClip:
        """Generates a continuous `2..600`-frame motion clip by chaining `<=300`-frame Kimodo
        windows with `KimodoConditioner.set_prefix_features` overlap conditioning and root-aligned
        Hermite cross-fading across seams."""
        if (
            frames < 2
            or frames > KIMODO_MAX_CHAINED_FRAMES
            or steps < 2
            or steps > 1000
            or not isfinite(text_guidance)
            or not isfinite(spatial_guidance)
        ):
            raise Error("Kimodo needs 2-600 frames, 2-1000 steps and finite guidance weights")
        if frames <= KIMODO_WINDOW_MAX_FRAMES:
            var raw0 = self.sample_conditioned_window_features(
                conditioner, frames, steps, seed, text_guidance, spatial_guidance
            )
            self.last_windows_chained = 1
            return self._decode(raw0, frames)

        var w0 = min(KIMODO_WINDOW_MAX_FRAMES, frames)
        var w0_cond = conditioner.window_slice(0, w0)
        if len(conditioner.prefix_frames) > 0:
            w0_cond.set_prefix_features(conditioner.prefix_frames)
        var stitched = self.sample_conditioned_window_features(
            w0_cond, w0, steps, seed, text_guidance, spatial_guidance
        )
        var emitted = w0
        var win_idx = 1

        while emitted < frames:
            var ov = max(2, min(overlap_frames, min(emitted, KIMODO_WINDOW_MAX_FRAMES // 2)))
            var remaining = frames - emitted
            var win_len = min(KIMODO_WINDOW_MAX_FRAMES, ov + remaining)
            var win_start = emitted - ov

            # Feed the trailing `ov` raw 369-dim feature frames as autoregressive prefix conditioning
            var prefix = List[List[Float32]](capacity=ov)
            for k in range(ov):
                var src_base = (emitted - ov + k) * KIMODO_FEATURES
                var pf = List[Float32](capacity=KIMODO_FEATURES)
                for c in range(KIMODO_FEATURES):
                    pf.append(stitched[src_base + c])
                prefix.append(pf^)

            var w_cond = conditioner.window_slice(win_start, win_len)
            w_cond.set_prefix_features(prefix)
            var hc = prefix[0][3]
            var hs = prefix[0][4]
            if hc * hc + hs * hs > Float32(1.0e-6):
                w_cond.set_heading(Float32(atan2(Float64(hs), Float64(hc))))

            var win_seed = seed ^ UInt32(win_idx * 2654435761)
            var raw_w = self.sample_conditioned_window_features(
                w_cond, win_len, steps, win_seed, text_guidance, spatial_guidance
            )

            # Align world root XYZ offset at seam `ov - 1` <-> `emitted - 1` for C0 continuity
            var seam_prev = (emitted - 1) * KIMODO_FEATURES
            var seam_next = (ov - 1) * KIMODO_FEATURES
            var dx = (stitched[seam_prev + 0] + stitched[seam_prev + 5]) - (raw_w[seam_next + 0] + raw_w[seam_next + 5])
            var dy = stitched[seam_prev + 6] - raw_w[seam_next + 6]
            var dz = (stitched[seam_prev + 2] + stitched[seam_prev + 7]) - (raw_w[seam_next + 2] + raw_w[seam_next + 7])
            for f in range(win_len):
                var fb = f * KIMODO_FEATURES
                raw_w[fb + 0] += dx
                raw_w[fb + 6] += dy
                raw_w[fb + 2] += dz

            # Hermite smoothstep cross-fade across the `ov`-frame overlap region
            for k in range(ov):
                var u = Float32(k + 1) / Float32(ov + 1)
                var alpha = u * u * (Float32(3.0) - Float32(2.0) * u)
                var inv_a = Float32(1.0) - alpha
                var dst_b = (emitted - ov + k) * KIMODO_FEATURES
                var src_b = k * KIMODO_FEATURES
                for c in range(95):
                    stitched[dst_b + c] = stitched[dst_b + c] * inv_a + raw_w[src_b + c] * alpha
                # Ortho-6D joint rotation bases (channels 95..274): blend + re-orthonormalize
                for j in range(30):
                    var roff = 95 + j * 6
                    var ax = MbVec3(
                        stitched[dst_b + roff + 0] * inv_a + raw_w[src_b + roff + 0] * alpha,
                        stitched[dst_b + roff + 1] * inv_a + raw_w[src_b + roff + 1] * alpha,
                        stitched[dst_b + roff + 2] * inv_a + raw_w[src_b + roff + 2] * alpha,
                    )
                    var ay = MbVec3(
                        stitched[dst_b + roff + 3] * inv_a + raw_w[src_b + roff + 3] * alpha,
                        stitched[dst_b + roff + 4] * inv_a + raw_w[src_b + roff + 4] * alpha,
                        stitched[dst_b + roff + 5] * inv_a + raw_w[src_b + roff + 5] * alpha,
                    )
                    if ax.length() < Float32(1.0e-4):
                        ax = _vec(raw_w, src_b + roff)
                    ax = ax.normalized()
                    var ay_orth = ay - ax * (ax.x * ay.x + ax.y * ay.y + ax.z * ay.z)
                    if ay_orth.length() < Float32(1.0e-4):
                        ay_orth = _vec(raw_w, src_b + roff + 3)
                    ay_orth = ay_orth.normalized()
                    stitched[dst_b + roff + 0] = ax.x
                    stitched[dst_b + roff + 1] = ax.y
                    stitched[dst_b + roff + 2] = ax.z
                    stitched[dst_b + roff + 3] = ay_orth.x
                    stitched[dst_b + roff + 4] = ay_orth.y
                    stitched[dst_b + roff + 5] = ay_orth.z
                for c in range(275, 365):
                    stitched[dst_b + c] = stitched[dst_b + c] * inv_a + raw_w[src_b + c] * alpha
                for c in range(365, KIMODO_FEATURES):
                    if alpha >= Float32(0.5):
                        stitched[dst_b + c] = raw_w[src_b + c]

            # Append new post-overlap frames `[ov .. win_len - 1]`
            var new_frames = win_len - ov
            for f in range(ov, win_len):
                var fb = f * KIMODO_FEATURES
                for c in range(KIMODO_FEATURES):
                    stitched.append(raw_w[fb + c])
            emitted += new_frames
            win_idx += 1

        self.last_windows_chained = win_idx
        return self._decode(stitched, frames)

    def sample_conditioned(
        mut self,
        conditioner: KimodoConditioner,
        frames: Int,
        steps: Int = 20,
        seed: UInt32 = 0,
        text_guidance: Float32 = 3.5,
        spatial_guidance: Float32 = 2.0,
    ) raises -> MbClip:
        """Full 3-branch CFG conditioned sampling with multi-token text, heading, spatial masks,
        and automatic sliding-window `set_prefix_features` chaining for `301..600` frames."""
        return self.sample_conditioned_multi_window(
            conditioner, frames, steps, seed, text_guidance, spatial_guidance
        )

    def sample(
        mut self,
        embedding: List[Float32],
        frames: Int,
        steps: Int = 20,
        seed: UInt32 = 1,
        guidance: Float32 = 2,
    ) raises -> MbClip:
        """Backwards-compatible sampling supporting 1-token `[4096]` or multi-token `[T*4096]` embeddings."""
        if (
            frames < 2
            or frames > KIMODO_MAX_CHAINED_FRAMES
            or steps < 2
            or steps > 1000
            or len(embedding) == 0
            or (len(embedding) % KIMODO_TOKEN_DIM) != 0
            or not isfinite(guidance)
        ):
            raise Error(
                "Kimodo needs 2-600 frames, 2-1000 steps and 1..50 x 4096-value"
                " text embeddings"
            )
        var cond = KimodoConditioner()
        cond.set_token_embeddings(embedding)
        return self.sample_conditioned(cond, frames, steps, seed, guidance, Float32(0.0))

    def _decode(self, data: List[Float32], frames: Int) raises -> MbClip:
        if frames < 1 or frames > KIMODO_MAX_CHAINED_FRAMES or len(data) != frames * KIMODO_FEATURES:
            raise Error("Invalid denormalized SOMA feature buffer")
        var clip = MbClip()
        clip.skeleton.names = soma_joint_names()
        clip.skeleton.parents = [
            -1,
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            6,
            6,
            3,
            10,
            11,
            12,
            13,
            13,
            3,
            16,
            17,
            18,
            19,
            19,
            0,
            22,
            23,
            24,
            0,
            26,
            27,
            28,
        ]
        for j in range(30):
            var p = _vec(self.rest, 3 * j)
            if j > 0:
                p = p - _vec(self.rest, 3 * clip.skeleton.parents[j])
            clip.skeleton.reference.append(MbXform(p, MbQuat.identity()))
        clip.left_foot_contacts = List[Bool](capacity=frames)
        clip.right_foot_contacts = List[Bool](capacity=frames)
        clip.left_hand_contacts = List[Bool](length=frames, fill=False)
        clip.right_hand_contacts = List[Bool](length=frames, fill=False)
        for f in range(frames):
            var base = f * KIMODO_FEATURES
            var pose = clip.skeleton.reference.copy()
            var globals = List[MbQuat](capacity=30)
            pose[0].p = MbVec3(
                data[base + 5] + data[base],
                data[base + 6],
                data[base + 7] + data[base + 2],
            )
            for j in range(30):
                var off = base + 95 + j * 6
                var x = _vec(data, off).normalized()
                var z = _cross(x, _vec(data, off + 3)).normalized()
                if x.length() < 0.99 or z.length() < 0.99:
                    raise Error("Degenerate predicted SOMA rotation")
                var q = quat_from_basis(x, _cross(z, x), z).normalized()
                globals.append(q)
                pose[j].q = (
                    q if j
                    == 0 else globals[clip.skeleton.parents[j]].inverse() * q
                )
            clip.frames.append(pose^)
            # Preserve Kimodo predicted foot contacts (channels 365..368: LF heel/toe, RF heel/toe)
            var lf_c = data[base + 365] >= Float32(0.5) or data[base + 366] >= Float32(0.5)
            var rf_c = data[base + 367] >= Float32(0.5) or data[base + 368] >= Float32(0.5)
            clip.left_foot_contacts.append(lf_c)
            clip.right_foot_contacts.append(rf_c)
        return clip^
