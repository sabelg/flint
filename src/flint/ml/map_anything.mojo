"""MapAnything (`facebook/map-anything-apache`, Apache-2.0) as it was trained: photos of one place in, their cameras out.

`MapAnything.load(model.safetensors)` reads the published file; `run` gives every photo's camera (camera to world, OpenCV axes,
in the frame of the first photo), its lens, the distance to every pixel and one scale to metres. The lens, the distances
and the cameras of some photos may be given too, and the rest is then found to fit them.

  photos     DINOv2 giant, first 24 layers, SwiGLU, no final norm
  hints      rays and distances through small convolutions, turns, places and scales through small dense layers; all added to the
             photo features, then normalised
  together   16 layers that look at all photos at once and at each photo by itself, in turns, with one token for the scale
  answers    a DPT head for rays, distance, confidence and mask, a pooled head for the camera, a small one for the scale

Checked against the original's numbers in `tests/test_flint_v6_map_anything_real.mojo`. Give known cameras with one sign convention for
their turns (say qw >= 0): the model, the original too, answers a little differently for q and -q.
"""

from std.collections import List
from std.math import abs, ceil, exp, floor, isfinite, log, max, min, sqrt

from max.gpu import global_idx

from flint.ml.depth.dpt import DPT_DA3, DptConfig, DptHead, Fusion
from flint.ml.depth.image import Planar, Rgb8, imagenet_mean, imagenet_std
from flint.ml.depth.layers import add_rows, copy_rows, linear_rows, load_conv, load_conv_t, load_linear, load_norm, relu_, take_tokens
from flint.ml.depth.vit import POS_OFFSET, VIT_DINO, DinoVit, VitConfig
from flint.ml.depth.weights import Weights
from flint.ml.diffusion.nn import ACT_GELU, PAD_ZERO, Act, Conv, Linear, Norm, Runtime
from flint.ml.gpu import FP
from flint.ml.map_anything_geom import MaIntrinsics, MaPose, canonicalize_poses_to_view0, get_rays_in_camera_frame, normalize_depth_non_zero, normalize_pose_translations, recover_pinhole_intrinsics_from_rays

comptime WIDE: Int = 1536
comptime HEADS: Int = 24
comptime PATCH: Int = 14
comptime PHOTO_LAYERS: Int = 24
comptime JOINT_LAYERS: Int = 16
comptime EPS: Float32 = 1e-6
comptime _EW: Int = 256


def _swiglu_kernel(h: FP, o: FP, rows: Int32, inner: Int32):
    """`o`[r, j] = silu(h[r, j]) * h[r, inner + j]"""
    var i = Int(global_idx.x)
    var n = Int(inner)
    if i >= Int(rows) * n:
        return
    var at = (i // n) * 2 * n + i % n
    var a = h.unsafe_offset(at).unsafe_load()
    var b = h.unsafe_offset(at + n).unsafe_load()
    o.unsafe_offset(i).unsafe_store(a / (1.0 + exp(-a)) * b)


struct _Block(Movable):
    var n1: Norm
    var q: Linear
    var k: Linear
    var v: Linear
    var proj: Linear
    var n2: Norm
    var w12: Linear
    var w3: Linear

    def __init__(out self, mut rt: Runtime, w: Weights, b: String) raises:
        self.n1 = load_norm(rt, w, b + "norm1", 1, EPS)
        self.q = linear_rows(rt, w, b + "attn.qkv", 0, WIDE)
        self.k = linear_rows(rt, w, b + "attn.qkv", WIDE, 2 * WIDE)
        self.v = linear_rows(rt, w, b + "attn.qkv", 2 * WIDE, 3 * WIDE)
        self.proj = linear_rows(rt, w, b + "attn.proj", 0, WIDE, True, w.floats(b + "ls1.gamma"))
        self.n2 = load_norm(rt, w, b + "norm2", 1, EPS)
        self.w12 = load_linear(rt, w, b + "mlp.w12")
        self.w3 = linear_rows(rt, w, b + "mlp.w3", 0, WIDE, True, w.floats(b + "ls2.gamma"))

    def run(self, mut rt: Runtime, mut x: Act) raises:
        """`x` [images, tokens, 1, WIDE]; the tokens of one image see each other."""
        var n = rt.layer_norm(x, self.n1)
        var q = rt.linear(n, self.q)
        var k = rt.linear(n, self.k)
        var v = rt.linear(n, self.v)
        rt.free(n^)
        var a = rt.attention(q, k, v, HEADS)
        rt.free(q^)
        rt.free(k^)
        rt.free(v^)
        var o = rt.linear(a, self.proj)
        rt.free(a^)
        rt.add_(x, o)
        rt.free(o^)
        var m = rt.layer_norm(x, self.n2)
        var h = rt.linear(m, self.w12)
        rt.free(m^)
        var g = _swiglu(rt, h)
        rt.free(h^)
        var r = rt.linear(g, self.w3)
        rt.free(g^)
        rt.add_(x, r)
        rt.free(r^)


def _swiglu(mut rt: Runtime, h: Act) raises -> Act:
    var n = h.c // 2
    var o = rt.alloc(h.b, h.h, h.w, n)
    if rt.on_gpu():
        rt.gpu.value().ctx.enqueue_function[_swiglu_kernel](rt.ptr(h), rt.ptr(o), Int32(h.rows()), Int32(n), grid_dim=(o.numel() + _EW - 1) // _EW, block_dim=_EW)
        return o^
    for r in range(h.rows()):
        for j in range(n):
            var a = h.host[r * 2 * n + j]
            o.host[r * n + j] = a / (1.0 + exp(-a)) * h.host[r * 2 * n + n + j]
    return o^


def _check(v: MapView, h: Int, w: Int) raises:
    """Refuses what would give a believable answer from nonsense."""
    for q in v.pixels:
        if not isfinite(q):
            raise Error("MapAnything: a photo has pixels that are not numbers")
    for q in v.far:
        if not isfinite(q) or q < 0.0:
            raise Error("MapAnything: distances must be numbers from 0 (unknown) up")
    if v.lens:
        ref k = v.lens.value()
        if k.width != w or k.height != h:
            raise Error("MapAnything: the lens is for " + String(k.width) + " x " + String(k.height) + ", the photo is " + String(w) + " x " + String(h))
        if not (isfinite(k.fx) and isfinite(k.fy) and isfinite(k.cx) and isfinite(k.cy) and k.fx > 0.0 and k.fy > 0.0):
            raise Error("MapAnything: a lens needs a focal length above 0")
    if v.pose:
        ref p = v.pose.value()
        var n = p.qx * p.qx + p.qy * p.qy + p.qz * p.qz + p.qw * p.qw
        if not (isfinite(n) and isfinite(p.tx) and isfinite(p.ty) and isfinite(p.tz)) or abs(n - 1.0) > 0.01:
            raise Error("MapAnything: a known camera has no proper turn or place")


struct _MapHint(Movable):
    """Rays or distances, one row per 14 x 14 patch."""
    var first: Conv
    var c1: List[Conv]
    var c2: List[Conv]
    var skip: List[Linear]
    var out: Linear
    var norm: Norm

    def __init__(out self, mut rt: Runtime, w: Weights, p: String) raises:
        self.first = load_conv(rt, w, p + ".conv_in")
        self.c1 = List[Conv]()
        self.c2 = List[Conv]()
        self.skip = List[Linear]()
        for i in range(2):
            var b = p + ".encoder." + String(i) + "."
            self.c1.append(load_conv(rt, w, b + "conv1"))
            self.c2.append(load_conv(rt, w, b + "conv2"))
            self.skip.append(load_linear(rt, w, b + "shortcut"))
        self.out = load_linear(rt, w, p + ".encoder.2")
        self.norm = load_norm(rt, w, p + ".norm_layer", 1, EPS)

    def run(self, mut rt: Runtime, maps: List[Float32], c: Int, h: Int, w: Int) raises -> Act:
        """`maps` [h, w, c] of one photo -> [1, h / 14 * w / 14, 1, WIDE]"""
        var gh = h // PATCH
        var gw = w // PATCH
        var n = c * PATCH * PATCH
        var t = List[Float32](length=gh * gw * n, fill=0.0)
        for y in range(gh * PATCH):
            for x in range(gw * PATCH):
                for k in range(c):
                    t[((y // PATCH) * gw + x // PATCH) * n + (k * PATCH + y % PATCH) * PATCH + x % PATCH] = maps[(y * w + x) * c + k]
        var a = rt.upload(1, gh, gw, n, t)
        var x = rt.conv2d(a, self.first, PAD_ZERO)
        rt.free(a^)
        for i in range(2):
            var s = rt.linear(x, self.skip[i])
            var u = rt.conv2d(x, self.c1[i], PAD_ZERO)
            rt.free(x^)
            rt.activate(u, ACT_GELU)
            var v = rt.conv2d(u, self.c2[i], PAD_ZERO)
            rt.free(u^)
            rt.add_(v, s)
            rt.free(s^)
            rt.activate(v, ACT_GELU)
            x = v^
        var o = rt.linear(x, self.out)
        rt.free(x^)
        o = rt.reshape(o^, 1, gh * gw, 1, WIDE)
        var r = rt.layer_norm(o, self.norm)
        rt.free(o^)
        return r^


struct _NumberHint(Movable):
    """A few numbers about a photo: its turn, its place or a scale."""
    var l: List[Linear]
    var norm: Norm

    def __init__(out self, mut rt: Runtime, w: Weights, p: String) raises:
        self.l = List[Linear]()
        for s in ["0.0.0.0", "0.0.1", "0.1", "1"]:
            self.l.append(load_linear(rt, w, p + ".encoder." + String(s)))
        self.norm = load_norm(rt, w, p + ".norm_layer", 1, EPS)

    def run(self, mut rt: Runtime, v: List[Float32]) raises -> Act:
        var x = rt.upload(1, 1, 1, len(v), v)
        for i in range(4):
            var y = rt.linear(x, self.l[i])
            rt.free(x^)
            if i < 3:
                rt.activate(y, ACT_GELU)
            x = y^
        var r = rt.layer_norm(x, self.norm)
        rt.free(x^)
        return r^


struct MapView(Copyable, Movable):
    """One photo, and what is known about it."""
    var pixels: List[Float32]    # [3, h, w], ImageNet-normalised
    var lens: Optional[MaIntrinsics]   # in pixels of this h x w, the middle of the first pixel being 0
    var pose: Optional[MaPose]   # camera to world; used only if the first photo has one too
    var far: List[Float32]       # [h, w] distance along the ray, 0 where not known; or empty
    var metres: Bool             # `pose` and `far` are in metres

    def __init__(out self, var pixels: List[Float32]):
        self.pixels = pixels^
        self.lens = None
        self.pose = None
        self.far = List[Float32]()
        self.metres = True


struct MapAnswer(Movable):
    """What is found; places and distances are in metres."""
    var pose: List[MaPose]            # camera to world
    var lens: List[MaIntrinsics]
    var scale: Float32
    var h: Int
    var w: Int
    var rays: List[List[Float32]]     # [h, w, 3] per photo
    var far: List[List[Float32]]      # [h, w] along the ray
    var sure: List[List[Float32]]     # [h, w], 1 and up
    var valid: List[List[Float32]]    # [h, w], 0 to 1

    def __init__(out self, h: Int, w: Int):
        self.pose = List[MaPose]()
        self.lens = List[MaIntrinsics]()
        self.scale = 1.0
        self.h = h
        self.w = w
        self.rays = List[List[Float32]]()
        self.far = List[List[Float32]]()
        self.sure = List[List[Float32]]()
        self.valid = List[List[Float32]]()


struct MapAnything(Movable):
    var rt: Runtime
    var photo: DinoVit
    var photo_blocks: List[_Block]
    var rays: _MapHint
    var far: _MapHint
    var far_scale: _NumberHint
    var turn: _NumberHint
    var place: _NumberHint
    var place_scale: _NumberHint
    var fused: Norm
    var scale_token: List[Float32]
    var first_mark: List[Float32]
    var joint: List[_Block]
    var joint_norm: Norm
    var dense: DptHead
    var pose_in: Linear
    var pose_res: List[Linear]
    var pose_mlp: List[Linear]
    var pose_place: Linear
    var pose_turn: Linear
    var scale: List[Linear]

    def __init__(out self, path: String, gpu: Bool = True) raises:
        var w = Weights.open(path)
        if not w.has("info_sharing.self_attention_blocks.15.mlp.w3.weight") or not w.has("scale_token"):
            raise Error("this is not the published MapAnything model file: " + path)
        self.rt = Runtime(gpu)
        self.rt.fused_attention = True
        var c = VitConfig()
        c.dim = WIDE
        c.depth = PHOTO_LAYERS
        c.heads = HEADS
        c.patch = PATCH
        c.style = VIT_DINO
        c.pos_mode = POS_OFFSET
        var photo = DinoVit(c^)
        photo.patch_w = load_linear(self.rt, w, "encoder.model.patch_embed.proj")
        photo.cls = w.floats("encoder.model.cls_token")
        photo.pos = w.floats("encoder.model.pos_embed")
        self.photo = photo^
        self.photo_blocks = List[_Block]()
        for i in range(PHOTO_LAYERS):
            self.photo_blocks.append(_Block(self.rt, w, "encoder.model.blocks." + String(i) + "."))
        self.rays = _MapHint(self.rt, w, "ray_dirs_encoder")
        self.far = _MapHint(self.rt, w, "depth_encoder")
        self.far_scale = _NumberHint(self.rt, w, "depth_scale_encoder")
        self.turn = _NumberHint(self.rt, w, "cam_rot_encoder")
        self.place = _NumberHint(self.rt, w, "cam_trans_encoder")
        self.place_scale = _NumberHint(self.rt, w, "cam_trans_scale_encoder")
        self.fused = load_norm(self.rt, w, "fusion_norm_layer", 1, EPS)
        self.scale_token = w.floats("scale_token")
        self.first_mark = w.floats("info_sharing.view_pos_table")
        self.joint = List[_Block]()
        for i in range(JOINT_LAYERS):
            self.joint.append(_Block(self.rt, w, "info_sharing.self_attention_blocks." + String(i) + "."))
        self.joint_norm = load_norm(self.rt, w, "info_sharing.norm", 1, EPS)
        self.dense = _load_dense(self.rt, w)
        self.pose_in = load_linear(self.rt, w, "pose_head.proj")
        self.pose_res = List[Linear]()
        for i in range(2):
            for j in range(1, 4):
                self.pose_res.append(load_linear(self.rt, w, "pose_head.res_conv." + String(i) + ".res_conv" + String(j)))
        self.pose_mlp = [load_linear(self.rt, w, "pose_head.more_mlps.0"), load_linear(self.rt, w, "pose_head.more_mlps.2")]
        self.pose_place = load_linear(self.rt, w, "pose_head.fc_t")
        self.pose_turn = load_linear(self.rt, w, "pose_head.fc_rot")
        self.scale = [load_linear(self.rt, w, "scale_head.proj"), load_linear(self.rt, w, "scale_head.mlp.0.0"), load_linear(self.rt, w, "scale_head.mlp.1.0"), load_linear(self.rt, w, "scale_head.output_proj")]

    def _hints(mut self, mut x: Act, views: List[MapView], h: Int, w: Int) raises:
        """Adds what is known to the features `x` [views, patches, 1, WIDE]."""
        var n = x.h
        var per = n * WIDE
        var ps = List[MaPose]()
        var known = List[Bool]()
        if views[0].pose:
            for v in views:
                known.append(Bool(v.pose))
                ps.append(v.pose.value().copy() if v.pose else views[0].pose.value().copy())
            ps = canonicalize_poses_to_view0(ps)
        var norm = normalize_pose_translations(ps)
        for i in range(len(views)):
            ref v = views[i]
            if v.lens:
                var a = self.rays.run(self.rt, get_rays_in_camera_frame(v.lens.value(), True), 3, h, w)
                add_rows(self.rt, x, a, 1, per, per, i * per, per)
                self.rt.free(a^)
            if len(v.far) > 0:
                var d = normalize_depth_non_zero(v.far)
                var m = List[Float32](capacity=h * w)
                for q in d[0]:
                    m.append(log(1.0 + q))
                var a = self.far.run(self.rt, m, 1, h, w)
                add_rows(self.rt, x, a, 1, per, per, i * per, per)
                self.rt.free(a^)
                if v.metres:
                    _add_everywhere(self.rt, x, self.far_scale.run(self.rt, [log(d[1] + 1e-8)]), i)
            if len(known) > 0 and known[i]:
                ref p = norm[0][i]
                _add_everywhere(self.rt, x, self.turn.run(self.rt, [p.qx, p.qy, p.qz, p.qw]), i)
                _add_everywhere(self.rt, x, self.place.run(self.rt, [p.tx, p.ty, p.tz]), i)
                if v.metres:
                    _add_everywhere(self.rt, x, self.place_scale.run(self.rt, [log(norm[1] + 1e-8)]), i)

    def run(mut self, views: List[MapView], h: Int, w: Int, maps: Bool = True) raises -> MapAnswer:
        """Photos of one size, a multiple of 14 both ways. Without `maps` only the cameras are found, which is quicker; a lens that was not given then has focal length 0."""
        if h <= 0 or w <= 0 or h % PATCH != 0 or w % PATCH != 0 or len(views) == 0:
            raise Error("MapAnything needs at least one photo, and sizes that are multiples of 14")
        var S = len(views)
        var px = List[Float32](capacity=S * 3 * h * w)
        if not views[0].pose:
            for v in views:
                if v.pose:
                    raise Error("MapAnything: known cameras count only if the first photo's is known; put such a photo first")
        for v in views:
            if len(v.pixels) != 3 * h * w or (len(v.far) > 0 and len(v.far) != h * w):
                raise Error("MapAnything: a photo or its distances are not " + String(w) + " x " + String(h))
            _check(v, h, w)
            px.extend(v.pixels.copy())
        var n = (h // PATCH) * (w // PATCH)
        var T = n + 1
        var x = self.photo.embed(self.rt, px, S, h, w)
        for i in range(PHOTO_LAYERS):
            self.photo_blocks[i].run(self.rt, x)
        # the patches take the hints; the token of the whole photo goes on as it is
        var own = take_tokens(self.rt, x, 0, 1)
        var f = take_tokens(self.rt, x, 1, n)
        self.rt.free(x^)
        self._hints(f, views, h, w)
        var fused = self.rt.layer_norm(f, self.fused)
        self.rt.free(f^)
        var all = self.rt.alloc(1, S * T + 1, 1, WIDE)
        copy_rows(self.rt, own, all, S, WIDE, WIDE, 0, T * WIDE, 0)
        copy_rows(self.rt, fused, all, S, n * WIDE, n * WIDE, 0, T * WIDE, WIDE)
        self.rt.free(own^)
        var st = self.rt.upload(1, 1, 1, WIDE, self.scale_token)
        copy_rows(self.rt, st, all, 1, WIDE, WIDE, 0, WIDE, S * T * WIDE)
        self.rt.free(st^)
        var mark = self.rt.upload(1, 1, 1, WIDE, self.first_mark)
        add_rows(self.rt, all, mark, T, WIDE, WIDE, 0, 0)
        self.rt.free(mark^)
        var feats = List[Act]()
        feats.append(fused^)
        for i in range(JOINT_LAYERS):
            if i % 2 == 0:
                self.joint[i].run(self.rt, all)
            else:
                var each = self.rt.alloc(S, T, 1, WIDE)
                copy_rows(self.rt, all, each, 1, S * T * WIDE, 0, 0, 0, 0)
                self.joint[i].run(self.rt, each)
                copy_rows(self.rt, each, all, 1, S * T * WIDE, 0, 0, 0, 0)
                self.rt.free(each^)
            if i == 7 or i == 11 or i == JOINT_LAYERS - 1:
                var y = self.rt.layer_norm(all, self.joint_norm)
                var p = self.rt.alloc(S, n, 1, WIDE)
                copy_rows(self.rt, y, p, S, n * WIDE, T * WIDE, WIDE, n * WIDE, 0)
                feats.append(p^)
                if i == JOINT_LAYERS - 1:
                    var s = self.rt.alloc(1, 1, 1, WIDE)
                    copy_rows(self.rt, y, s, 1, WIDE, WIDE, S * T * WIDE, WIDE, 0)
                    all = _swap(self.rt, all^, s^)
                self.rt.free(y^)
        var o = MapAnswer(h, w)
        o.scale = self._scale(all^)
        o.pose = self._poses(feats[3], o.scale)
        if maps:
            self._maps(feats, o)
        for i in range(S):
            if views[i].lens:
                o.lens.append(views[i].lens.value().copy())
            elif maps:
                o.lens.append(recover_pinhole_intrinsics_from_rays(o.rays[i], w, h))
            else:
                o.lens.append(MaIntrinsics(0.0, 0.0, 0.0, 0.0, w, h))
        while len(feats) > 0:
            var a = feats.pop()
            self.rt.free(a^)
        return o^

    def _scale(mut self, var x: Act) raises -> Float32:
        for i in range(4):
            var y = self.rt.linear(x, self.scale[i])
            self.rt.free(x^)
            if i == 1 or i == 2:
                relu_(self.rt, y)
            x = y^
        var v = self.rt.download(x)
        self.rt.free(x^)
        return max(exp(v[0]), Float32(1e-8))

    def _poses(mut self, f: Act, scale: Float32) raises -> List[MaPose]:
        var x = self.rt.linear(f, self.pose_in)
        for i in range(2):
            var y = self.rt.copy(x)
            for j in range(3):
                var z = self.rt.linear(y, self.pose_res[i * 3 + j])
                self.rt.free(y^)
                relu_(self.rt, z)
                y = z^
            self.rt.add_(x, y)
            self.rt.free(y^)
        var a = self.rt.download(x)
        var S = x.b
        var n = x.h
        var c = x.c
        self.rt.free(x^)
        var mean = List[Float32](length=S * c, fill=0.0)
        for s in range(S):
            for k in range(c):
                var t = 0.0
                for i in range(n):
                    t += Float64(a[(s * n + i) * c + k])
                mean[s * c + k] = Float32(t / Float64(n))
        var m = self.rt.upload(S, 1, 1, c, mean)
        for i in range(2):
            var z = self.rt.linear(m, self.pose_mlp[i])
            self.rt.free(m^)
            relu_(self.rt, z)
            m = z^
        var pt = self.rt.linear(m, self.pose_place)
        var pq = self.rt.linear(m, self.pose_turn)
        self.rt.free(m^)
        var t = self.rt.download(pt)
        var q = self.rt.download(pq)
        self.rt.free(pt^)
        self.rt.free(pq^)
        var o = List[MaPose]()
        for s in range(S):
            o.append(MaPose(q[s * 4], q[s * 4 + 1], q[s * 4 + 2], q[s * 4 + 3], t[s * 3] * scale, t[s * 3 + 1] * scale, t[s * 3 + 2] * scale))
        return o^

    def _maps(mut self, feats: List[Act], mut o: MapAnswer) raises:
        var n = feats[0].h * WIDE
        for s in range(feats[0].b):
            var one = List[Act]()
            for i in range(4):
                var a = self.rt.alloc(1, feats[0].h, 1, WIDE)
                copy_rows(self.rt, feats[i], a, 1, n, n, s * n, n, 0)
                one.append(a^)
            var d = self.dense.forward(self.rt, one, o.h, o.w)
            while len(one) > 0:
                var a = one.pop()
                self.rt.free(a^)
            var m = o.h * o.w
            var rays = List[Float32](length=m * 3, fill=0.0)
            var far = List[Float32](length=m, fill=0.0)
            var sure = List[Float32](length=m, fill=0.0)
            var valid = List[Float32](length=m, fill=0.0)
            for i in range(m):
                var x = d.main[i * 6]
                var y = d.main[i * 6 + 1]
                var z = d.main[i * 6 + 2]
                var l = max(sqrt(x * x + y * y + z * z), Float32(1e-8))
                rays[i * 3] = x / l
                rays[i * 3 + 1] = y / l
                rays[i * 3 + 2] = z / l
                far[i] = exp(d.main[i * 6 + 3]) * o.scale
                sure[i] = 1.0 + exp(d.main[i * 6 + 4])
                valid[i] = 1.0 / (1.0 + exp(-d.main[i * 6 + 5]))
            o.rays.append(rays^)
            o.far.append(far^)
            o.sure.append(sure^)
            o.valid.append(valid^)


def _swap(mut rt: Runtime, var old: Act, var new: Act) -> Act:
    rt.free(old^)
    return new^


def _add_everywhere(mut rt: Runtime, mut x: Act, var a: Act, i: Int) raises:
    """Adds one row to every patch of photo `i`."""
    add_rows(rt, x, a, x.h, WIDE, WIDE, i * x.h * WIDE, 0)
    rt.free(a^)


def _load_dense(mut rt: Runtime, w: Weights) raises -> DptHead:
    var c = DptConfig()
    c.style = DPT_DA3
    c.dim_in = WIDE
    c.features = 256
    c.out_channels = [96, 192, 384, 768]
    c.out_dim = 6
    c.patch = PATCH
    c.crop_top = True
    var m = DptHead(c^)
    var p = String("dense_head.0.")
    for i in range(4):
        m.proj.append(load_linear(rt, w, p + "input_process." + String(i) + ".0.0"))
        m.rn.append(load_conv(rt, w, p + "input_process." + String(i) + ".1", 1, 1, False))
    m.up0 = load_conv_t(rt, w, p + "input_process.0.0.1")
    m.up1 = load_conv_t(rt, w, p + "input_process.1.0.1")
    m.down3 = load_conv(rt, w, p + "input_process.3.0.1", 2, 1)
    for j in range(4):
        var b = p + "scratch.refinenet" + String(4 - j) + "."
        var f = Fusion()
        f.has_res = j > 0
        if f.has_res:
            f.rcu1.c1 = load_conv(rt, w, b + "resConfUnit1.conv1")
            f.rcu1.c2 = load_conv(rt, w, b + "resConfUnit1.conv2")
        f.rcu2.c1 = load_conv(rt, w, b + "resConfUnit2.conv1")
        f.rcu2.c2 = load_conv(rt, w, b + "resConfUnit2.conv2")
        f.out = load_linear(rt, w, b + "out_conv")
        m.fuse.append(f^)
    m.oc1 = load_conv(rt, w, "dense_head.1.conv1")
    m.oc2a = load_conv(rt, w, "dense_head.1.conv2.0")
    m.oc2b = load_linear(rt, w, "dense_head.1.conv2.2")
    return m^


# ----------------------------------------------------------------------------- photos

struct Fit(Copyable, Movable):
    """A whole photo inside h x w pixels, gray around it. Photo x = (x + 0.5 - x0) * step."""
    var pixels: List[Float32]
    var step: Float64
    var x0: Float64
    var y0: Float64

    def __init__(out self, var pixels: List[Float32], step: Float64, x0: Float64, y0: Float64):
        self.pixels = pixels^
        self.step = step
        self.x0 = x0
        self.y0 = y0

    def lens_in(self, fx: Float64, fy: Float64, cx: Float64, cy: Float64, h: Int, w: Int) -> MaIntrinsics:
        """A lens in photo pixels (edges at 0) as the model wants it."""
        return MaIntrinsics(Float32(fx / self.step), Float32(fy / self.step), Float32(cx / self.step + self.x0 - 0.5), Float32(cy / self.step + self.y0 - 0.5), w, h)

    def lens_out(self, k: MaIntrinsics) -> List[Float64]:
        """`fx, fy, cx, cy` in photo pixels"""
        return [Float64(k.fx) * self.step, Float64(k.fy) * self.step, (Float64(k.cx) + 0.5 - self.x0) * self.step, (Float64(k.cy) + 0.5 - self.y0) * self.step]


def best_size(ws: List[Int], hs: List[Int], long: Int = 518) -> Tuple[Int, Int]:
    """(h, w) for all photos: the size it was trained on, in the shape most of them have."""
    var t = 0.0
    for i in range(len(ws)):
        t += log(Float64(ws[i]) / Float64(hs[i]))
    var a = exp(t / Float64(max(1, len(ws))))
    var short = max(14, Int(Float64(long) * min(a, 1.0 / a) / 14.0 + 0.5) * 14)
    return (short, long) if a >= 1.0 else (long, short)


def _taps(n: Int, out_n: Int, step: Float64, x0: Float64) -> Tuple[List[Int], List[List[Float32]]]:
    """Tent filter, as wide as one new pixel (or one old one, if that is wider)."""
    var first = List[Int]()
    var ws = List[List[Float32]]()
    var r = max(step, 1.0)
    for o in range(out_n):
        var c = (Float64(o) + 0.5 - x0) * step
        var a = max(0, Int(floor(c - r)))
        var b = min(n, Int(ceil(c + r)))
        var w = List[Float32]()
        var t = 0.0
        if c >= 0.0 and c <= Float64(n):
            for i in range(a, b):
                var v = max(0.0, 1.0 - abs(Float64(i) + 0.5 - c) / r)
                w.append(Float32(v))
                t += v
            for i in range(len(w)):
                w[i] /= Float32(max(t, 1e-9))
        first.append(a)
        ws.append(w^)
    return (first^, ws^)


def fit_photo(img: Rgb8, h: Int, w: Int) -> Fit:
    var step = max(Float64(img.w) / Float64(w), Float64(img.h) / Float64(h))
    var x0 = 0.5 * (Float64(w) - Float64(img.w) / step)
    var y0 = 0.5 * (Float64(h) - Float64(img.h) / step)
    var tx = _taps(img.w, w, step, x0)
    var ty = _taps(img.h, h, step, y0)
    var rows = List[Float32](length=img.h * w * 3, fill=0.0)
    for y in range(img.h):
        for x in range(w):
            ref t = tx[1][x]
            var at = (y * img.w + tx[0][x]) * 3
            for k in range(3):
                var v: Float32 = 0.0
                for i in range(len(t)):
                    v += t[i] * Float32(Int(img.rgb[at + i * 3 + k]))
                rows[(y * w + x) * 3 + k] = v
    var mean = imagenet_mean()
    var std = imagenet_std()
    var o = List[Float32](length=3 * h * w, fill=0.0)
    for y in range(h):
        ref t = ty[1][y]
        for x in range(w):
            var inside = len(t) > 0 and len(tx[1][x]) > 0
            for k in range(3):
                var v: Float32 = 0.0 if inside else 128.0
                for i in range(len(t) if inside else 0):
                    v += t[i] * rows[((ty[0][y] + i) * w + x) * 3 + k]
                o[(k * h + y) * w + x] = (v / 255.0 - mean[k]) / std[k]
    return Fit(o^, step, x0, y0)
