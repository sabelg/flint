"""Text to animated character (`flint.ml.gen_character`): a prompt in, a textured, rigged and
animated GLB out, one stage at a time so a host can show each result as it arrives.

    mesh     TRELLIS Text XL latent -> FlexiCubes mesh with Gaussian vertex colours
    texture  the Gaussian field baked into a texture atlas (fast path), or UltraTex PBR (slow)
    rig      Make-It-Animatable auto-rig: 52 `mixamorig:` joints, T-pose facing +Z, feet on y = 0
    clip     a BVH (SOMA / MotionBricks / GEM-X or Mixamo-named) retargeted onto the rig

Every stage yields a loadable GLB (`<name>_mesh.glb`, `<name>_texture.glb`, `<name>_rig.glb`,
and `<name>.glb` for the final model) and a CPU-rendered contact sheet
(`<name>_<stage>_preview.png`: a turntable for the static stages, clip frames for the animated
one; the last one is copied to `<name>_preview.png`). From the mesh stage on, the model is
scaled to `height_m`, centred on x / z with its lowest point on y = 0 (the TRELLIS frame is a
unit cube); the texture stage still works in the TRELLIS frame, where the Gaussian field lives.

Games call `generate_character(req)` (writes every file, returns a `GenCharacterResult`); hosts
that want to publish stages themselves (the `gen.*` MCP tools, `flint.devtools.mcp_gen`) drive a
`GenCharacterRun` with `run_next()` and write `last_glb` where they like.

`dry_run` swaps the model stages for small placeholders (a tube humanoid, a checker texture, a
synthetic `mixamorig:` skeleton with nearest-bone weights) so the sequencing, files and the real
retarget can be tested without the networks. Models stay outside the repository (see
`licenses/`): TRELLIS Text XL (`trellis_dir`), Make-It-Animatable v1 (`mia_dir`), and for
UltraTex the folder holding `flux-2-klein-base-9b.safetensors` and `ultratex/` (`ultratex_root`).
"""
from std.collections import Optional
from std.math import abs, cos, sin
from std.time import perf_counter_ns
from flint.anim.skinning import SKIN_LBS, skin_mesh
from flint.assets.glb_writer import encode_native_glb
from flint.assets.image import write_png
from flint.assets.model import NativeMesh, NativeModel, NativeNode, NativeSkin, NativeTexture
from flint.core.math import Vec3
from flint.ml.make_it_animatable import (
    MIA_SKIN_T_POSE,
    MakeItAnimatable,
    RetargetClipOptions,
    mia_joint_names,
    mia_parents,
    retarget_clip_with,
    rig_native_model,
)
from flint.ml.mesh_render import render_model_rgba
from flint.ml.motionbricks import load_bvh
from flint.ml.trellis_gaussians import GaussianColorField, bake_gaussian_texture, gaussian_vertex_colors
from flint.ml.trellis_mesh import trellis_mesh, trellis_model
from flint.ml.trellis_text_pipeline import trellis_latent_gaussians, trellis_latent_surface, trellis_text_latent
from flint.ml.ultratex_pipeline import ultratex_texture
from flint.platform.os import file_size, make_dirs, read_bytes, write_bytes

comptime GEN_STAGE_MESH: Int = 0
comptime GEN_STAGE_TEXTURE: Int = 1
comptime GEN_STAGE_RIG: Int = 2
comptime GEN_STAGE_CLIP: Int = 3
comptime GEN_STAGE_COUNT: Int = 4


def gen_stage_name(stage: Int) -> String:
    if stage == GEN_STAGE_MESH:
        return "mesh"
    if stage == GEN_STAGE_TEXTURE:
        return "texture"
    if stage == GEN_STAGE_RIG:
        return "rig"
    if stage == GEN_STAGE_CLIP:
        return "clip"
    return "unknown"


struct GenCharacterRequest(Copyable, Movable):
    """What to generate and where. Paths are used as given (the MCP tool sandboxes them)."""
    var prompt: String
    var out_dir: String
    var name: String                # file stem; letters, digits, '_' and '-'
    var trellis_dir: String         # TRELLIS Text XL folder
    var seed: Int
    var steps: Int                  # TRELLIS flow steps (both stages)
    var faces: Int                  # simplification target (0 keeps the FlexiCubes mesh)
    var fast_attention: Bool        # TRELLIS tensor-core attention
    var texture_size: Int           # Gaussian bake atlas size
    var ultratex: Bool              # UltraTex PBR instead of the Gaussian bake (minutes)
    var ultratex_root: String       # folder with flux-2-klein-base-9b.safetensors and ultratex/
    var view_size: Int
    var ultratex_steps: Int
    var rig: Bool
    var mia_dir: String             # Make-It-Animatable v1 folder
    var clip_bvh: String            # empty: no clip stage
    var clip_name: String
    var in_place: Bool              # pin the clip's root path to its first frame
    var height_m: Float32
    var use_gpu: Bool
    var preview_frames: Int         # 0: no previews
    var preview_size: Int
    var preview_yaw: Float32
    var dry_run: Bool               # placeholder model stages (tests, tooling)
    var verbose: Bool

    def __init__(out self, prompt: String = "", out_dir: String = "."):
        self.prompt = prompt
        self.out_dir = out_dir
        self.name = String("character")
        self.trellis_dir = String()
        self.seed = 42
        self.steps = 25
        self.faces = 200000
        self.fast_attention = False
        self.texture_size = 2048
        self.ultratex = False
        self.ultratex_root = String()
        self.view_size = 1024
        self.ultratex_steps = 25
        self.rig = True
        self.mia_dir = String()
        self.clip_bvh = String()
        self.clip_name = String("walk")
        self.in_place = False
        self.height_m = 1.75
        self.use_gpu = True
        self.preview_frames = 8
        self.preview_size = 256
        self.preview_yaw = 30
        self.dry_run = False
        self.verbose = False


def _valid_name(name: String) -> Bool:
    if name.byte_length() == 0 or name.byte_length() > 64:
        return False
    for i in range(name.byte_length()):
        var c = Int(name.as_bytes()[i])
        var ok = (c >= 48 and c <= 57) or (c >= 65 and c <= 90) or (c >= 97 and c <= 122) or c == 95 or c == 45
        if not ok:
            return False
    return True


def gen_character_validate(req: GenCharacterRequest) raises:
    """Raises with a readable message on the first bad argument (before any model loads)."""
    if String(req.prompt.strip()).byte_length() == 0:
        raise Error("prompt is empty: describe the character")
    if req.prompt.byte_length() > 2000:
        raise Error("prompt is longer than 2000 bytes")
    if req.out_dir.byte_length() == 0:
        raise Error("out_dir is empty")
    if not _valid_name(req.name):
        raise Error("name must be 1-64 letters, digits, '_' or '-'")
    if req.steps < 1 or req.steps > 100:
        raise Error("steps must be 1..100")
    if req.faces != 0 and (req.faces < 1000 or req.faces > 2000000):
        raise Error("faces must be 0 (keep all) or 1000..2000000")
    if req.texture_size < 256 or req.texture_size > 8192 or (req.texture_size & (req.texture_size - 1)) != 0:
        raise Error("texture_size must be a power of two in 256..8192")
    if req.height_m < 0.2 or req.height_m > 10:
        raise Error("height_m must be 0.2..10")
    if req.preview_frames < 0 or req.preview_frames > 32:
        raise Error("preview_frames must be 0..32")
    if req.preview_size < 64 or req.preview_size > 1024:
        raise Error("preview_size must be 64..1024")
    if req.ultratex and (req.view_size < 256 or req.view_size > 2048 or req.ultratex_steps < 1 or req.ultratex_steps > 100):
        raise Error("view_size must be 256..2048 and ultratex_steps 1..100")
    if req.clip_bvh.byte_length() > 0:
        if not req.rig:
            raise Error("a clip needs the rig stage (rig=false with clip_bvh)")
        if file_size(req.clip_bvh) <= 0:
            raise Error("cannot read clip " + req.clip_bvh)
    if req.dry_run:
        return
    if req.trellis_dir.byte_length() == 0:
        raise Error("no TRELLIS Text XL folder: set trellis_dir (or $FLINT_TRELLIS_DIR)")
    if file_size(req.trellis_dir + "/pipeline.json") < 0 and file_size(req.trellis_dir + "/clip") < 0:
        raise Error("not a TRELLIS Text XL folder: " + req.trellis_dir)
    if req.rig:
        if req.mia_dir.byte_length() == 0:
            raise Error("no Make-It-Animatable folder: set mia_dir (or $FLINT_MIA_DIR)")
        if file_size(req.mia_dir + "/mia_coarse.onnx") <= 0:
            raise Error("no mia_coarse.onnx in " + req.mia_dir)
    if req.ultratex:
        if req.ultratex_root.byte_length() == 0:
            raise Error("ultratex needs ultratex_root (or $FLINT_ULTRATEX_ROOT)")
        if file_size(req.ultratex_root + "/flux-2-klein-base-9b.safetensors") <= 0:
            raise Error("no flux-2-klein-base-9b.safetensors in " + req.ultratex_root)


def gen_character_plan(req: GenCharacterRequest) -> List[Int]:
    """The stages `req` runs, in order: mesh, texture, then rig and clip when asked for."""
    var plan = List[Int]()
    plan.append(GEN_STAGE_MESH)
    plan.append(GEN_STAGE_TEXTURE)
    if req.rig:
        plan.append(GEN_STAGE_RIG)
        if req.clip_bvh.byte_length() > 0:
            plan.append(GEN_STAGE_CLIP)
    return plan^


def _dir_prefix(req: GenCharacterRequest) -> String:
    var d = req.out_dir
    if d.endswith("/"):
        return d
    return d + "/"


def gen_character_stage_path(req: GenCharacterRequest, stage: Int) -> String:
    """`<out_dir>/<name>_<stage>.glb`; the clip stage writes the final `<out_dir>/<name>.glb`."""
    if stage == GEN_STAGE_CLIP:
        return gen_character_final_path(req)
    return _dir_prefix(req) + req.name + "_" + gen_stage_name(stage) + ".glb"


def gen_character_final_path(req: GenCharacterRequest) -> String:
    return _dir_prefix(req) + req.name + ".glb"


def gen_character_stage_preview_path(req: GenCharacterRequest, stage: Int) -> String:
    return _dir_prefix(req) + req.name + "_" + gen_stage_name(stage) + "_preview.png"


def gen_character_preview_path(req: GenCharacterRequest) -> String:
    return _dir_prefix(req) + req.name + "_preview.png"


struct GenCharacterResult(Copyable, Movable):
    """Per-stage outputs (indexed by stage id; empty when the stage did not run)."""
    var stage_glb: List[String]
    var stage_preview: List[String]
    var stage_seconds: List[Float64]
    var stage_note: List[String]
    var final_glb: String
    var preview: String
    var seconds: Float64

    def __init__(out self):
        self.stage_glb = List[String](length=GEN_STAGE_COUNT, fill=String())
        self.stage_preview = List[String](length=GEN_STAGE_COUNT, fill=String())
        self.stage_seconds = List[Float64](length=GEN_STAGE_COUNT, fill=0)
        self.stage_note = List[String](length=GEN_STAGE_COUNT, fill=String())
        self.final_glb = String()
        self.preview = String()
        self.seconds = 0


# ============================================================================
# Placeholder stages (dry_run)
# ============================================================================

def _dry_offset(name: String) -> Vec3:
    var side = Float32(1.0) if name.startswith("Left") else Float32(-1.0)
    if name == "Hips":
        return Vec3(0.0, 0.95, 0.0)
    if name.startswith("Spine") or name == "Neck":
        return Vec3(0.0, 0.12, 0.0)
    if name == "Head":
        return Vec3(0.0, 0.1, 0.0)
    if name == "HeadTop_End":
        return Vec3(0.0, 0.18, 0.0)
    if name.endswith("Shoulder"):
        return Vec3(side * 0.06, 0.08, 0.0)
    if name.endswith("ForeArm"):
        return Vec3(side * 0.25, 0.0, 0.0)
    if name.endswith("Arm"):
        return Vec3(side * 0.12, 0.0, 0.0)
    if name.endswith("Hand"):
        return Vec3(side * 0.25, 0.0, 0.0)
    if name.find("Hand").or_else(-1) >= 0:
        return Vec3(side * 0.03, 0.0, 0.0)
    if name.endswith("UpLeg"):
        return Vec3(side * 0.1, -0.05, 0.0)
    if name.endswith("Leg"):
        return Vec3(0.0, -0.42, 0.0)
    if name.endswith("Foot"):
        return Vec3(0.0, -0.4, 0.0)
    if name.endswith("ToeBase"):
        return Vec3(0.0, -0.06, 0.12)
    return Vec3()


def _dry_skeleton() -> List[Vec3]:
    var names = mia_joint_names()
    var par = mia_parents()
    var world = List[Vec3]()
    for j in range(len(names)):
        var o = _dry_offset(names[j])
        world.append(o if par[j] < 0 else world[par[j]] + o)
    return world^


def _dry_bones() -> List[Tuple[Int, Int]]:
    var names = mia_joint_names()
    var pairs = [
        ("Hips", "Spine"), ("Spine", "Spine1"), ("Spine1", "Spine2"), ("Spine2", "Neck"), ("Neck", "Head"),
        ("Head", "HeadTop_End"),
        ("LeftArm", "LeftForeArm"), ("LeftForeArm", "LeftHand"), ("RightArm", "RightForeArm"), ("RightForeArm", "RightHand"),
        ("LeftUpLeg", "LeftLeg"), ("LeftLeg", "LeftFoot"), ("RightUpLeg", "RightLeg"), ("RightLeg", "RightFoot"),
        ("LeftFoot", "LeftToeBase"), ("RightFoot", "RightToeBase"),
    ]
    var out = List[Tuple[Int, Int]]()
    for p in pairs:
        var a = -1
        var b = -1
        for j in range(len(names)):
            if names[j] == p[0]:
                a = j
            if names[j] == p[1]:
                b = j
        if a >= 0 and b >= 0:
            out.append((a, b))
    return out^


def _dry_tube(mut mesh: NativeMesh, a: Vec3, b: Vec3, radius: Float32, rgb: Tuple[UInt8, UInt8, UInt8]):
    var axis = (b - a).normalized()
    var up = Vec3(0, 1, 0) if abs(axis.y) < 0.9 else Vec3(1, 0, 0)
    var u = axis.cross(up).normalized()
    var v = axis.cross(u).normalized()
    var rings = 6
    var sides = 10
    var base = mesh.vertex_count()
    for r in range(rings + 1):
        var c = a + (b - a) * (Float32(r) / Float32(rings))
        for s in range(sides):
            var ang = Float32(6.2831853) * Float32(s) / Float32(sides)
            var n = u * cos(ang) + v * sin(ang)
            var p = c + n * radius
            mesh.positions.append(p.x)
            mesh.positions.append(p.y)
            mesh.positions.append(p.z)
            mesh.normals.append(n.x)
            mesh.normals.append(n.y)
            mesh.normals.append(n.z)
            mesh.colors.append(rgb[0])
            mesh.colors.append(rgb[1])
            mesh.colors.append(rgb[2])
            mesh.colors.append(255)
    for r in range(rings):
        for s in range(sides):
            var i0 = base + r * sides + s
            var i1 = base + r * sides + (s + 1) % sides
            mesh.indices.append(i0)
            mesh.indices.append(i0 + sides)
            mesh.indices.append(i1)
            mesh.indices.append(i1)
            mesh.indices.append(i0 + sides)
            mesh.indices.append(i1 + sides)


def _dry_mesh() -> NativeMesh:
    """A tube humanoid in a TRELLIS-like frame (about 0.9 units tall, centred on the origin)."""
    var world = _dry_skeleton()
    var bones = _dry_bones()
    var names = mia_joint_names()
    var mesh = NativeMesh()
    var k = Float32(0.5)
    for bone in bones:
        var a = world[bone[0]]
        var b = world[bone[1]]
        var trunk = names[bone[0]].startswith("Spine") or names[bone[0]] == "Hips"
        var r = Float32(0.13) if trunk else Float32(0.05)
        var col = (UInt8(60), UInt8(110), UInt8(70)) if trunk else (UInt8(150), UInt8(120), UInt8(90))
        _dry_tube(mesh, (a - Vec3(0, 0.95, 0)) * k, (b - Vec3(0, 0.95, 0)) * k, r * k, col)
    return mesh^


def _dry_texture(mut model: NativeModel):
    """Planar UVs and a 64x64 checker tinted by the vertex colours' mean."""
    ref mesh = model.meshes[0]
    var n = mesh.vertex_count()
    var lo = Vec3(Float32(1e30), Float32(1e30), Float32(1e30))
    var hi = Vec3(Float32(-1e30), Float32(-1e30), Float32(-1e30))
    for i in range(n):
        lo = Vec3(min(lo.x, mesh.positions[3 * i]), min(lo.y, mesh.positions[3 * i + 1]), min(lo.z, mesh.positions[3 * i + 2]))
        hi = Vec3(max(hi.x, mesh.positions[3 * i]), max(hi.y, mesh.positions[3 * i + 1]), max(hi.z, mesh.positions[3 * i + 2]))
    mesh.texcoords = List[Float32](capacity=2 * n)
    for i in range(n):
        mesh.texcoords.append((mesh.positions[3 * i] - lo.x) / max(Float32(1e-6), hi.x - lo.x))
        mesh.texcoords.append(1 - (mesh.positions[3 * i + 1] - lo.y) / max(Float32(1e-6), hi.y - lo.y))
    var tex = NativeTexture()
    tex.width = 64
    tex.height = 64
    tex.pixels = List[UInt32](capacity=64 * 64)
    for y in range(64):
        for x in range(64):
            var on = ((x // 8) + (y // 8)) % 2 == 0
            tex.pixels.append(UInt32(0xFFC8A070) if on else UInt32(0xFF5A7A50))
    mesh.texture = len(model.textures)
    mesh.colors = List[UInt8]()
    model.textures.append(tex^)


def _seg_dist(p: Vec3, a: Vec3, b: Vec3) -> Tuple[Float32, Float32]:
    var ab = b - a
    var t = max(Float32(0), min(Float32(1), (p - a).dot(ab) / max(Float32(1e-12), ab.dot(ab))))
    return ((p - (a + ab * t)).length(), t)


def _dry_rig(src: NativeModel, scale: Float32, offset: Vec3) -> NativeModel:
    """`src` (one static mesh) skinned to a synthetic 52-joint `mixamorig:` T-pose skeleton
    placed like the mesh; each vertex blends the two ends of its nearest bone."""
    var names = mia_joint_names()
    var par = mia_parents()
    var raw = _dry_skeleton()
    var world = List[Vec3]()
    for p in raw:
        world.append((p - Vec3(0, 0.95, 0)) * Float32(0.5) * scale + offset)
    var bones = _dry_bones()
    var model = NativeModel()
    model.textures = src.textures.copy()
    var mesh = src.meshes[0].copy()
    var n = mesh.vertex_count()
    mesh.joints = List[UInt16](capacity=4 * n)
    mesh.weights = List[Float32](capacity=4 * n)
    for i in range(n):
        var p = Vec3(mesh.positions[3 * i], mesh.positions[3 * i + 1], mesh.positions[3 * i + 2])
        var best = 0
        var best_d = Float32(1e30)
        var best_t = Float32(0)
        for b in range(len(bones)):
            var dt = _seg_dist(p, world[bones[b][0]], world[bones[b][1]])
            if dt[0] < best_d:
                best_d = dt[0]
                best = b
                best_t = dt[1]
        var wb = max(Float32(0), min(Float32(1), (best_t - Float32(0.6)) / Float32(0.4)))
        mesh.joints.append(UInt16(bones[best][0]))
        mesh.joints.append(UInt16(bones[best][1]))
        mesh.joints.append(0)
        mesh.joints.append(0)
        mesh.weights.append(1 - wb)
        mesh.weights.append(wb)
        mesh.weights.append(0)
        mesh.weights.append(0)
    mesh.skin = 0
    model.meshes.append(mesh^)
    var mn = NativeNode()
    mn.name = "Body"
    mn.mesh = 0
    mn.mesh_indices.append(0)
    model.nodes.append(mn^)
    model.roots.append(0)
    var skin = NativeSkin()
    skin.name = MIA_SKIN_T_POSE
    for j in range(len(names)):
        var node = NativeNode()
        node.name = "mixamorig:" + names[j]
        node.translation = world[j] if par[j] < 0 else world[j] - world[par[j]]
        node.base_translation = node.translation
        model.nodes.append(node^)
        skin.joints.append(1 + j)
        for k in range(16):
            var v = Float32(1) if k % 5 == 0 else Float32(0)
            if k == 12:
                v = -world[j].x
            elif k == 13:
                v = -world[j].y
            elif k == 14:
                v = -world[j].z
            skin.inverse_bind.append(v)
    for j in range(len(names)):
        if par[j] >= 0:
            model.nodes[1 + par[j]].children.append(1 + j)
        else:
            model.roots.append(1 + j)
    model.skins.append(skin^)
    model.max_influences = 4
    return model^


# ============================================================================
# Placement, previews
# ============================================================================

def _mesh_bounds(mesh: NativeMesh) -> Tuple[Vec3, Vec3]:
    var lo = Vec3(Float32(1e30), Float32(1e30), Float32(1e30))
    var hi = Vec3(Float32(-1e30), Float32(-1e30), Float32(-1e30))
    for i in range(len(mesh.positions) // 3):
        lo = Vec3(min(lo.x, mesh.positions[3 * i]), min(lo.y, mesh.positions[3 * i + 1]), min(lo.z, mesh.positions[3 * i + 2]))
        hi = Vec3(max(hi.x, mesh.positions[3 * i]), max(hi.y, mesh.positions[3 * i + 1]), max(hi.z, mesh.positions[3 * i + 2]))
    return (lo, hi)


def _place(mut mesh: NativeMesh, scale: Float32, offset: Vec3):
    for i in range(len(mesh.positions) // 3):
        mesh.positions[3 * i] = mesh.positions[3 * i] * scale + offset.x
        mesh.positions[3 * i + 1] = mesh.positions[3 * i + 1] * scale + offset.y
        mesh.positions[3 * i + 2] = mesh.positions[3 * i + 2] * scale + offset.z
    mesh.bounds_verts = 0


def _reset_to_rest(mut model: NativeModel):
    for i in range(len(model.nodes)):
        model.nodes[i].translation = model.nodes[i].base_translation
        model.nodes[i].rotation = model.nodes[i].base_rotation
        model.nodes[i].scale = model.nodes[i].base_scale
    model.transforms_revision += 1


def _composite(src: List[UInt32], i: Int) -> UInt32:
    var p = src[i]
    if (p >> 24) == 0:
        return UInt32(0xFF202226)
    return p | UInt32(0xFF000000)


def write_contact_sheet(frames: List[List[UInt32]], size: Int, path: String) raises:
    """Frames (ARGB, `size`^2, transparent background) side by side, up to 4 per row, over a
    dark grey; one frame is written as it is."""
    var count = len(frames)
    if count == 0:
        raise Error("no frames")
    var cols = min(4, count)
    var rows = (count + cols - 1) // cols
    var sw = cols * size
    var sh = rows * size
    var sheet = List[UInt32](length=sw * sh, fill=UInt32(0xFF202226))
    for f in range(count):
        var ox = (f % cols) * size
        var oy = (f // cols) * size
        for y in range(size):
            for x in range(size):
                sheet[(oy + y) * sw + ox + x] = _composite(frames[f], y * size + x)
    if not write_png(path, sheet, sw, sh, False):
        raise Error("cannot write " + path)


def _posed_positions(mut model: NativeModel) -> List[List[Float32]]:
    """Every mesh's positions in the current pose (skinned meshes through LBS)."""
    var out = List[List[Float32]]()
    for m in range(len(model.meshes)):
        var n = model.meshes[m].vertex_count()
        if model.meshes[m].skin >= 0 and len(model.meshes[m].weights) == 4 * n and n > 0:
            var sk = skin_mesh(model, m, SKIN_LBS)
            var p = List[Float32](capacity=3 * n)
            for v in range(n):
                p.append(sk[8 * v])
                p.append(sk[8 * v + 1])
                p.append(sk[8 * v + 2])
            out.append(p^)
        else:
            out.append(model.meshes[m].positions.copy())
    return out^


def render_character_preview(
    mut model: NativeModel, animation: Int, frames: Int, size: Int, yaw_deg: Float32, path: String
) raises:
    """A contact sheet of `model`: `frames` turntable views (animation < 0) or `frames` evenly
    spaced clip frames, all with one camera framing every frame."""
    if frames <= 0:
        return
    var poses = List[List[List[Float32]]]()
    var yaws = List[Float32]()
    var animated = animation >= 0 and animation < len(model.animations)
    for f in range(frames):
        if animated:
            var d = model.animations[animation].duration
            model.sample_clip(animation, d * Float32(f) / Float32(max(1, frames)))
            yaws.append(yaw_deg)
            poses.append(_posed_positions(model))
        else:
            yaws.append(yaw_deg + Float32(360) * Float32(f) / Float32(frames))
            if f == 0:  # static: one pose, turned
                _reset_to_rest(model)
                poses.append(_posed_positions(model))
    # The camera follows each frame's x / z centre (a walk with root motion stays in frame) and
    # keeps one height and one radius, so the frames compare.
    var centres = List[Vec3]()
    var radius = Float32(0)
    var y_lo = Float32(1e30)
    var y_hi = Float32(-1e30)
    for pose in poses:
        var lo = Vec3(Float32(1e30), Float32(1e30), Float32(1e30))
        var hi = Vec3(Float32(-1e30), Float32(-1e30), Float32(-1e30))
        for p in pose:
            for i in range(len(p) // 3):
                lo = Vec3(min(lo.x, p[3 * i]), min(lo.y, p[3 * i + 1]), min(lo.z, p[3 * i + 2]))
                hi = Vec3(max(hi.x, p[3 * i]), max(hi.y, p[3 * i + 1]), max(hi.z, p[3 * i + 2]))
        if lo.x > hi.x:
            raise Error("nothing to preview")
        centres.append((lo + hi) * Float32(0.5))
        radius = max(radius, (hi - lo).length() * Float32(0.5))
        y_lo = min(y_lo, lo.y)
        y_hi = max(y_hi, hi.y)
    radius = max(radius, (y_hi - y_lo) * Float32(0.5))
    var saved = List[List[Float32]]()
    for m in range(len(model.meshes)):
        saved.append(model.meshes[m].positions.copy())
    var images = List[List[UInt32]]()
    try:
        for f in range(frames):
            ref pose = poses[min(f, len(poses) - 1)]
            for m in range(len(model.meshes)):
                model.meshes[m].positions = pose[m].copy()
            var c = centres[min(f, len(centres) - 1)]
            var img = render_model_rgba(model, size, yaws[f], Float32(8), Float32(0.92), Vec3(c.x, (y_lo + y_hi) * Float32(0.5), c.z), radius)
            images.append(img.pixels.copy())
    finally:
        for m in range(len(model.meshes)):
            model.meshes[m].positions = saved[m].copy()
        _reset_to_rest(model)
    write_contact_sheet(images, size, path)


# ============================================================================
# The pipeline
# ============================================================================

def _seconds_since(t0: Int) -> Float64:
    return Float64(Int(perf_counter_ns()) - t0) / 1e9


struct GenCharacterRun(Movable):
    """Runs a request one stage at a time. After `run_next()`, `last_glb` holds the encoded GLB
    of the stage that just ran (for `result.stage_glb[stage]`), `model` the placed model, and the
    stage preview sheet is on disk."""
    var req: GenCharacterRequest
    var plan: List[Int]
    var cursor: Int
    var mesh_trellis: NativeMesh          # TRELLIS-frame mesh with Gaussian vertex colours
    var field: Optional[GaussianColorField]
    var model: NativeModel
    var scale: Float32
    var offset: Vec3
    var last_glb: List[UInt8]
    var result: GenCharacterResult

    def __init__(out self, req: GenCharacterRequest) raises:
        gen_character_validate(req)
        self.req = req.copy()
        self.plan = gen_character_plan(req)
        self.cursor = 0
        self.mesh_trellis = NativeMesh()
        self.field = None
        self.model = NativeModel()
        self.scale = 1
        self.offset = Vec3()
        self.last_glb = List[UInt8]()
        self.result = GenCharacterResult()
        _ = make_dirs(req.out_dir)

    def done(self) -> Bool:
        return self.cursor >= len(self.plan)

    def next_stage(self) -> Int:
        return self.plan[self.cursor] if self.cursor < len(self.plan) else -1

    def is_last(self) -> Bool:
        return self.cursor == len(self.plan)

    def run_next(mut self) raises -> Int:
        """Runs the next stage; returns its id (-1 when every stage has run)."""
        if self.done():
            return -1
        var stage = self.plan[self.cursor]
        var t0 = Int(perf_counter_ns())
        var animation = -1
        if stage == GEN_STAGE_MESH:
            self._mesh()
        elif stage == GEN_STAGE_TEXTURE:
            self._texture()
        elif stage == GEN_STAGE_RIG:
            self._rig()
        else:
            animation = self._clip()
        _reset_to_rest(self.model)
        self.last_glb = encode_native_glb(self.model)
        if len(self.last_glb) == 0:
            raise Error(gen_stage_name(stage) + ": GLB encode failed")
        self.result.stage_glb[stage] = gen_character_stage_path(self.req, stage)
        if self.req.preview_frames > 0:
            var pp = gen_character_stage_preview_path(self.req, stage)
            render_character_preview(
                self.model, animation, self.req.preview_frames, self.req.preview_size, self.req.preview_yaw, pp
            )
            self.result.stage_preview[stage] = pp
        self.result.stage_seconds[stage] = _seconds_since(t0)
        self.result.seconds += self.result.stage_seconds[stage]
        self.cursor += 1
        if self.done():
            self.result.final_glb = gen_character_final_path(self.req)
            if self.req.preview_frames > 0:
                self.result.preview = gen_character_preview_path(self.req)
        if self.req.verbose:
            print("[gen_character]", gen_stage_name(stage), self.result.stage_seconds[stage], "s", self.result.stage_note[stage])
        return stage

    def _mesh(mut self) raises:
        if self.req.dry_run:
            self.mesh_trellis = _dry_mesh()
            self.result.stage_note[GEN_STAGE_MESH] = "placeholder tube humanoid"
        else:
            var latent = trellis_text_latent(
                self.req.prompt, self.req.trellis_dir, UInt32(self.req.seed), self.req.steps, self.req.verbose,
                self.req.fast_attention,
            )
            var mesh = trellis_mesh(trellis_latent_surface(latent, self.req.trellis_dir, self.req.verbose), self.req.faces)
            self.field = GaussianColorField(trellis_latent_gaussians(latent, self.req.trellis_dir, self.req.verbose))
            gaussian_vertex_colors(mesh, self.field.value())
            self.mesh_trellis = mesh^
        if self.mesh_trellis.vertex_count() == 0:
            raise Error("mesh: the generated mesh is empty")
        var b = _mesh_bounds(self.mesh_trellis)
        var h = b[1].y - b[0].y
        if h <= 0:
            raise Error("mesh: the generated mesh is flat")
        self.scale = self.req.height_m / h
        self.offset = Vec3(
            -(b[0].x + b[1].x) * Float32(0.5) * self.scale, -b[0].y * self.scale, -(b[0].z + b[1].z) * Float32(0.5) * self.scale
        )
        var placed = self.mesh_trellis.copy()
        _place(placed, self.scale, self.offset)
        self.model = trellis_model(placed^, self.req.name)
        self.result.stage_note[GEN_STAGE_MESH] = String(self.mesh_trellis.vertex_count()) + " vertices, " + String(
            len(self.mesh_trellis.indices) // 3
        ) + " faces"

    def _texture(mut self) raises:
        var model: NativeModel
        if self.req.dry_run:
            model = trellis_model(self.mesh_trellis.copy(), self.req.name)
            _dry_texture(model)
            self.result.stage_note[GEN_STAGE_TEXTURE] = "placeholder checker"
        elif self.req.ultratex:
            var coloured = trellis_model(self.mesh_trellis.copy(), self.req.name)
            var reference = render_model_rgba(coloured, 1024)
            coloured.meshes[0].colors = List[UInt8]()
            model = ultratex_texture(
                coloured^, reference, self.req.ultratex_root, self.req.view_size, self.req.ultratex_steps,
                UInt32(self.req.seed), self.req.use_gpu, self.req.verbose, self.field,
            )
            self.result.stage_note[GEN_STAGE_TEXTURE] = "UltraTex base colour + metallic-roughness"
        else:
            if not self.field:
                raise Error("texture: no Gaussian field (the mesh stage did not run)")
            model = bake_gaussian_texture(self.mesh_trellis, self.field.value(), self.req.texture_size)
            self.result.stage_note[GEN_STAGE_TEXTURE] = "Gaussian bake " + String(self.req.texture_size) + "^2"
        if len(model.meshes) == 0:
            raise Error("texture: no mesh")
        for m in range(len(model.meshes)):
            _place(model.meshes[m], self.scale, self.offset)
        if len(model.nodes) > 0:
            model.nodes[0].name = self.req.name
        self.model = model^
        self.field = None  # the field is only needed in the TRELLIS frame

    def _rig(mut self) raises:
        if self.req.dry_run:
            self.model = _dry_rig(self.model, self.scale, self.offset)
            self.result.stage_note[GEN_STAGE_RIG] = "placeholder skeleton, nearest-bone weights"
            return
        var mia = MakeItAnimatable.load(self.req.mia_dir, self.req.use_gpu)
        var rigged = rig_native_model(mia, self.model, rest=True, seed=UInt64(max(0, self.req.seed)))
        if len(rigged.skins) == 0:
            raise Error("rig: Make-It-Animatable returned no skin")
        self.model = rigged^
        self.result.stage_note[GEN_STAGE_RIG] = String(len(self.model.skins[0].joints)) + " joints"

    def _clip(mut self) raises -> Int:
        var clip = load_bvh(self.req.clip_bvh)
        var out = retarget_clip_with(clip, self.model, RetargetClipOptions(self.req.clip_name))
        var anim = out.anim.copy()
        if self.req.in_place:
            for c in range(len(anim.channels)):
                if anim.channels[c].path != 0:
                    continue
                var nv = len(anim.channels[c].values) // 3
                if nv == 0:
                    continue
                var x0 = anim.channels[c].values[0]
                var z0 = anim.channels[c].values[2]
                for k in range(nv):
                    anim.channels[c].values[3 * k] = x0
                    anim.channels[c].values[3 * k + 2] = z0
        var slot = -1
        for a in range(len(self.model.animations)):
            if self.model.animations[a].name == self.req.clip_name:
                slot = a
        var duration = anim.duration
        if slot >= 0:
            self.model.animations[slot] = anim^
        else:
            self.model.animations.append(anim^)
            slot = len(self.model.animations) - 1
        self.result.stage_note[GEN_STAGE_CLIP] = (
            "'" + self.req.clip_name + "' " + String(Float64(duration)) + " s, skate " + String(Float64(out.report.skate))
            + " m/s, penetration " + String(Float64(out.report.penetration_max)) + " m"
        )
        return slot


def gen_character_result_json(req: GenCharacterRequest, result: GenCharacterResult) -> String:
    """`{"stages":[{"stage","glb","preview","seconds","note"}...],"glb","preview","seconds"}` (no
    JSON escaping beyond quotes and backslashes: paths and notes are plain)."""
    var plan = gen_character_plan(req)
    var s = String('{"stages":[')
    for i in range(len(plan)):
        var st = plan[i]
        if i > 0:
            s += ","
        s += '{"stage":"' + gen_stage_name(st) + '","glb":' + _q(result.stage_glb[st]) + ',"preview":' + _q(result.stage_preview[st])
        s += ',"seconds":' + String(result.stage_seconds[st]) + ',"note":' + _q(result.stage_note[st]) + "}"
    s += '],"glb":' + _q(result.final_glb) + ',"preview":' + _q(result.preview) + ',"seconds":' + String(result.seconds) + "}"
    return s


def _q(s: String) -> String:
    var out = String('"')
    for i in range(s.byte_length()):
        var c = s.as_bytes()[i]
        if c == 34 or c == 92:
            out += "\\"
        if c < 32:
            out += " "
            continue
        out += String(s[byte = i : i + 1])
    return out + '"'


def generate_character(req: GenCharacterRequest) raises -> GenCharacterResult:
    """Runs every stage of `req`, writing each stage GLB, the final `<name>.glb` and the preview
    sheets. Raises on bad arguments or the first failing stage (earlier files stay on disk)."""
    var run = GenCharacterRun(req)
    while not run.done():
        var stage = run.run_next()
        if not write_bytes(run.result.stage_glb[stage], run.last_glb):
            raise Error("cannot write " + run.result.stage_glb[stage])
        if run.done():
            if run.result.final_glb != run.result.stage_glb[stage]:
                if not write_bytes(run.result.final_glb, run.last_glb):
                    raise Error("cannot write " + run.result.final_glb)
            if run.result.preview.byte_length() > 0:
                _copy_file(run.result.stage_preview[stage], run.result.preview)
    return run.result.copy()


def _copy_file(src: String, dst: String) raises:
    var data = read_bytes(src)
    if len(data) == 0 or not write_bytes(dst, data):
        raise Error("cannot copy " + src + " to " + dst)
