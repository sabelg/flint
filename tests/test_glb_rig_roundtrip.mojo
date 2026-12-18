"""The general model writer must preserve editable rigs, shape keys and their clips."""
from std.testing import assert_equal, assert_true
from flint.assets.glb_writer import append_f32_le, append_u32_le, encode_native_glb, pad4
from flint.assets.glb_native import parse_native_glb
from flint.assets.manifest import ClipEvent
from flint.assets.model import (
    INTERP_CUBICSPLINE, INTERP_STEP, NativeAnimation, NativeChannel,
    NativeMesh, NativeModel, NativeNode, NativeSkin,
)


def _split_skin_glb(over_budget: Bool = False, missing_partner: Bool = False) -> List[UInt8]:
    # The first set leaves holes in lanes 0 and 2. Two other sets drive bones
    # 1 and 5. A fifth positive weight exercises the native budget diagnostic.
    var positions: List[Float32] = [0, 0, 0, 1, 0, 0, 0, 1, 0]
    var binary = List[UInt8]()
    for x in positions:
        append_f32_le(binary, x)
    var attributes = String('"POSITION":0')
    var accessors = String('{"bufferView":0,"type":"VEC3","componentType":5126,"count":3,"min":[0,0,0],"max":[1,1,0]}')
    var views = String('{"buffer":0,"byteLength":36}')
    var sets: List[List[UInt8]] = [[0,4,2,3], [0,44,0,11], [1,0,0,0], [150,0,0,0], [5,0,0,0], [50,0,0,0]]
    if over_budget:
        sets[5][0] = 25
        sets[5][1] = 25
    for i in range(len(sets)):
        var weight = i % 2 == 1
        if not missing_partner or i != 4:
            attributes += ',"' + ("WEIGHTS_" if weight else "JOINTS_") + String(i // 2) + '":' + String(i + 1)
        accessors += ',{"bufferView":' + String(i + 1) + ',"type":"VEC4","componentType":5121,"count":3'
        accessors += ',"normalized":true}' if weight else '}'
        views += ',{"buffer":0,"byteOffset":' + String(len(binary)) + ',"byteLength":12}'
        for _ in range(3):
            binary.extend(sets[i].copy())
    var json = (
        '{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,1]}],'
        '"nodes":[{"mesh":0,"skin":0},{"children":[2,3,4,5,6]},{},{},{},{},{}],'
        '"skins":[{"joints":[1,2,3,4,5,6]}],"meshes":[{"primitives":[{"attributes":{'
        + attributes + '}}]}],"accessors":[' + accessors + '],"bufferViews":[' + views
        + '],"buffers":[{"byteLength":' + String(len(binary)) + '}]}'
    )
    var json_bytes = List[UInt8]()
    for b in json.as_bytes():
        json_bytes.append(b)
    pad4(json_bytes, 32)
    var glb = List[UInt8]()
    for field in [Int(0x46546c67), 2, 28 + len(json_bytes) + len(binary), len(json_bytes), 0x4e4f534a]:
        append_u32_le(glb, field)
    glb.extend(json_bytes^)
    append_u32_le(glb, len(binary))
    append_u32_le(glb, 0x004e4942)
    glb.extend(binary^)
    return glb^


def _test_split_skin_attributes() raises:
    var loaded = parse_native_glb(_split_skin_glb())
    assert_equal(len(loaded.meshes), 1)
    assert_equal(loaded.max_influences, 4)
    # The loader sorts all sets together before splitting primary and extra lanes.
    var joints: List[UInt16] = [1, 5, 4, 3]
    var weights: List[UInt8] = [150, 50, 44, 11]
    for k in range(12):
        assert_equal(loaded.meshes[0].joints[k], joints[k % 4])
        assert_equal(loaded.meshes[0].weights[k], Float32(weights[k % 4]) / 255)
    var roundtrip = parse_native_glb(encode_native_glb(loaded))
    assert_true(roundtrip.meshes[0].joints == loaded.meshes[0].joints)
    assert_true(roundtrip.meshes[0].weights == loaded.meshes[0].weights)
    var too_many = parse_native_glb(_split_skin_glb(over_budget=True))
    assert_equal(too_many.max_influences, 5)
    for vertex in range(3):
        assert_equal(too_many.meshes[0].joints_extra[vertex * 4], UInt16(3))
        assert_equal(too_many.meshes[0].weights_extra[vertex * 4], Float32(11) / 255)
    var incomplete = parse_native_glb(_split_skin_glb(missing_partner=True))
    assert_true(not incomplete.loaded())


def test_glb_rig_roundtrip() raises:
    _test_split_skin_attributes()
    var model = NativeModel()
    var joint = NativeNode()
    joint.name = "wrist"
    model.nodes.append(joint^)
    model.roots.append(0)
    var actor = NativeNode()
    actor.name = "hand"
    actor.mesh = 0
    actor.skin = 0
    actor.base_morph_weights = [Float32(.2), Float32(.3)]
    actor.morph_weights = actor.base_morph_weights.copy()
    model.nodes.append(actor^)
    model.roots.append(1)
    var second = model.nodes[1].copy()
    second.name = "second hand"
    second.base_morph_weights = [Float32(0), .65]
    second.morph_weights = second.base_morph_weights.copy()
    model.nodes.append(second^)
    model.roots.append(2)
    var skin = NativeSkin()
    skin.joints.append(0)
    for i in range(16):
        skin.inverse_bind.append(Float32(Int(i % 5 == 0)))
    skin.inverse_bind[12] = -.25
    model.skins.append(skin^)
    var mesh = NativeMesh()
    mesh.material_name = 'glove "leather"'
    mesh.roughness = .22
    mesh.positions = [Float32(0), 0, 0, 1, 0, 0, 0, 1, 0]
    mesh.morph_count = 2
    mesh.morph_names = ["bend", "spread"]
    mesh.morph_positions = List[Float32](length=18, fill=0)
    mesh.morph_positions[2] = .5
    mesh.morph_positions[16] = -.2
    mesh.morph_normals = List[Float32](length=18, fill=0)
    mesh.morph_normals[0] = .25
    for _ in range(3):
        for j in range(4):
            mesh.joints.append(0)
            mesh.weights.append(Float32(Int(j == 0)))
    model.meshes.append(mesh^)
    var clip = NativeAnimation()
    clip.name = "wave"
    clip.duration = 1.25
    clip.loop = False
    clip.ground_speed = .75
    clip.events.append(ClipEvent("contact", "left", 1.1))
    var weights = NativeChannel()
    weights.path = 3
    weights.node = 1
    weights.interp_mode = INTERP_CUBICSPLINE
    weights.times = [Float32(0), 1]
    weights.values = [Float32(0), 0, .2, .3, .1, 0, 0, -.2, .9, .7, 0, 0]
    clip.channels.append(weights^)
    var motion = NativeChannel()
    motion.node = 0
    motion.path = 0
    motion.times = [Float32(0), .8, 1]
    motion.values = [Float32(0), 0, 0, .7, 1, 0, .6, 0, 0]
    motion.step = True
    motion.interp_mode = INTERP_STEP
    clip.channels.append(motion^)
    model.animations.append(clip^)

    model.sample_clip(0, .8)
    var result = parse_native_glb(encode_native_glb(model))
    assert_equal(len(result.meshes), 1)
    assert_equal(result.meshes[0].material_name, model.meshes[0].material_name)
    assert_equal(result.meshes[0].roughness, Float32(.22))
    assert_equal(result.nodes[0].base_translation.x, Float32(0))
    assert_equal(result.nodes[1].skin, 0)
    assert_equal(result.nodes[1].mesh, result.nodes[2].mesh)
    assert_true(result.nodes[2].base_morph_weights == model.nodes[2].base_morph_weights)
    assert_true(result.skins[0].joints == model.skins[0].joints)
    assert_true(result.skins[0].inverse_bind == model.skins[0].inverse_bind)
    assert_true(result.meshes[0].joints == model.meshes[0].joints)
    assert_true(result.meshes[0].weights == model.meshes[0].weights)
    assert_true(result.meshes[0].morph_names == model.meshes[0].morph_names)
    assert_true(result.meshes[0].morph_positions == model.meshes[0].morph_positions)
    assert_true(result.meshes[0].morph_normals == model.meshes[0].morph_normals)
    assert_true(result.nodes[1].base_morph_weights == model.nodes[1].base_morph_weights)
    assert_equal(result.animations[0].duration, Float32(1.25))
    assert_equal(result.animations[0].name, "wave")
    assert_equal(result.animations[0].ground_speed, Float32(.75))
    assert_equal(result.animations[0].events[0].kind, "contact")
    assert_equal(result.animations[0].events[0].arg, "left")
    assert_equal(result.animations[0].events[0].time, Float32(1.1))
    assert_true(not result.animations[0].loop)
    for i in range(2):
        ref a = result.animations[0].channels[i]
        ref b = model.animations[0].channels[i]
        assert_equal(a.interp_mode, b.interp_mode)
        assert_true(a.times == b.times and a.values == b.values)
    for i in range(21):
        var time = Float32(i) / 20
        result.sample_clip(0, time)
        model.sample_clip(0, time)
        assert_equal(result.nodes[0].translation.x, model.nodes[0].translation.x)
        assert_true(result.nodes[1].morph_weights == model.nodes[1].morph_weights)

    # Procedural models without an explicit node use their global morph defaults.
    var loose = NativeModel()
    var shape = model.meshes[0].copy()
    shape.joints.clear()
    shape.weights.clear()
    loose.meshes.append(shape^)
    loose.morph_weights = [Float32(.4), .6]
    var loaded = parse_native_glb(encode_native_glb(loose))
    assert_equal(len(loaded.nodes), 1)
    assert_true(loaded.nodes[0].base_morph_weights == loose.morph_weights)
    assert_true(loaded.meshes[0].morph_names == model.meshes[0].morph_names)
    loose.meshes[0].morph_positions.clear()
    var normals_only = parse_native_glb(encode_native_glb(loose))
    assert_true(normals_only.meshes[0].morph_normals == loose.meshes[0].morph_normals)
    assert_equal(len(normals_only.meshes[0].morph_positions), 18)
    for offset in normals_only.meshes[0].morph_positions:
        assert_equal(offset, Float32(0))


def main() raises:
    test_glb_rig_roundtrip()
    print("Passed GLB skin, morph, keyframe, marker and sampled pose round trip.")
