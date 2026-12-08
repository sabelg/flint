"""Native image-sequence worker for the render-sequence CLI."""
from std.sys import argv
from flint.assets.json import JsonDocument, parse_json
from flint.core.math import Vec3
from flint.platform.os import read_bytes
from flint.scene.transform_hierarchy import LocalTransform
from flint.sketch import Stage3D
from flint.sketch.stage_camera import compute_world_matrix
from flint.studio.timeline_panel import TimelinePanelState


def vector(doc: JsonDocument, arr: Int) -> Vec3:
    return Vec3(
        Float32(doc.number(doc.at(arr, 0))),
        Float32(doc.number(doc.at(arr, 1))),
        Float32(doc.number(doc.at(arr, 2))),
    )


def main() raises:
    var args = argv()
    if len(args) != 2:
        raise Error("Expected the resolved render job")
    var job = parse_json(read_bytes(args[1]))
    var root = job.root
    var seq = TimelinePanelState()
    var data = read_bytes(job.text(job.object_get(root, "sequence")))
    if not seq.load_flseq_json(String(unsafe_from_utf8=data)):
        raise Error("Could not read Director sequence")
    var stage = Stage3D("Director render", width=job.integer(job.object_get(root, "width")),
        height=job.integer(job.object_get(root, "height")), headless=True,
        mood=job.text(job.object_get(root, "mood")))
    var model = stage.load_model(job.text(job.object_get(root, "scene")))
    if model < 0:
        raise Error("Failed to open scene model")
    var bindings = job.object_get(root, "bindings")
    var animated = Dict[Int, Int]()
    for i in range(job.array_size(bindings)):
        var binding = job.at(bindings, i)
        var name = job.text(job.object_get(binding, "node"))
        var handle = stage.model_node(model, name)
        if handle < 0:
            raise Error("Unknown animated node: " + name)
        animated[job.integer(job.object_get(binding, "target"))] = handle
    var contact = job.object_get(root, "contact_probe")
    var anchor_handles = List[Int]()
    var anchor_points = List[Vec3]()
    if contact >= 0:
        for key in ["a", "b"]:
            var anchor = job.object_get(contact, key)
            var name = job.text(job.object_get(anchor, "node"))
            var handle = stage.model_node(model, name)
            if handle < 0:
                raise Error("Unknown contact node: " + name)
            anchor_handles.append(handle)
            anchor_points.append(vector(job, job.object_get(anchor, "point")))
    var edits = job.object_get(root, "placements")
    for i in range(job.array_size(edits)):
        var edit = job.at(edits, i)
        var name = job.text(job.object_get(edit, "node"))
        var handle = stage.model_node(model, name)
        if handle < 0:
            raise Error("Unknown placement: " + name)
        stage.set_pos(handle, vector(job, job.object_get(edit, "translation")))
    var light = job.object_get(root, "sun")
    if light >= 0:
        stage.sun(Float32(job.number(job.at(light, 0))), Float32(job.number(job.at(light, 1))),
            color=Vec3(1.0, .93, .81), intensity=Float32(job.number(job.at(light, 2))))
    var env = job.text(job.object_get(root, "environment"))
    if env.byte_length() and not stage.set_environment_map(env):
        raise Error("Could not load environment map")
    var exposure = job.object_get(root, "exposure")
    if exposure >= 0:
        stage.set_exposure(Float32(job.number(exposure)))
    var folder = job.text(job.object_get(root, "frames"))
    var frames = job.object_get(root, "indices")
    var fps = job.integer(job.object_get(root, "fps"))
    for i in range(job.array_size(frames)):
        var frame = job.integer(job.at(frames, i))
        var t = Float32(frame)/Float32(fps)
        var pose = seq.evaluate_at(t)
        if not pose.has_camera:
            raise Error("The sequence needs an active camera track")
        for j in range(len(pose.entity_ids)):
            var handle = animated[pose.entity_ids[j]]
            var local = stage.app.world.get_ptr_mut[LocalTransform](stage.entity_of(handle))
            if not local:
                raise Error("Animated node has no local transform")
            ref transform = local.value()[unsafe_offset=0]
            transform.translation = pose.entity_positions[j]
            transform.rotation = pose.entity_rotations[j]
            transform.scale = pose.entity_scales[j]
        if contact >= 0:
            # Read the same authored hierarchy immediately after the Director pose.
            var a = compute_world_matrix(stage.app.world, stage.entity_of(anchor_handles[0])).transform_point(anchor_points[0])
            var b = compute_world_matrix(stage.app.world, stage.entity_of(anchor_handles[1])).transform_point(anchor_points[1])
            print("FLINT_CONTACT", frame, a.x, a.y, a.z, b.x, b.y, b.z)
            continue
        stage.set_camera(pose.cam_eye, pose.cam_target, fov_deg=pose.cam_fov_deg)
        if not stage._capture_at(folder + "/" + String(frame) + ".png", 1/Float32(fps), t):
            raise Error("Capture failed at frame " + String(frame))
