"""Native image-sequence & zero-ffmpeg H.264/AVC MP4 worker for the render-sequence CLI."""
from std.collections import Dict, List
from std.sys import argv
from flint.assets.image import encode_png
from flint.assets.json import JsonDocument, parse_json
from flint.core.math import Vec3
from flint.platform.os import read_bytes, write_bytes
from flint.scene.transform_hierarchy import LocalTransform
from flint.sketch import Stage3D
from flint.sketch.stage_camera import compute_world_matrix
from flint.sketch.stage_capture import execute_capture_subframes_pixels
from flint.studio.mp4_muxer import Mp4StreamWriter
from flint.studio.timeline_panel import TimelinePanelState


def vector(doc: JsonDocument, arr: Int) -> Vec3:
    return Vec3(
        Float32(doc.number(doc.at(arr, 0))),
        Float32(doc.number(doc.at(arr, 1))),
        Float32(doc.number(doc.at(arr, 2))),
    )


def main() raises:
    var args = argv()
    if len(args) < 2 or len(args) > 3:
        raise Error("Expected the resolved render job (and optional output .mp4 path)")
    var job = parse_json(read_bytes(args[1]))
    var root = job.root
    var seq = TimelinePanelState()
    var data = read_bytes(job.text(job.object_get(root, "sequence")))
    if not seq.load_flseq_json(String(unsafe_from_utf8=data)):
        raise Error("Could not read Director sequence")
    var out_w = job.integer(job.object_get(root, "width"))
    var out_h = job.integer(job.object_get(root, "height"))
    var stage = Stage3D("Director render", width=out_w, height=out_h, headless=True,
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
    var folder_node = job.object_get(root, "frames")
    var folder = job.text(folder_node) if folder_node >= 0 else String("")
    var mp4_node = job.object_get(root, "mp4_out")
    var mp4_out = args[2] if len(args) == 3 else (job.text(mp4_node) if mp4_node >= 0 else String(""))
    var qp_node = job.object_get(root, "qp")
    var qp = job.integer(qp_node) if qp_node >= 0 else 26
    var frames = job.object_get(root, "indices")
    var fps = job.integer(job.object_get(root, "fps"))
    var total_idx = job.array_size(frames)
    var mp4_writer = Mp4StreamWriter(
        mp4_out,
        out_w,
        out_h,
        fps=max(1, fps),
        keyframe_interval=min(30, max(1, fps)),
        audio_sample_rate=0,
        chunk_frames=15,
        qp=qp,
        faststart=True,
    )
    var streaming_mp4 = mp4_out.byte_length() > 0 and contact < 0 and total_idx > 0
    if streaming_mp4:
        if not mp4_writer.open():
            raise Error("Pure-Mojo H.264/AVC Mp4StreamWriter.open failed: " + mp4_out)
    var mp4_frames_pushed = 0

    for i in range(total_idx):
        var frame = job.integer(job.at(frames, i))
        var t = Float32(frame) / Float32(fps)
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
        if streaming_mp4:
            if not stage.app.started:
                stage.app.startup()
            stage.time_sec = t
            var cap = execute_capture_subframes_pixels(stage.app, Float32(1.0) / Float32(fps))
            if not cap[0] or len(cap[1]) == 0:
                raise Error("Capture failed at frame " + String(frame))
            if folder.byte_length() > 0:
                var png = encode_png(cap[1], cap[2], cap[3])
                if len(png) == 0 or not write_bytes(folder + "/" + String(frame) + ".png", png):
                    raise Error("PNG write failed at frame " + String(frame))
            if not mp4_writer.push_video_frame(cap[1]):
                raise Error("Pure-Mojo H.264/AVC frame encode failed at frame " + String(frame))
            mp4_frames_pushed += 1
        else:
            if not stage._capture_at(folder + "/" + String(frame) + ".png", 1 / Float32(fps), t):
                raise Error("Capture failed at frame " + String(frame))

    if streaming_mp4 and mp4_frames_pushed > 0:
        var res = mp4_writer.finish()
        if not res[0]:
            raise Error("Pure-Mojo H.264/AVC MP4 finish failed: " + mp4_out)
        print("FLINT_MP4_OK", mp4_out, res[1], mp4_frames_pushed)
