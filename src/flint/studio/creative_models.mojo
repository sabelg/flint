"""Run separately installed Mojo model workers on a project input and collect their outputs."""
from flint.studio.creative_mesh import prepare_generated_mesh_uvs
from flint.assets.json import JsonDocument
from flint.platform.os import (
    env_value,
    real_path,
    parent_directory,
    file_size,
    read_bytes,
    write_file_durable,
    run_process_redirected,
)


def model_root() -> String:
    var configured = env_value("FLINT_CREATIVE_MODELS")
    return configured if configured else env_value("HOME") + "/flint-models"


def _reference(project: String, path: String) raises -> String:
    var file = real_path(project + "/" + path)
    var base = real_path(project)
    if (
        not path
        or not file[0]
        or not base[0]
        or not file[1].startswith(base[1] + "/")
        or file_size(file[1]) <= 0
    ):
        raise Error("Select an existing image inside this project")
    return file[1]


def _range(
    d: JsonDocument,
    node: Int,
    field: String,
    default_val: Int,
    low: Int,
    high: Int,
) raises -> String:
    var pos = d.object_get(node, field)
    if pos < 0:
        return String(default_val)
    var n = d.integer(pos, low - 1)
    if n < low or n > high or Float64(n) != d.number(pos):
        raise Error("Invalid " + field)
    return String(n)


def generate_with_flint_model(
    key: String, doc: JsonDocument, node: Int, project: String, dir: String
) raises -> String:
    var root = model_root()
    var args = List[String]()
    var prompt = doc.text(doc.object_get(node, "prompt"))
    var image = doc.text(doc.object_get(node, "image"))
    var result: String
    var preview = String("")
    var weights = String("")
    if key == "text-image":
        var exe = env_value("FLINT_CREATIVE_IMAGE_WORKER")
        if not exe:
            exe = (
                parent_directory(real_path("/proc/self/exe")[1])
                + "/flint-creative-image"
            )
        args.append(exe)
        weights = root + "/Qwen3-8B-hf"
        args.append(root.copy())
        args.append(prompt.copy())
        result = "preview.png"
        args.append(dir + "/" + result)
        args.append(_range(doc, node, "size", 512, 256, 2048))
        args.append(_range(doc, node, "steps", 20, 1, 80))
        args.append(_range(doc, node, "seed", 42, 0, 2147483647))
    elif key == "text-video":
        var exe = env_value("FLINT_CREATIVE_VIDEO_WORKER")
        if not exe:
            exe = (
                parent_directory(real_path("/proc/self/exe")[1])
                + "/flint-creative-video"
            )
        args.append(exe)
        weights = root + "/ltx-video"
        args.append(weights.copy())
        if not prompt:
            raise Error("Enter a video prompt")
        args.append(prompt.copy())
        args.append(dir.copy())
        args.append(_range(doc, node, "width", 192, 64, 768))
        args.append(_range(doc, node, "height", 128, 64, 768))
        args.append(_range(doc, node, "frames", 17, 9, 121))
        args.append(_range(doc, node, "seed", 42, 0, 2147483647))
        var guide = doc.text(doc.object_get(node, "motion_guide"))
        if doc.object_get(node, "fps") >= 0:
            args.append("--fps")
            args.append(_range(doc, node, "fps", 12, 1, 60))
        var variant_node = doc.object_get(node, "model_variant")
        var dev = False
        if variant_node >= 0:
            var variant = doc.text(variant_node)
            if variant != "distilled" and variant != "dev":
                raise Error("model_variant must be distilled or dev")
            dev = variant == "dev"
            if dev:
                if doc.object_get(node, "motion_guide") >= 0:
                    raise Error("The dev sampler requires a prompt-only run")
                args.append("--dev")
        var cfg_node = doc.object_get(node, "guidance_scale")
        var cfg = Float64(3) if dev else Float64(1)
        if cfg_node >= 0:
            cfg = doc.number(cfg_node, 0)
            if not (cfg >= 1 and cfg <= 8):
                raise Error("guidance_scale must be in 1..8")
            args.append("--cfg")
            args.append(String(cfg))
        var negative = doc.text(doc.object_get(node, "negative_prompt"))
        if negative:
            if cfg == 1:
                raise Error("negative_prompt requires guidance_scale above one")
            args.append("--negative")
            args.append(negative.copy())
        if doc.object_get(node, "motion_guide") >= 0:
            if not guide:
                raise Error("motion_guide requires a project-relative PNG path")
            args.append("--guide")
            args.append(_reference(project, guide))
            args.append(_range(doc, node, "guide_steps", 2, 1, 7))
        elif doc.object_get(node, "guide_steps") >= 0:
            raise Error("guide_steps requires a motion_guide PNG")
        result = "movie.mp4"
    elif key == "text-layout":
        args.append(root + "/_build/llm/creative_layout")
        weights = root + "/Qwen3-8B-hf"
        args.append(weights.copy())
        args.append(prompt.copy())
        args.append(dir.copy())
        args.append(_range(doc, node, "seed", 42, 0, 2147483647))
        result = "layout.glb"
    elif key == "trained-material":
        args.append(root + "/_build/images/materials")
        weights = root + "/diffusion"
        args.append(weights.copy())
        args.append(dir.copy())
        args.append(prompt.copy())
        args.append("--model")
        var model = doc.text(doc.object_get(node, "model"), "stablematerials")
        if model != "stablematerials" and model != "matfuse":
            raise Error("Choose stablematerials or matfuse")
        args.append(model.copy())
        args.append("--name")
        args.append("material")
        args.append("--steps")
        args.append(
            _range(
                doc,
                node,
                "steps",
                4 if model == "stablematerials" else 20,
                1,
                80,
            )
        )
        if image:
            args.append("--image")
            args.append(_reference(project, image))
        result = "material.glb"
        preview = "material_basecolor.png"
    elif key == "speech":
        args.append(root + "/_build/audio/ex_kokoro")
        weights = env_value("FLINT_KOKORO_DIR")
        if not weights:
            weights = root + "/kokoro"
        args.append(weights.copy())
        args.append(prompt.copy())
        result = "voice.wav"
        args.append(dir + "/" + result)
    elif key == "music":
        args.append(root + "/_build/audio/ex_magenta_rt")
        weights = env_value("FLINT_MAGENTA_RT_DIR")
        if not weights:
            weights = root + "/magenta_rt"
        args.append(weights.copy())
        result = "music.wav"
        args.append(dir + "/" + result)
        args.append("--prompt")
        args.append(prompt.copy())
        args.append("--seconds")
        args.append(_range(doc, node, "seconds", 4, 1, 60))
    elif key == "image-mesh":
        args.append(root + "/_build/rigging3d/triposg")
        weights = root + "/triposg/model"
        args.append(weights.copy())
        args.append(_reference(project, image))
        result = "model.glb"
        args.append(dir + "/" + result)
        args.append("--steps")
        args.append(_range(doc, node, "steps", 12, 1, 80))
        args.append("--res")
        args.append(_range(doc, node, "resolution", 128, 32, 256))
        var opening = doc.text(doc.object_get(node, "opening_z"))
        if opening:
            args.append("--opening-z")
            args.append(opening.copy())
        args.append("--preview")
        args.append(dir + "/preview.png")
    elif key == "upscale":
        args.append(root + "/_build/images/upscale")
        args.append(_reference(project, image))
        result = "preview.png"
        args.append(dir + "/" + result)
        args.append("--filter")
        args.append("scale2x")
    else:
        raise Error("Unknown Flint model worker")
    if key != "image-mesh" and key != "upscale" and not prompt and not image:
        raise Error("Enter a prompt or choose a reference")
    if weights and not real_path(weights)[0]:
        raise Error("Model weights unavailable: " + weights)
    if file_size(args[0]) <= 0:
        raise Error("Install the Flint model worker: " + args[0])
    if key == "music" or key == "trained-material" or key == "image-mesh":
        args.append("--seed")
        args.append(_range(doc, node, "seed", 42, 0, 2147483647))
    var rc = run_process_redirected(
        args, cwd=project, log_path=dir + "/model.log"
    )
    if rc != 0 or file_size(dir + "/" + result) <= 0:
        raise Error("Model generation failed; inspect model.log")
    if key == "image-mesh":
        prepare_generated_mesh_uvs(dir + "/" + result)
    if preview:
        var bytes = read_bytes(dir + "/" + preview)
        if not bytes or not write_file_durable(dir + "/preview.png", bytes):
            raise Error("Missing generated material preview")
    return result
