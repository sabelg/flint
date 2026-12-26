"""Sequence native generative workers and pass their saved outputs to later shots."""
from std.collections import Dict
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_text, json_quote
from flint.devtools.mcp_transport import sanitize_output_path
from flint.platform.os import (
    read_bytes,
    make_dirs,
    write_file_durable,
    file_size,
)
from flint.studio.creative_render import creative_worker, save_creative_text
from flint.studio.model_inspector import model_inspector_json


def _resolve(
    d: JsonDocument, node: Int, outputs: Dict[String, String]
) raises -> String:
    var kind = d.nodes[node].kind
    if kind == 3:
        var value = d.text(node)
        if value.startswith("@"):
            var alias = String(value[byte=1:])
            if alias not in outputs:
                raise Error("Unknown earlier step: " + value)
            return json_quote(outputs[alias])
    elif kind == 4 or kind == 5:
        var parts = List[String]()
        for i in range(len(d.nodes[node].children)):
            var child = _resolve(d, d.nodes[node].children[i], outputs)
            if kind == 5:
                var updated_child = json_quote(d.nodes[node].keys[i]) + ":" + child
                child = updated_child^
            parts.append(child^)
        return (
            ("{" if kind == 5 else "[")
            + String(",").join(parts)
            + ("}" if kind == 5 else "]")
        )
    return json_text(d, node)


def run_production(
    request: JsonDocument, node: Int, dir: String, project: String
) raises -> String:
    var path = sanitize_output_path(
        project, request.text(request.object_get(node, "recipe"))
    )
    var bytes = read_bytes(path)
    var doc = parse_json(bytes)
    var steps = doc.object_get(doc.root, "steps")
    if not doc.valid or doc.array_size(steps) < 1 or doc.array_size(steps) > 32:
        raise Error("Production recipe must contain 1..32 steps")
    if not write_file_durable(dir + "/recipe.json", bytes):
        raise Error("Could not save production recipe")
    var outputs = Dict[String, String]()
    var result = String("")
    for i in range(doc.array_size(steps)):
        var step = doc.at(steps, i)
        var tag = doc.text(doc.object_get(step, "id"))
        if not tag or tag in outputs:
            raise Error("Each step needs a unique id")
        for ch in tag.as_bytes():
            var c = Int(ch)
            if not ((97 <= c and c <= 122) or (48 <= c and c <= 57) or c == 45):
                raise Error(
                    "Use lowercase letters, digits and hyphens in step ids"
                )
        var key = doc.text(doc.object_get(step, "workflow"))
        var opts = doc.object_get(step, "options")
        if opts < 0 or doc.nodes[opts].kind != 5:
            raise Error("Provide options for step " + tag)
        var resolved = _resolve(doc, opts, outputs)
        var config = model_inspector_json(resolved)
        var folder = dir + "/" + tag
        if not make_dirs(folder):
            raise Error("Could not create step directory")
        save_creative_text(
            folder + "/request.json",
            '{"workflow":' + json_quote(key) + ',"options":' + resolved + "}",
        )
        try:
            var file = creative_worker(
                key, config, config.root, folder, project
            )
            save_creative_text(
                folder + "/step.json",
                '{"state":"complete","artifact":' + json_quote(file) + "}",
            )
            outputs[tag] = (
                String(folder[byte = project.byte_length() + 1 :]) + "/" + file
            )
            result = tag + "/" + file
            if file_size(folder + "/preview.png") > 0:
                var cover = read_bytes(folder + "/preview.png")
                if not write_file_durable(dir + "/preview.png", cover):
                    raise Error("Could not save production thumbnail")
        except error:
            save_creative_text(
                folder + "/step.json",
                '{"state":"failed","error":' + json_quote(String(error)) + "}",
            )
            raise Error(tag + ": " + String(error))
    return result
