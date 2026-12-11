"""Persistence and replay for native creative project jobs."""
from std.ffi import external_call
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote, json_text
from flint.devtools.mcp_transport import sanitize_output_path
from flint.platform.os import make_dirs, read_bytes, unix_time_sec, last_errno
from flint.studio.creative_production import run_production
from flint.studio.creative_render import save_creative_text, creative_worker


def _receipt(
    dir: String,
    state: String,
    title: String,
    detail: String,
    result: String = "{}",
) raises:
    save_creative_text(
        dir + "/run.json",
        '{"state":'
        + json_quote(state)
        + ',"title":'
        + json_quote(title)
        + ',"detail":'
        + json_quote(detail)
        + ',"result":'
        + result
        + "}",
    )


def _reserve(root: String) raises -> String:
    var parent = sanitize_output_path(root, "creative/runs")
    if not make_dirs(parent):
        raise Error("Cannot create project library")
    var stamp = (
        String(unix_time_sec())
        + "-"
        + String(Int(external_call["getpid", Int32]()))
    )
    for i in range(10000):
        var id = stamp + "-" + String(i)
        var path = parent + "/" + id
        if (
            external_call["mkdirat", Int32](
                Int32(-100), path.as_c_string_span(), Int32(493)
            )
            == 0
        ):
            return id
        if last_errno() != 17:
            raise Error("Cannot reserve a run directory")
    raise Error("Unable to reserve a unique run")


def run_creative_worker(project: String, id: String) -> Int:
    if not id or id == "." or id == ".." or "/" in id:
        return 2
    var dir = project + "/creative/runs/" + id
    var request = parse_json(read_bytes(dir + "/request.json"))
    var title = request.text(request.object_get(request.root, "title"))
    try:
        if not request.valid:
            raise Error("Invalid worker request")
        var key = request.text(request.object_get(request.root, "workflow"))
        var opts = request.object_get(request.root, "options")
        var result = run_production(
            request, opts, dir, project
        ) if key == "production" else creative_worker(
            key, request, opts, dir, project
        )
        _receipt(
            dir,
            "complete",
            title,
            result,
            '{"artifact":' + json_quote(result) + "}",
        )
        return 0
    except error:
        try:
            _receipt(dir, "failed", title, String(error))
        except:
            pass
        return 1


def _live_args(doc: JsonDocument, extra_key: String, value: String) -> String:
    var args = String("{")
    for i in range(len(doc.nodes[doc.root].keys)):
        ref key = doc.nodes[doc.root].keys[i]
        if key != extra_key:
            args += (
                json_quote(key)
                + ":"
                + json_text(doc, doc.nodes[doc.root].children[i])
                + ","
            )
    if extra_key:
        args += json_quote(extra_key) + ":" + json_quote(value)
    elif args.endswith(","):
        var clean = String(args[byte = 0 : args.byte_length() - 1])
        args = clean^
    return args + "}"
