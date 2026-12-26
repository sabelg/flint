"""Dispatch the Creative Studio panel and monitor the native media worker."""
from flint.assets.json_write import json_text
from flint.assets.json import parse_json
from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.platform.os import read_bytes
from flint.studio.creative_jobs import _receipt, _live_args
from flint.studio.model_inspector import model_inspector_json
from flint.studio.studio_app import FlintStudioState
from flint.studio.studio_mcp_handlers import McpServerV2


def tick_creative(
    mut server: McpServerV2,
    mut studio: FlintStudioState,
    mut assets: AssetServer,
    mut pool: JobPool,
):
    ref panel = studio.creative
    if not panel.visible and not panel.active_id:
        return
    var root = server.workspace_root
    if panel.last_root != root:
        panel.refresh(root)
    try:
        if panel.active_id:
            _ = panel.process.read_available()
            _ = panel.process.take_inbox()
            if panel.request == "cancel":
                panel.process.stop()
                panel.process.force_reap()
                var dir = root + "/creative/runs/" + panel.active_id
                var old = parse_json(read_bytes(dir + "/run.json"))
                if old.text(old.object_get(old.root, "state")) == "running":
                    _receipt(
                        dir,
                        "cancelled",
                        old.text(old.object_get(old.root, "title")),
                        "Cancelled in Studio",
                    )
                panel.request = ""
            if panel.process.poll_exit():
                var dir = root + "/creative/runs/" + panel.active_id
                var old = parse_json(read_bytes(dir + "/run.json"))
                if old.text(old.object_get(old.root, "state")) == "running":
                    _receipt(
                        dir,
                        "failed",
                        old.text(old.object_get(old.root, "title")),
                        "Worker exited without a result",
                    )
                panel.inspect(root, panel.active_id.copy())
                panel.active_id = ""
                panel.refresh(root)
        if panel.request == "reuse":
            panel.request = ""
            var doc = parse_json(
                read_bytes(
                    root
                    + "/creative/runs/"
                    + panel.reviewed_id
                    + "/request.json"
                )
            )
            for i in range(len(panel.lanes)):
                if panel.lanes[i].key == doc.text(
                    doc.object_get(doc.root, "workflow")
                ):
                    panel.choice = i
                    panel.options = json_text(
                        doc, doc.object_get(doc.root, "options")
                    )
                    panel.prompt = ""
                    panel.title = doc.text(doc.object_get(doc.root, "title"))
                    break
        if panel.request == "place":
            panel.request = ""
            _ = studio.place_creative_result()
        if panel.request == "run" and not panel.active_id:
            panel.request = ""
            var lane = panel.lanes[panel.choice].copy()
            var options = panel.options.copy()
            if panel.prompt and '"prompt"' in lane.options:
                var doc = model_inspector_json(options)
                if not doc.valid or doc.nodes[doc.root].kind != 5:
                    raise Error("Workflow options must be a JSON object")
                options = _live_args(doc, "prompt", panel.prompt)
            var id = server.submit_creative(
                studio, assets, pool, lane, panel.title.copy(), options, True
            )
            panel.refresh(root)
            panel.inspect(root, id)
    except error:
        panel.request = ""
        panel.status = String(error)
