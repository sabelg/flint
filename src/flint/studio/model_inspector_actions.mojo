"""Dispatch one Inspector action through the live Studio model transaction and proof cache."""

from flint.assets.json_write import json_quote, json_text
from flint.studio.model_inspector import model_inspector_json
from flint.studio.model_source import StudioModelSource
from flint.studio.studio_app import FlintStudioState
from flint.studio.studio_mcp_handlers import McpServerV2


@no_inline
def dispatch_model_inspector(mut server: McpServerV2, mut studio: FlintStudioState):
    if not studio.model_inspector.request:
        return
    var mode = studio.model_inspector.request.copy()
    studio.model_inspector.request = ""
    var slot = studio.slot_for_editor_id(studio.model_inspector.target)
    if not studio.is_alive_id(slot) or slot != studio.selected_entity_id or studio.selected_count() != 1:
        studio.model_inspector.invalidate()
        studio.model_inspector.status = "Select this model placement again."
        return
    try:
        var args = '{"target_editor_id":' + String(studio.model_inspector.target)
        if mode != "read":
            ref panel = studio.model_inspector
            if panel.choice < 0 or panel.choice >= len(panel.fields):
                raise Error("Choose an editable field")
            ref field = panel.fields[panel.choice]
            var raw = "[" + panel.value + "]" if field.vector else panel.value.copy()
            var parsed = model_inspector_json(raw)
            if not parsed.valid:
                raise Error("Enter numeric values for " + field.label)
            args += ',"kind":' + json_quote(field.kind) + ',"key":' + json_quote(field.key) + ',"field":' + json_quote(field.field) + ',"value":' + json_text(parsed, parsed.root) + ',"expected_revision":' + json_quote(panel.revision)
            if mode == "preview_patch":
                args += ',"proof":"finish"'
            elif mode == "apply_patch":
                args += ',"preview_token":' + json_quote(panel.token) + ',"preview_revision":' + json_quote(panel.proposed)
            else:
                raise Error("Unknown model Inspector action")
        var input = model_inspector_json(args + "}")
        var result = server._tool_model_source(mode, input, input.root, studio, True)
        var doc = model_inspector_json(result[1])
        if result[0] or not doc.valid:
            raise Error(doc.text(doc.object_get(doc.root, "error"), "Could not complete model edit"))
        if mode == "read":
            var root = studio.model_root(slot)
            ref saved = studio.app.world.get_ptr[StudioModelSource](studio.resolve_entity(root)).value()[]
            studio.model_inspector.load_fields(doc, saved.source, saved.resolution)
        elif mode == "preview_patch":
            studio.model_inspector.load_review(doc, server.workspace_root)
            ref field = studio.model_inspector.fields[studio.model_inspector.choice]
            studio.model_inspector.status = field.value + " -> " + studio.model_inspector.value
        else:
            studio.model_inspector.invalidate()
            studio.model_inspector.request = "read"
            studio.push_toast("Applied model edit", 0, 2.0)
    except error:
        studio.model_inspector.invalidate()
        studio.model_inspector.status = String(error)
