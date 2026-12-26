"""The native Creative Studio composer and project-local run library."""
from flint.devtools.acp_client import PipeProcess
from std.math import min, max, round
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote
from flint.platform.os import read_bytes, list_directory, file_size
from flint.studio.model_inspector import _thumbnail, THUMB_W, THUMB_H
from flint.ui.context import UiContext
from flint.ui.draw_list import UI_FLAG_BORDER


comptime CREATIVE_OPT_BOOL: Int = 1
comptime CREATIVE_OPT_NUM: Int = 2
comptime CREATIVE_OPT_STR: Int = 3
comptime CREATIVE_OPT_RAW: Int = 4


@fieldwise_init
struct CreativeOptionField(Copyable, Movable):
    """Typed workflow parameter parsed from `CreativeWorkflow.options` JSON."""
    var key: String
    var kind: Int
    var str_val: String
    var num_val: Float32
    var bool_val: Bool
    var is_int: Bool
    var min_val: Float32
    var max_val: Float32
    var raw_json: String


def _creative_num_bounds(key: String, cur: Float32) -> Tuple[Float32, Float32]:
    if key == "size" or key == "width" or key == "height" or key == "resolution":
        return (Float32(64.0), Float32(2048.0))
    if key == "steps":
        return (Float32(1.0), Float32(64.0))
    if key == "frames":
        return (Float32(1.0), Float32(240.0))
    if key == "fps":
        return (Float32(5.0), Float32(60.0))
    if key == "bpm":
        return (Float32(40.0), Float32(240.0))
    if key == "seed":
        return (Float32(0.0), Float32(99999.0))
    if key == "sun_elevation":
        return (Float32(-10.0), Float32(90.0))
    if key == "sun_azimuth":
        return (Float32(0.0), Float32(360.0))
    if key == "turbidity":
        return (Float32(1.0), Float32(10.0))
    if key == "duration" or key == "seconds":
        return (Float32(1.0), Float32(60.0))
    if key == "grid_size":
        return (Float32(4.0), Float32(64.0))
    if key == "wfc_nx" or key == "wfc_nz":
        return (Float32(1.0), Float32(16.0))
    if key == "entity_id" or key == "view" or key == "candidate":
        return (Float32(0.0), Float32(1024.0))
    var hi = max(Float32(100.0), cur * Float32(4.0))
    var lo = min(Float32(0.0), cur * Float32(2.0))
    return (lo, hi)


def _creative_serialize_json_node(doc: JsonDocument, node: Int) -> String:
    if node < 0 or node >= len(doc.nodes):
        return "null"
    var k = doc.nodes[node].kind
    if k == 0:
        return "null"
    if k == 1:
        return "true" if doc.nodes[node].boolean else "false"
    if k == 2:
        var nt = doc.nodes[node].text
        return nt if nt.byte_length() > 0 else String(doc.nodes[node].number)
    if k == 3:
        return json_quote(doc.nodes[node].text)
    if k == 4:
        var s = String("[")
        for i in range(len(doc.nodes[node].children)):
            if i > 0:
                s += ","
            s += _creative_serialize_json_node(doc, doc.nodes[node].children[i])
        return s + "]"
    if k == 5:
        var s = String("{")
        for i in range(len(doc.nodes[node].keys)):
            if i > 0:
                s += ","
            s += json_quote(doc.nodes[node].keys[i]) + ":" + _creative_serialize_json_node(doc, doc.nodes[node].children[i])
        return s + "}"
    return "null"


def _creative_fmt_f32(v: Float32, is_int: Bool) -> String:
    if is_int:
        return String(Int(round(Float64(v))))
    var scaled = Int(round(Float64(v) * 100.0))
    var neg = scaled < 0
    var a = -scaled if neg else scaled
    var frac = a % 100
    var fs = ("0" + String(frac)) if frac < 10 else String(frac)
    return ("-" if neg else "") + String(a // 100) + "." + fs


def parse_creative_options(options_json: String) -> List[CreativeOptionField]:
    """Parses a workflow options JSON object into typed UI field descriptors."""
    var out = List[CreativeOptionField]()
    var raw = List[UInt8](capacity=options_json.byte_length())
    for b in options_json.as_bytes():
        raw.append(b)
    var doc = parse_json(raw)
    if not doc.valid or doc.root < 0 or doc.root >= len(doc.nodes) or doc.nodes[doc.root].kind != 5:
        return out^
    var n_keys = len(doc.nodes[doc.root].keys)
    for i in range(n_keys):
        var k = doc.nodes[doc.root].keys[i]
        var ch = doc.nodes[doc.root].children[i]
        if ch < 0 or ch >= len(doc.nodes):
            continue
        var ck = doc.nodes[ch].kind
        if ck == 1:
            out.append(CreativeOptionField(k, CREATIVE_OPT_BOOL, "", Float32(0.0), doc.nodes[ch].boolean, False, Float32(0.0), Float32(1.0), ""))
        elif ck == 2:
            var fv = Float32(doc.nodes[ch].number)
            var is_i = doc.nodes[ch].text.find(".").or_else(-1) < 0 and doc.nodes[ch].text.find("e").or_else(-1) < 0 and doc.nodes[ch].text.find("E").or_else(-1) < 0
            var bnd = _creative_num_bounds(k, fv)
            out.append(CreativeOptionField(k, CREATIVE_OPT_NUM, "", fv, False, is_i, bnd[0], bnd[1], ""))
        elif ck == 3:
            out.append(CreativeOptionField(k, CREATIVE_OPT_STR, doc.nodes[ch].text, Float32(0.0), False, False, Float32(0.0), Float32(1.0), ""))
        else:
            out.append(CreativeOptionField(k, CREATIVE_OPT_RAW, "", Float32(0.0), False, False, Float32(0.0), Float32(1.0), _creative_serialize_json_node(doc, ch)))
    return out^


def serialize_creative_options(fields: List[CreativeOptionField]) -> String:
    """Serializes typed `CreativeOptionField` entries back into deterministic workflow options JSON."""
    var s = String("{")
    for i in range(len(fields)):
        if i > 0:
            s += ","
        ref f = fields[i]
        s += json_quote(f.key) + ":"
        if f.kind == CREATIVE_OPT_BOOL:
            s += "true" if f.bool_val else "false"
        elif f.kind == CREATIVE_OPT_NUM:
            s += _creative_fmt_f32(f.num_val, f.is_int)
        elif f.kind == CREATIVE_OPT_STR:
            s += json_quote(f.str_val)
        else:
            s += f.raw_json if f.raw_json.byte_length() > 0 else "null"
    s += "}"
    return s^


@fieldwise_init
struct CreativeWorkflow(Copyable, Movable):
    var key: String
    var title: String
    var tool: String
    var options: String


def creative_workflows() -> List[CreativeWorkflow]:
    var lanes = List[CreativeWorkflow]()
    lanes.append(
        CreativeWorkflow(
            "text-image",
            "Generate image (FLUX.2)",
            "",
            '{"prompt":"studio photograph of a blue ceramic cup","size":512,"steps":20,"seed":42}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "image",
            "Viewport still",
            "render.capture_viewport",
            '{"width":640,"height":360}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "multiview",
            "Camera contact sheet",
            "render.capture_multiview",
            "{}",
        )
    )
    lanes.append(
        CreativeWorkflow(
            "turntable",
            "Camera orbit video",
            "render.capture_turntable_gif",
            '{"frames":16,"fps":12,"width":256,"height":192}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "video",
            "Motion graphics video",
            "",
            '{"preset":"signal_lab_explainer","frames":36,"fps":24,"bpm":120}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "mesh",
            "Generate 3D mesh",
            "procedural.generate_asset",
            '{"preset":"arch_bay","seed":1,"spawn_in_scene":true}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "material",
            "Bake PBR material",
            "",
            '{"preset":"patinated_verdigris_bronze","size":128}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "surface",
            "Create scene material",
            "material.create_procedural",
            '{"preset":"marble","name":"Marble"}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "assign",
            "Apply scene material",
            "material.assign",
            '{"entity_id":1,"material_path":"assets/surface.flmat"}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "audio", "Generate beat soundtrack", "", '{"duration":4,"bpm":120}'
        )
    )
    lanes.append(
        CreativeWorkflow(
            "pattern",
            "Audition Cycles pattern",
            "audio.eval_cycles_pattern",
            '{"code":"d1 $ s \\"bd sn\\"","bpm":120}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "environment",
            "Generate HDR panorama",
            "",
            '{"sun_elevation":28,"sun_azimuth":45,"turbidity":2}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "sky",
            "Light the scene",
            "render.set_atmosphere",
            '{"sun_elevation":28,"sun_azimuth":45}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "text-layout",
            "Scene brief to greybox",
            "",
            '{"prompt":"An outdoor stage with a platform, two speaker towers and a bench for the audience","seed":42}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "blockout",
            "Build world layout",
            "world.build_recipe",
            '{"seed":42,"grid_size":16,"wfc_nx":3,"wfc_nz":3,"spawn":true}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "film",
            "Edit a shot sequence",
            "",
            '{"fps":24,"shots":[{"preset":"signal_lab_explainer","frames":16},{"preset":"beat_kinetic_card","frames":24}]}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "scene-film",
            "Render authored camera sequence",
            "director.render_sequence",
            '{"job":"film/job.json"}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "import",
            "Import an asset",
            "asset.import",
            '{"path":"assets/model.glb"}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "trained-material",
            "Prompt or photo to PBR",
            "",
            '{"model":"stablematerials","prompt":"blue glazed ceramic","steps":4,"seed":42}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "image-mesh",
            "Photo to 3D (TripoSG)",
            "",
            '{"image":"reference.png","steps":12,"resolution":128,"seed":42}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "speech",
            "Text to speech (Kokoro)",
            "",
            '{"prompt":"Welcome to Flint Studio."}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "music",
            "Text to music (Magenta)",
            "",
            '{"prompt":"gentle piano","seconds":4,"seed":42}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "upscale",
            "Upscale image (Scale2x)",
            "",
            '{"image":"reference.png"}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "review",
            "Compare saved materials",
            "",
            '{"manifest":"comparison/review.json","view":0,"candidate":0}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "model",
            "Generate with a local model",
            "",
            '{"workflow":"image","prompt":""}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "production",
            "Run a production recipe",
            "",
            '{"recipe":"production.json"}',
        )
    )
    lanes.append(
        CreativeWorkflow(
            "text-video",
            "Text to video (LTX)",
            "",
            '{"prompt":"A blue ceramic cup rolling across a table","width":192,"height":128,"frames":17,"seed":42}',
        )
    )
    return lanes^


def workflow_group(key: String) -> Int:
    if key in ["text-image", "image", "multiview", "upscale"]:
        return 0
    if key in [
        "image-mesh",
        "mesh",
        "blockout",
        "text-layout",
        "environment",
        "sky",
        "import",
    ]:
        return 1
    if key in ["material", "trained-material", "review", "surface", "assign"]:
        return 2
    if key in ["audio", "pattern", "speech", "music"]:
        return 3
    if key in ["film", "scene-film", "turntable", "video", "text-video"]:
        return 4
    return 5


struct CreativePanel(Movable):
    var visible: Bool
    var choice: Int
    var options: String
    var typed_options: List[CreativeOptionField]
    var _parsed_options_src: String
    var title: String
    var prompt: String
    var request: String
    var artifact: String
    var reviewed_id: String
    var status: String
    var runs: List[String]
    var run_titles: List[String]
    var history_filter: String
    var selected: Int
    var step: Int
    var step_ids: List[String]
    var preview: List[UInt32]
    var preview_tex_slot: Int
    var preview_tex_dirty: Bool
    var lanes: List[CreativeWorkflow]
    var process: PipeProcess
    var active_id: String
    var last_root: String

    def __init__(out self):
        self.visible = False
        self.choice = 1
        self.lanes = creative_workflows()
        self.options = self.lanes[self.choice].options.copy()
        self.typed_options = parse_creative_options(self.options)
        self._parsed_options_src = self.options.copy()
        self.title = ""
        self.prompt = ""
        self.request = ""
        self.artifact = ""
        self.reviewed_id = ""
        self.status = ""
        self.runs = List[String]()
        self.run_titles = List[String]()
        self.history_filter = ""
        self.selected = 0
        self.step = 0
        self.step_ids = List[String]()
        self.preview = List[UInt32]()
        self.preview_tex_slot = -1
        self.preview_tex_dirty = False
        self.process = PipeProcess()
        self.active_id = ""
        self.last_root = ""

    def sync_typed_options(mut self):
        """Re-parses `self.typed_options` whenever `self.options` changed externally (e.g. workflow switch or reuse)."""
        if self._parsed_options_src != self.options:
            self.typed_options = parse_creative_options(self.options)
            self._parsed_options_src = self.options.copy()

    def flush_typed_options_to_json(mut self):
        """Serializes edited `self.typed_options` back into `self.options` JSON."""
        self.options = serialize_creative_options(self.typed_options)
        self._parsed_options_src = self.options.copy()

    def bind_preview_texture_slot(mut self, tex_slot: Int):
        """Binds a GPU-uploaded `RGBA8` thumbnail bindless slot onto `CreativePanel`."""
        self.preview_tex_slot = tex_slot
        self.preview_tex_dirty = False

    def preview_rgba8_bytes(self) -> List[UInt8]:
        """Converts `self.preview` (packed ARGB `UInt32`) into tightly packed `RGBA8` bytes for GPU texture upload."""
        var n = len(self.preview)
        var out = List[UInt8](capacity=n * 4)
        for i in range(n):
            var p = self.preview[i]
            out.append(UInt8((p >> 16) & 255))
            out.append(UInt8((p >> 8) & 255))
            out.append(UInt8(p & 255))
            out.append(UInt8((p >> 24) & 255))
        return out^

    def refresh(mut self, root: String):
        self.last_root = root
        self.runs.clear()
        self.run_titles.clear()
        var entries = list_directory(root + "/creative/runs")
        for name in entries:
            if file_size(root + "/creative/runs/" + name + "/run.json") > 0:
                self.runs.append(name.copy())
                var saved = parse_json(
                    read_bytes(root + "/creative/runs/" + name + "/run.json")
                )
                self.run_titles.append(
                    saved.text(saved.object_get(saved.root, "title"), name)
                )
        self.selected = max(0, len(self.runs) - 1)

    def inspect(mut self, root: String, id: String):
        var dir = root + "/creative/runs/" + id
        var doc = parse_json(read_bytes(dir + "/run.json"))
        self.preview.clear()
        self.artifact = ""
        self.reviewed_id = id
        self.step = 0
        self.step_ids.clear()
        for i in range(len(self.runs)):
            if self.runs[i] == id:
                self.selected = i
        if not doc.valid:
            self.status = "Could not read run"
            return
        self.status = (
            doc.text(doc.object_get(doc.root, "state"))
            + "  "
            + doc.text(doc.object_get(doc.root, "title"))
            + "  "
            + doc.text(doc.object_get(doc.root, "detail"))
        )
        if doc.text(doc.object_get(doc.root, "state")) == "complete":
            self.artifact = doc.text(doc.object_get(doc.root, "detail"))
            if file_size(dir + "/material.flmat") > 0:
                self.artifact = "material.flmat"
        var recipe = parse_json(read_bytes(dir + "/recipe.json"))
        if recipe.valid:
            var steps = recipe.object_get(recipe.root, "steps")
            for i in range(recipe.array_size(steps)):
                var name = recipe.text(
                    recipe.object_get(recipe.at(steps, i), "id")
                )
                if (
                    name
                    and "/" not in name
                    and name != "."
                    and name != ".."
                    and file_size(dir + "/" + name + "/step.json") > 0
                ):
                    self.step_ids.append(name.copy())
            if self.step_ids:
                self.step = len(self.step_ids) - 1
                self.inspect_step()
                return
        self.load_preview(dir)

    def load_preview(mut self, dir: String):
        self.preview.clear()
        self.preview_tex_dirty = False
        if file_size(dir + "/preview.png") > 0:
            try:
                self.preview = _thumbnail(dir + "/preview.png")
                if len(self.preview) == THUMB_W * THUMB_H:
                    self.preview_tex_dirty = True
            except:
                self.status += " (preview unavailable)"

    def inspect_step(mut self):
        var name = self.step_ids[self.step].copy()
        var dir = (
            self.last_root + "/creative/runs/" + self.reviewed_id + "/" + name
        )
        var doc = parse_json(read_bytes(dir + "/step.json"))
        self.artifact = ""
        if doc.text(doc.object_get(doc.root, "state")) == "complete":
            var file = doc.text(doc.object_get(doc.root, "artifact"))
            self.artifact = (
                name
                + "/"
                + (
                    "material.flmat" if file_size(dir + "/material.flmat")
                    > 0 else file
                )
            )
            self.status = name + "  " + file
        else:
            self.status = (
                name + "  " + doc.text(doc.object_get(doc.root, "error"))
            )
        self.load_preview(dir)

    def draw(mut self, mut ui: UiContext, width: Float32):
        var groups: List[String] = [
            "Images",
            "3D and worlds",
            "Materials",
            "Audio",
            "Film",
            "Production",
        ]
        var group = workflow_group(self.lanes[self.choice].key)
        var switched = ui.combo_box(
            "creative_group", "Create", group, groups, w=width
        )
        var labels = List[String]()
        var indices = List[Int]()
        var selected = 0
        for i in range(len(self.lanes)):
            if workflow_group(self.lanes[i].key) == group:
                if self.choice == i:
                    selected = len(indices)
                labels.append(self.lanes[i].title.copy())
                indices.append(i)
        var picked = ui.combo_box(
            "creative_workflow", "Workflow", selected, labels, w=width
        )
        if switched or picked:
            self.choice = indices[selected]
            self.options = self.lanes[self.choice].options.copy()
            self.sync_typed_options()
            self.prompt = ""
        self.sync_typed_options()
        _ = ui.text_input("creative_title", self.title, width, "Run name")
        if '"prompt"' in self.lanes[self.choice].options:
            _ = ui.text_input(
                "creative_prompt",
                self.prompt,
                width,
                "Prompt (overrides options)",
            )
        var opts_changed = False
        for fi in range(len(self.typed_options)):
            var fk = self.typed_options[fi].key
            var fkind = self.typed_options[fi].kind
            if fk == "prompt" and '"prompt"' in self.lanes[self.choice].options:
                continue
            var wid_k = "creative_opt_" + self.lanes[self.choice].key + "_" + fk
            if fkind == CREATIVE_OPT_BOOL:
                var bv = self.typed_options[fi].bool_val
                if ui.checkbox(wid_k, fk, bv):
                    self.typed_options[fi].bool_val = bv
                    opts_changed = True
            elif fkind == CREATIVE_OPT_NUM:
                var nv = self.typed_options[fi].num_val
                var lo = self.typed_options[fi].min_val
                var hi = self.typed_options[fi].max_val
                if ui.slider_float_v2(wid_k, fk, nv, lo, hi, w=width):
                    self.typed_options[fi].num_val = Float32(Int(round(Float64(nv)))) if self.typed_options[fi].is_int else nv
                    opts_changed = True
            elif fkind == CREATIVE_OPT_STR:
                var sv = self.typed_options[fi].str_val
                if ui.text_input(wid_k, sv, width, fk):
                    self.typed_options[fi].str_val = sv
                    opts_changed = True
            elif fkind == CREATIVE_OPT_RAW:
                var rv = self.typed_options[fi].raw_json
                if ui.text_input(wid_k, rv, width, fk):
                    self.typed_options[fi].raw_json = rv
                    opts_changed = True
        if opts_changed:
            self.flush_typed_options_to_json()
        if self.active_id:
            if ui.button("creative_cancel", "Cancel current job", width, 24):
                self.request = "cancel"
        elif ui.button("creative_run", "Run workflow", width, 24):
            self.request = "run"
        if self.runs:
            _ = ui.text_input(
                "creative_history_filter",
                self.history_filter,
                width,
                "Find a saved run by name or ID",
            )
            var matches = List[Int]()
            var titles = List[String]()
            var item = 0
            var filter = self.history_filter.lower()
            for offset in range(len(self.runs)):
                var i = len(self.runs) - 1 - offset
                if (
                    filter in self.run_titles[i].lower()
                    or filter in self.runs[i].lower()
                ):
                    if self.selected == i:
                        item = len(matches)
                    matches.append(i)
                    titles.append(self.run_titles[i] + "  " + self.runs[i])
                    if len(matches) == 10:
                        break
            if matches:
                var changed = ui.combo_box(
                    "creative_history", "Saved runs", item, titles, w=width
                )
                if changed or ui.button(
                    "creative_open_run", "Review saved run", width, 24
                ):
                    self.inspect(
                        self.last_root.copy(), self.runs[matches[item]].copy()
                    )
        if self.step_ids:
            if ui.combo_box(
                "creative_steps",
                "Production step",
                self.step,
                self.step_ids,
                w=width,
            ):
                self.inspect_step()
        if self.reviewed_id:
            if ui.button("creative_reuse", "Reuse saved settings", width, 24):
                self.request = "reuse"
            if (
                self.artifact.endswith(".glb")
                or self.artifact.endswith(".flmat")
                or self.artifact.endswith(".wav")
            ):
                if ui.button(
                    "creative_place", "Use result in scene", width, 24
                ):
                    self.request = "place"
        if self.status:
            var status_rect = ui._alloc_item_rect(ui.widget_id("creative_status"), width, ui.theme.row_height)
            ui._draw_text(self.status, status_rect.x + 2, status_rect.y + 3, ui.theme.font_size, ui.theme.text_primary)
        if len(self.preview) == THUMB_W * THUMB_H or self.preview_tex_slot >= 0:
            var scale = min(Float32(3), width / Float32(THUMB_W))
            var img_w = Float32(THUMB_W) * scale
            var img_h = Float32(THUMB_H) * scale
            var r = ui._alloc_item_rect(
                ui.widget_id("creative_preview"),
                width,
                img_h,
            )
            if self.preview_tex_slot >= 0:
                ui.draw_list.add_image(
                    self.preview_tex_slot,
                    r.x,
                    r.y,
                    img_w,
                    img_h,
                    corner_radius=Float32(4.0),
                )
            else:
                ui.draw_list.add_rect_styled(
                    r.x,
                    r.y,
                    img_w,
                    img_h,
                    ui.studio_theme.l0_canvas,
                    ui.studio_theme.border_subtle,
                    Float32(4.0),
                    Float32(1.0),
                    Float32(1.0),
                    UI_FLAG_BORDER,
                )
                ui._draw_text(
                    "Preview ready (" + String(THUMB_W) + "x" + String(THUMB_H) + ")",
                    r.x + Float32(8.0),
                    r.y + img_h * Float32(0.5) - Float32(6.0),
                    ui.theme.font_size,
                    ui.theme.text_muted,
                )
