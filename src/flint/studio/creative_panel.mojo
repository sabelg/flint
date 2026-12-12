"""The native Creative Studio composer and project-local run library."""
from flint.devtools.acp_client import PipeProcess
from std.math import min, max
from flint.assets.json import parse_json
from flint.platform.os import read_bytes, list_directory, file_size
from flint.studio.model_inspector import _thumbnail, THUMB_W, THUMB_H
from flint.ui.context import UiContext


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
    var lanes: List[CreativeWorkflow]
    var process: PipeProcess
    var active_id: String
    var last_root: String

    def __init__(out self):
        self.visible = False
        self.choice = 1
        self.lanes = creative_workflows()
        self.options = self.lanes[self.choice].options.copy()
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
        self.process = PipeProcess()
        self.active_id = ""
        self.last_root = ""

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
        if file_size(dir + "/preview.png") > 0:
            try:
                self.preview = _thumbnail(dir + "/preview.png")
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
            self.prompt = ""
        _ = ui.text_input("creative_title", self.title, width, "Run name")
        if '"prompt"' in self.lanes[self.choice].options:
            _ = ui.text_input(
                "creative_prompt",
                self.prompt,
                width,
                "Prompt (overrides options)",
            )
        _ = ui.text_input(
            "creative_options", self.options, width, "Workflow options (JSON)"
        )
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
        if len(self.preview) == THUMB_W * THUMB_H:
            var scale = min(Float32(3), width / Float32(THUMB_W))
            var r = ui._alloc_item_rect(
                ui.widget_id("creative_preview"),
                width,
                Float32(THUMB_H) * scale,
            )
            for y in range(THUMB_H):
                for x in range(THUMB_W):
                    ui.draw_list.add_rect(
                        r.x + Float32(x) * scale,
                        r.y + Float32(y) * scale,
                        scale,
                        scale,
                        self.preview[y * THUMB_W + x],
                    )
