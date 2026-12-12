"""Selection, controls and review images for revision-checked model Inspector edits."""

from flint.assets.image import decode_png
from flint.assets.json import JsonDocument, parse_json
from flint.platform.os import read_bytes
from flint.procedural.model_edit import read_model_declaration
from flint.procedural.model_assembly import _tokens
from flint.ui.context import UiContext


def model_inspector_json(text: String) -> JsonDocument:
    var bytes = List[UInt8]()
    for b in text.as_bytes():
        bytes.append(b)
    return parse_json(bytes)


@fieldwise_init
struct ModelInspectorField(Copyable, Movable):
    var label: String
    var kind: String
    var key: String
    var field: String
    var value: String
    var scope: String
    var vector: Bool


comptime THUMB_W = 56
comptime THUMB_H = 39


def _thumbnail(path: String) raises -> List[UInt32]:
    var img = decode_png(read_bytes(path), 2048)
    if not img.valid:
        raise Error("Could not load model review image")
    var result = List[UInt32]()
    for y in range(THUMB_H):
        for x in range(THUMB_W):
            # Area filtering preserves subpixel details such as the orrery's screw heads.
            var x0 = x * img.width // THUMB_W
            var x1 = max(x0 + 1, (x + 1) * img.width // THUMB_W)
            var y0 = y * img.height // THUMB_H
            var y1 = max(y0 + 1, (y + 1) * img.height // THUMB_H)
            var red = 0
            var green = 0
            var blue = 0
            for py in range(y0, y1):
                for px in range(x0, x1):
                    var color = img.pixels[py * img.width + px]
                    red += Int((color >> 16) & 255)
                    green += Int((color >> 8) & 255)
                    blue += Int(color & 255)
            var count = (x1 - x0) * (y1 - y0)
            result.append(UInt32(0xFF000000) | (UInt32(red // count) << 16) | (UInt32(green // count) << 8) | UInt32(blue // count))
    return result^


struct ModelInspectorState(Movable):
    var target: UInt64
    var request: String
    var revision: String
    var token: String
    var proposed: String
    var picked: String
    var pattern: String
    var fields: List[ModelInspectorField]
    var choice: Int
    var value: String
    var status: String
    var proof_files: String
    var before: List[UInt32]
    var after: List[UInt32]

    def __init__(out self):
        self.target = 0
        self.request = ""
        self.revision = ""
        self.token = ""
        self.proposed = ""
        self.picked = ""
        self.pattern = ""
        self.fields = List[ModelInspectorField]()
        self.choice = 0
        self.value = ""
        self.status = ""
        self.proof_files = ""
        self.before = List[UInt32]()
        self.after = List[UInt32]()

    def open(mut self, target: UInt64):
        self = Self()
        self.target = target
        self.request = "read"

    def invalidate(mut self):
        self.token = ""
        self.proposed = ""
        self.proof_files = ""
        self.before.clear()
        self.after.clear()
        self.status = ""

    def choose(mut self, index: Int):
        self.choice = index
        self.value = self.fields[index].value.copy()
        self.invalidate()

    def load_fields(mut self, doc: JsonDocument, source: String, resolution: Int) raises:
        var previous_field = self.fields[self.choice].field.copy() if self.fields else String("")
        self.fields.clear()
        self.revision = doc.text(doc.object_get(doc.root, "revision"))
        self.picked = doc.text(doc.object_get(doc.root, "key"))
        self.pattern = doc.text(doc.object_get(doc.root, "pattern"))
        var w = _tokens(doc.text(doc.object_get(doc.root, "declaration")))
        if len(w) < 3:
            raise Error("Could not resolve picked placement")
        var kind = String("placement")
        var owner = self.picked.copy()
        var scope = "Placement " + owner
        if self.pattern:
            kind = "pattern"
            owner = self.pattern.copy()
            scope = "Pattern " + owner + " (" + w[3] + " instances)"
            self.fields.append(ModelInspectorField("Instance count", kind, owner, "count", w[3], scope, False))
            if w[0] == "radial":
                self.fields.append(ModelInspectorField("Radius (m)", kind, owner, "radius_m", w[4], scope, False))
            else:
                self.fields.append(ModelInspectorField("Spacing X, Y, Z (m)", kind, owner, "step_m", w[4] + ", " + w[5] + ", " + w[6], scope, True))
        for option in range(2):
            var token = "at" if option == 0 else "rotate"
            var value = String("0, 0, 0")
            var i = 7 if w[0] == "linear" else (5 if w[0] == "radial" else 3)
            while i < len(w):
                if w[i] == token:
                    value = w[i + 1] + ", " + w[i + 2] + ", " + w[i + 3]
                    break
                i += 2 if w[i] == "parent" else 4
            self.fields.append(ModelInspectorField("Position X, Y, Z (m)" if option == 0 else "Rotation X, Y, Z (deg)", kind, owner, "position_m" if option == 0 else "rotation_deg", value, scope, True))
        var part = read_model_declaration(source, "part", w[2], 0)
        var material = String("")
        var detail = String(resolution)
        var i = 2
        while i < len(part.words):
            if part.words[i] == "material":
                material = part.words[i + 1].copy()
            elif part.words[i] == "resolution":
                detail = part.words[i + 1].copy()
            i += 4 if part.words[i] == "pivot" else (3 if part.words[i].startswith("uv_") else 2)
        var uses = part.placed_instances
        self.fields.append(ModelInspectorField("Part resolution", "part", w[2], "resolution", detail, "Part " + w[2] + " (" + String(uses) + " instances)", False))
        if material:
            var mat = read_model_declaration(source, "material", material, 0)
            var parts = mat.dependent_count
            scope = "Material " + material + " (" + String(parts) + " shared parts)"
            self.fields.append(ModelInspectorField("Roughness (0-1)", "material", material, "roughness", mat.words[6], scope, False))
            self.fields.append(ModelInspectorField("Metallic (0-1)", "material", material, "metallic", mat.words[5], scope, False))
        var index = 0
        for j in range(len(self.fields)):
            if self.fields[j].field == previous_field:
                index = j
                break
        self.choose(index)

    def load_review(mut self, doc: JsonDocument, workspace: String) raises:
        var proof = doc.object_get(doc.root, "proof")
        var before_path = workspace + "/" + doc.text(doc.object_get(proof, "before"))
        var after_path = workspace + "/" + doc.text(doc.object_get(proof, "after"))
        self.before = _thumbnail(before_path)
        self.after = _thumbnail(after_path)
        self.proof_files = before_path + "\n" + after_path
        self.proposed = doc.text(doc.object_get(doc.root, "revision"))
        self.token = doc.text(doc.object_get(doc.root, "preview_token"))

    def draw_thumbnails(self, mut ui: UiContext, width: Float32):
        if len(self.before) != THUMB_W * THUMB_H or len(self.after) != THUMB_W * THUMB_H:
            return
        ui.label("Before / After")
        var scale = min(Float32(2), (width - 4) / (2 * THUMB_W))
        var rect = ui._alloc_item_rect(ui.widget_id("model_inspector_proof"), width, THUMB_H * scale)
        # CPU and Vulkan Studio both display proof pixels, including in a headless capture.
        for side in range(2):
            ref pixels = self.before if side == 0 else self.after
            for y in range(THUMB_H):
                var x = 0
                while x < THUMB_W:
                    var end = x + 1
                    while end < THUMB_W and pixels[y * THUMB_W + end] == pixels[y * THUMB_W + x]:
                        end += 1
                    ui.draw_list.add_rect(rect.x + Float32(side) * (THUMB_W * scale + 4) + Float32(x) * scale, rect.y + Float32(y) * scale, Float32(end - x) * scale, scale, pixels[y * THUMB_W + x])
                    x = end

    def draw(mut self, mut ui: UiContext, target: UInt64, width: Float32):
        if target != self.target:
            if ui.button("model_inspector_open", "Edit this part", width, 24):
                self.open(target)
            return
        ui.label("Picked instance: " + self.picked)
        if self.pattern:
            ui.label("Owning pattern: " + self.pattern)
        if self.fields:
            var names = List[String]()
            for field in self.fields:
                names.append(field.label.copy())
            var chosen = self.choice
            if ui.combo_box("model_inspector_field", "Field", chosen, names, w=width):
                self.choose(chosen)
            ui.rich_label(self.fields[self.choice].scope, width)
            if ui.text_input("model_inspector_value", self.value, width, self.fields[self.choice].label):
                self.invalidate()
            if ui.button("model_inspector_preview", "Preview change", width, 24):
                self.invalidate()
                self.request = "preview_patch"
        if self.status:
            ui.rich_label(self.status, width)
        if self.token:
            self.draw_thumbnails(ui, width)
            if ui.button("model_inspector_paths", "Copy full-size image paths", width, 22):
                ui.set_clipboard(self.proof_files)
                ui.clipboard_out = self.proof_files.copy()
                ui.clipboard_out_dirty = True
            if ui.button("model_inspector_apply", "Apply reviewed change", width, 24):
                self.request = "apply_patch"
        if ui.button("model_inspector_reload", "Read current values", width, 22):
            self.open(target)
        if ui.button("model_inspector_close", "Close part editor", width, 22):
            self = Self()
