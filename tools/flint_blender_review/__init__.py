"""Flint's offline Blender capture and material review sidebar."""

import hashlib
import json
from pathlib import Path

import bpy
import bpy.utils.previews
from bpy.props import (
    CollectionProperty,
    EnumProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy_extras.io_utils import ImportHelper
from .capture import capture

_cache = {}
_icons = None


def checked(root, run, rel):
    path = (root / rel).resolve()
    if not path.is_relative_to(root) or rel not in run["sha256"]:
        raise ValueError("File is outside the saved comparison")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != run["sha256"][rel]:
        raise ValueError(f"Comparison file has changed: {rel}")
    return path


def read_run(path):
    global _icons
    path = Path(bpy.path.abspath(str(path))).resolve()
    stamp = (str(path), path.stat().st_mtime_ns)
    if stamp not in _cache:
        run = json.loads(path.read_text())
        if (
            run.get("format") != "flint.review.v1"
            or not run.get("views")
            or not run.get("candidates")
        ):
            raise ValueError(
                "Select a Flint review.json with saved views and candidates"
            )
        root = path.parent
        for rel in run["sha256"]:
            checked(root, run, rel)
        names = [c["name"] for c in run["candidates"]]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate candidate")
        for view in run["views"]:
            if set(view["renders"]) != set(names):
                raise ValueError("Incomplete view")
        # Keep enum strings alive while Blender holds references to them.
        view_items = [(str(i), v["name"], "") for i, v in enumerate(run["views"])]
        candidate_items = [
            (str(i), c.get("label", c["name"]), "")
            for i, c in enumerate(run["candidates"])
        ]
        _cache.clear()
        if _icons is not None:
            _icons.clear()
        _cache[stamp] = root, run, view_items, candidate_items
    return _cache[stamp]


def menu_items(settings, index):
    if settings.manifest:
        try:
            return read_run(settings.manifest)[index]
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return []


class FlintSettings(bpy.types.PropertyGroup):
    manifest: StringProperty()
    view: EnumProperty(name="View", items=lambda self, ctx: menu_items(self, 2))
    candidate: EnumProperty(
        name="Candidate", items=lambda self, ctx: menu_items(self, 3)
    )
    output: StringProperty(name="Capture folder", subtype="DIR_PATH")


class FlintPreview(bpy.types.PropertyGroup):
    index: IntProperty()
    link: StringProperty()
    original: PointerProperty(type=bpy.types.Material)
    applied: PointerProperty(type=bpy.types.Material)


def remove_preview_material(material):
    if material is None or material.users or not material.get("flint_review_preview"):
        return
    images = {
        node.image
        for node in material.node_tree.nodes
        if node.type == "TEX_IMAGE" and node.image
    }
    bpy.data.materials.remove(material)
    for im in images:
        if not im.users and im.get("flint_review_image"):
            bpy.data.images.remove(im)


def build_material(original, root, run, candidate):
    """Keep the target's shader and replace its Principled color, roughness and metal inputs."""
    paths = [checked(root, run, candidate[key]) for key in ("color", "finish")]
    mat = original.copy() if original else bpy.data.materials.new("Flint candidate")
    mat.use_fake_user = False
    mat.name = "Flint " + candidate["name"]
    mat["flint_review_preview"] = True
    try:
        if not mat.node_tree:
            mat.use_nodes = True
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        shaders = [n for n in nodes if n.type == "BSDF_PRINCIPLED"]
        if len(shaders) != 1:
            raise ValueError("The target material needs one Principled BSDF shader")
        shader = shaders[0]
        for key, path in zip(("color", "finish"), paths):
            tex = nodes.new("ShaderNodeTexImage")
            tex.image = bpy.data.images.load(str(path), check_existing=False)
            tex.image["flint_review_image"] = True
            tex.image.colorspace_settings.name = (
                "sRGB" if key == "color" else "Non-Color"
            )
            tex.image.pack()
            if key == "color":
                links.new(tex.outputs["Color"], shader.inputs["Base Color"])
            else:
                split = nodes.new("ShaderNodeSeparateColor")
                links.new(tex.outputs["Color"], split.inputs["Color"])
                links.new(split.outputs["Green"], shader.inputs["Roughness"])
                links.new(split.outputs["Blue"], shader.inputs["Metallic"])
        return mat
    except Exception:
        remove_preview_material(mat)
        raise


def state_for(obj, index):
    return next((s for s in obj.flint_previews if s.index == index), None)


def preview_slot(obj, index, root, run, candidate):
    if obj is None or obj.type != "MESH" or not 0 <= index < len(obj.material_slots):
        raise ValueError("Select a mesh with a material slot")
    if not obj.is_editable or not obj.data.uv_layers.active:
        raise ValueError("Select an editable mesh with a UV map")
    slot = obj.material_slots[index]
    record = state_for(obj, index)
    if record and record.applied != slot.material:
        raise ValueError(
            "The slot changed since preview; resolve the existing preview first"
        )
    original = record.original if record else slot.material
    new = build_material(original, root, run, candidate)
    previous = slot.material if record else None
    if record is None:
        record = obj.flint_previews.add()
        record.index = index
        record.link = slot.link
        record.original = original
    slot.link = "OBJECT"
    slot.material = new
    record.applied = new
    remove_preview_material(previous)


def finish_preview(obj, index, keep):
    record = state_for(obj, index)
    if not record:
        raise ValueError("This slot has no active preview")
    slot = obj.material_slots[index]
    old = record.applied
    changed = slot.link != "OBJECT" or slot.material != old
    if not changed and not keep:
        slot.material = record.original if record.link == "OBJECT" else None
        slot.link = record.link
    pos = next(i for i, r in enumerate(obj.flint_previews) if r.index == index)
    obj.flint_previews.remove(pos)
    remove_preview_material(old)


class FLINT_OT_open(bpy.types.Operator, ImportHelper):
    bl_idname = "flint_review.open"
    bl_label = "Open comparison"
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def execute(self, ctx):
        try:
            read_run(self.filepath)
            settings = ctx.scene.flint_review
            settings.manifest = (
                bpy.path.relpath(self.filepath) if bpy.data.filepath else self.filepath
            )
            settings.view = "0"
            settings.candidate = "0"
        except (OSError, ValueError, TypeError, KeyError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


class FLINT_OT_slot(bpy.types.Operator):
    bl_idname = "flint_review.slot"
    bl_label = "Review active material slot"
    bl_options = {"UNDO"}
    action: EnumProperty(
        items=[
            ("PREVIEW", "Preview", ""),
            ("KEEP", "Keep", ""),
            ("RESTORE", "Restore", ""),
        ]
    )

    def execute(self, ctx):
        obj = ctx.active_object
        try:
            if obj is None or obj.type != "MESH":
                raise ValueError("Select the target mesh")
            i = obj.active_material_index
            if self.action == "PREVIEW":
                settings = ctx.scene.flint_review
                root, run, _, _ = read_run(settings.manifest)
                preview_slot(
                    obj, i, root, run, run["candidates"][int(settings.candidate)]
                )
            else:
                finish_preview(obj, i, self.action == "KEEP")
        except (
            OSError,
            ValueError,
            RuntimeError,
            TypeError,
            KeyError,
            IndexError,
        ) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


class FLINT_OT_capture(bpy.types.Operator):
    bl_idname = "flint_review.capture"
    bl_label = "Capture selected meshes"

    def execute(self, ctx):
        selected = ctx.selected_objects
        cameras = sorted(
            (o for o in selected if o.type == "CAMERA"), key=lambda o: o.name
        )
        if not cameras and ctx.scene.camera:
            cameras = [ctx.scene.camera]
        try:
            output = ctx.scene.flint_review.output
            if not output:
                raise ValueError("Set a new capture folder")
            capture(
                ctx,
                [o for o in selected if o.type == "MESH"],
                cameras,
                Path(bpy.path.abspath(output)).resolve(),
            )
        except (OSError, ValueError, RuntimeError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


def thumbnail(layout, root, run, rel, title):
    column = layout.column()
    column.label(text=title)
    if rel not in _icons:
        _icons.load(rel, str(checked(root, run, rel)), "IMAGE")
    column.template_icon(icon_value=_icons[rel].icon_id, scale=5)


class FLINT_PT_review(bpy.types.Panel):
    bl_label = "Flint Review"
    bl_idname = "FLINT_PT_offline_review"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Flint"

    def draw(self, ctx):
        layout = self.layout
        settings = ctx.scene.flint_review
        layout.prop(settings, "output")
        layout.operator("flint_review.capture")
        layout.separator()
        layout.operator("flint_review.open")
        obj = ctx.active_object
        record = (
            state_for(obj, obj.active_material_index)
            if obj and obj.type == "MESH"
            else None
        )
        if record:
            row = layout.row()
            row.operator("flint_review.slot", text="Restore slot").action = "RESTORE"
            row.operator("flint_review.slot", text="Keep material").action = "KEEP"
        if not settings.manifest:
            return
        try:
            root, run, _, _ = read_run(settings.manifest)
            layout.label(text=run["title"])
            layout.prop(settings, "view")
            layout.prop(settings, "candidate")
            view = run["views"][int(settings.view)]
            candidate = run["candidates"][int(settings.candidate)]
            row = layout.row()
            thumbnail(row, root, run, view["reference"], "Reference")
            thumbnail(
                row, root, run, view["renders"][candidate["name"]], "Saved render"
            )
            layout.label(text=f"{run['metric']}: {candidate['score']:.2f}")
            if obj and obj.type == "MESH" and len(obj.material_slots):
                layout.prop(obj, "active_material_index", text="Target slot")
                layout.label(
                    text=obj.name
                    + " / "
                    + obj.material_slots[obj.active_material_index].name
                )
                layout.operator(
                    "flint_review.slot", text="Preview on this slot"
                ).action = "PREVIEW"
        except (OSError, ValueError, TypeError, KeyError, IndexError) as e:
            layout.label(text=str(e), icon="ERROR")


classes = (
    FlintSettings,
    FlintPreview,
    FLINT_OT_open,
    FLINT_OT_slot,
    FLINT_OT_capture,
    FLINT_PT_review,
)


def register():
    global _icons
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.flint_review = PointerProperty(type=FlintSettings)
    bpy.types.Object.flint_previews = CollectionProperty(type=FlintPreview)
    _icons = bpy.utils.previews.new()


def unregister():
    global _icons
    del bpy.types.Object.flint_previews
    del bpy.types.Scene.flint_review
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    bpy.utils.previews.remove(_icons)
    _icons = None
    _cache.clear()
