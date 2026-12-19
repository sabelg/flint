"""Emit editable native/web plate-gate sketches and standalone interactive 3D explainer bundles."""
from std.ffi import external_call
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.platform.os import last_errno, make_dirs, read_bytes, remove_file, write_file_durable
from flint.procedural.brep import BRepSolid
from flint.studio.explainer import ExplainerDeck
from flint.studio.explainer_html import export_explainer_html
from flint.studio.exploded_view import (
    ExplodedAssembly,
    brep_to_exploded_assembly,
    export_exploded_view_html,
    scene_or_glb_to_explainer_deck,
)


def export_explainer_bundle(out_html_path: String, deck: ExplainerDeck) raises -> Int:
    """Exports an `ExplainerDeck` (with `SimExpr` AST & live WebGL2 3D kinematics) durably to disk."""
    var html = export_explainer_html(deck)
    var raw = List[UInt8](capacity=html.byte_length())
    for b in html.as_bytes():
        raw.append(b)
    if len(raw) == 0 or not write_file_durable(out_html_path, raw):
        raise Error("Cannot write explainer HTML bundle: " + out_html_path)
    return len(raw)


def export_assembly_explainer(out_html_path: String, assembly: ExplodedAssembly) raises -> Int:
    """Exports any `ExplodedAssembly` as a live WebGL2 3D exploded-view HTML5 bundle."""
    var html = export_exploded_view_html(assembly)
    var raw = List[UInt8](capacity=html.byte_length())
    for b in html.as_bytes():
        raw.append(b)
    if len(raw) == 0 or not write_file_durable(out_html_path, raw):
        raise Error("Cannot write exploded-view HTML bundle: " + out_html_path)
    return len(raw)


def export_glb_explainer(
    out_html_path: String,
    glb_path: String,
    title: String = "",
    explode_scale: Float32 = Float32(1.15),
    axial_mode: Bool = False,
) raises -> Int:
    """Loads an arbitrary `.glb` asset and exports a live-animated WebGL2 3D explainer HTML bundle."""
    var deck = scene_or_glb_to_explainer_deck(glb_path, title, explode_scale=explode_scale, axial_mode=axial_mode)
    return export_explainer_bundle(out_html_path, deck)


def export_brep_explainer(
    out_html_path: String,
    name: String,
    solids: List[BRepSolid],
    explode_scale: Float32 = Float32(1.15),
    axial_mode: Bool = False,
) raises -> Int:
    """Tessellates CAD `BRepSolid` bodies into an `ExplodedAssembly` and exports a live WebGL2 3D explainer."""
    var asm = brep_to_exploded_assembly(name, solids, explode_scale=explode_scale, axial_mode=axial_mode)
    return export_assembly_explainer(out_html_path, asm)


def export_scene_explainer(
    out_html_path: String,
    scene_name: String,
    meshes: List[NativeMesh],
    part_names: List[String] = List[String](),
    explode_scale: Float32 = Float32(1.15),
    axial_mode: Bool = False,
) raises -> Int:
    """Exports arbitrary Studio scene meshes directly into a live-animated WebGL2 3D explainer HTML bundle."""
    var deck = scene_or_glb_to_explainer_deck(
        scene_name, meshes, part_names, explode_scale=explode_scale, axial_mode=axial_mode
    )
    return export_explainer_bundle(out_html_path, deck)

def _world_point(p: Vec3) -> String:
    return "Vec3(" + String(p.x) + ", " + String(p.y) + ", " + String(p.z) + ")"

def export_plate_gate(template_dir: String, project_dir: String, plate: Vec3, gate: Vec3) raises -> String:
    var parent = project_dir + "/interactions"
    if not make_dirs(parent):
        raise Error("Cannot create interactions folder")
    var index = 1
    var target = parent + "/plate-gate-1"
    while external_call["mkdirat", Int32](Int32(-100), target.as_c_string_span(), Int32(511)) != 0:
        if last_errno() != 17:
            raise Error("Cannot create interaction sketch folder")
        index += 1
        target = parent + "/plate-gate-" + String(index)
    var files = [String("main.mojo"), String("behavior.mojo"), String("motion.mojo"), String("interaction_layout.mojo")]
    try:
        for name in files:
            var bytes = List[UInt8]()
            if name == "interaction_layout.mojo":
                var layout = "from flint.core.math import Vec3\n\ndef plate_top() -> Vec3:\n    return " + _world_point(plate) + "\n\ndef gate_hinge() -> Vec3:\n    return " + _world_point(gate) + "\n"
                for byte in layout.as_bytes():
                    bytes.append(byte)
            else:
                bytes = read_bytes(template_dir + "/" + name)
            if len(bytes) == 0 or not write_file_durable(target + "/" + name, bytes):
                raise Error("Cannot export " + name)
    except e:
        for name in files:
            _ = remove_file(target + "/" + name)
        _ = external_call["rmdir", Int32](target.as_c_string_span())
        raise e
    return target + "/main.mojo"
