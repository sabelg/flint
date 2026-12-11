"""A/B an existing Flint review bundle without rerunning the model or the renderer."""
from flint.assets.flpk_v3 import ASSET_KIND_TEXTURE
from flint.assets.asset_card import _words_to_hex
from flint.assets.cooker_v2 import sha256_bytes
from flint.assets.asset_ref import AssetRef
from flint.assets.flmat import FlmatAsset, save_flmat_file
from flint.assets.json_write import json_text, json_quote
from flint.assets.json import JsonDocument, parse_json
from flint.assets.image import decode_png, write_png
from flint.platform.os import (
    read_bytes,
    parent_directory,
    real_path,
    write_file_durable,
)
from flint.devtools.mcp_transport import sanitize_output_path


def creative_material(
    dir: String, albedo: String, normal: String, orm: String, project: String
) raises:
    var prefix = project + "/"
    var mat = FlmatAsset("Creative Studio material")
    mat.base_color.x = 1
    mat.base_color.y = 1
    mat.base_color.z = 1
    mat.roughness = 1
    mat.metallic = 1
    mat.albedo_tex = AssetRef.from_path(
        String(albedo[byte = prefix.byte_length() :]), ASSET_KIND_TEXTURE
    )
    mat.orm_tex = AssetRef.from_path(
        String(orm[byte = prefix.byte_length() :]), ASSET_KIND_TEXTURE
    )
    if normal:
        mat.normal_tex = AssetRef.from_path(
            String(normal[byte = prefix.byte_length() :]), ASSET_KIND_TEXTURE
        )
    if not save_flmat_file(dir + "/material.flmat", mat):
        raise Error("Could not write Flint scene material")


def _checked(
    base: String, doc: JsonDocument, rel: String
) raises -> List[UInt8]:
    var bytes = read_bytes(sanitize_output_path(base, rel))
    var expected = doc.text(
        doc.object_get(doc.object_get(doc.root, "sha256"), rel)
    )
    if not expected or _words_to_hex(sha256_bytes(bytes)) != expected:
        raise Error("Comparison file does not match its receipt: " + rel)
    return bytes^


def compare_bundle(
    project: String, dir: String, manifest: String, view: Int, candidate: Int
) raises:
    var path = sanitize_output_path(project, manifest)
    var base = parent_directory(path)
    var doc = parse_json(read_bytes(path))
    if doc.text(doc.object_get(doc.root, "format")) != "flint.review.v1":
        raise Error("Expected a Flint comparison manifest")
    var v = doc.at(doc.object_get(doc.root, "views"), view)
    var c = doc.at(doc.object_get(doc.root, "candidates"), candidate)
    if v < 0 or c < 0:
        raise Error("View or candidate outside comparison")
    var name = doc.text(doc.object_get(c, "name"))
    var refpath = doc.text(doc.object_get(v, "reference"))
    var rend = doc.text(doc.object_get(doc.object_get(v, "renders"), name))
    var before = decode_png(_checked(base, doc, refpath), 2048)
    var after = decode_png(_checked(base, doc, rend), 2048)
    if (
        not before.valid
        or not after.valid
        or before.width != after.width
        or before.height != after.height
    ):
        raise Error(
            "The comparison requires registered PNG frames of the same size"
        )
    var pixels = List[UInt32]()
    for y in range(before.height):
        for x in range(before.width):
            pixels.append(before.pixels[y * before.width + x])
        for x in range(after.width):
            pixels.append(after.pixels[y * after.width + x])
    if not write_png(
        dir + "/preview.png", pixels, before.width * 2, before.height, False
    ):
        raise Error("Could not save comparison")
    for role in ["color", "finish"]:
        var data = _checked(base, doc, doc.text(doc.object_get(c, role)))
        if not data or not write_file_durable(dir + "/" + role + ".png", data):
            raise Error("Could not copy " + role)
    creative_material(dir, dir + "/color.png", "", dir + "/finish.png", project)
    var receipt = (
        '{"candidate":'
        + json_quote(name)
        + ',"score":'
        + json_text(doc, doc.object_get(c, "score"))
        + ',"metric":'
        + json_quote(doc.text(doc.object_get(doc.root, "metric")))
        + ',"view":'
        + json_quote(doc.text(doc.object_get(v, "name")))
        + "}"
    )
    var receipt_bytes = List[UInt8]()
    for byte in receipt.as_bytes():
        receipt_bytes.append(byte)
    if not write_file_durable(dir + "/comparison.json", receipt_bytes):
        raise Error("Could not save comparison score")
