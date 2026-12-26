"""Generate a named greybox GLB from a scene brief using a local Qwen model."""
from std.sys import argv
from std.math import isfinite
from flint.assets.glb_writer import write_native_glb
from flint.assets.model import NativeModel
from flint.ml.llm import LlmModel, BpeTokenizer, Sampler, Q_INT8
from flint.ml.llm.chat import generate, ChatTemplate, ChatMessage
from flint.ml.triposg_mesh import TriMesh, mesh_to_model
from flint.platform.os import write_file_durable


def make_box(fields: List[String]) raises -> TriMesh:
    var box = TriMesh()
    var values = List[Float32]()
    for i in range(1, 7):
        var value = Float32(Float64(fields[i].strip()))
        if not isfinite(value) or abs(value) > 100 or (i >= 4 and value <= 0):
            raise Error("Box coordinates must be finite and sizes positive")
        values.append(value)
    for corner in range(8):
        for axis in range(3):
            var offset = Float32((corner >> axis) & 1) - 0.5
            box.positions.append(values[axis] + offset * values[axis + 3])
    box.indices = [
        0,
        4,
        6,
        0,
        6,
        2,
        1,
        3,
        7,
        1,
        7,
        5,
        0,
        1,
        5,
        0,
        5,
        4,
        2,
        6,
        7,
        2,
        7,
        3,
        0,
        2,
        3,
        0,
        3,
        1,
        4,
        5,
        7,
        4,
        7,
        6,
    ]
    return box^


def main() raises:
    var args = argv()
    if len(args) != 5:
        raise Error(
            "Expected model directory, scene brief, output directory and seed"
        )
    var dir = String(args[1])
    var output = String(args[3])
    var model = LlmModel.load(dir, Q_INT8, True, 2048)
    var tokenizer = BpeTokenizer.load(dir + "/tokenizer.json")
    var template = ChatTemplate.for_model(model.cfg, tokenizer)
    var messages = List[ChatMessage]()
    messages.append(
        ChatMessage(
            "system",
            "You lay out film sets using named cuboids. Y is up. X goes left to right. Positive Z points toward the audience. Use world positions and vary Z across foreground and background. Space distinct pieces apart. Place a freestanding object on the ground by setting its center Y to half its height. Reply only with 3 to 10 lines of name|center_x|center_y|center_z|width|height|depth in meters. Put each element on its own line. Use numbers without units. Ground is at Y=0. Example: bench|0|0.45|2|2|0.9|0.6",
        )
    )
    messages.append(ChatMessage("user", String(args[2]) + " /no_think"))
    var tokens = template.render(tokenizer, messages)
    var sampler = Sampler(0.1, 0.9, 20, UInt64(Int(String(args[4]))), 1.0)
    var result = generate(
        model, tokenizer, tokens, sampler, 480, template.stops
    )
    var raw = List[UInt8]()
    for byte in result.text.as_bytes():
        raw.append(byte)
    if not write_file_durable(output + "/layout.txt", raw):
        raise Error("Could not save model response")
    var scene = NativeModel()
    for line in result.text.split("\n"):
        var cells = String(line.strip()).split("|")
        if len(cells) != 7:
            continue
        var fields = List[String]()
        for cell in cells:
            fields.append(String(cell.strip()))
        if not fields[0] or fields[0].byte_length() > 96:
            raise Error("Expected a short part name")
        var box = make_box(fields)
        var part = mesh_to_model(box, fields[0])
        var index = len(scene.meshes)
        if index >= 32:
            raise Error("The generated layout exceeds 32 boxes")
        part.nodes[0].mesh = index
        part.nodes[0].mesh_indices[0] = index
        scene.meshes.append(part.meshes[0].copy())
        scene.nodes.append(part.nodes[0].copy())
        scene.roots.append(index)
    if not scene.roots or not write_native_glb(output + "/layout.glb", scene):
        raise Error(
            "No valid greybox layout. Inspect layout.txt or revise the brief"
        )
    print("Saved", len(scene.roots), "named parts")
