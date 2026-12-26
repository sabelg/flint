"""`flint figure`: builds a character from a table recipe, reviews it from every side and exports a rigged GLB.

    flint figure check RECIPE.flfig
    flint figure build RECIPE.flfig --out figure.glb [--sheet sheet.png] [--clay clay.png]
    flint figure view  RECIPE.flfig --out view.png [--yaw 35] [--pitch 4] [--crop 0.8,1] [--size 900x1200] [--clip NAME --time 1.5]
    flint figure strip RECIPE.flfig --clip NAME --out strip.png [--frames 6] [--yaw 60]
    flint figure faces RECIPE.flfig --out faces.png [--yaw 18]
    flint figure film  RECIPE.flfig --clip NAME --out board.png [--frames 12] [--size 480x270]

`--look` is painted, clay or anime. `film` lays out stills from the clip's own `shot` rows.
"""
from std.sys import argv
from flint.assets.glb_writer import encode_native_glb
from flint.assets.model import NativeModel
from flint.platform.os import make_dirs, parent_directory, read_bytes, write_file_durable
from flint.procedural.figure_recipe import build_figure_source
from flint.core.math import Vec3
from flint.render.figure_review import (
    LOOK_ANIME, LOOK_CLAY, LOOK_PAINTED, FigureView, figure_clip_ground, render_figure_faces, render_figure_film, render_figure_sheet,
    render_figure_strip, render_figure_view,
)


def _save(path: String, var data: List[UInt8]) raises:
    var parent = parent_directory(path)
    if parent.byte_length() > 0 and parent != ".":
        _ = make_dirs(parent)
    if len(data) == 0 or not write_file_durable(path, data):
        raise Error("cannot write " + path)


def _clip(model: NativeModel, name: String) raises -> Int:
    if name == "":
        return -1
    var known = String("")
    for i in range(len(model.animations)):
        if model.animations[i].name == name:
            return i
        known += " " + model.animations[i].name
    raise Error("there is no clip named '" + name + "'; the recipe has:" + known)


def _pair(text: String, by: String) raises -> Tuple[Float32, Float32]:
    var at = text.find(by).or_else(-1)
    if at < 0:
        raise Error("'" + text + "' needs two numbers separated by '" + by + "'")
    return (Float32(atof(String(text[byte=0:at]))), Float32(atof(String(text[byte=at + 1:text.byte_length()]))))


def main() raises:
    var args = argv()
    if len(args) < 3:
        raise Error("Usage: figure <check|build|view|strip|faces|film> RECIPE.flfig [options]")
    var action = String(args[1])
    var path = String(args[2])
    if (" " + action + " ") not in " check build view strip faces film ":
        raise Error("unknown action '" + action + "'; use check, build, view, strip, faces or film")
    var out = String("")
    var sheet = String("")
    var clay = String("")
    var clip_name = String("")
    var yaw = Float32(35)
    var pitch = Float32(4)
    var time = Float32(0)
    var frames = 0
    var look = LOOK_PAINTED
    var sized = False
    var size: Tuple[Float32, Float32] = (900, 1200)
    var crop: Tuple[Float32, Float32] = (0, 1)
    var i = 3
    while i < len(args):
        var key = String(args[i])
        if i + 1 >= len(args):
            raise Error(key + " needs a value")
        var value = String(args[i + 1])
        if key == "--out":
            out = value
        elif key == "--sheet":
            sheet = value
        elif key == "--clay":
            clay = value
        elif key == "--clip":
            clip_name = value
        elif key == "--yaw":
            yaw = Float32(atof(value))
        elif key == "--pitch":
            pitch = Float32(atof(value))
        elif key == "--time":
            time = Float32(atof(value))
        elif key == "--frames":
            frames = Int(value)
        elif key == "--size":
            size = _pair(value, "x")
            sized = True
        elif key == "--look":
            if value != "painted" and value != "clay" and value != "anime":
                raise Error("--look is painted, clay or anime")
            look = LOOK_CLAY if value == "clay" else (LOOK_ANIME if value == "anime" else LOOK_PAINTED)
        elif key == "--crop":
            crop = _pair(value, ",")
        else:
            raise Error("unknown option " + key)
        i += 2
    var data = read_bytes(path)
    if len(data) == 0:
        raise Error("cannot read " + path)
    var figure = build_figure_source(String(from_utf8_lossy=data))
    if action == "build":
        if out == "":
            raise Error("build needs --out FILE.glb")
        _save(out, encode_native_glb(figure.model))
        var clip = _clip(figure.model, clip_name)
        if sheet != "":
            _save(sheet, render_figure_sheet(figure.model, clip, time, look))
        if clay != "":
            _save(clay, render_figure_sheet(figure.model, clip, time, LOOK_CLAY))
    elif action == "view":
        if out == "":
            raise Error("view needs --out FILE.png")
        _save(out, render_figure_view(figure.model, FigureView(yaw, pitch, crop[0], crop[1]), Int(size[0]), Int(size[1]),
                                      _clip(figure.model, clip_name), time, look))
    elif action == "strip":
        if out == "":
            raise Error("strip needs --out FILE.png")
        var clip = _clip(figure.model, clip_name)
        _save(out, render_figure_strip(figure.model, clip, frames if frames > 0 else 6, yaw, look))
        var ground = figure_clip_ground(figure.model, clip)
        var line = String('{"clip":"') + clip_name + '","lowest_point":['
        for f in range(len(ground)):
            line += ("," if f > 0 else "") + String(ground[f])
        print(line + "]}")
    elif action == "faces":
        if out == "":
            raise Error("faces needs --out FILE.png")
        var clips = List[Int]()
        for f in range(len(figure.model.animations)):
            if figure.model.animations[f].name.startswith("Face "):
                clips.append(f)
        var head = -1
        for n in range(len(figure.model.nodes)):
            if figure.model.nodes[n].name == "head":
                head = n
        if len(clips) == 0 or head < 0:
            raise Error("the recipe needs face blocks and a joint named head")
        var at = figure.model.global_transforms()[head].transform_point(Vec3())
        _save(out, render_figure_faces(figure.model, clips, Vec3(at.x, at.y + 0.13, at.z), 0.42, yaw, look if look != LOOK_PAINTED else LOOK_ANIME))
    elif action == "film":
        if out == "" or clip_name == "":
            raise Error("film needs --clip NAME and --out FILE.png")
        var shots = figure.shots(clip_name)
        if len(shots) == 0:
            raise Error("clip " + clip_name + " has no shot rows")
        if not sized:
            size = (480, 270)
        _save(out, render_figure_film(figure.model, _clip(figure.model, clip_name), shots, frames if frames > 0 else 12, Int(size[0]), Int(size[1]), look if look != LOOK_PAINTED else LOOK_ANIME))
    print(figure.report.to_json())
    if not figure.report.ok():
        raise Error("the figure has problems; see the report")
