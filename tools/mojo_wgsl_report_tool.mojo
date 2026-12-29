"""Prints the JSON compile report of one Mojo shader file. Used by `tools/flint_web.py`."""

from std.sys import argv
from flint.platform.os import parent_directory, read_bytes
from flint.render.mojo_wgsl_report import compile_report_json


def main() raises:
    var args = argv()
    if len(args) != 3:
        raise Error("usage: flint-wgsl-report <shader.mojo> <level 0-3>")
    var path = String(args[1])
    var source = String(unsafe_from_utf8=read_bytes(path))
    print(String(unsafe_from_utf8=compile_report_json(source, Int(String(args[2])), parent_directory(path))))
