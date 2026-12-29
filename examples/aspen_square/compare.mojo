"""Compare a rendered view with a local reference at the same resolution."""
from std.sys import argv
from flint.platform.os import read_bytes
from flint.render.unrender_fit import rank_image_residuals

def main() raises:
    var args=argv()
    var a=read_bytes(String(args[1]))
    var b=read_bytes(String(args[2]))
    if len(a)!=320*200*4 or len(b)!=len(a):
        raise Error("expected matching 320x200 RGBA images")
    print(rank_image_residuals(a,b,320,200,5,4).to_json(3))
