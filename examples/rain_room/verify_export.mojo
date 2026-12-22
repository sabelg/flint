"""Reload the measured window through Flint's ordinary native GLB reader."""
from std.sys import argv
from std.testing import assert_true, assert_equal
from flint.assets.glb_native import load_native_glb


def main() raises:
    var args=argv()
    var m=load_native_glb(String(args[1]))
    assert_equal(len(m.meshes),1)
    assert_equal(len(m.textures),1)
    ref pane=m.meshes[0]
    assert_equal(len(pane.indices),384)
    assert_equal(pane.vertex_count(),81)
    assert_equal(len(pane.texcoords),162)
    assert_equal(pane.texture,0)
    assert_equal(m.textures[0].width,512)
    assert_true(m.textures[0].height>300)
    assert_true(len(m.textures[0].pixels)>0)
    assert_true(pane.positions[0] < -1.31 and pane.positions[0] > -1.39)
    assert_true(pane.positions[1]>2.24 and pane.positions[1]<2.34)
    assert_true(pane.positions[2] < -3.49 and pane.positions[2] > -3.79)
    print("PASS measured textured surface GLB round trip")
