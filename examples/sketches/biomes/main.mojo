"""Author the initial river crossing for the Flint browser game."""
from flint.sketch import Stage3D
from flint.core.math import Vec3
from world import CELLS, COLS, ROWS, load_region
from scene import patch, material, setup
from player import Walker

def main():
    var stage=Stage3D("Biomes in Flint")
    var cells=List[UInt8](length=2*CELLS,fill=0)
    var bytes=Span(cells)
    load_region(bytes)
    var mat=material(stage)
    for cz in range(ROWS):
        for cx in range(COLS): _=patch(stage,bytes,mat,cx,cz)
    var bench=stage.load_model("examples/sketches/biomes/art/workbench.glb")
    _=stage.set_name(bench,"Workbench")
    stage.set_pos(bench,Vec3(0,-100,0))
    for _ in range(4):
        var visitor=stage.load_model("examples/sketches/biomes/art/visitor.glb")
        _=stage.set_name(visitor,"Fellow explorer")
        stage.set_pos(visitor,Vec3(0,-110,0))
    setup(stage,Walker())
    stage.run()
