"""Village tools, seeds and supplies."""
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D
from craft import TIMBER, block, pebble

def add_workers(mut stage: Stage3D) raises:
    var paint=mat_pbr(Vec3(1,1,1),roughness=.84)
    var parked=Vec3(0,-130,0)
    var spoon=MeshBuilder()
    spoon.add_cylinder(Vec3(0,0,-.14),Vec3(0,0,.86),.022,.026,segments=9,color=0xffbf8e59)
    pebble(spoon,Vec3(0,0,.96),Vec3(.062,.031,.16),0xffad7545)
    _=stage.add(spoon^.finish(),paint,pos=parked,name="Wooden spoon")
    var mallet=MeshBuilder()
    mallet.add_cylinder(Vec3(0,0,-.12),Vec3(0,0,1),.028,.033,segments=8,color=TIMBER)
    block(mallet,0,0,.92,.28,.13,.23,0xff8e7060)
    _=stage.add(mallet^.finish(),paint,pos=parked,name="Work mallet")
    var rod=MeshBuilder()
    rod.add_cylinder(Vec3(0,0,-.12),Vec3(0,0,1),.032,.008,segments=8,color=0xffcda76f)
    _=stage.add(rod^.finish(),paint,pos=parked,name="Fishing rod")
    var line=MeshBuilder()
    line.add_cylinder(Vec3(0,0,0),Vec3(0,0,1),.008,.008,segments=4,color=0xffe5e0c8)
    _=stage.add(line^.finish(),paint,pos=parked,name="Fishing line")
    var crate=MeshBuilder()
    block(crate,0,-.03,0,.40,.29,.32,0xffa87a4c)
    for j in range(2):
        block(crate,0,-.14+.22*Float32(j),0,.42,.04,.34,TIMBER)
    _=stage.add(crate^.finish(),paint,pos=parked,name="Supply crate")
    var hoe=MeshBuilder()
    hoe.add_cylinder(Vec3(0,0,-.15),Vec3(0,0,1),.022,.026,segments=8,color=0xffb78a60)
    block(hoe,0,.043,.98,.18,.09,.13,0xff6e7470)
    _=stage.add(hoe^.finish(),paint,pos=parked,name="Garden hoe")
    var seeds=MeshBuilder()
    for j in range(5):
        pebble(seeds,Vec3(Float32(j%3)*.034-.034,0,.024*Float32(j//2)),Vec3(.017,.012,.025),0xffd5ae65)
    _=stage.add(seeds^.finish(),paint,pos=parked,name="Scattered seeds")
    var logs=MeshBuilder()
    for j in range(3):
        var offset=Vec3(0,.066*Float32(j//2),.057*Float32(j%2))
        logs.add_cylinder(offset+Vec3(-.31,0,0),offset+Vec3(.31,0,0),.068,.062,segments=9,color=0xff89623d)
    _=stage.add(logs^.finish(),paint,pos=parked,name="Carried timber")
