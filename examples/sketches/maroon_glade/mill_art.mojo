from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.sketch import Stage3D
from flint.procedural.textures import mat_pbr
from mill import MILL_X, RAMP_Z, cable_vertex, mill_ball
from crossing import deck_angle

comptime DIRECTORY="examples/sketches/maroon_glade/crossing/"

def rope_mesh(angle: Float32) -> MeshBuilder:
    var mesh=MeshBuilder()
    for i in range(8): _=mesh.add_vertex(cable_vertex(i,angle),Vec3(.7,.6,0),0,0)
    var around: Array[Int,4]=[0,2,1,3]
    for i in range(4):
        var a=around[i]
        var b=around[(i+1)%4]
        mesh.add_quad(a,b,b+4,a+4)
    return mesh^

def place_part(mut stage: Stage3D, file: String, name: String, pos: Vec3) raises:
    var root=stage.load_model(DIRECTORY+file+".glb")
    if root<0: raise Error("Could not load "+file)
    _=stage.set_name(root,name)
    stage.set_pos(root,pos)

def make_mill(mut stage: Stage3D) raises:
    place_part(stage,"plate","Crossing plate",Vec3(-2,0,7))
    place_part(stage,"drum","Winch drum",Vec3(-2,.68,7.87))
    place_part(stage,"overlook","Mill overlook",Vec3(6.4,0,14))
    place_part(stage,"mill","Alder mill",Vec3(MILL_X,0,RAMP_Z))
    place_part(stage,"creek-wheel","Creek wheel",Vec3(MILL_X+3.20,1.32,RAMP_Z-3.55))
    place_part(stage,"sluice","Mill gate",Vec3(MILL_X,0,19.15))
    place_part(stage,"ball","Mill ball",mill_ball().center)
    place_part(stage,"ripple","Stream ripple",Vec3(0,-15,0))
    var cable=rope_mesh(deck_angle(0))
    _=stage.add(cable^.finish(),mat_pbr(Vec3(.48,.33,.16)),name="Winch cable")

def move_winch(mut stage: Stage3D, progress: Float32):
    var t=min(Float32(1),progress)
    stage.set_pos(stage.find("Crossing plate"),Vec3(-2,-t*.085,7))
    stage.set_rot(stage.find("Winch drum"),Vec3(450*t,0,0))
    var mesh=rope_mesh(deck_angle(progress))
    _=stage.update_geometry(stage.find("Winch cable"),mesh^.finish())
