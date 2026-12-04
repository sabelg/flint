"""Explore and build in a section of the original Biomes world using Flint."""
from flint.assets.model import NativeMesh
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.render.stage_material import StageMaterial
from flint.sketch import Stage3D
from world import FaceWriter, faces, point, uv, forward
from player import Walker
from terrain.backdrop import add_backdrop

struct Surface(FaceWriter):
    var mesh: MeshBuilder
    def __init__(out self):
        self.mesh=MeshBuilder()
    def finish(deinit self) -> NativeMesh:
        return self.mesh^.finish()
    def face(mut self,x:Int,y:Int,z:Int,b:Int,side:Int,shade:UInt32):
        var a=point(x,y,z,b,side,0)
        var normal=(point(x,y,z,b,side,1)-a).cross(point(x,y,z,b,side,2)-a)
        var start=self.mesh.mesh.vertex_count()
        for k in range(4):
            var tex=uv(x,y,z,b,side,k)
            var value=(shade >> UInt32(8*k)) & 255
            _=self.mesh.add_vertex(point(x,y,z,b,side,k),normal,tex[0],tex[1],0xff000000+value*0x010101)
        self.mesh.add_quad(start,start+1,start+2,start+3)

def patch(mut stage:Stage3D,cells:Span[UInt8,_],mat:StageMaterial,cx:Int,cz:Int) -> Int:
    var surface=Surface()
    faces(cells,cx,cz,surface)
    if surface.mesh.mesh.vertex_count()==0:
        surface.face(cx*8,-100,cz*8,4,2,0xffffffff)
    return stage.add(surface^.finish(),mat,name="Terrain patch")

def material(mut stage:Stage3D) -> StageMaterial:
    var atlas=stage.load_texture("examples/sketches/biomes/art/atlas.png")
    var mat=mat_pbr(Vec3(1,1,1),roughness=.93,albedo_tex=atlas)
    mat.asset.alpha_cutoff=.42
    return mat^

def setup(mut stage:Stage3D,walker:Walker):
    add_backdrop(stage)
    stage.set_camera(walker.eye(),walker.eye()+forward(walker.yaw,walker.pitch),75)
    stage.sun(azimuth_deg=-80,elevation_deg=51,color=Vec3(1,.96,.86),intensity=3.1)
    stage.set_environment_intensity(3.1)
    stage.set_exposure(2.2)
    stage.set_camera_controls(False)
