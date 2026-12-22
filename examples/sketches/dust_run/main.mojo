"""Coldwater Ridge time trial. Local Blender geometry uses the same 16-knot spline as the driver."""
from std.math import sin, cos
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D
from course import TAU, lane_point


def tire_contact(mut stage: Stage3D):
    # Feathered contact ovals under the axles anchor the wheels to the crowned road.
    var mesh=MeshBuilder()
    var up=Vec3(0,1,0)
    for patch in range(5):
        var x=Float32(0 if patch==0 else 1 if patch%2==0 else -1)*.78
        var z=Float32(0 if patch==0 else -1 if patch<3 else 1)*1.21
        var w=Float32(1.02 if patch==0 else .23)
        var length=Float32(2.19 if patch==0 else .40)
        var middle=mesh.add_vertex(Vec3(x,0,z),up,.5,.5,0xb72f2925)
        for i in range(20):
            var angle=TAU*Float32(i)/20
            _=mesh.add_vertex(Vec3(x+w*cos(angle),0,z+length*sin(angle)),up,0,0,0x003b352c)
        for i in range(20):
            mesh.add_tri(middle,middle+1+i,middle+1+(i+1)%20)
    _=stage.add(mesh^.finish(),mat_pbr(Vec3(.27,.23,.18),opacity=.71),name="Vehicle ground shadow")


def main() raises:
    var stage=Stage3D("Dust Run",width=1000,height=640,mood="overcast_studio")
    stage.set_background(Vec3(.54,.73,.77))
    stage.set_exposure(2.04)
    stage.set_environment_intensity(2.05)
    stage.sun(azimuth_deg=-63,elevation_deg=31,intensity=2.55)
    var surface=stage.load_model("examples/sketches/dust_run/assets/coldwater-stage.glb")
    if surface<0: raise Error("Unable to load Coldwater Ridge")
    var forest=stage.load_model("examples/sketches/dust_run/assets/sawtooth-pass.glb")
    if forest<0: raise Error("Unable to load the alpine woods")
    tire_contact(stage)
    var car=stage.load_model("examples/sketches/dust_run/assets/rally.glb")
    if car<0: raise Error("Unable to load rally hatch")
    _=stage.set_name(car,"Race vehicle")
    stage.set_pos(car,lane_point(0,0,.10))
    stage.set_camera(lane_point(-.07,0,4.1),lane_point(.04,0,.98),fov_deg=64)
    stage.run()
