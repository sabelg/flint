"""Ion Ribbon. A sunset run on a magnetic guideway above an ocean observatory."""
from std.math import sin, cos
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D
from contact import contact_shadow
from course import TAU, lane_point

def engine_plumes(mut stage: Stage3D):
    # Local zero is the nozzle exit. Scaling Z changes flame length without moving the rim.
    var m = MeshBuilder()
    for side in range(2):
        var x = Float32(2*side-1)*.78
        for j in range(12):
            var a = TAU*Float32(j)/12
            var b = TAU*Float32(j+1)/12
            var n = Vec3(cos(a),sin(a),0)
            var base = m.add_vertex(Vec3(x+.116*cos(a), .28+.116*sin(a),0),n,0,0,0xFFFFFBDF)
            _=m.add_vertex(Vec3(x+.116*cos(b),.28+.116*sin(b),0),n,1,0,0xFFFFFBDF)
            _=m.add_vertex(Vec3(x+.065*cos(b),.28+.065*sin(b),-.38),n,1,1,0xD060F2FD)
            _=m.add_vertex(Vec3(x+.065*cos(a),.28+.065*sin(a),-.38),n,0,1,0xD060F2FD)
            _=m.add_vertex(Vec3(x,.28,-1.0),n,0,1,0x084465FA)
            m.add_quad(base,base+1,base+2,base+3)
            m.add_tri(base+2,base+4,base+3)
    var plasma = mat_pbr(Vec3(.70,.9,1),opacity=.82)
    plasma.asset.emissive = Vec3(1.1,2.4,2.7)
    _=stage.add(m^.finish(),plasma,name="Twin plasma jets")


def main() raises:
    var stage=Stage3D("Ion Ribbon",width=1000,height=640,mood="overcast_studio")
    stage.set_background(Vec3(.26,.20,.43))
    stage.set_exposure(1.75)
    if not stage.set_environment_map("examples/sketches/ion_ribbon/assets/pelagos-dusk.hdr"):
        raise Error("Unable to load the Pelagos dusk lighting probe")
    stage.set_environment_intensity(.82)
    stage.sun(azimuth_deg=-58,elevation_deg=32,intensity=2.4)
    var district=stage.load_model("examples/sketches/ion_ribbon/assets/pelagos.glb")
    if district<0: raise Error("Unable to load Pelagos architecture")
    var circuit=stage.load_model("examples/sketches/ion_ribbon/assets/tidal-circuit.glb")
    if circuit<0: raise Error("Unable to load the tidal circuit")
    engine_plumes(stage)
    contact_shadow(stage,1.9,3.3)
    var player=stage.load_model("examples/sketches/ion_ribbon/assets/skiff.glb")
    if player<0: raise Error("Unable to load Peregrine skiff")
    _=stage.set_name(player,"Race vehicle")
    stage.set_pos(player,lane_point(0,0,.48))
    stage.set_camera(lane_point(-.07,0,4.3),lane_point(.035,0,1),fov_deg=65)
    stage.run()
