"""Press Space or click to release the weight and open the linked hinge."""
from flint.core.math import Vec3
from flint.procedural.shapes import box
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D
from interaction_layout import plate_top, gate_hinge
from motion import gate_angle, step_link, gate_center

def animate(mut stage: Stage3D, dt: Float32):
    var elapsed = stage.state_get("drop")
    var opening = stage.state_get("hinge")
    var center = step_link(elapsed, opening, stage.key_down(32) or stage.pointer_down(), dt)
    stage.set_pos(stage.find("Counterweight"), center)
    stage.set_pos(stage.find("Hinged gate"), gate_center(opening))
    stage.set_rot(stage.find("Hinged gate"), Vec3(0, gate_angle(opening), 0))
    stage.state_set("drop", elapsed)
    stage.state_set("hinge", opening)

def main():
    var stage = Stage3D("Plate and gate", mood="overcast_studio")
    var plate = plate_top()
    var hinge = gate_hinge()
    var brass = mat_pbr(Vec3(.75,.44,.12), roughness=.45, metallic=.4)
    var green = mat_pbr(Vec3(.16,.39,.32), roughness=.7)
    _ = stage.add(box(1.2,.12,1.2), brass, pos=plate-Vec3(0,.06,0), name="Pressure plate")
    _ = stage.add(box(.5,.5,.5), brass, pos=plate+Vec3(0,2.25,0), name="Counterweight")
    _ = stage.add(box(1.6,2,.15), green, pos=gate_center(0), name="Hinged gate")
    _ = stage.add(box(.12,2.15,.12), brass, pos=hinge+Vec3(0,1,0), name="Gate post")
    var midpoint = (plate+hinge)*.5+Vec3(.4,.9,0)
    var distance = max(Float32(3), (plate-hinge).length()+2)
    stage.set_camera(midpoint+Vec3(.37,.62,-1)*distance, midpoint, 42)
    stage.on_frame(animate)
    stage.run()
