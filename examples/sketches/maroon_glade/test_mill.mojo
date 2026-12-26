from std.testing import assert_true
from flint.core.math import Vec3
from flint.sketch.prop_physics import BALL, PropBody
from motion import Walker, platform_height, slope_direction, planted_offset, pivot_height
from mill import mill_ball, step_mill, MILL_X, mill_plate, cable_vertex, hit_water
from props import parcel, advance_glade_prop
from rocks import RockField

def main() raises:
    var walk=Walker(MILL_X,0,14.5,0,0,0)
    var state: Float32=0
    var ball=mill_ball()
    step_mill(state,ball,walk,Vec3(),False,.025)
    assert_true(ball.center.z==14.5 and state==0)
    for t in range(210):
        step_mill(state,ball,walk,Vec3(),t==0,.025)
    assert_true(state==2 and mill_plate().pressed(ball))
    assert_true(cable_vertex(4,0).z>11.5)
    assert_true(cable_vertex(4,-72).y>3.5)
    var field=RockField()
    var crate=parcel()
    crate.center=Vec3(-6.7,.8,10)
    var stone=parcel()
    stone.preset=BALL
    stone.center=crate.center
    var splash=False
    for _ in range(500):
        var before=crate.center
        advance_glade_prop(field,crate,walk,Vec3(walk.x,0,walk.z),.016,Vec3(0,-100,0),Vec3())
        advance_glade_prop(field,stone,walk,Vec3(walk.x,0,walk.z),.016,Vec3(0,-100,0),Vec3())
        if hit_water(before,crate.center,crate.support_height()): splash=True
    assert_true(splash and abs(crate.center.y)<.15 and abs(crate.velocity.y)<.02)
    assert_true(stone.center.y < -1.1)
    walk=Walker(6.4,0,13.8,0,0,0)
    for _ in range(48): walk.step(.016,0,1,False)
    assert_true(walk.y>.45 and abs(walk.y-platform_height(walk.x,walk.z))<.002)
    assert_true(slope_direction(walk.x,walk.z,walk.yaw)==0)
    var contact=Vec3(walk.x,0,walk.z)+planted_offset(walk.yaw)
    var pivot_frames=0
    for _ in range(20):
        walk.step(.016,0,-1,False)
        if walk.clip==7:
            var landed=Vec3(walk.x,0,walk.z)+planted_offset(walk.yaw)
            assert_true((contact-landed).length()<.001)
            var slope=slope_direction(walk.x,walk.z,walk.yaw)
            var ankle_floor=walk.y+pivot_height(walk.yaw,slope)+.16*planted_offset(Float32(slope*90)).z
            assert_true(abs(ankle_floor-platform_height(contact.x,contact.z))<.001)
            pivot_frames+=1
    assert_true(pivot_frames>=12)
    assert_true(slope_direction(walk.x,walk.z,walk.yaw)==2)
    var parked=Walker(-10,0,0,0,0,0)
    var box=PropBody(Vec3(6.4,1.75,20.6),Vec3(.25,.25,.25))
    for _ in range(120):
        advance_glade_prop(field,box,parked,Vec3(-10,0,0),Float32(1)/60,Vec3(),Vec3())
    assert_true(abs(box.center.y-box.half.y-.96)<.002)
    box.center=Vec3(8.4,1.75,20.6)
    for _ in range(120):
        advance_glade_prop(field,box,parked,Vec3(-10,0,0),Float32(1)/60,Vec3(),Vec3())
    assert_true(abs(box.center.y-box.half.y)<.002)
    var roller=PropBody(Vec3(6.4,platform_height(6.4,18)+.26,18),Vec3(.25,.25,.25))
    roller.preset=BALL
    for _ in range(35):
        advance_glade_prop(field,roller,parked,Vec3(-10,0,0),Float32(1)/60,Vec3(),Vec3())
    assert_true(roller.center.z<17.8 and roller.velocity.z<-.5)
    assert_true(abs(roller.center.y-platform_height(roller.center.x,roller.center.z)-.25)<.01)
    print("Passed sloped timber path, mill latch, ramp, pressure plate, gate, cable hinge and floating/sinking props.")
