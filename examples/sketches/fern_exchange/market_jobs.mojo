"""Mechanical work cycles for the market scale and the theatre projection booth."""
from std.math import max, min, floor, sqrt
from flint.core.detmath import det_cos, det_sin
from flint.sketch.browser import find_draw, set_position, set_rotation, set_scale, state_get_int, state_set_int
from flint.sketch.browser_geometry import set_positions, set_uvs

comptime HOIST_X=Float32(4.08)
comptime HOIST_Z=Float32(-.35)
comptime JIB_REACH=Float32(1.14)
comptime SHEAVE_Y=Float32(2.41)
comptime RACK_Y=Float32(.61)
comptime SCALE_Y=Float32(.81)
comptime CARRY_Y=Float32(1.66)
comptime PROJECT_X=Float32(4.35)
comptime PROJECT_Z=Float32(-.35)
comptime SCREEN_X=Float32(4.62)
comptime SCREEN_Z=Float32(-3.40)
comptime FRAME_COUNT=12
comptime GROOVE_RADIUS=Float32(.091)
comptime DANCER_Z=Float32(.040)

def tangent_normal(dy:Float32,dz:Float32,r0:Float32,r1:Float32,sign:Float32)->Array[Float32,2]:
    # Signed r1 selects an external or crossing tangent to two rollers.
    var d2=dy*dy+dz*dz
    var dr=r0-r1
    var side=sign*sqrt(d2-dr*dr)
    return [(dr*dy-side*dz)/d2,(dr*dz+side*dy)/d2]

def film_loop_positions(angle:Float32)->Array[Float32,48]:
    var cy=1.34-.15*det_cos(angle)-.16*det_sin(angle)
    var cz=DANCER_Z-.15*det_sin(angle)+.16*det_cos(angle)
    var u=tangent_normal(cy-1.37,cz+.14,.105,.034,1)
    var v=tangent_normal(.992-cy,.39-cz,.034,-.18,-1)
    var by=u[0]+v[0]
    var bz=u[1]+v[1]
    var midway=.034/sqrt(by*by+bz*bz)
    var y: Array[Float32,5]=[1.37+.105*u[0],cy+.034*u[0],cy+midway*by,cy+.034*v[0],.992-.18*v[0]]
    var z: Array[Float32,5]=[-.14+.105*u[1],cz+.034*u[1],cz+midway*bz,cz+.034*v[1],.39-.18*v[1]]
    var points=Array[Float32,48](fill=0)
    for span in range(4):
        for vertex in range(4):
            var k=(span*4+vertex)*3
            var end=span+Int(vertex>=2)
            points[k]= -.3975 if vertex==0 or vertex==3 else -.3625
            points[k+1]=y[end]
            points[k+2]=z[end]
    return points^

def bind_market_jobs():
    state_set_int(65,find_draw("Factor slewing jib"))
    state_set_int(66,find_draw("Factor hoist cable"))
    state_set_int(67,find_draw("Factor lifting magnet"))
    state_set_int(68,find_draw("Factor copper winding"))
    state_set_int(69,find_draw("Factor scale pointer"))
    state_set_int(70,find_draw("Theatre supply reel"))
    state_set_int(71,find_draw("Theatre take-up reel"))
    state_set_int(72,find_draw("Theatre shutter spindle"))
    state_set_int(73,find_draw("Theatre projected swan"))
    state_set_int(74,find_draw("Projectionist gate loop"))
    state_set_int(75,find_draw("Factor measuring head"))
    state_set_int(76,find_draw("Factor amber optics"))
    state_set_int(77,find_draw("Factor cable sheave"))
    state_set_int(78,find_draw("Factor scale pan"))
    state_set_int(79,find_draw("Projectionist focus observer"))
    state_set_int(80,find_draw("Projectionist lens carrier"))
    state_set_int(81,find_draw("Projectionist film dancer"))
    state_set_int(82,find_draw("Projectionist blower"))

def stroke(t:Float32,start:Float32,end:Float32)->Float32:
    var u=max(Float32(0),min(Float32(1),(t-start)/(end-start)))
    return u*u*(3-2*u)

def run_market_job(room:Int,cz:Float32,time:Float32):
    if room==1:
        var t=time-12*floor(time/12)
        var yaw=stroke(t,2.0,4.3)-stroke(t,8.7,11.0)
        var angle=yaw*3.14159265
        var x=HOIST_X+JIB_REACH*det_sin(angle)
        var z=cz+HOIST_Z+JIB_REACH*det_cos(angle)
        var height=RACK_Y+(CARRY_Y-RACK_Y)*(stroke(t,.48,2)-stroke(t,11,11.96))
        height-=(CARRY_Y-SCALE_Y)*(stroke(t,4.3,5.4)-stroke(t,7.45,8.7))
        # The head detaches and clears the coil while the scale takes the load.
        var released=stroke(t,5.47,6.02)-stroke(t,6.80,7.36)
        # Spring deflection is shared by the tray and the suspended load.
        var weight=stroke(t,5.38,5.72)-stroke(t,7.40,7.65)
        var bounce=det_sin((t-5.38)*24)*stroke(t,5.38,5.52)*(1-stroke(t,5.52,6.12))
        var travel=.048*weight+.007*bounce
        height-=travel
        var hook=height+.391+.36*released
        var payoff=SHEAVE_Y-(hook+.144)
        var eye_yaw=-44+77*stroke(t,.28,1.30)+131*stroke(t,2.12,4.62)-131*stroke(t,8.72,11.0)-77*stroke(t,11.02,11.99)
        var eye_pitch=4-21*stroke(t,.55,2.0)+27*stroke(t,4.50,5.70)-18*stroke(t,7.60,8.70)+12*stroke(t,11.1,11.90)
        set_rotation(state_get_int(75),eye_pitch,eye_yaw,0)
        set_rotation(state_get_int(76),eye_pitch,eye_yaw,0)
        set_position(state_get_int(77),x-GROOVE_RADIUS*det_sin(angle),SHEAVE_Y,z-GROOVE_RADIUS*det_cos(angle))
        set_rotation(state_get_int(77),-payoff*57.29578/GROOVE_RADIUS,yaw*180,0)
        set_position(state_get_int(78),HOIST_X,SCALE_Y-travel,cz+HOIST_Z-JIB_REACH)
        set_rotation(state_get_int(65),0,yaw*180,0)
        set_position(state_get_int(66),x,SHEAVE_Y,z)
        set_scale(state_get_int(66),1,payoff,1)
        set_position(state_get_int(67),x,hook,z)
        set_position(state_get_int(68),x,height,z)
        set_rotation(state_get_int(69),0,0,-58*weight-6*bounce)
    elif room==5:
        var t=time-10*floor(time/10)
        var check=stroke(t,1.3,2.55)-stroke(t,6.1,7.8)
        var focus=stroke(t,2.6,4.2)-.32*stroke(t,4.4,5.35)-.68*stroke(t,7.8,9.1)
        var gate=stroke(t,.65,1.45)-stroke(t,1.45,2.30)
        set_rotation(state_get_int(79),4+33*gate-2*check,-51-66*gate-137*check,2*check)
        set_position(state_get_int(80),PROJECT_X+.0068*focus,1.37+.0015*focus,cz+PROJECT_Z-.53-.063*focus)
        set_rotation(state_get_int(80),1.36,-6.12,-28*focus)
        set_rotation(state_get_int(82),0,0,440*time)
        # At seven four-perf frames per second the 35 mm strip travels 133 mm/s.
        set_rotation(state_get_int(70),-25.401*time,0,0)
        set_rotation(state_get_int(71),42.336*time,0,0)
        # The three-lobed timing drive triggers the shutter once for each frame.
        set_rotation(state_get_int(72),-840*time,0,0)
        var pulse=det_sin(time*43.982297)
        var tension=3.4*pulse+1.1*det_sin(time*2.7)
        set_rotation(state_get_int(81),tension,0,0)
        var a=tension*.017453293
        var points=film_loop_positions(a)
        _=set_positions(state_get_int(74),0,Span(points))
        var cel=Int(floor(time*7))%FRAME_COUNT
        var u=Float32(cel%4)*.25
        var v=Float32(cel//4)/3
        var uv: Array[Float32,8]=[u+.001,v+.331,u+.249,v+.331,u+.249,v+.002,u+.001,v+.002]
        _=set_uvs(state_get_int(73),0,Span(uv))
