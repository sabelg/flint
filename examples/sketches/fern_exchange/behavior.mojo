"""Walk the connected city and inspect the nursery keeper in the Exchange."""
from city_route import LAST_WALK_Z, ROOM_COUNT, START_WALK_Z, district_at, floor_height, lane_width, room_center
from hydraulic_flow import flow_cascades
from market_jobs import bind_market_jobs, run_market_job
from hydro_jobs import bind_hydro_jobs, run_hydro_job
from garden_jobs import bind_garden_jobs, run_garden_job
from flint.core.detmath import det_atan2, det_cos, det_sin
from std.math import abs, max, min, sqrt
from gait import bind_gait, walk_pose
from flint.sketch.browser import find_draw, set_position, set_rotation, state_get, state_get_int, state_set, state_set_int
from flint.sketch.browser_lights import add_point_light, set_point_light, set_sun_shadow

comptime X=0
comptime Z=1
comptime TARGET_X=2
comptime TARGET_Z=3
comptime AXIS_X=4
comptime AXIS_Z=5
comptime INSPECT=6
comptime AUTO=7
comptime GUIDE=12
comptime PENDING_X=13
comptime MOTION=14
comptime SHADOW_BAND=16
comptime WATER_DRAW=50
comptime WHEEL_DRAW=51
comptime TROLLEY=52
comptime OPTICS=53
comptime FIRST_AXLE=54
comptime RANGE_LIGHT=56
comptime TURRET=57
comptime LAST_ROOM=58
comptime JOB_EPOCH=59
comptime SCAN_ANGLE=60
comptime WATCH=61

# The four-wheel reversible drive coasts to its mark and keeps its optics on the curb.
comptime CART_X=45
comptime CART_Z=46
comptime CART_VX=47
comptime CART_VZ=48
comptime CART_YAW=49
comptime CART_TRAVEL=62
comptime CART_PITCH=63

def inspector_pose(x:Float32,z:Float32,dt:Float32):
    var h=max(Float32(0),min(Float32(.1),dt))
    var approach=max(Float32(0),min(Float32(1),(-z-22.45)/3))
    var target_x=3.86+(1.12+.27*x-3.86)*approach
    var target_z=min(Float32(-20.60),z+1.85)
    var px=state_get(CART_X)
    var pz=state_get(CART_Z)
    var vx=state_get(CART_VX)
    var vz=state_get(CART_VZ)
    # A critically damped carriage, with an acceleration limit at takeoff and braking.
    var ax=max(Float32(-5),min(Float32(5),20*(target_x-px)-9*vx))
    var az=max(Float32(-5),min(Float32(5),20*(target_z-pz)-9*vz))
    vx+=ax*h
    vz+=az*h
    px+=vx*h
    pz+=vz*h
    state_set(CART_X,px)
    state_set(CART_Z,pz)
    state_set(CART_VX,vx)
    state_set(CART_VZ,vz)
    var heading=state_get(CART_YAW)
    if vx*vx+vz*vz>.0064:
        var sign:Float32=-1 if vz<0 else 1
        var desired=max(Float32(-.74),min(Float32(.74),det_atan2(sign*vx,max(Float32(.025),abs(vz)))))
        heading+=max(-1.8*h,min(1.8*h,desired-heading))
    state_set(CART_YAW,heading)
    var sn=det_sin(heading)
    var cs=det_cos(heading)
    var forward=vx*sn+vz*cs
    var travel=state_get(CART_TRAVEL)+forward*h
    state_set(CART_TRAVEL,travel)
    var pitch=state_get(CART_PITCH)
    pitch+=(.34*(ax*sn+az*cs)-pitch)*min(Float32(1),h*6)
    state_set(CART_PITCH,pitch)
    var roll=.24*(ax*cs-az*sn)
    var ground=floor_height(pz)
    var body=state_get_int(TROLLEY)
    set_position(body,px,ground,pz)
    set_rotation(body,pitch,heading*57.29578,roll)
    var yaw=heading+state_get(SCAN_ANGLE)
    var hx=px+.16*sn
    var hz=pz+.16*cs
    var head=state_get_int(TURRET)
    var lenses=state_get_int(OPTICS)
    set_position(head,hx,ground+.982,hz)
    set_position(lenses,hx,ground+.982,hz)
    set_rotation(head,.35*pitch,yaw*57.29578,0)
    set_rotation(lenses,.35*pitch,yaw*57.29578,0)
    _=set_point_light(state_get_int(RANGE_LIGHT),hx+.38*det_sin(yaw),ground+1.08,hz+.38*det_cos(yaw),.75,.92,.87,2.9,2.6)
    for axle in range(2):
        var offset=Float32(2*axle-1)*.41
        var handle=state_get_int(FIRST_AXLE+axle)
        set_position(handle,px+offset*sn,ground+.198,pz+offset*cs)
        set_rotation(handle,travel*298.42,heading*57.29578,0)

comptime KX=Float32(.25)
comptime KZ=Float32(-1.85)

def init():
    if state_get_int(20): return
    state_set_int(20,1)
    state_set_int(21,find_draw("Surveyor"))
    state_set(GUIDE,-1)
    state_set_int(WATER_DRAW,find_draw("Spillway cascades"))
    state_set_int(WHEEL_DRAW,find_draw("Garden millwheel"))
    state_set_int(RANGE_LIGHT,add_point_light(3.86,1.08,-20.02,.75,.92,.87,2.9,2.6))
    state_set_int(TROLLEY,find_draw("Line inspector"))
    state_set_int(OPTICS,find_draw("Inspector rangefinder"))
    for axle in range(2): state_set_int(FIRST_AXLE+axle,find_draw("Inspector wheelset",axle))
    state_set_int(TURRET,find_draw("Inspector optical turret"))
    state_set(CART_X,3.86)
    state_set(CART_Z,-20.60)
    bind_market_jobs()
    bind_hydro_jobs()
    bind_garden_jobs()
    bind_gait()
    walk_pose(-.80,2.50,0,0,0)
    state_set(X,-.80)
    state_set(Z,2.50)
    state_set(TARGET_X,-.80)
    state_set(TARGET_Z,2.50)
    _=set_sun_shadow(0,1,-2,13,.88)

def near()->Bool:
    var x=state_get(X)-KX
    var z=state_get(Z)-KZ
    return x*x+z*z<4.41

@export("flint_control")
def control(key: Int32,value: Float32) abi("C"):
    init()
    # The contact review seeks the same absolute-time job pose as the live city.
    if key==14:
        run_garden_job(6,room_center(6),value)
        return
    if key==15:
        set_position(find_draw("Induction test bus"),4.94,.38,room_center(6)+1.77+value)
        return
    if key==8:
        state_set(INSPECT,0)
        return
    if state_get(INSPECT)>0: return
    if key==12:
        state_set(MOTION,value)
    elif key==13:
        state_set(WATCH,value)
    elif key==11:
        state_set(TARGET_X,state_get(X))
        state_set(TARGET_Z,state_get(Z))
        state_set(AXIS_X,0)
        state_set(AXIS_Z,0)
        state_set(AUTO,0)
        state_set(GUIDE,-1)
    elif key==10:
        var destination=Int(value)
        if destination<0 or destination>=ROOM_COUNT or abs(destination-district_at(state_get(Z)))!=1: return
        state_set(GUIDE,value)
        state_set(AUTO,0)
        state_set(AXIS_X,0)
        state_set(AXIS_Z,0)
        state_set(TARGET_X,Float32(-.80) if destination==0 else 0)
        state_set(TARGET_Z,2.50 if destination==0 else room_center(destination))
    elif key==9:
        if district_at(state_get(Z))!=0: return
        state_set(GUIDE,-1)
        if near():
            state_set(INSPECT,1)
        else:
            state_set(TARGET_X,KX)
            state_set(TARGET_Z,KZ+1.60)
            state_set(AUTO,1)
    elif key==2:
        state_set(PENDING_X,value)
    elif key==3:
        var tx=state_get(PENDING_X)
        if value<LAST_WALK_Z or value>START_WALK_Z or abs(tx)>lane_width(value)+.20: return
        var width=lane_width(value)
        state_set(TARGET_X,max(-width,min(width,tx)))
        state_set(TARGET_Z,value)
        state_set(GUIDE,-1)
        state_set(AUTO,0)
    elif key==4 or key==5:
        state_set(Int(key),value)
        if value!=0:
            state_set(AUTO,0)
            state_set(GUIDE,-1)

@export("flint_read")
def read(key: Int32) abi("C")->Float32:
    init()
    if key==9: return Float32(Int(near()))
    if key==10: return Float32(district_at(state_get(Z)))
    if key==11: return floor_height(state_get(Z))
    return state_get(Int(key))

@export("flint_frame")
def frame(dt: Float32,time: Float32) abi("C"):
    init()
    if state_get(INSPECT)>0:
        walk_pose(state_get(X),state_get(Z),0,0,dt)
        return
    var x=state_get(X)
    var z=state_get(Z)
    var band=Int(z/6)
    if band!=state_get_int(SHADOW_BAND):
        _=set_sun_shadow(0,1,z-2,14,.88)
        state_set_int(SHADOW_BAND,band)
    var room=district_at(z)
    var entered=room!=state_get_int(LAST_ROOM)
    if entered:
        state_set_int(LAST_ROOM,room)
        state_set(JOB_EPOCH,time)
    var working=state_get(MOTION)>0 or state_get(WATCH)>0
    if room>0 and (working or entered):
        var work_time=max(Float32(0),time-state_get(JOB_EPOCH))
        var center=room_center(room)
        if room==1 or room==5: run_market_job(room,center,work_time)
        elif room==2 or room==3: run_hydro_job(room,center,work_time)
        else: run_garden_job(room,center,work_time)
        # Hold on a reading, then pick up the next one. The head leads the chassis.
        var sweep=det_sin(work_time*.92)
        var glance=sweep*(1.50-.50*sweep*sweep)
        state_set(SCAN_ANGLE,.67*glance+.045*det_sin(work_time*2.76))
    if working:
        if room==3: flow_cascades(state_get_int(WATER_DRAW),time)
        elif room==4: set_rotation(state_get_int(WHEEL_DRAW),0,0,time*5)
    var dx=state_get(AXIS_X)
    var dz=state_get(AXIS_Z)
    var step=max(Float32(0),min(Float32(.10),dt))*2.4
    if dx==0 and dz==0:
        dx=state_get(TARGET_X)-x
        dz=state_get(TARGET_Z)-z
        var remaining=sqrt(dx*dx+dz*dz)
        if remaining<.025:
            state_set(GUIDE,-1)
            if room>0 and (working or entered): inspector_pose(x,z,dt)
            walk_pose(x,z,0,0,dt)
            if state_get(AUTO)>0 and near():
                state_set(AUTO,0)
                state_set(INSPECT,1)
            return
        step=min(step,remaining)
    # Route clicks around the chassis when the straight aisle path crosses it.
    if state_get(AXIS_X)==0 and state_get(AXIS_Z)==0:
        var len2=dx*dx+dz*dz
        var t=max(Float32(0),min(Float32(1),((KX-x)*dx+(KZ-z)*dz)/len2))
        var cx=x+t*dx-KX
        var cz=z+t*dz-KZ
        if t>0 and cx*cx+cz*cz<1.28:
            # Select the nearer of the two tangents to the keeper's clearance circle.
            var rx=x-KX
            var rz=z-KZ
            var radius=max(Float32(.001),sqrt(rx*rx+rz*rz))
            var side: Float32=1 if rx*dz-rz*dx>=0 else -1
            var tangent=min(Float32(1),1.16/radius)
            var inward=sqrt(max(Float32(0),1-tangent*tangent))
            dx=(-rx*inward-side*rz*tangent)/radius
            dz=(-rz*inward+side*rx*tangent)/radius
    var length=max(Float32(.001),sqrt(dx*dx+dz*dz))
    var nz=max(LAST_WALK_Z,min(START_WALK_Z,z+dz*step/length))
    var width=lane_width(nz)
    var nx=max(-width,min(width,x+dx*step/length))
    var rx=nx-KX
    var rz=nz-KZ
    var dist=sqrt(rx*rx+rz*rz)
    if dist<1.12 and dist>.001:
        nx=KX+1.12*rx/dist
        nz=KZ+1.12*rz/dist
    state_set(X,nx)
    state_set(Z,nz)
    if state_get(AXIS_X)!=0 or state_get(AXIS_Z)!=0:
        state_set(TARGET_X,nx)
        state_set(TARGET_Z,nz)
    inspector_pose(nx,nz,dt)
    walk_pose(nx,nz,nx-x,nz-z,dt)
