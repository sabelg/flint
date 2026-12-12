"""Harbor adventure simulation. Distances are metres, headings radians."""
from std.math import max, min, sqrt
from flint.core.detmath import det_sin as sin, det_cos as cos, det_atan2 as atan2
from flint.sketch.browser import find_draw, set_position, set_rotation, set_scale, state_get as get, state_set as put, state_get_int, state_set_int

from flint.sketch.browser_lights import set_sun_shadow

comptime STARTED=0
comptime ABOARD=1
comptime X=2
comptime Z=3
comptime BX=4
comptime BZ=5
comptime HEADING=6
comptime WATER=7
comptime TIMER=8
comptime FLAGS=9  # 1 heard, 2 bread delivered, 4 reached loft, 8 chart recovered
comptime ACTION=10
comptime VX=11
comptime VZ=12
comptime INPUT_X=13
comptime INPUT_Z=14
comptime PILOT_YAW=15
comptime CLOCK=16
comptime INIT=17
comptime EVENT=18
comptime RING_X=19
comptime RING_Z=20
comptime ACCUM=21
comptime PAUSED=22
comptime LIFTED=23
comptime BERTH=24
comptime GAIT_PHASE=25
comptime GAIT_WEIGHT=26
comptime HANDLES=32
comptime FLOAT_STATE=64
comptime CARGO_STATE=96
comptime STEP=Float32(1.0/60.0)
comptime HIGH=Float32(1.30)
comptime LOW=Float32(-1.05)


def initialize():
    if get(INIT)>0: return
    state_set_int(HANDLES,find_draw("Skiff"))
    state_set_int(HANDLES+1,find_draw("Pilot"))
    state_set_int(HANDLES+2,find_draw("Seated pilot"))
    state_set_int(HANDLES+3,find_draw("Port oar"))
    state_set_int(HANDLES+4,find_draw("Starboard oar"))
    state_set_int(HANDLES+5,find_draw("Sea"))
    state_set_int(HANDLES+6,find_draw("Water glints"))
    state_set_int(HANDLES+7,find_draw("Bell ripple"))
    state_set_int(HANDLES+8,find_draw("Quay bell"))
    state_set_int(HANDLES+9,find_draw("Foundry bell"))
    state_set_int(HANDLES+10,find_draw("Sleeve left"))
    state_set_int(HANDLES+11,find_draw("Thigh left"))
    state_set_int(HANDLES+12,find_draw("Boot left"))
    state_set_int(HANDLES+13,find_draw("Sleeve right"))
    state_set_int(HANDLES+14,find_draw("Thigh right"))
    state_set_int(HANDLES+15,find_draw("Boot right"))
    state_set_int(HANDLES+16,find_draw("Quay float"))
    state_set_int(HANDLES+17,find_draw("Lighthouse float"))
    state_set_int(HANDLES+18,find_draw("Foundry float"))
    for i in range(3):
        put(FLOAT_STATE+i*8,anchor_x(i))
        put(FLOAT_STATE+i*8+1,anchor_z(i))
        put(FLOAT_STATE+i*8+4,HIGH)
    state_set_int(HANDLES+19,find_draw("Quay fish box"))
    state_set_int(HANDLES+20,find_draw("Station fish box"))
    state_set_int(HANDLES+21,find_draw("Shore wash"))
    state_set_int(HANDLES+22,find_draw("Oar wake"))
    state_set_int(HANDLES+23,find_draw("Boot shadow"))
    put(CARGO_STATE,-10)
    put(CARGO_STATE+1,-4.85)
    put(CARGO_STATE+2,2.26)
    put(CARGO_STATE+7,8.1)
    put(CARGO_STATE+8,9.82)
    put(CARGO_STATE+9,2.26)
    _=set_sun_shadow(0,2,1,33,.56)
    put(X,-10)
    put(Z,-4)
    put(BX,-4.5)
    put(BZ,-4)
    put(HEADING,1.57)
    put(WATER,HIGH)
    put(PILOT_YAW,-2.65)
    put(INIT,1)


def near(x: Float32,z: Float32, px: Float32,pz: Float32,r: Float32) -> Bool:
    return (x-px)*(x-px)+(z-pz)*(z-pz)<r*r


def rect(x: Float32,z: Float32, left: Float32,right: Float32,back: Float32,front: Float32) -> Bool:
    return left<=x<=right and back<=z<=front


def land(x: Float32,z: Float32) -> Bool:
    # The sheltered center of each island is walkable. Keep the cottage walls
    # and lighthouse base solid at the same coordinates as the Blender models.
    var village=((x+23)/6.5)**2+((z+1)/8.9)**2<1
    if village:
        return not (rect(x,z,-21.8,-18.2,-.1,3.3) or rect(x,z,-27.1,-22.9,1.9,5.6)
            or rect(x,z,-26.7,-23.3,-3.7,-.4) or rect(x,z,-22.6,-19.4,-10.7,-7.3))
    var station=((x-19)/5.9)**2+((z-16)/6.5)**2<1
    if station: return not near(x,z,19,16,2.55) and not rect(x,z,15.1,17.7,11.95,14.95)
    return (rect(x,z,-18.4,-6.15,-5.23,-2.78) or rect(x,z,-20,-17,-6.8,-2.8)
        or rect(x,z,3.7,16.7,9.26,11.74) or rect(x,z,14.3,17.8,8.8,11.74)
        or rect(x,z,14.7,17.4,-7.55,-4.45))


def navigable(x: Float32,z: Float32) -> Bool:
    if not rect(x,z,-29,29,-18,26): return False
    if ((x+23)/9.4)**2+((z+1)/12.8)**2<1 or ((x-19)/8.4)**2+((z-16)/8.9)**2<1: return False
    if rect(x,z,-20,-5.75,-5.77,-2.24) or rect(x,z,3.16,17.3,8.72,12.24): return False
    if rect(x,z,5.60,18.7,-9,-3):
        if not rect(x,z,5.60,13.96,-7.38,-4.62): return False
        if x<7.28 and get(WATER)>-.38: return False
    return True


def available() -> Int:
    var x=get(X)
    var z=get(Z)
    var flags=Int(get(FLAGS))
    if get(ABOARD)>0:
        if flags&4 and not flags&8 and get(WATER)<-.45 and near(x,z,-11,-6.25,2.8): return 8
        if x>12 and rect(x,z,11.9,14.1,-7.4,-4.6) and get(WATER)>.99 and get(LIFTED)>0: return 6
        if near(x,z,-4.8,-4,2.45): return 3
        if near(x,z,2.55,10.5,2.8): return 4
        if near(x,z,5,-7.4,4.5) or near(x,z,-9,-4,5.4): return 1
        return 0
    if near(x,z,-6.2,-4,1.54) or near(x,z,3.8,10.5,1.65) or x>=14.6 and z<0: return 2
    if near(x,z,9,10.7,2.0): return 5
    if near(x,z,-9,-3.4,2.85): return 1
    return 0


def stop_motion():
    put(VX,0)
    put(VZ,0)
    put(INPUT_X,0)
    put(INPUT_Z,0)


def act():
    var action=available()
    var flags=Int(get(FLAGS))
    if action==0: return
    if action==1:
        put(RING_X,Float32(-9) if get(X)<0 else 5.9)
        put(RING_Z,-2.72 if get(X)<0 else Float32(-8.32))
        put(TIMER,15)
        put(FLAGS,Float32(flags|1))
    elif action==2:
        if get(X)>14:
            put(BX,13.4)
            put(BZ,-6)
        elif get(Z)>0:
            put(BX,2.45)
            put(BZ,10.5)
        else:
            put(BX,-4.5)
            put(BZ,-4)
        put(ABOARD,1)
        put(X,get(BX))
        put(Z,get(BZ))
    elif action==3 or action==4 or action==6:
        put(ABOARD,0)
        put(BERTH,Float32(action))
        if action==3:
            put(X,-6.55)
            put(Z,-4)
        elif action==4:
            put(X,4.2)
            put(Z,10.5)
        else:
            put(X,15.15)
            put(Z,-6)
            put(FLAGS,Float32(flags|4))
    elif action==5: put(FLAGS,Float32(flags|2))
    elif action==8: put(FLAGS,Float32(flags|8))
    put(EVENT,get(EVENT)+1)
    stop_motion()


@export("flint_control")
def control(key: Int32,value: Float32) abi("C"):
    initialize()
    if key==0: put(STARTED,1)
    elif key==1: put(INPUT_X,min(Float32(1),max(Float32(-1),value)))
    elif key==2: put(INPUT_Z,min(Float32(1),max(Float32(-1),value)))
    elif key==3 and get(STARTED)>0 and get(PAUSED)==0: act()
    elif key==4:
        put(PAUSED,value)
        stop_motion()
    elif key==5:
        # Safe harbor return also recovers an abandoned or beached boat.
        put(BERTH,3)
        put(ABOARD,0)
        put(X,-10)
        put(Z,-4)
        put(BX,-4.5)
        put(BZ,-4)
        put(TIMER,0)
        put(WATER,HIGH)
        put(LIFTED,0)
        stop_motion()
    elif key==6 and get(STARTED)==0 and value>=0 and value<=15:
        put(FLAGS,Float32(Int(value)))
    elif key==7 and get(STARTED)==0:
        if value==4:
            put(BERTH,4)
            put(X,4.2)
            put(Z,10.5)
            put(BX,2.45)
            put(BZ,10.5)
        elif value==6 and Int(get(FLAGS))&4:
            put(BERTH,6)
            put(X,15.15)
            put(Z,-6)
            put(BX,13.4)
            put(BZ,-6)
            put(LIFTED,1)


@export("flint_read")
def read(key: Int32) abi("C") -> Float32:
    return get(Int(key))



# Each mooring is a damped horizontal tether and a spring-supported vertical
# body. Contact uses relative velocity so a receding hull adds no further kick.
def anchor_x(i: Int) -> Float32:
    if i==0: return -3.4
    if i==1: return .7
    return 4


def anchor_z(i: Int) -> Float32:
    if i==0: return -1.9
    if i==1: return 7.6
    return -9.7


def update_floats():
    for i in range(3):
        var k=FLOAT_STATE+i*8
        var x=get(k)
        var z=get(k+1)
        var t=get(CLOCK)
        var vx=get(k+2)+STEP*((anchor_x(i)-x)*2.8-get(k+2)*1.4+.13*sin(t*1.5+Float32(i)))
        var vz=get(k+3)+STEP*((anchor_z(i)-z)*2.8-get(k+3)*1.4+.09*cos(t*1.2+Float32(i)))
        var vz_up=get(k+5)
        var heel_v=get(k+7)
        # Closest point on the skiff centreline approximates its long hull.
        var h=get(HEADING)
        var fx=sin(h)
        var fz=cos(h)
        var proj=max(Float32(-1.04),min(Float32(1.19),(x-get(BX))*fx+(z-get(BZ))*fz))
        var dx=x-get(BX)-fx*proj
        var dz=z-get(BZ)-fz*proj
        var dist=sqrt(dx*dx+dz*dz)
        if dist<1.18 and get(ABOARD)>0:
            if dist<.001:
                dx=fz
                dz=-fx
            else:
                dx/=dist
                dz/=dist
            var approach=max(Float32(0),(get(VX)-vx)*dx+(get(VZ)-vz)*dz)
            var impulse=(1.18-dist)*STEP*40+approach*.36
            vx+=dx*impulse
            vz+=dz*impulse
            put(VX,get(VX)-dx*impulse*.08)
            put(VZ,get(VZ)-dz*impulse*.08)
            heel_v+=(dx*.72+dz*.28)*impulse*.56
            vz_up-=impulse*.16
        var swell=get(WATER)+.055*sin(t*2+x*.48+z*.23)
        vz_up+=STEP*(19*(swell-get(k+4))-4.2*vz_up)
        heel_v+=STEP*(-12*get(k+6)-2.7*heel_v+.28*sin(t*2.4+Float32(i)))
        put(k,x+vx*STEP)
        put(k+1,z+vz*STEP)
        put(k+2,vx)
        put(k+3,vz)
        put(k+4,get(k+4)+vz_up*STEP)
        put(k+5,vz_up)
        put(k+6,get(k+6)+heel_v*STEP)
        put(k+7,heel_v)



def update_cargo():
    for i in range(2):
        var k=CARGO_STATE+i*7
        var x=get(k)
        var z=get(k+1)
        var y=get(k+2)
        var vx=get(k+3)
        var vz=get(k+4)
        var vy=get(k+5)
        var aboard=get(ABOARD)>0
        var dx=x-get(X)
        var dz=z-get(Z)
        var distance=sqrt(dx*dx+dz*dz)
        var radius=Float32(1.3) if aboard else Float32(.70)
        var player_height=get(WATER)+.15 if aboard else Float32(2.26)
        if distance<radius and abs(y-player_height)<.65:
            var nx=dx/max(Float32(.001),distance)
            var nz=dz/max(Float32(.001),distance)
            var pvx=get(VX) if aboard else get(INPUT_X)*3.6
            var pvz=get(VZ) if aboard else get(INPUT_Z)*3.6
            var push=(radius-distance)*16*STEP+max(Float32(0),(pvx-vx)*nx+(pvz-vz)*nz)*.68
            vx+=nx*push
            vz+=nz*push
            put(k+6,get(k+6)+.045*push*(nx-nz))
            if aboard:
                put(VX,get(VX)-nx*push*.06)
                put(VZ,get(VZ)-nz*push*.06)
        var nx=x+vx*STEP
        var nz=z+vz*STEP
        var support=land(nx,nz) or rect(nx,nz,-19,-6,-5.45,-2.55) or rect(nx,nz,3.5,17,9.05,11.95)
        var deck=support and y>=2.20
        # Stop a floating box at a shoreline. The piers themselves are open below deck.
        if not deck and land(nx,nz) and not land(x,z):
            nx=x
            nz=z
            vx*=Float32(-.22)
            vz*=Float32(-.22)
        if deck:
            y=2.26
            vy=0
            vx*=1-5.4*STEP
            vz*=1-5.4*STEP
        else:
            var surface=get(WATER)+.045*sin(get(CLOCK)*1.7+nx*.3)
            var depth=max(Float32(0),surface+.22-y)
            vy+=STEP*(-9.81+depth*49-min(Float32(1),depth*8)*vy*5.6)
            y+=vy*STEP
            var drag=min(Float32(1),depth*7)*1.45*STEP
            vx*=1-drag
            vz*=1-drag
        put(k,nx)
        put(k+1,nz)
        put(k+2,y)
        put(k+3,vx)
        put(k+4,vz)
        put(k+5,vy)


def tick():
    put(CLOCK,get(CLOCK)+STEP)
    var timer=max(Float32(0),get(TIMER)-STEP)
    put(TIMER,timer)
    var target=LOW if timer>3.5 else HIGH
    var delta=max(-STEP*.93,min(STEP*.93,target-get(WATER)))
    put(WATER,get(WATER)+delta)
    var ix=get(INPUT_X)
    var iz=get(INPUT_Z)
    var norm=max(Float32(1),sqrt(ix*ix+iz*iz))
    var x=get(X)
    var z=get(Z)
    if get(ABOARD)>0:
        var vx=get(VX)+(ix/norm*5.4-get(VX))*STEP*1.8
        var vz=get(VZ)+(iz/norm*5.4-get(VZ))*STEP*1.8
        if navigable(x+vx*STEP,z): x+=vx*STEP
        else: vx=0
        if navigable(x,z+vz*STEP): z+=vz*STEP
        else: vz=0
        if abs(vx)+abs(vz)>.13:
            var h=get(HEADING)
            var gap=atan2(vx,vz)-h
            put(HEADING,h+atan2(sin(gap),cos(gap))*STEP*5)
        put(VX,vx)
        put(VZ,vz)
        put(BX,x)
        put(BZ,z)
        if x<6: put(LIFTED,0)
        elif x>8 and rect(x,z,8,14,-7.4,-4.6) and get(WATER)<-.3: put(LIFTED,1)
    else:
        if abs(ix)+abs(iz)>.01:
            var yaw=get(PILOT_YAW)
            var turn=atan2(ix,iz)-yaw
            put(PILOT_YAW,yaw+atan2(sin(turn),cos(turn))*min(Float32(1),STEP*16))
        var dx=ix/norm*3.6*STEP
        var dz=iz/norm*3.6*STEP
        if land(x+dx,z): x+=dx
        if land(x,z+dz): z+=dz
    var travelled=sqrt((x-get(X))**2+(z-get(Z))**2) if get(ABOARD)==0 else Float32(0)
    var weight=min(Float32(1),travelled/(STEP*3.6))
    put(GAIT_WEIGHT,get(GAIT_WEIGHT)+(weight-get(GAIT_WEIGHT))*STEP*14)
    put(GAIT_PHASE,(get(GAIT_PHASE)+travelled*3.65)%Float32(6.2831853))
    put(X,x)
    put(Z,z)
    update_floats()
    update_cargo()
    put(ACTION,Float32(available()))


def pose(slot: Int,x: Float32,y: Float32,z: Float32,yaw: Float32,roll: Float32=0):
    var handle=state_get_int(HANDLES+slot)
    set_position(handle,x,y,z)
    set_rotation(handle,0,yaw*57.29578,roll)



def limb(slot: Int,side_offset: Float32,forward: Float32,y: Float32,yaw: Float32,pitch: Float32):
    var handle=state_get_int(HANDLES+slot)
    set_position(handle,get(X)+cos(yaw)*side_offset+sin(yaw)*forward,y,
                 get(Z)-sin(yaw)*side_offset+cos(yaw)*forward)
    set_rotation(handle,-pitch*57.29578,yaw*57.29578,0)


def walk_pose(shore: Float32, ride: Bool):
    var phase=get(GAIT_PHASE)
    var blend=get(GAIT_WEIGHT)
    var yaw=get(PILOT_YAW)
    var hip=shore+.014*blend*cos(phase*2) if not ride else Float32(-8)
    var sway=blend*.025*cos(phase)
    var breath=.007*sin(get(CLOCK)*1.9)
    pose(1,get(X)+cos(yaw)*sway,hip+breath,get(Z)-sin(yaw)*sway,yaw,blend*1.8*cos(phase))
    for i in range(2):
        var side=Float32(2*i-1)
        var beat=side*sin(phase)
        var thigh=blend*(.53*beat+.08)
        var swing=thigh-blend*(.09+.78*max(Float32(0),-side*cos(phase)))
        var offset=side*.148+sway
        var hip_y=hip+.818
        limb(10+i*3,side*.288+sway,.008,hip+1.425+breath,yaw,-beat*.48*blend+.045)
        limb(11+i*3,offset,0,hip_y,yaw,thigh)
        limb(12+i*3,offset,.396*sin(thigh),hip_y-.396*cos(thigh),yaw,swing)


def animate():
    var t=get(CLOCK)
    var h=get(HEADING)
    var x=get(BX)
    var z=get(BZ)
    var water=get(WATER)
    var y=water+.04+.035*sin(t*2)
    var ride=get(ABOARD)>0
    pose(0,x,y,z,h,1.2*sin(t*2.2))
    var shore=Float32(2.04)
    if get(X)>14 and get(Z)<0: shore=2.2+min(Float32(1.15),(get(X)-14.7)*.55)
    walk_pose(shore,ride)
    pose(23,get(X),Float32(-8) if ride else shore+.012,get(Z),get(PILOT_YAW))
    for i in range(3):
        var k=FLOAT_STATE+i*8
        pose(16+i,get(k),get(k+4),get(k+1),0,get(k+6)*57.29578)
    for i in range(2):
        var k=CARGO_STATE+i*7
        pose(19+i,get(k),get(k+2),get(k+1),get(k+6))
    pose(2,x,y-.42 if ride else Float32(-8),z,h)
    var strength=min(Float32(1),(abs(get(VX))+abs(get(VZ)))*.28)
    for i in range(2):
        var side=Float32(2*i-1)
        if ride:
            var shoulder=side*.288
            var sleeve_pitch=.70+strength*.34*sin(t*5)
            limb(10+i*3,shoulder,.014,y+.955,h,sleeve_pitch)
        var aft=Float32(.06)
        pose(3+i,x+side*.78*cos(h)+aft*sin(h),y+.47,z-side*.78*sin(h)+aft*cos(h),
             h+side*.37*sin(t*5)*strength,side*(5+12*cos(t*5)*strength))
    pose(21,.05*sin(t*1.1),water+.03,.07*cos(t*.95),0)
    pose(22,x,water+.046 if ride and strength>.07 else Float32(-6),z,h)
    set_scale(state_get_int(HANDLES+22),1,1,.55+strength*.85)
    var ring_age=15-get(TIMER)
    var swing=max(Float32(0),1-ring_age*.25)*sin(ring_age*9)*21
    pose(8,-9,4.79,-2.72,0,swing if get(RING_X)<0 else Float32(0))
    pose(9,5.9,4.87,-8.32,0,swing if get(RING_X)>0 else Float32(0))
    pose(5,0,water,0,0)
    pose(6,.25*sin(t*.7),water+.024,.09*cos(t*.6),0)
    var r=max(Float32(.03),(15-get(TIMER))*4)
    pose(7,get(RING_X),water+.045 if get(TIMER)>10 else Float32(-5),get(RING_Z),0)
    set_scale(state_get_int(HANDLES+7),r,1,r)


@export("flint_frame")
def frame(dt: Float32,time: Float32) abi("C"):
    initialize()
    if get(STARTED)>0 and get(PAUSED)==0:
        var left=get(ACCUM)+min(Float32(.15),max(Float32(0),dt))
        while left>=STEP:
            tick()
            left-=STEP
        put(ACCUM,left)
    animate()
