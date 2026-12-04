"""A free-steering gravel car with tyre slip, a handbrake and ordered timing gates."""
from std.math import sqrt, min, max
from flint.core.detmath import det_atan2 as atan2, det_sin as sin, det_cos as cos
from flint.core.math import Vec3
from flint.sketch.browser_storage import persistent_bytes
from flint.sketch.browser import state_get as get, state_set as put
from course import TAU, GATES, HALF_WIDTH, center, tangent, ground, pine_site, lane_point
from vehicle import bind_vehicle, pose, shadow

comptime STEP=Float32(1.0/90)
comptime SAMPLES=96
comptime MAX_OBSTACLES=300

def obstacles() -> Span[Float32, MutAnyOrigin]:
    return Span(unsafe_ptr=persistent_bytes().unsafe_ptr().unsafe_bitcast[Float32](),length=3*MAX_OBSTACLES)

def add_obstacle(points: Span[Float32, MutAnyOrigin],mut count: Int,x: Float32,z: Float32,radius: Float32):
    points[3*count]=x
    points[3*count+1]=z
    points[3*count+2]=radius*radius
    count+=1

def bake_obstacles():
    var points=obstacles()
    var count=0
    for i in range(240):
        var p=pine_site(i)
        if p.y < -50: continue
        add_obstacle(points,count,p.x,p.z,1.31)
    for i in range(GATES):
        for side in range(2):
            var p=lane_point(TAU*Float32(i)/GATES,6.3*Float32(2*side-1))
            add_obstacle(points,count,p.x,p.z,.82)
    for side in range(2):
        var p=lane_point(.145,7.6*Float32(2*side-1))
        add_obstacle(points,count,p.x,p.z,1.10)
    for i in range(16):
        if i==3 or i==6 or i==7 or i==12 or i==13:
            var side=Float32(-1 if i==6 or i==12 else 1)
            for k in range(3):
                var p=lane_point(TAU*Float32(i)/16+Float32(k-1)*.087,side*8.2)
                add_obstacle(points,count,p.x,p.z,.93)
    put(37,Float32(count))

def blocked(x: Float32,z: Float32) -> Bool:
    if ((x-62)/19)**2+((z-60)/12)**2<1 and ground(x,z)<4.1: return True
    var points=obstacles()
    for i in range(Int(get(37))):
        var dx=points[3*i]-x
        var dz=points[3*i+1]-z
        if dx*dx+dz*dz<points[3*i+2]: return True
    for i in range(3):
        var stack=lane_point(.19,12+Float32(i)*3)
        if abs(z-stack.z)<3.2 and x>stack.x-1.0 and x<stack.x+3.1: return True
    return False

def reset_at(gate: Int):
    var t=TAU*Float32(gate)/GATES
    var p=center(t)
    var f=tangent(t)
    var yaw=atan2(f.x,f.z)
    put(30,p.x)
    put(31,p.z)
    put(32,yaw)
    put(33,yaw)
    put(36,Float32(gate*SAMPLES//GATES))
    put(3,0)
    put(38,0)

def restart():
    for i in range(20): put(i,0)
    reset_at(0)
    put(0,1)

@export("flint_control")
def control(k: Int32,v: Float32) abi("C"):
    if k==0: restart()
    elif k>=1 and k<=3: put(Int(k)+6,v)
    elif k==4:
        if get(0)==1: put(0,3)
        elif get(0)==3: put(0,1)
    elif k==5 and get(0)==1:
        reset_at(Int(get(5)))
        put(1,get(1)+3)
        put(14,1.5)

@export("flint_read")
def read(k: Int32) abi("C") -> Float32:
    if k>=64 and k<192:
        var p=center(TAU*Float32((Int(k)-64)//2)/64)
        return p.x if k%2==0 else p.z
    if k==60: return 2
    return get(Int(k))

def road_distance(x: Float32,z: Float32) -> Float32:
    # Project onto nearby segments of a cached road polyline. The control order
    # remains independent of this projection so that shortcuts cannot skip gates.
    var nearest=Int(get(36))
    var best=Float32(1e9)
    var selected=nearest
    for offset in range(-3,4):
        var segment=(nearest+offset+SAMPLES)%SAMPLES
        var t=TAU*Float32(segment)/SAMPLES
        var p=center(t)
        var q=center(t+TAU/SAMPLES)
        var dx=q.x-p.x
        var dz=q.z-p.z
        var u=max(Float32(0),min(Float32(1),((x-p.x)*dx+(z-p.z)*dz)/(dx*dx+dz*dz)))
        var d=(x-p.x-u*dx)*(x-p.x-u*dx)+(z-p.z-u*dz)*(z-p.z-u*dz)
        if d<best:
            best=d
            selected=segment
    put(36,Float32(selected))
    return sqrt(best)

def tick():
    if get(0)!=1: return
    var speed=get(3)
    var x=get(30)
    var z=get(31)
    var yaw=get(32)
    var travel=get(33)
    var steer=get(7)
    var loose=get(9)>.5
    var brake=get(8)>.5
    var distance=road_distance(x,z)
    var goal=Float32(0) if brake else Float32(9.8) if distance>HALF_WIDTH else Float32(19.8) if loose else Float32(28.5)
    speed+=(goal-speed)*STEP*Float32(2.4 if brake else .82)
    var turn=get(38)
    var target_turn=steer*min(Float32(1),speed/5)*Float32(2.47 if loose else 1.6)
    turn+=(target_turn-turn)*min(Float32(1),STEP*6.5)
    yaw+=turn*STEP
    travel+=(yaw-travel)*min(Float32(1),STEP*Float32(1.8 if loose else 8.8))
    x+=sin(travel)*speed*STEP
    z+=cos(travel)*speed*STEP
    if distance>HALF_WIDTH-1 and blocked(x,z):
        x=get(30)-sin(travel)*.18
        z=get(31)-cos(travel)*.18
        speed=min(speed,Float32(2.3))
        put(15,.75)
    put(15,max(Float32(0),get(15)-STEP))
    put(30,x)
    put(31,z)
    put(32,yaw)
    put(33,travel)
    put(38,turn)
    var elapsed=get(1)+STEP
    var gates=Int(get(5))
    var t=TAU*Float32(gates+1)/GATES
    var gate=center(t)
    var f=tangent(t).normalized()
    var dx=x-gate.x
    var dz=z-gate.z
    var longitudinal=dx*f.x+dz*f.z
    # The car must cross the flag line in the forward direction within its posts.
    var previous=longitudinal-speed*STEP*(sin(travel)*f.x+cos(travel)*f.z)
    if previous<=0 and longitudinal>=0 and abs(dx*f.z-dz*f.x)<6.3:
        gates+=1
        put(5,Float32(gates))
        put(10,.95)
        if gates==GATES: put(0,2)
    if abs(x)>151 or abs(z)>151:
        reset_at(gates)
        elapsed+=3
        speed=0
        put(14,1.5)
    put(1,elapsed)
    put(2,Float32(gates)/GATES)
    put(3,speed)
    put(4,distance)
    put(10,max(Float32(0),get(10)-STEP))
    put(14,max(Float32(0),get(14)-STEP))

@export("flint_frame")
def frame(dt: Float32,time: Float32) abi("C"):
    if get(40)==0:
        bind_vehicle()
        bake_obstacles()
        reset_at(0)
        put(40,1)
    var left=get(16)+min(dt,Float32(.14))
    while left>=STEP:
        tick()
        left-=STEP
    put(16,left)
    var x=get(30)
    var z=get(31)
    var yaw=get(32)
    var y=ground(x,z)
    var fy=ground(x+sin(yaw),z+cos(yaw))-y
    var side=ground(x+cos(yaw),z-sin(yaw))-y
    pose(Vec3(x,y+.10,z),-atan2(fy,1)*57.29578,yaw*57.29578,atan2(side,1)*57.29578+get(38)*1.3)
    shadow(Vec3(x,y+.065,z),-atan2(fy,1)*57.29578,yaw*57.29578,atan2(side,1)*57.29578)
    var heading=get(33)*.78+yaw*.22
    var ex=x-sin(heading)*8.9
    var ez=z-cos(heading)*8.9
    put(20,ex)
    put(21,max(y+4.55,ground(ex,ez)+2.7))
    put(22,ez)
    put(23,x+sin(heading)*4.5)
    put(24,y+1.05+fy*3)
    put(25,z+cos(heading)*4.5)
