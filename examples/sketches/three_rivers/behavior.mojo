"""Settlement economy, timed activities and seasonal scene composition in Flint WASM."""
from std.math import abs, max, min, sqrt
from flint.core.math import Vec3
from work_motion import BUILD, SOW, HARVEST, FISH, REEL, TRACKING, CARRY, QUARRY, TIMBER_RUN, WORK, WORK_LEFT, WORK_TARGET, SPOON, MALLET, LOGS, bind_workers, work_for, park, cook_pose, task_pose, resident_clip, REST, WALK, RESIDENT
from flint.core.detmath import det_sin, det_cos, det_atan2
from flint.sketch.browser import find_draw, set_position, set_rotation, set_scale, state_get, state_get_int, state_set, state_set_int
from flint.sketch.browser_lights import set_sun_shadow

# Save slots 1..20: style, timber, stone, 3 crops, fish, game, meals, coins,
# wall, 4 lots, 3 growing cycles, kitchen countdown and servings in the pot.
comptime MODE=21
comptime LOT=22
comptime MESSAGE=23
comptime CLOCK=24
comptime CAST=25
comptime TRACK=26
comptime GATHER_DELAY=27
comptime MAP=28
comptime SCHOOL=29
comptime TRAIL=30
comptime WILDLIFE=165
comptime PEOPLE=RESIDENT
comptime FIRE=169
comptime STAKES=170
comptime FLOAT=171

def number(slot: Int) -> Int:
    return Int(state_get(slot))

def add(slot: Int,amount: Float32):
    state_set(slot,min(Float32(9999),state_get(slot)+amount))

def lot_x(i: Int) -> Float32:
    if i==0: return 5.96
    if i==1: return -5.75
    if i==2: return .8
    return 6.0

def lot_z(i: Int) -> Float32:
    if i==0: return -3.65
    if i==1: return -6.95
    if i==2: return -7.18
    return .86

def display(slot: Int,x: Float32,z: Float32,active: Bool):
    set_position(state_get_int(slot),x,Float32(0 if active else -130),z)

def compose():
    var style=number(1)
    var region=number(MAP)
    for k in range(3):
        display(183+k,0,0,k==region)
        display(180+k,0,0,k==region)
        display(70+k,0,0,k==region)
        display(73+k,0,0,k==style)
        for i in range(4):
            var id=k*4+i
            display(80+id,lot_x(i),lot_z(i),style==k and number(12+i)==1)
            display(92+id,lot_x(i),lot_z(i),style==k and number(12+i)==2)
    display(105,0,0,number(11)==1)
    var lot=number(LOT)
    display(STAKES,lot_x(lot),lot_z(lot),number(MODE)==1)

def start(region: Int):
    for i in range(1,31):
        state_set(i,0)
    state_set(MAP,Float32(region))
    state_set(1,Float32(region))
    state_set(2,9)
    state_set(3,5)
    state_set(4,2)
    state_set(5,1)
    state_set(16,13)
    state_set(17,5)
    state_set(18,1)
    state_set(33,-2.4)
    state_set(34,-1.1)
    state_set(35,0)
    state_set(WORK,0)
    state_set(WORK_LEFT,0)
    compose()

def initialize():
    if state_get(0)==1: return
    state_set(0,1)
    for i in range(3):
        state_set_int(183+i,find_draw("Woodland",i))
        state_set_int(180+i,find_draw("Valley floor",i))
        state_set_int(70+i,find_draw("Valley",i))
        state_set_int(73+i,find_draw("Village",i))
        state_set_int(110+i,find_draw("Field",i))
        state_set_int(PEOPLE+i,find_draw("Villager",i))
    for i in range(6):
        state_set_int(190+i,find_draw("Woodsmoke",i))
    for i in range(12):
        state_set_int(80+i,find_draw("Cottage",i))
        state_set_int(92+i,find_draw("Granary",i))
    state_set_int(105,find_draw("Town wall"))
    state_set_int(WILDLIFE,find_draw("Boar"))
    state_set_int(FIRE,find_draw("Fire"))
    state_set_int(STAKES,find_draw("Survey stakes"))
    state_set_int(FLOAT,find_draw("Fishing float"))
    _=set_sun_shadow(0,0,-1,14,.68)
    bind_workers()
    start(0)

def build(kind: Int):
    var target=12+number(LOT)
    if kind==3: target=11
    if number(target)>0:
        state_set(MESSAGE,2)
        return
    var wood=6 if kind==1 else (4 if kind==2 else 10)
    var stone=2 if kind==1 else (2 if kind==2 else 8)
    if number(2)<wood or number(3)<stone:
        state_set(MESSAGE,3)
        return
    add(2,-Float32(wood))
    add(3,-Float32(stone))
    state_set(target,Float32(1 if kind==3 else kind))
    state_set(MESSAGE,1)
    work_for(BUILD,4 if kind==3 else number(LOT))
    compose()

def crew_bonus(kind: Int) -> Int:
    var n=0
    for i in range(4):
        if number(12+i)==kind: n+=1
    return n

def farm(i: Int):
    var age=state_get(16+i)
    if age==0:
        state_set(16+i,1)
        state_set(MESSAGE,4)
        work_for(SOW,i)
    elif age>=13:
        add(4+i,Float32(3+crew_bonus(2)))
        state_set(16+i,0)
        state_set(MESSAGE,5)
        work_for(HARVEST,i)
    else:
        state_set(MESSAGE,6)

def outing_phase(timer: Int) -> Int:
    var age=state_get(timer)
    if age==0: return 0
    var opening=Float32(1.35) if timer==CAST else Float32(1.95)
    if age<opening: return 1
    if age<=opening+2: return 2
    return 3

def outing(timer: Int,cooldown: Int,reward: Int):
    if state_get(cooldown)>0:
        state_set(MESSAGE,17)
    elif state_get(timer)==0:
        state_set(WORK_LEFT,0)
        state_set(timer,.01)
        state_set(MESSAGE,7)
    else:
        if outing_phase(timer)==2:
            add(reward,2)
            if timer==CAST: work_for(REEL)
            state_set(MESSAGE,Float32(8 if timer==CAST else 9))
            state_set(cooldown,Float32(4 if timer==CAST else 7))
        else:
            state_set(MESSAGE,10)
        state_set(timer,0)

def cook(i: Int):
    if state_get(19)>0:
        state_set(MESSAGE,11)
        return
    var ingredient=5 if i==0 else (7 if i==1 else 8)
    var base=4 if i!=2 else 6
    if number(ingredient)<1 or number(base)<1:
        state_set(MESSAGE,3)
        return
    add(ingredient,-1)
    add(base,-1)
    state_set(19,4)
    state_set(20,Float32(2+i))
    state_set(MESSAGE,12)

@export("flint_control")
def control(key: Int32,value: Float32) abi("C"):
    initialize()
    var v=Int(value)
    if key==0 and 0<=v<3: start(v)
    elif key==1 and 0<=v<3:
        state_set(1,value)
        compose()
    elif key==2 and 0<=v<=6:
        state_set(MODE,value)
        state_set(MESSAGE,0)
        compose()
    elif key==3 and 0<=v<4:
        state_set(MESSAGE,0)
        state_set(LOT,value)
        compose()
    elif key==4 and 1<=v<=3: build(v)
    elif key==5 and 0<=v<3: farm(v)
    elif key==6: outing(CAST,SCHOOL,7)
    elif key==7: outing(TRACK,TRAIL,8)
    elif key==8 and 0<=v<3: cook(v)
    elif key==9 and 0<=v<2:
        if state_get(GATHER_DELAY)<=0:
            add(2+v,Float32((3 if v==0 else 2)+crew_bonus(1)))
            state_set(GATHER_DELAY,1.8)
            work_for(TIMBER_RUN if v==0 else QUARRY)
            state_set(MESSAGE,13)
    elif key==10:
        if number(9)>0:
            add(9,-1)
            add(10,3)
            work_for(CARRY)
            state_set(MESSAGE,14)
        else: state_set(MESSAGE,3)
    elif key==11:
        if number(10)>=3:
            add(10,-3)
            add(2,4)
            add(3,2)
            work_for(CARRY)
            state_set(MESSAGE,15)
        else: state_set(MESSAGE,3)
    elif key>=101 and key<=120:
        state_set(Int(key)-100,min(Float32(9999),max(Float32(0),value)))
    elif key==31: state_set(31,value)
    elif key==32:
        state_set(32,value)
        state_set(35,1)
    elif key==121: compose()

@export("flint_read")
def read(key: Int32) abi("C") -> Float32:
    initialize()
    if key==41: return Float32(outing_phase(CAST))
    if key==42: return Float32(outing_phase(TRACK))
    return state_get(Int(key))

def passable(x: Float32,z: Float32) -> Bool:
    if abs(x)>11.6 or z< -10.4 or z>11.3: return False
    var t=x+3
    var channel=6.5+1.35*det_sin(t*.23)
    if number(MAP)==1: channel=6.5+1.9*det_sin(t*.35)
    if number(MAP)==2: channel=6.5+t*.11-1.4*det_sin(t*.24)
    if abs(z-channel)<1.98 and abs(x+3)>.73 and not(abs(x-4.9)<.75 and z<5.87): return False
    if (abs(x+1.5)<1.55 and abs(z+4.22)<1.07) or (abs(x+5.25)<1.32 and abs(z+3.18)<1.03) or (abs(x-2.34)<1.32 and abs(z+3.51)<1.03): return False
    for i in range(4):
        if number(12+i)>0 and abs(x-lot_x(i))<1.33 and abs(z-lot_z(i))<1.01: return False
    if number(11)>0 and ((abs(z+9.4)<.38 and abs(x)<8.6) or (abs(abs(x)-8.4)<.37 and z> -9.4 and z<1.5)): return False
    return True

def walk(step: Float32):
    if number(35)!=1: return
    var x=state_get(33)
    var z=state_get(34)
    var dx=state_get(31)-x
    var dz=state_get(32)-z
    var distance=sqrt(dx*dx+dz*dz)
    if distance<.11:
        state_set(35,0)
        return
    var fraction=min(Float32(1),step*3.6/distance)
    var xx=x+dx*fraction
    var zz=z+dz*fraction
    if passable(xx,z): state_set(33,xx)
    if passable(state_get(33),zz): state_set(34,zz)
    state_set(36,det_atan2(dx,dz)*57.29578)
    if x==state_get(33) and z==state_get(34): state_set(35,0)

@export("flint_frame")
def frame(dt: Float32,time: Float32) abi("C"):
    initialize()
    var step=max(Float32(0),dt)
    state_set(WORK_LEFT,max(Float32(0),state_get(WORK_LEFT)-step))
    add(CLOCK,step)
    var t=state_get(CLOCK)
    if t>=9900: state_set(CLOCK,0)
    for i in range(3):
        var age=state_get(16+i)
        if age>0 and age<13:
            age=min(Float32(13),age+step)
            state_set(16+i,age)
        var scale=.12+.88*age/13 if age>0 else Float32(.001)
        set_scale(state_get_int(110+i),scale,scale,scale)
    for timer in range(CAST,TRACK+1):
        if state_get(timer)>0:
            # A stalled render must not consume the whole input cue in one frame.
            add(timer,min(Float32(.25),step))
            if state_get(timer)>4.8:
                state_set(timer,0)
                if number(MODE)==(3 if timer==CAST else 4): state_set(MESSAGE,10)
    for cd in [GATHER_DELAY,SCHOOL,TRAIL]:
        state_set(cd,max(Float32(0),state_get(cd)-step))
    if state_get(19)>0:
        var left=max(Float32(0),state_get(19)-step)
        state_set(19,left)
        if left==0:
            add(9,state_get(20))
            state_set(20,0)
            if number(MODE)==5: state_set(MESSAGE,16)
    park(FLOAT)
    var fire=.84+.18*det_sin(t*8) if state_get(19)>0 else Float32(.33)
    set_scale(state_get_int(FIRE),fire,fire,fire)
    for i in range(6):
        var phase=(t*.23+Float32(i%3)/3)%1
        var chimney=i>=3
        var x=Float32(-5.89) if chimney else Float32(-5.7)
        var y=Float32(2.96) if chimney else Float32(.48)
        var z=Float32(-3.48) if chimney else Float32(1.71)
        var size=(.31+.85*phase)*det_sin(phase*3.14159)
        if chimney and number(1)!=0: size=0
        if not chimney and state_get(19)==0: size*=.45
        set_position(state_get_int(190+i),x+phase*phase*.76,y+phase*1.42,z+.12*phase)
        set_scale(state_get_int(190+i),size,size*1.25,size)
    var bx=8.1+1.6*det_sin(t*.35)
    var bz=2.42+.52*det_cos(t*.35)
    set_position(state_get_int(WILDLIFE),bx,Float32(-130 if state_get(TRAIL)>0 else 0),bz)
    set_rotation(state_get_int(WILDLIFE),0,Float32(0 if det_cos(t*.35)>0 else 180),0)
    var cooking=state_get(19)>0
    if cooking: cook_pose(state_get(19))
    else: park(SPOON)
    var task=number(WORK) if state_get(WORK_LEFT)>0 else 0
    var age=2.4-state_get(WORK_LEFT)
    if state_get(CAST)>0 and (number(MODE)==3 or (task==0 and state_get(TRACK)==0)):
        task=FISH
        age=state_get(CAST)
    if state_get(TRACK)>0 and (number(MODE)==4 or task==0):
        task=TRACKING
        age=state_get(TRACK)
    for tool in range(MALLET,LOGS+1): park(tool)
    var worker=2 if task==SOW or task==HARVEST else 1
    if task!=0:
        var target=number(WORK_TARGET)
        var origin=Vec3(-1.5,.035,-2.4)
        var yaw=Float32(180)
        if task==BUILD:
            if target==4: origin=Vec3(0,.04,-8.8)
            else: origin=Vec3(lot_x(target),.04,lot_z(target)+1.52)
        elif task==SOW or task==HARVEST: origin=Vec3(Float32(target)*1.4-.75,.03,3.02)
        elif task==FISH or task==REEL:
            origin=Vec3(4.9,.255,5.55)
            yaw=0
        elif task==TRACKING:
            origin=Vec3(7.05+.30*age,.02,1.39+.11*age)
            yaw=det_atan2(bx-origin.x,bz-origin.z)*57.29578
        elif task==QUARRY:
            origin=Vec3(-2.06,.025,3.38)
            yaw=22
        elif task==TIMBER_RUN:
            origin=Vec3(-6.51+.46*age,.035+.022*det_sin(age*9),2.99)
            yaw=90
        elif task==CARRY:
            origin=Vec3(-2.12+.46*age,.035+.02*det_sin(age*9),-1.89)
            yaw=90
        task_pose(worker,task,age,origin,yaw)
    if number(MODE)==0: walk(min(Float32(.25),step))
    for i in range(3):
        if (i==0 and cooking) or (i==worker and task!=0):
            continue
        var phase=t*.35+Float32(i)*2.09
        var x=Float32(i-1)*3.2+1.1*det_sin(phase)
        var z=-1.1+.32*det_cos(phase)
        if number(MODE)==3 and i==1:
            x=4.88
            z=4.63
        if number(MODE)==5 and i==0:
            x=-5.68
            z=2.56
        if number(MODE)==4 and i==1:
            x=7.1
            z=1.6
        if i==0 and number(MODE)==0:
            x=state_get(33)
            z=state_get(34)
            var height=Float32(.06)
            if abs(x+3)<.83 and z>=3.35 and z<=9.65: height=.2+.51*det_sin((z-3.35)/6.3*3.14159)
            if abs(x-4.9)<.81 and z>3.68 and z<6: height=.28
            set_position(state_get_int(PEOPLE+i),x,height,z)
            set_rotation(state_get_int(PEOPLE+i),0,state_get(36),0)
            resident_clip(i,WALK if number(35)==1 else REST,t)
            continue
        var ground=Float32(.26) if number(MODE)==3 and i==1 else Float32(.06)
        set_position(state_get_int(PEOPLE+i),x,ground,z)
        var stationary=(number(MODE)==5 and i==0) or ((number(MODE)==3 or number(MODE)==4) and i==1)
        resident_clip(i,REST if stationary else WALK,t*(Float32(1) if stationary else Float32(.72))+Float32(i)*.39)
        var yaw=Float32(90 if det_cos(phase)>0 else -90)
        if number(MODE)==5 and i==0: yaw=180
        if number(MODE)==3 and i==1: yaw=0
        set_rotation(state_get_int(PEOPLE+i),0,yaw,0)
