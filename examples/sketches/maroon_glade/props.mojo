"""The same interaction for an authored parcel and an imported scan."""
from flint.core.math import Vec3
from flint.core.detmath import det_cos, det_sin
from flint.sketch.prop_physics import PropBody, BALL, BREAKABLE_ROCK
from forest import TREES, tree_base, trunk_radius, tree_scale
from rocks import RockField, BOULDERS, GROUND, PLAYER_RADIUS, radius
from motion import Walker, platform_height, platform_normal
from mill import in_stream
from flint.sketch.mechanisms import water_acceleration
from crossing import PAD_X, PAD_Z

def parcel() -> PropBody:
    return PropBody(Vec3(-2.6,.38,1.6),Vec3(.48,.38,.40),2)

def grip_pose(body: PropBody) -> Int:
    var span=body.radius() if body.preset==BALL else body.half.x
    return 0 if span<.30 else (2 if span>=.55 else 1)

def grip_height(grip: Int) -> Float32:
    return 2.29 if grip==0 else 2.40

def pickup_duration(mass: Float32) -> Float32:
    return .12+.032*min(Float32(20),max(Float32(.25),mass))

def surface_distance_squared(body: PropBody, hand: Vec3) -> Float32:
    var delta = body.center-hand
    if body.preset == BALL:
        var distance = max(Float32(0), delta.length()-body.radius())
        return distance*distance
    return Vec3(max(Float32(0),abs(delta.x)-body.half.x),
                max(Float32(0),abs(delta.y)-body.half.y),
                max(Float32(0),abs(delta.z)-body.half.z)).length_squared()

def in_reach(body: PropBody, walk: Walker) -> Bool:
    return surface_distance_squared(body,Vec3(walk.x,walk.y+.8,walk.z)) < 2.8

def target_prop(field: RockField, body: PropBody, walk: Walker) -> Bool:
    if body.broken: return False
    if body.carried: return True
    if field.held()>=0 or not in_reach(body,walk): return False
    var near = field.nearest(walk)
    if near<0: return True
    var hand = Vec3(walk.x,walk.y+.8,walk.z)
    var r = radius(near)
    var center = field.bodies[near].position + Vec3(0,.72*r,0)
    var rock_distance = max(Float32(0), (center-hand).length()-r)
    return surface_distance_squared(body,hand) <= rock_distance*rock_distance

def update_glade(mut field: RockField, mut body: PropBody, mut walk: Walker, dt: Float32,
                dx: Float32, dz: Float32, jump: Bool, use: Bool, smash: Bool,
                base_center: Vec3 = Vec3(0,-100,0), base_half: Vec3 = Vec3(),
                grip: Vec3 = Vec3(), use_grip: Bool = False):
    var target = target_prop(field,body,walk)
    var previous = Vec3(walk.x, walk.y, walk.z)
    var break_scan = smash and target and body.preset==BREAKABLE_ROCK and field.action_left<=0
    field.update(walk,dt,dx,dz,jump,use and not target,smash and not target)
    if break_scan:
        body.broken=True
        body.carried=False
        field.action=5
        field.action_left=.45
        walk.clip=5
    if body.broken: return
    var forward = Vec3(det_sin(walk.yaw*.017453293),0,det_cos(walk.yaw*.017453293))
    var anchor = Vec3(walk.x,walk.y+grip_height(grip_pose(body))+body.support_height(),walk.z)+forward*.09
    if use_grip:
        anchor = Vec3(walk.x,walk.y+grip_height(grip_pose(body)),walk.z)+forward*.09-grip
    if use and target and field.action_left==0:
        if body.carried:
            body.attach(anchor)
            body.release((forward*6.5+Vec3(0,4.4,0))*min(Float32(2),body.mass))
            field.action=4
            field.action_left=.55
            walk.clip=4
        else:
            var start=body.center
            body.attach(start)
            field.action=3
            field.action_left=pickup_duration(body.mass)
    if body.carried:
        if field.action==3 and field.action_left>0:
            # Advance by the same fraction of the remaining reach as elapsed time.
            var elapsed=min(Float32(.06),max(Float32(0),dt))
            var fraction=elapsed/(field.action_left+elapsed)
            body.attach(body.center+(anchor-body.center)*fraction)
        else: body.attach(anchor)
        walk.clip=6 if walk.clip==1 else 3
        return
    advance_glade_prop(field,body,walk,previous,dt,base_center,base_half)

def push_from_walker(mut body: PropBody, feet: Vec3, velocity: Vec3):
    # A shoulder or shin pushes sideways. A sphere inside a thin, wide box
    # otherwise chooses its closest vertical face and drives the box underground.
    var dy = body.support_height()
    if feet.y >= body.center.y+dy or feet.y+1.8 <= body.center.y-dy:
        return
    var delta = (body.center-feet).horizontal()
    var reach = Float32(PLAYER_RADIUS)
    if body.preset == BALL:
        reach += body.radius()
    else:
        var gap_x = abs(delta.x)-body.half.x
        var gap_z = abs(delta.z)-body.half.z
        var sx = Float32(1) if delta.x >= 0 else Float32(-1)
        var sz = Float32(1) if delta.z >= 0 else Float32(-1)
        if max(gap_x,gap_z) <= 0:
            var normal = Vec3(sx,0,0) if gap_x>=gap_z else Vec3(0,0,sz)
            _ = body.resolve(normal,reach-max(gap_x,gap_z),1+BOULDERS+TREES,velocity)
            return
        delta = Vec3(sx*max(Float32(0),gap_x),0,sz*max(Float32(0),gap_z))
    var distance = delta.length()
    if distance < reach:
        var normal = delta*(1/distance) if distance>.00001 else Vec3(1,0,0)
        _ = body.resolve(normal,reach-distance,1+BOULDERS+TREES,velocity)

def advance_glade_prop(field: RockField, mut body: PropBody, walk: Walker, previous: Vec3,
                       dt: Float32, base_center: Vec3, base_half: Vec3):
    var elapsed = min(Float32(.06), max(Float32(0), dt))
    var h = elapsed * .25
    var movement = Vec3(walk.x, walk.y, walk.z) - previous
    var player_velocity = movement * (1 / elapsed) if elapsed > .000001 else Vec3()
    body.contact = -1
    body.impact = 0
    for substep in range(4):
        var water=in_stream(body.center) and abs(body.center.x)>1
        var accel=Vec3(0,-18,0)
        if water:
            # The wooden parcel and crate preset float. Stone and dense balls sink.
            var density=Float32(.46) if body.preset==0 else Float32(2.4)
            accel=water_acceleration(body,.017,density)
        body.advance(h,accel)
        var x=body.center.x
        var z=body.center.z
        var floor=Float32(-1.8) if water else platform_height(x,z)
        if body.plane(Vec3(x,floor,z),platform_normal(x,z),0):
            var drag=max(Float32(0),1-(Float32(.8) if body.preset==BALL else Float32(8))*h)
            body.velocity.x*=drag
            body.velocity.z*=drag
        _=body.box(Vec3(PAD_X,.0725,PAD_Z),Vec3(.70,.0725,.70),3+BOULDERS+TREES)
        if base_half.y>0 and body.box(base_center,base_half,2+BOULDERS+TREES):
            if body.center.y>=base_center.y+base_half.y:
                var drag=max(Float32(0),1-10*h)
                body.velocity.x*=drag
                body.velocity.z*=drag
        for i in range(BOULDERS):
            if field.bodies[i].mode==GROUND:
                var r=radius(i)
                _=body.sphere(field.bodies[i].position+Vec3(0,r*.72,0),r,1+i)
        for i in range(TREES):
            var base=tree_base(i)
            if abs(base.x-body.center.x)>body.half.x+1 or abs(base.z-body.center.z)>body.half.z+1: continue
            base.y=max(base.y,min(base.y+tree_scale(i)*10,body.center.y))
            _=body.sphere(base,trunk_radius(i),1+BOULDERS+i)
        var player = previous + movement * (Float32(substep + 1) * .25)
        push_from_walker(body,player,player_velocity)
        if body.preset==BREAKABLE_ROCK and body.impact>body.mass*5.5:
            body.broken=True
            break
