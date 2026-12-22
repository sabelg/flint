"""Rock interactions shared by the native stage and the freestanding browser guest."""
from std.math import sqrt
from forest import trunk_contact, trunk_radius, tree_base, separate
from debris import Chip, BURIED
from flint.core.detmath import det_sin, det_cos, det_atan2
from flint.core.math import Vec3
from motion import Walker, platform_height
from mill import in_stream

comptime BOULDERS = 6
comptime CHIPS = 4
comptime GROUND = 0
comptime CARRIED = 1
comptime FLYING = 2
comptime BROKEN = 3
comptime SUNKEN = 4
comptime PLAYER_RADIUS = .32

@fieldwise_init
struct Rock(Copyable, ImplicitlyCopyable, Movable):
    var position: Vec3
    var velocity: Vec3
    var age: Float32
    var mode: Int

    def values(self) -> Array[Float32,8]:
        return [self.position.x,self.position.y,self.position.z,
                                self.velocity.x,self.velocity.y,self.velocity.z,self.age,Float32(self.mode)]

    @staticmethod
    def restore(values: Array[Float32,8]) -> Self:
        return Self(Vec3(values[0],values[1],values[2]), Vec3(values[3],values[4],values[5]),
                    values[6],Int(values[7]))

    def carry(mut self, walk: Walker, fx: Float32, fz: Float32):
        # Maroon_Carry raises both paws above the ears. The mesh pivot is at its base.
        self.position = Vec3(walk.x+fx*.09,walk.y+2.40,walk.z+fz*.09)

    def draw_position(self) -> Vec3:
        return Vec3(self.position.x,BURIED,self.position.z) if self.mode == BROKEN else self.position

    def shatter(mut self):
        self.mode = BROKEN
        self.age = 0

def spawn_rock(i: Int) -> Rock:
    var xs: Array[Float32,BOULDERS] = [1.15, -1.5, 1.2, 4.1, -3.8, 2.6]
    var zs: Array[Float32,BOULDERS] = [-.25, 3.3, 5.3, 8.6, 10.2, 13.8]
    return Rock(Vec3(xs[i], 0, zs[i]), Vec3(), 0, GROUND)

def radius(i: Int) -> Float32:
    return .42 + Float32(i % 3) * .045

def chip_radius(i: Int, j: Int) -> Float32:
    return radius(i)*(.26+.045*Float32(j))

def top(i: Int) -> Float32:
    return radius(i)*1.48

struct RockField(Copyable, Movable):
    var bodies: Array[Rock, BOULDERS]
    var chips: Array[Chip,BOULDERS*CHIPS]
    var action: Int
    var action_left: Float32

    def __init__(out self):
        self.bodies = Array[Rock, BOULDERS](fill=spawn_rock(0))
        for i in range(1,BOULDERS):
            self.bodies[i] = spawn_rock(i)
        self.chips = Array[Chip,BOULDERS*CHIPS](fill=Chip(Vec3(0,BURIED,0),Vec3()))
        self.action = 0
        self.action_left = 0

    def held(self) -> Int:
        for i in range(BOULDERS):
            if self.bodies[i].mode == CARRIED: return i
        return -1

    def nearest(self, walk: Walker) -> Int:
        var best = Float32(1.7*1.7)
        var index = -1
        for i in range(BOULDERS):
            var rock = self.bodies[i]
            if rock.mode != GROUND or walk.y > 1: continue
            var dx = rock.position.x-walk.x
            var dz = rock.position.z-walk.z
            var d = dx*dx+dz*dz
            if d < best:
                best = d
                index = i
        return index

    def support(self, walk: Walker) -> Bool:
        for i in range(BOULDERS):
            var rock = self.bodies[i]
            var dx = walk.x-rock.position.x
            var dz = walk.z-rock.position.z
            var r = radius(i)+.08
            if rock.mode==GROUND and abs(walk.y-top(i))<.002 and dx*dx+dz*dz<r*r:
                return True
        return False

    def update(mut self, mut walk: Walker, dt: Float32, dx: Float32, dz: Float32,
               jump: Bool, use: Bool, smash: Bool):
        var previous = Vec3(walk.x,walk.y,walk.z)
        walk.step(dt,dx,dz,jump,self.support(walk))
        self.step(walk,dt,use,smash,previous)

    def fracture(mut self, i: Int):
        ref rock = self.bodies[i]
        rock.shatter()
        for j in range(CHIPS):
            var angle = Float32(j)*1.5707963+Float32(i)*.73
            var n = Vec3(det_sin(angle),0,det_cos(angle))
            var v = n*(1.25+Float32((i+j)%3)*.42)
            v.x += rock.velocity.x*.15
            v.z += rock.velocity.z*.15
            v.y = 2.3+Float32(j)*.48
            self.chips[i*CHIPS+j] = Chip(rock.position+n*.17+Vec3(0,.16,0),v)

    def move_chips(mut self, walk: Walker, previous: Vec3, dt: Float32):
        if dt<=0: return
        var player = Vec3(walk.x,walk.y,walk.z)
        var movement = Vec3(walk.x-previous.x,0,walk.z-previous.z)*(1/dt)
        for i in range(BOULDERS):
            if self.bodies[i].mode != BROKEN: continue
            for j in range(CHIPS):
                ref chip = self.chips[i*CHIPS+j]
                var r = chip_radius(i,j)
                var dx = chip.pos.x-walk.x
                var dz = chip.pos.z-walk.z
                var reach = PLAYER_RADIUS+r
                if dx*dx+dz*dz < reach*reach and chip.pos.y+r*1.3>=walk.y and chip.pos.y<walk.y+2:
                    var n = separate(chip.pos,player,reach)
                    var kick = min(Float32(5),max(Float32(0),movement.dot(n)))
                    if kick>.12:
                        chip.velocity = n*(kick*.76)+Vec3(0,max(chip.velocity.y,kick*.29),0)
                if chip.pos.y==platform_height(chip.pos.x,chip.pos.z) and chip.velocity.length_squared()==0: continue
                for _ in range(2):
                    chip.advance(dt*.5,r)
                    for k in range(BOULDERS):
                        var solid = self.bodies[k]
                        if solid.mode!=GROUND or chip.pos.y>=top(k): continue
                        var offset = chip.pos-solid.position
                        var clearance = r+radius(k)
                        if offset.x*offset.x+offset.z*offset.z<clearance*clearance:
                            chip.hit_side(solid.position,clearance)

        # Exchange momentum where two chunks meet. Positions use the bottom
        # pivot of each mesh, so compare the centres at their respective radii.
        for a in range(BOULDERS*CHIPS):
            if self.bodies[a//CHIPS].mode!=BROKEN: continue
            var ra = chip_radius(a//CHIPS,a%CHIPS)
            for b in range(a+1,BOULDERS*CHIPS):
                if self.bodies[b//CHIPS].mode!=BROKEN: continue
                var rb = chip_radius(b//CHIPS,b%CHIPS)
                ref first = self.chips[a]
                ref second = self.chips[b]
                var delta = second.pos-first.pos
                delta.y += rb-ra
                var d2 = delta.length_squared()
                if d2 >= (ra+rb)*(ra+rb): continue
                var distance = sqrt(d2)
                var n = delta*(1/distance) if distance>.0001 else Vec3(1,0,0)
                var separation = n*((ra+rb-distance)*.5)
                first.pos = first.pos-separation
                second.pos = second.pos+separation
                first.pos.y = max(Float32(0),first.pos.y)
                second.pos.y = max(Float32(0),second.pos.y)
                var closing = (first.velocity-second.velocity).dot(n)
                if closing>0:
                    var impulse = n*(closing*.62)
                    first.velocity = first.velocity-impulse
                    second.velocity = second.velocity+impulse

    def step(mut self, mut walk: Walker, elapsed: Float32, use: Bool, smash: Bool, previous: Vec3):
        var dt = max(Float32(0), min(Float32(.06),elapsed))
        var held = self.held()
        var target = held if held >= 0 else self.nearest(Walker(previous.x,previous.y,previous.z,0,walk.yaw,0))
        var yaw = walk.yaw*.01745329252
        var fx = det_sin(yaw)
        var fz = det_cos(yaw)
        self.action_left = max(Float32(0),self.action_left-dt)
        if target >= 0 and self.action_left == 0:
            ref rock = self.bodies[target]
            if held >= 0:
                rock.carry(walk,fx,fz)
            if smash:
                if held<0:
                    var dx = rock.position.x-walk.x
                    var dz = rock.position.z-walk.z
                    if dx*dx+dz*dz>.0001: walk.yaw = det_atan2(dx,dz)*57.29578
                self.fracture(target)
                self.action = 5
                self.action_left = .5
            elif use:
                if held >= 0:
                    rock.mode = FLYING
                    rock.velocity = Vec3(fx*6.5, 4.4+max(Float32(0),walk.speed_y)*.4, fz*6.5)
                    rock.age = 0
                    self.action = 4
                    self.action_left = .55
                else:
                    rock.mode = CARRIED
        var player = Vec3(walk.x,walk.y,walk.z)
        var tree = trunk_contact(player,PLAYER_RADIUS)
        if tree>=0:
            _ = separate(player,tree_base(tree),trunk_radius(tree)+PLAYER_RADIUS)
        var grounded = walk.y<=platform_height(walk.x,walk.z)+.001
        for i in range(BOULDERS):
            var rock = self.bodies[i]
            if rock.mode!=GROUND: continue
            var dx = player.x-rock.position.x
            var dz = player.z-rock.position.z
            var d2 = dx*dx+dz*dz
            var landing = radius(i)+.08
            var clearance = radius(i)+PLAYER_RADIUS
            if previous.y>=top(i)-.002 and walk.y<=top(i) and walk.speed_y<=0 and d2<landing*landing:
                walk.y = top(i)
                walk.speed_y = 0
                grounded = True
            elif walk.y<top(i) and d2<clearance*clearance:
                _ = separate(player,rock.position,clearance)
        walk.x = player.x
        walk.z = player.z
        var travel = (walk.x-previous.x)**2+(walk.z-previous.z)**2
        walk.clip = (7 if walk.clip==7 else (1 if travel>.000001 else 0)) if grounded else 2
        for i in range(BOULDERS):
            ref rock = self.bodies[i]
            if rock.mode == CARRIED:
                rock.carry(walk,fx,fz)
                walk.clip = 6 if walk.clip==1 else 3
            elif rock.mode == BROKEN:
                rock.age = min(Float32(2),rock.age+dt)
            elif rock.mode == FLYING:
                # Four bounded steps keep a thrown stone from skipping a nearby boulder.
                var h = dt*.25
                for _ in range(4):
                    rock.position = rock.position + rock.velocity*h
                    rock.position.y -= 9*h*h
                    rock.velocity.y -= 18*h
                    rock.age += h
                    if rock.position.y<=0 and in_stream(rock.position) and abs(rock.position.x)>1:
                        rock.position.y=-1.8
                        rock.velocity=Vec3()
                        rock.mode=SUNKEN
                        break
                    var floor=platform_height(rock.position.x,rock.position.z)
                    if rock.position.y <= floor:
                        rock.position.y = floor
                        self.fracture(i)
                        break
                    if trunk_contact(rock.position,radius(i))>=0:
                        self.fracture(i)
                        break
                    for j in range(BOULDERS):
                        if self.bodies[j].mode != GROUND: continue
                        var delta = rock.position-self.bodies[j].position
                        var contact = radius(i)+radius(j)
                        if delta.x*delta.x+delta.z*delta.z < contact*contact and delta.y < radius(j)*1.55:
                            self.fracture(j)
                            self.fracture(i)
                            break
                    if rock.mode == BROKEN: break
        self.move_chips(walk,previous,dt)
        if self.action_left > 0:
            walk.clip = self.action
