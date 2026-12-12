"""Portable prop bodies for interactive sketches. Coordinates are metres,
body positions are collider centres and impulses are in kg m/s."""
from flint.core.math import Vec3
from flint.core.transform import Quat
from flint.physics.narrowphase import collide_sphere_box, collide_sphere_sphere

comptime CRATE = 0
comptime BALL = 1
comptime BREAKABLE_ROCK = 2
comptime PROP_WORDS = 16
comptime PROP_SLOTS = 32

struct PropBody(Copyable, Movable):
    var center: Vec3
    var half: Vec3
    var velocity: Vec3
    var mass: Float32
    var bounce: Float32
    var carried: Bool
    var contact: Int
    var impact: Float32

    var preset: Int
    var broken: Bool

    def __init__(out self, center: Vec3, half: Vec3, mass: Float32 = 1, restitution: Float32 = .28):
        self.center = center
        self.half = Vec3(max(Float32(.005),half.x),max(Float32(.005),half.y),max(Float32(.005),half.z))
        self.velocity = Vec3()
        self.mass = max(Float32(.001),mass)
        self.preset = CRATE
        self.broken = False
        self.bounce = min(Float32(1),max(Float32(0),restitution))
        self.carried = False
        self.contact = -1
        self.impact = 0

    def radius(self) -> Float32:
        return max(self.half.x,max(self.half.y,self.half.z))

    def support_height(self) -> Float32:
        return self.radius() if self.preset == BALL else self.half.y

    def attach(mut self, anchor: Vec3):
        self.carried = True
        self.center = anchor
        self.velocity = Vec3()
        self.contact = -1
        self.impact = 0

    def release(mut self, impulse: Vec3):
        self.carried = False
        self.apply_impulse(impulse)

    def apply_impulse(mut self, impulse: Vec3):
        if not self.carried: self.velocity = self.velocity+impulse*(1/self.mass)

    def advance(mut self, dt: Float32, gravity: Vec3):
        if self.carried: return
        self.center = self.center+self.velocity*dt+gravity*(.5*dt*dt)
        self.velocity = self.velocity+gravity*dt

    def resolve(mut self, normal: Vec3, depth: Float32, collider: Int,
                collider_velocity: Vec3 = Vec3()) -> Bool:
        if depth < 0 or self.carried: return False
        self.center = self.center+normal*depth
        var speed = (collider_velocity - self.velocity).dot(normal)
        if speed > 0:
            var restitution = self.bounce if speed>.65 else Float32(0)
            self.velocity = self.velocity+normal*(speed*(1+restitution))
            if speed*self.mass>=self.impact:
                self.contact = collider
                self.impact = speed*self.mass
        return True

    def plane(mut self, point: Vec3, unit_normal: Vec3, collider: Int) -> Bool:
        var span = abs(unit_normal.x)*self.half.x+abs(unit_normal.y)*self.half.y+abs(unit_normal.z)*self.half.z
        if self.preset == BALL: span = self.radius()
        return self.resolve(unit_normal,span-(self.center-point).dot(unit_normal),collider)

    def sphere(mut self, center: Vec3, radius: Float32, collider: Int,
               collider_velocity: Vec3 = Vec3()) -> Bool:
        """Resolve against a fixed or kinematic sphere using its world-space velocity."""
        if self.preset == BALL:
            var balls = collide_sphere_sphere(center,radius,self.center,self.radius())
            return balls.count>0 and self.resolve(balls.p0.normal,balls.p0.depth,collider,collider_velocity)
        var m = collide_sphere_box(center,radius,self.center,Quat.identity(),self.half)
        return m.count>0 and self.resolve(m.p0.normal,m.p0.depth,collider,collider_velocity)

    def box(mut self, center: Vec3, half: Vec3, collider: Int) -> Bool:
        """Resolve against a stationary upright crate or support."""
        if self.preset == BALL:
            var m = collide_sphere_box(self.center,self.radius(),center,Quat.identity(),half)
            return m.count>0 and self.resolve(m.p0.normal*(-1),m.p0.depth,collider)
        var surface = self._box_overlap(center,half)
        return self.resolve(surface[0],surface[1],collider)

    def _box_overlap(self, center: Vec3, half: Vec3) -> Tuple[Vec3,Float32]:
        var d=self.center-center
        var px=self.half.x+half.x-abs(d.x)
        var py=self.half.y+half.y-abs(d.y)
        var pz=self.half.z+half.z-abs(d.z)
        if py<=px and py<=pz: return (Vec3(0,Float32(1 if d.y>=0 else -1),0),py)
        if px<=pz: return (Vec3(Float32(1 if d.x>=0 else -1),0,0),px)
        return (Vec3(0,0,Float32(1 if d.z>=0 else -1)),pz)

    def collide(mut self, mut other: PropBody, self_id: Int, other_id: Int) -> Bool:
        """Resolve one dynamic pair, with the normal pointing from other to self."""
        if self.carried or self.broken or other.carried or other.broken: return False
        var normal: Vec3
        var depth: Float32
        if self.preset != BALL and other.preset != BALL:
            var surface=self._box_overlap(other.center,other.half)
            normal=surface[0]
            depth=surface[1]
            if depth<0: return False
        else:
            if self.preset==BALL and other.preset==BALL:
                var hit=collide_sphere_sphere(other.center,other.radius(),self.center,self.radius())
                if hit.count==0: return False
                normal=hit.p0.normal
                depth=hit.p0.depth
            elif self.preset==BALL:
                var hit=collide_sphere_box(self.center,self.radius(),other.center,Quat.identity(),other.half)
                if hit.count==0: return False
                normal=hit.p0.normal*(-1)
                depth=hit.p0.depth
            else:
                var hit=collide_sphere_box(other.center,other.radius(),self.center,Quat.identity(),self.half)
                if hit.count==0: return False
                normal=hit.p0.normal
                depth=hit.p0.depth
        var inv_a=1/self.mass
        var inv_b=1/other.mass
        var effective_mass=1/(inv_a+inv_b)
        self.center=self.center+normal*(depth*effective_mass*inv_a)
        other.center=other.center-normal*(depth*effective_mass*inv_b)
        var closing=(other.velocity-self.velocity).dot(normal)
        if closing>0:
            var impact=closing*effective_mass
            var bounce=min(self.bounce,other.bounce) if closing>.65 else Float32(0)
            var impulse=normal*(impact*(1+bounce))
            self.velocity=self.velocity+impulse*inv_a
            other.velocity=other.velocity-impulse*inv_b
            if impact>=self.impact:
                self.impact=impact
                self.contact=other_id
            if impact>=other.impact:
                other.impact=impact
                other.contact=self_id
        return True

    def words(self) -> Array[Float32,PROP_WORDS]:
        return [self.center.x,self.center.y,self.center.z,self.half.x,self.half.y,self.half.z,
                self.velocity.x,self.velocity.y,self.velocity.z,self.mass,self.bounce,
                Float32(Int(self.carried)),Float32(self.contact),self.impact,Float32(self.preset),Float32(Int(self.broken))]

    @staticmethod
    def restore(a: Array[Float32,PROP_WORDS]) -> Self:
        var body = Self(Vec3(a[0],a[1],a[2]),Vec3(a[3],a[4],a[5]),a[9],a[10])
        body.velocity = Vec3(a[6],a[7],a[8])
        body.carried = a[11]!=0
        body.contact = Int(a[12])
        body.impact = a[13]
        body.preset = Int(a[14])
        body.broken = a[15]!=0
        return body^
