from flint.core.math import Vec3
from motion import platform_height
from forest import tree_base, trunk_radius, trunk_contact, separate

comptime BURIED = -14.0

@fieldwise_init
struct Chip(Copyable, ImplicitlyCopyable, Movable):
    var pos: Vec3
    var velocity: Vec3

    def values(self) -> Array[Float32,6]:
        return [self.pos.x,self.pos.y,self.pos.z,self.velocity.x,self.velocity.y,self.velocity.z]

    @staticmethod
    def restore(a: Array[Float32,6]) -> Self:
        return Self(Vec3(a[0],a[1],a[2]),Vec3(a[3],a[4],a[5]))

    def hit_side(mut self, center: Vec3, clearance: Float32):
        var n = separate(self.pos,center,clearance)
        var incoming = self.velocity.x*n.x+self.velocity.z*n.z
        if incoming < 0: self.velocity = self.velocity-n*(1.3*incoming)

    def advance(mut self, dt: Float32, r: Float32):
        self.pos = self.pos+self.velocity*dt
        self.pos.y -= 9*dt*dt
        self.velocity.y -= 18*dt
        var floor=platform_height(self.pos.x,self.pos.z)
        if self.pos.y <= floor:
            self.pos.y = floor
            self.velocity.y = -self.velocity.y*.29 if self.velocity.y < -.8 else 0
            var drag = max(Float32(0),1-7*dt)
            self.velocity.x *= drag
            self.velocity.z *= drag
            if self.velocity.y==0 and self.velocity.length_squared()<.0025:
                self.velocity = Vec3()
        var tree = trunk_contact(self.pos,r)
        if tree>=0: self.hit_side(tree_base(tree),trunk_radius(tree)+r)
