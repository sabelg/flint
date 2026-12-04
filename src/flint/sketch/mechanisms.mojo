"""Small deterministic mechanisms for both native sketches and the browser guest."""
from flint.core.math import Vec3
from flint.sketch.prop_physics import PropBody

@fieldwise_init
struct PressurePlate(Copyable, Movable):
    var top: Vec3
    var half_x: Float32
    var half_z: Float32

    def pressed(self, body: PropBody) -> Bool:
        return (not body.carried and not body.broken and abs(body.center.x-self.top.x)<=self.half_x
                and abs(body.center.z-self.top.z)<=self.half_z
                and abs(body.center.y-body.support_height()-self.top.y)<.09)

@fieldwise_init
struct Hinge(Copyable, Movable):
    var closed_degrees: Float32
    var open_degrees: Float32

    def angle(self, fraction: Float32) -> Float32:
        var t = max(Float32(0), min(Float32(1), fraction))
        return self.closed_degrees + (self.open_degrees-self.closed_degrees)*t*t*(3-2*t)


@fieldwise_init
struct BellTrigger(Copyable, Movable):
    var anchor: Vec3
    var reach: Float32
    var vertical_reach: Float32

    def in_reach(self, visitor: Vec3) -> Bool:
        var delta = visitor - self.anchor
        return delta.x*delta.x + delta.z*delta.z < self.reach*self.reach and abs(delta.y) < self.vertical_reach


def step_gate(open_fraction: Float32, seconds: Float32, dt: Float32) -> Float32:
    return min(Float32(1),open_fraction+min(Float32(.06),max(Float32(0),dt))/max(Float32(.01),seconds))

def submerged_fraction(body: PropBody, water_y: Float32) -> Float32:
    var r=body.support_height()
    return max(Float32(0),min(Float32(1),(water_y-body.center.y+r)/(2*r)))

def water_acceleration(body: PropBody, water_y: Float32, relative_density: Float32) -> Vec3:
    """Buoyancy and velocity drag for a fluid column; gravity is 18 m/s²."""
    var fraction=submerged_fraction(body,water_y)
    var drag=body.velocity*(-4*fraction)
    return drag+Vec3(0,18*(fraction/max(Float32(.05),relative_density)-1),0)
