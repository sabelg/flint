"""Shared placement and trunk collision dimensions for the glade's tree models."""
from flint.core.math import Vec3
from std.math import sqrt

comptime TREES = 50

def tree_base(i: Int) -> Vec3:
    var z = Float32((i*19)%43)-5
    var side = Float32(1 if i%2 else -1)
    var x = side*(8.9+Float32((i*13)%17))
    if z>21: x = Float32((i*17)%49)-24
    # An aspen and a distant fir frame the belfry without filling its roofline.
    if i==13: x=5.65
    if i==36: x=-7.1
    return Vec3(x, -.10*tree_scale(i), z)

def tree_scale(i: Int) -> Float32:
    return .37+.06*Float32(i%6)

def trunk_radius(i: Int) -> Float32:
    return tree_scale(i)*Float32(.84 if i%5<3 else .55)

def trunk_contact(p: Vec3, body_radius: Float32) -> Int:
    for i in range(TREES):
        var base = tree_base(i)
        var r = body_radius+trunk_radius(i)
        var dx = p.x-base.x
        var dz = p.z-base.z
        if dx*dx+dz*dz<r*r and p.y < tree_scale(i)*10:
            return i
    return -1

def separate(mut p: Vec3, center: Vec3, clearance: Float32) -> Vec3:
    """Resolve circular overlap and return the outward unit normal."""
    var dx = p.x-center.x
    var dz = p.z-center.z
    var d = sqrt(dx*dx+dz*dz)
    var n = Vec3(dx/d,0,dz/d) if d>.0001 else Vec3(1,0,0)
    p.x = center.x+n.x*clearance
    p.z = center.z+n.z*clearance
    return n

def blocks_view(i: Int, x: Float32, z: Float32) -> Bool:
    # Cover the entrance dolly in portrait and landscape. Past the creek
    # this reduces to the regular 6.5 m, straight-behind follow segment.
    var base = tree_base(i)
    var opening = max(Float32(0),1-max(Float32(0),z)/8)
    var reach = 6.5+5.1*opening
    var along = min(Float32(1),max(Float32(0),(z-base.z)/reach))
    var dx = base.x-(x-2.3*opening*along)
    var dz = base.z-(z-reach*along)
    var clearance = tree_scale(i)*3.6+.45+1.28*opening*along
    return dx*dx+dz*dz < clearance*clearance

def view_mask(group: Int, x: Float32, z: Float32) -> Int:
    var mask = 0
    for bit in range(min(16,TREES-16*group)):
        if blocks_view(16*group+bit,x,z): mask |= 1<<bit
    return mask
