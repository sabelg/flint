"""Freestanding visibility and stable instance packing for native and Wasm hosts.

A blocker is a guaranteed opaque, world-axis aligned rectangle, clipped to the
reflecting half-space by the caller. The model and camera may both move inside
their stated bounding spheres. Accept occlusion only if all possible rays cross
the inside of the rectangle before reaching the model.
"""
from std.math import abs, sqrt

comptime FP = Pointer[Float32, MutAnyOrigin]
comptime IP = Pointer[Int32, MutAnyOrigin]


# The freestanding backend lowers std.math.max to an imported fmaxf.
# These inputs are finite. Keep the hot comparisons inside Wasm.
@always_inline
def bound_max(a: Float32, b: Float32) -> Float32:
    return a if a>b else b


@always_inline
def covered_axis(eye: Float32, point: Float32, middle: Float32, half: Float32,
                 t: Float32, inv_depth: Float32, padding: Float32) -> Bool:
    # Bound the displacement at the intersection of a perturbed ray and
    # the same plane. The new interpolation factor stays in [0,1].
    var offset = point-eye
    return abs(eye-middle+t*offset)+padding*(1+abs(offset*inv_depth)) < half


@always_inline
def plane_hides(eye: Float32, eu: Float32, ev: Float32, p: Float32, u: Float32, v: Float32,
                radius: Float32, drift: Float32, plane: Float32, cu: Float32, cv: Float32,
                hu: Float32, hv: Float32) -> Bool:
    var d=plane-eye
    if abs(d)<=drift or (p-plane)*Float32(1 if d>0 else -1)<=radius:
        return False
    var inv=1/(p-eye)
    var t=d*inv
    var pad=bound_max(radius,drift)
    return covered_axis(eu,u,cu,hu,t,inv,pad) and covered_axis(ev,v,cv,hv,t,inv,pad)


@always_inline
def hidden_by_rects(data: FP, n: Int, x: Float32, y: Float32, z: Float32, r: Float32) -> Bool:
    # Header: camera XYZ, floor, drift, spare x3. Records: axis, plane, U/V
    # centre and half sizes. Axes use (X,Z,Y), (Y,X,Z) and (Z,X,Y).
    var a=data[unsafe_offset=0]
    var b=data[unsafe_offset=1]
    var c=data[unsafe_offset=2]
    var floor=data[unsafe_offset=3]
    var drift=data[unsafe_offset=4]
    var eye2=floor*2-b
    var clipped=y+r<floor-0.03
    for i in range(n):
        var k=8+i*6
        var axis=data[unsafe_offset=k]
        var plane=data[unsafe_offset=k+1]
        var cu=data[unsafe_offset=k+2]
        var cv=data[unsafe_offset=k+3]
        var hu=data[unsafe_offset=k+4]
        var hv=data[unsafe_offset=k+5]
        if axis==1:
            if plane_hides(b,a,c,y,x,z,r,drift,plane,cu,cv,hu,hv):
                if clipped or (plane>floor+0.03 and plane_hides(eye2,a,c,y,x,z,r,drift,plane,cu,cv,hu,hv)):
                    return True
        else:
            var px=x if axis==0 else z
            var pu=z if axis==0 else x
            var ex=a if axis==0 else c
            var eu=c if axis==0 else a
            if plane_hides(ex,eu,b,px,pu,y,r,drift,plane,cu,cv,hu,hv):
                if clipped:
                    return True
                var low=bound_max(cv-hv,floor+0.03)
                var high=cv+hv
                if high>low and plane_hides(ex,eu,eye2,px,pu,y,r,drift,plane,cu,(high+low)*0.5,hu,(high-low)*0.5):
                    return True
    return False


def compact_instances(src: FP, dst: FP, ids: IP, old: IP, ranges: IP, control: FP,
                      blockers: Int, count: Int, capacity: Int, stride: Int,
                      unit_bound: Float32, gap: Int) -> Int:
    """Pack a stable subsequence and return its length. IDs are offsets in floats.

    Complement the offset to exempt an animated object or blocker from culling.
    Unchanged records remain at their previous GPU address. Clear old to -1
    when source data changes. Output ranges are [start,end) in record units,
    with the number of ranges in ranges[0]. Allocate 2*capacity+1 Int32s.
    """
    if stride<1 or count<0 or count>capacity or blockers<0 or gap<0 or (blockers>0 and stride<6):
        return -1
    var length=0
    var runs=0
    var first=0
    var end=0
    for j in range(count):
        var token=Int(ids[unsafe_offset=j])
        var index=token if token>=0 else -1-token
        if index>(capacity-1)*stride or index%stride!=0:
            return -1
        if blockers>0 and token>=0:
            var scale=bound_max(abs(src[unsafe_offset=index+3]),
                bound_max(abs(src[unsafe_offset=index+4]),abs(src[unsafe_offset=index+5])))
            var radius=scale*unit_bound+0.05
            if radius<2.4 and hidden_by_rects(control,blockers,src[unsafe_offset=index],src[unsafe_offset=index+1],
                                               src[unsafe_offset=index+2],radius):
                continue
        if old[unsafe_offset=length]!=Int32(index):
            if end>first and length-end>gap:
                ranges[unsafe_offset=1+runs*2]=Int32(first)
                ranges[unsafe_offset=2+runs*2]=Int32(end)
                runs+=1
                first=length
            if end==0:
                first=length
            end=length+1
            old[unsafe_offset=length]=Int32(index)
            for k in range(stride):
                dst[unsafe_offset=length*stride+k]=src[unsafe_offset=index+k]
        length+=1
    if end>first:
        ranges[unsafe_offset=1+runs*2]=Int32(first)
        ranges[unsafe_offset=2+runs*2]=Int32(end)
        runs+=1
    ranges[unsafe_offset=0]=Int32(runs)
    return length



def view_ranges(src: FP, ranges: IP, planes: FP, plane_count: Int,
                count: Int, capacity: Int, stride: Int, unit_bound: Float32,
                padding: Float32, gap: Int, max_runs: Int,
                origin_x: Float32 = 0, origin_y: Float32 = 0, origin_z: Float32 = 0,
                turn: Float32 = 0) -> Int:
    """Cull an already packed stream for another camera without repacking.

    Each record starts with a world centre and XYZ scale. The mesh's radius
    bounds all rotations. Padding covers deformation in world space. Planes
    are inward unit normals and offsets. Keep intersecting spheres, preserve
    order and merge small gaps so the driver receives at most max_runs draws.
    Allocate 1 + 2*capacity words. Return the submitted instance count.
    """
    if (count < 0 or count > capacity or stride < 6 or gap < 0 or max_runs < 1
            or unit_bound < 0 or padding < 0 or turn < 0 or plane_count < 0 or plane_count > 6):
        return -1
    var runs = 0
    var submitted = 0
    var end = 0
    for i in range(count):
        var k = stride * i
        var x = src[unsafe_offset=k]
        var y = src[unsafe_offset=k+1]
        var z = src[unsafe_offset=k+2]
        var scale = bound_max(abs(src[unsafe_offset=k+3]),
            bound_max(abs(src[unsafe_offset=k+4]), abs(src[unsafe_offset=k+5])))
        var limit = -(unit_bound * scale + padding)
        if turn > 0:
            # L1 distance times the maximum per-component normal change
            # bounds the increase in signed distance under camera rotation.
            limit -= turn * (abs(x-origin_x) + abs(y-origin_y) + abs(z-origin_z))
        var visible = True
        for j in range(plane_count):
            var p = 4*j
            if (planes[unsafe_offset=p]*x + planes[unsafe_offset=p+1]*y
                    + planes[unsafe_offset=p+2]*z + planes[unsafe_offset=p+3] < limit):
                visible = False
                break
        if not visible:
            continue
        if runs == 0 or (runs < max_runs and i-end > gap):
            runs += 1
            ranges[unsafe_offset=2*runs-1] = Int32(i)
            end = i
        submitted += i+1-end
        end = i+1
        ranges[unsafe_offset=2*runs] = Int32(end)
    ranges[unsafe_offset=0] = Int32(runs)
    return submitted


def visibility_ahead(records: FP, jumps: Pointer[UInt8, MutAnyOrigin], count: Int,
                     x: Float64, y: Float64, z: Float64, fx: Float64, fy: Float64, fz: Float64,
                     cone: Float64, travel: Float64, turn: Float64, slack: Float64) -> Int:
    """Conservative walking-camera broad phase. Each immutable record holds
    world XYZ, the cone support radius and maximum range (negative = infinite).
    |direction| <= 1. The absolute vertical term includes the reflected view.
    At distance d the projection can increase by travel + d*turn, and the
    distance threshold can fall by travel*abs(cone). Only skip if both views
    fail even at those extremes. Encode zero for survivors, otherwise the
    number to skip, saturating at 255. Exact selection still runs on survivors.
    """
    if count < 0 or travel < 0 or turn < 0 or slack < 0:
        return -1
    var run = 0
    var rejected = 0
    var margin = slack + travel * (1 + abs(cone))
    for i in range(count):
        var index = count-1-i
        var j = index*5
        var dx = Float64(records[unsafe_offset=j])-x
        var dy = Float64(records[unsafe_offset=j+1])-y
        var dz = Float64(records[unsafe_offset=j+2])-z
        var extent = Float64(records[unsafe_offset=j+3])
        var limit = Float64(records[unsafe_offset=j+4])
        var d = sqrt(dx*dx + dy*dy + dz*dz)
        var projection = dx*fx + dz*fz + abs(dy*fy)
        if ((limit >= 0 and d > limit+travel)
                or projection+extent+margin < d*(cone-turn)):
            if run < 255:
                run += 1
            rejected += 1
        else:
            run = 0
        jumps[unsafe_offset=index] = UInt8(run)
    return rejected
