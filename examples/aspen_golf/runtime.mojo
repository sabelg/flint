"""Freestanding Aspen Golf movement and visibility kernels, metres and radians.

The host allocates and bounds the arrays once in exported linear memory. Keep
camera and geometry predicates in binary64 to match the JS tour at boundaries.
"""
from std.math import abs, ceil, floor, max, min, sqrt
from std.ffi import external_call
from flint.render.draw_ranges import merge_draw_ranges

comptime D = Pointer[Float64, MutAnyOrigin]
comptime I = Pointer[Int32, MutAnyOrigin]
comptime H = Pointer[UInt16, MutAnyOrigin]
comptime B = Pointer[UInt8, MutAnyOrigin]
comptime BLOCKED = Float64(-1e30)


def smaller(a: Float64, b: Float64) -> Float64:
    return a if a < b else b


def larger(a: Float64, b: Float64) -> Float64:
    return a if a > b else b


def clamp(x: Float64, lo: Float64, hi: Float64) -> Float64:
    return smaller(hi, larger(lo, x))


def terrain(h: H, x: Float64, z: Float64) -> Float64:
    comptime N = 869
    var a = clamp(250 + x * 0.5, 100, 767.999)
    var b = clamp(378 + z * 0.5, 100, 767.999)
    var k = Int(a) + Int(b) * N
    var u = a - floor(a)
    var v = b - floor(b)
    var y: Float64
    if u + v <= 1:
        y = (Float64(h[unsafe_offset=k]) * (1-u-v) + Float64(h[unsafe_offset=k+1]) * u
             + Float64(h[unsafe_offset=k+N]) * v)
    else:
        y = (Float64(h[unsafe_offset=k+N+1]) * (u+v-1) + Float64(h[unsafe_offset=k+N]) * (1-u)
             + Float64(h[unsafe_offset=k+1]) * (1-v))
    return y / 24 - 450


def support(world: I, x: Float64, z: Float64, y: Float64, check: Bool) -> Float64:
    var top = terrain(H(unsafe_from_address=Int(world[unsafe_offset=0])), x, z)
    if check:
        var red = B(unsafe_from_address=Int(world[unsafe_offset=1]))
        var p = Int(floor((z+556)*3072/1336))*3072 + Int(floor((x+300)*3072/1336))
        if 0 <= p and p < 3072*3072 and (red[unsafe_offset=p>>3] & (UInt8(1) << UInt8(p&7))) != 0:
            return BLOCKED
    var col = Int(floor(x/12))+25
    var row = Int(floor(z/12))+47
    if col < 0 or col >= 112 or row < 0 or row >= 112:
        return top
    var grid = I(unsafe_from_address=Int(world[unsafe_offset=2]))
    var boxes = D(unsafe_from_address=Int(world[unsafe_offset=3]))
    var cell = col + row * 112
    var start = Int(grid[unsafe_offset=cell])
    var end = Int(grid[unsafe_offset=cell+1])
    for j in range(start, end):
        var k = Int(grid[unsafe_offset=j])
        var kind = boxes[unsafe_offset=k+8]
        if kind == 0:
            continue
        var dx = x-boxes[unsafe_offset=k]
        var dz = z-boxes[unsafe_offset=k+2]
        var w = boxes[unsafe_offset=k+3]
        var c = boxes[unsafe_offset=k+6]
        var s = boxes[unsafe_offset=k+7]
        var lx = c*dx+s*dz
        if abs(lx)>w+0.02 or abs(c*dz-s*dx)>boxes[unsafe_offset=k+5]+0.02:
            continue
        var f = boxes[unsafe_offset=k+1]
        if kind == 2:
            f += boxes[unsafe_offset=k+4] * clamp(0.5+0.5*lx/w,0,1)
        if f <= y+0.42:
            top = larger(top, f)
    if check:
        for j in range(start, end):
            var k = Int(grid[unsafe_offset=j])
            if boxes[unsafe_offset=k+8] != 0:
                continue
            var by = boxes[unsafe_offset=k+1]
            var half = boxes[unsafe_offset=k+4]*0.5
            if by+half < top+0.19 or by-half > top+1.82:
                continue
            var dx = x-boxes[unsafe_offset=k]
            var dz = z-boxes[unsafe_offset=k+2]
            var c = boxes[unsafe_offset=k+6]
            var s = boxes[unsafe_offset=k+7]
            if (abs(c*dx+s*dz)<boxes[unsafe_offset=k+3]+0.204
                and abs(c*dz-s*dx)<boxes[unsafe_offset=k+5]+0.204):
                return BLOCKED
    return top


@export("aspen_support")
def aspen_support(world: Int, x: Float64, z: Float64, y: Float64, check: Int32) abi("C") -> Float64:
    return support(I(unsafe_from_address=world), x, z, y, check != 0)


def try_step(world: I, pose: D, dx: Float64, dz: Float64) -> Bool:
    var x = clamp(pose[unsafe_offset=0]+dx,-293,1029)
    var z = clamp(pose[unsafe_offset=2]+dz,-548,772)
    var feet = pose[unsafe_offset=5]
    var top = support(world, x, z, feet, True)
    if top == BLOCKED or top-feet > 0.45:
        return False
    pose[unsafe_offset=0] = x
    pose[unsafe_offset=2] = z
    pose[unsafe_offset=5] = top
    return True


@export("aspen_move")
def aspen_move(data: Int, state: Int, dt: Float64, f: Float64, r: Float64, v: Float64,
               turn: Float64, tilt: Float64, speed: Float64, fly: Int32) abi("C"):
    var world = I(unsafe_from_address=data)
    var pose = D(unsafe_from_address=state)
    var yaw = pose[unsafe_offset=3] + turn*dt*1.69
    var pitch = clamp(pose[unsafe_offset=4]+tilt*dt*1.35,-1.52,1.52)
    pose[unsafe_offset=3] = yaw
    pose[unsafe_offset=4] = pitch
    var t = dt*speed/larger(Float64(1),sqrt(f*f+r*r))
    var dx = (external_call["sin", Float64](yaw)*f+external_call["cos", Float64](yaw)*r)*t
    var dz = (external_call["sin", Float64](yaw)*r-external_call["cos", Float64](yaw)*f)*t
    if fly != 0:
        var x = clamp(pose[unsafe_offset=0]+dx,-296,1031)
        var z = clamp(pose[unsafe_offset=2]+dz,-551,774)
        var ground = terrain(H(unsafe_from_address=Int(world[unsafe_offset=0])),x,z)
        pose[unsafe_offset=0] = x
        pose[unsafe_offset=2] = z
        pose[unsafe_offset=1] = clamp(pose[unsafe_offset=1]+t*(v+external_call["sin", Float64](pitch)*f),ground+0.72,620)
        return
    var bob = Float64(0)
    if f != 0 or r != 0:
        var n = max(1, Int(ceil(sqrt(dx*dx+dz*dz)/0.095)))
        dx /= Float64(n)
        dz /= Float64(n)
        for _ in range(n):
            if not try_step(world,pose,dx,dz):
                _ = try_step(world,pose,dx,0)
                _ = try_step(world,pose,0,dz)
        pose[unsafe_offset=6] += dt*smaller(Float64(10),speed*2.8)
        bob = 0.017*external_call["sin", Float64](pose[unsafe_offset=6])
    pose[unsafe_offset=1] += (pose[unsafe_offset=5]+1.6+bob-pose[unsafe_offset=1])*(1-external_call["exp", Float64](-dt*24))


def seen(dx: Float64, dz: Float64, r: Float64, fx: Float64, fz: Float64,
         cone: Float64, squared: Float64) -> Bool:
    return cone < -1 or dx*fx+dz*fz+r*1.6 > sqrt(squared)*cone


@export("aspen_view")
def aspen_view(records: Int, count: Int, tiles: Int, size: Int, output: Int,
               x: Float64, z: Float64, fx: Float64, fz: Float64, cone: Float64,
               cx: Float64, cz: Float64, shadows: Int32, fine: Float64,
               layout: Int, packed: Int) abi("C") -> Int32:
    # Each stream starts with its length, followed by indices in submission
    # order. The main view and all reflected layers use the same horizontal cone.
    var spans = D(unsafe_from_address=records)
    var result = I(unsafe_from_address=output)
    var stride = count+1
    var opaque = 0
    var glass = 0
    var sun = 0
    var local = 0
    for i in range(count):
        var k = i*5
        var px = spans[unsafe_offset=k]
        var pz = spans[unsafe_offset=k+1]
        var r = spans[unsafe_offset=k+2]
        var transparent = spans[unsafe_offset=k+4] != 0
        if not transparent and (shadows != 0 or fine > 0):
            var d = larger(abs(px-cx),abs(pz-cz))
            if shadows != 0 and d <= r+260:
                sun += 1
                result[unsafe_offset=2*stride+sun] = Int32(i)
            if fine > 0 and d <= r+fine:
                local += 1
                result[unsafe_offset=3*stride+local] = Int32(i)
        var dx = px-x
        var dz = pz-z
        var squared = dx*dx+dz*dz
        if squared > spans[unsafe_offset=k+3] or not seen(dx,dz,r,fx,fz,cone,squared):
            continue
        if transparent:
            glass += 1
            result[unsafe_offset=stride+glass] = Int32(i)
        else:
            opaque += 1
            result[unsafe_offset=opaque] = Int32(i)
    result[unsafe_offset=0] = Int32(opaque)
    result[unsafe_offset=stride] = Int32(glass)
    result[unsafe_offset=2*stride] = Int32(sun)
    result[unsafe_offset=3*stride] = Int32(local)
    var land = D(unsafe_from_address=tiles)
    var base = 4*stride
    var runs = 0
    var end = -1
    for i in range(size):
        var j = i*5
        var dx = land[unsafe_offset=j+2]-x
        var dz = land[unsafe_offset=j+3]-z
        if not seen(dx,dz,land[unsafe_offset=j+4]+24,fx,fz,cone,dx*dx+dz*dz):
            continue
        var start = Int(land[unsafe_offset=j])
        if start != end:
            runs += 2
            result[unsafe_offset=base+runs-1] = Int32(start)
        end = start+Int(land[unsafe_offset=j+1])
        result[unsafe_offset=base+runs] = Int32(end)
    result[unsafe_offset=base] = Int32(runs)
    if packed != 0:
        var desc = I(unsafe_from_address=layout)
        var dest = I(unsafe_from_address=packed)
        for stream in range(4):
            var src = stream*stride
            var dst = stream*(count*2+1)
            var used = merge_draw_ranges(desc, count, result.unsafe_offset(src+1),
                Int(result[unsafe_offset=src]), dest.unsafe_offset(dst+1), count)
            if used < 0:
                return -1
            dest[unsafe_offset=dst] = Int32(used)
    return 0


def plane(p: D, i: Int, a: Float64, b: Float64, c: Float64, d: Float64 = 0):
    p[unsafe_offset=i] = a
    p[unsafe_offset=i+1] = b
    p[unsafe_offset=i+2] = c
    p[unsafe_offset=i+3] = d-0.001


def dot(w: D, i: Int, dx: Float64, dy: Float64, dz: Float64) -> Float64:
    return w[unsafe_offset=i]*dx + w[unsafe_offset=i+1]*dy + w[unsafe_offset=i+2]*dz


def cuts(p: D, i: Int, q: D, j: Int, x: Float64, y: Float64, z: Float64) -> Bool:
    var a = p[unsafe_offset=i]
    var b = p[unsafe_offset=i+1]
    var c = p[unsafe_offset=i+2]
    var dx = q[unsafe_offset=j+(3 if a>0 else 0)]-x
    var dy = q[unsafe_offset=j+(4 if b>0 else 1)]-y
    var dz = q[unsafe_offset=j+(5 if c>0 else 2)]-z
    return dx*a+dy*b+dz*c < p[unsafe_offset=i+3]


def possible(p: D, end: Int, q: D, j: Int, x: Float64, y: Float64, z: Float64) -> Bool:
    for k in range(0,16,4):
        if cuts(p,k,q,j,x,y,z):
            return False
    # An occluder hides the entire box only if all five tests agree.
    for k in range(16,end,20):
        var hidden = True
        for n in range(0,20,4):
            if not cuts(p,k+n,q,j,x,y,z):
                hidden = False
                break
        if hidden:
            return False
    return True


@export("aspen_water")
def aspen_water(groups: Int, length: Int, walls: Int, count: Int, scratch: Int,
                output: Int, levels: Int, limit: Int, x: Float64, y: Float64, z: Float64,
                fx: Float64, fz: Float64, sp: Float64, cp: Float64, sx: Float64,
                sy: Float64) abi("C"):
    var p = D(unsafe_from_address=scratch)
    var w = D(unsafe_from_address=walls)
    var q = D(unsafe_from_address=groups)
    var dest = D(unsafe_from_address=output)
    var heights = D(unsafe_from_address=levels)
    for s in range(2):
        var k = Float64(2*s-1)
        plane(p,s*8,fx*cp-k*fz*sx,sp,fz*cp+k*fx*sx)
        plane(p,s*8+4,fx*(cp-k*sp*sy),sp+k*cp*sy,fz*(cp-k*sp*sy))
    var end = 16
    for i in range(0,count*15,15):
        var dx = w[unsafe_offset=i]-x
        var dy = w[unsafe_offset=i+1]-y
        var dz = w[unsafe_offset=i+2]-z
        var nd = dot(w,i+3,dx,dy,dz)
        var dist = abs(nd)
        if (dist < 0.13 or dist > 10 or abs(dot(w,i+7,dx,dy,dz)) > w[unsafe_offset=i+10]+10
            or abs(dot(w,i+11,dx,dy,dz)) > w[unsafe_offset=i+14]+10):
            continue
        var sign = Float64(1 if nd > 0 else -1)
        var nx = w[unsafe_offset=i+3]*sign
        var ny = w[unsafe_offset=i+4]*sign
        var nz = w[unsafe_offset=i+5]*sign
        plane(p,end,-nx,-ny,-nz,-dist)
        end += 4
        for axis in range(i+7,i+12,4):
            for side in range(2):
                sign = Float64(2*side-1)
                var off = w[unsafe_offset=axis+3]-0.025+sign*dot(w,axis,dx,dy,dz)
                plane(p,end,dist*sign*w[unsafe_offset=axis]-nx*off,
                      dist*sign*w[unsafe_offset=axis+1]-ny*off,
                      dist*sign*w[unsafe_offset=axis+2]-nz*off)
                end += 4
    for i in range(limit):
        dest[unsafe_offset=i*6] = 0
    var group = 0
    while group < length:
        var start = group+8
        var next_group = start+8*Int(q[unsafe_offset=group+6])
        var show = possible(p,end,q,group,x,y,z)
        group = next_group
        if not show:
            continue
        for j in range(start,group,8):
            if not possible(p,end,q,j,x,y,z):
                continue
            var idx = Int(q[unsafe_offset=j+6])-1
            if idx < 0 or idx >= limit:
                continue
            var level = heights[unsafe_offset=idx]
            var slot = idx*6
            if dest[unsafe_offset=slot] == 0:
                dest[unsafe_offset=slot] = 1
                dest[unsafe_offset=slot+1] = 0
                dest[unsafe_offset=slot+2] = 1
                dest[unsafe_offset=slot+3] = 1
                dest[unsafe_offset=slot+4] = 0
                dest[unsafe_offset=slot+5] = 0
            var l = Float64(1)
            var t = Float64(1)
            var r = Float64(0)
            var b = Float64(0)
            for mask in range(8):
                var dx = q[unsafe_offset=j+(3 if mask&1 else 0)]-x
                var dy = q[unsafe_offset=j+(4 if mask&2 else 1)]-y
                var dz = q[unsafe_offset=j+(5 if mask&4 else 2)]-z
                var along = fx*dx+fz*dz
                var depth = along*cp+dy*sp
                if depth < 0.07:
                    l = 0
                    t = 0
                    r = 1
                    b = 1
                    break
                var u = 0.5+0.5*sx*(fx*dz-fz*dx)/depth
                var v = 0.5-0.5*sy*(dy*cp-along*sp)/depth
                l = smaller(l,u)
                r = larger(r,u)
                t = smaller(t,v)
                b = larger(b,v)
            var dx = (q[unsafe_offset=j]+q[unsafe_offset=j+3])*0.5-x
            var dz = (q[unsafe_offset=j+2]+q[unsafe_offset=j+5])*0.5-z
            var d = larger(0.1,(dx*fx+dz*fz)*cp+(level-y)*sp)
            var area = (larger(0,smaller(1,r)-larger(0,l))*larger(0,smaller(1,b)-larger(0,t)))
            dest[unsafe_offset=slot+1] += smaller(area,q[unsafe_offset=j+7]*sx*sy*larger(0.04,abs(level-y))/(4*d*d*d))
            dest[unsafe_offset=slot+2] = smaller(dest[unsafe_offset=slot+2],larger(0,l-0.012))
            dest[unsafe_offset=slot+3] = smaller(dest[unsafe_offset=slot+3],larger(0,t-0.018))
            dest[unsafe_offset=slot+4] = larger(dest[unsafe_offset=slot+4],smaller(1,r+0.012))
            dest[unsafe_offset=slot+5] = larger(dest[unsafe_offset=slot+5],smaller(1,b+0.018))
