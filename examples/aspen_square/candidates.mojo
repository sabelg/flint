"""Exact near/far selection for the hotel's fixed-quality walking camera.

Pages and offsets come from the local page index. The optional byte table
only skips records proven invisible for the current eye and direction.
"""
from std.math import abs, sqrt

comptime F = Pointer[Float32, MutAnyOrigin]
comptime D = Pointer[Float64, MutAnyOrigin]
comptime I = Pointer[Int32, MutAnyOrigin]


@always_inline
def in_view(ax: Float64, side: Float64, y: Float64, r: Float64, cam: D) -> Bool:
    var horizontal = cam[unsafe_offset=9]
    var fy = cam[unsafe_offset=4]
    var z = ax*horizontal + y*fy
    return (z+r > .02 and side <= z*cam[unsafe_offset=6] + cam[unsafe_offset=12]*r
            and abs(horizontal*y-fy*ax) <= z*cam[unsafe_offset=7] + cam[unsafe_offset=13]*r)


@export("aspen_candidates")
def aspen_candidates(data: Int, pages: Int, n: Int, view: Int, first: Int, distant: Int, solid: Int,
                     kind: Int, ni: Int, simplified: Int, flags: Int, skip: Int) abi("C") -> Int32:
    var src=F(unsafe_from_address=data)
    var spans=I(unsafe_from_address=pages)
    var cam=D(unsafe_from_address=view)
    var ids=I(unsafe_from_address=first)
    var far=I(unsafe_from_address=distant)
    var blockers=I(unsafe_from_address=solid)
    var summer=(flags & 1)!=0
    var low=(flags & 2)!=0
    var wall=(flags & 4)!=0
    var tight=(flags & 8)!=0
    var occlude=(flags & 16)!=0
    var fx=cam[unsafe_offset=10]
    var fz=cam[unsafe_offset=11]
    var lift=cam[unsafe_offset=14]
    var count=0
    var coarse=0
    for page in range(n):
        var cursor=Int(spans[unsafe_offset=page*2])
        var end=Int(spans[unsafe_offset=page*2+1])
        while cursor<end:
            var j=cursor
            if skip!=0:
                var jumps=Pointer[UInt8, MutAnyOrigin](unsafe_from_address=skip)
                var step=Int(jumps[unsafe_offset=j//15])
                if step>0:
                    cursor+=step*15
                    continue
            cursor+=15
            var mat=src[unsafe_offset=j+12]
            if mat == -1:
                continue
            if summer:
                if ((mat==11 and src[unsafe_offset=j+3]<150) or mat==32 or mat==24
                        or (mat==17 and src[unsafe_offset=j+13]>.5)):
                    continue
            elif mat==30 or mat==31 or mat==33:
                continue
            var dx=Float64(src[unsafe_offset=j])-cam[unsafe_offset=0]
            var dy=Float64(src[unsafe_offset=j+1])-cam[unsafe_offset=1]
            var dz=Float64(src[unsafe_offset=j+2])-cam[unsafe_offset=2]
            var d=sqrt(dx*dx+dy*dy+dz*dz)
            var size=src[unsafe_offset=j+3]
            if src[unsafe_offset=j+4]>size:
                size=src[unsafe_offset=j+4]
            if src[unsafe_offset=j+5]>size:
                size=src[unsafe_offset=j+5]
            var r=Float64(size)*.76
            if (not (wall and d<6+r) and dx*cam[unsafe_offset=3]+dz*cam[unsafe_offset=5]
                    +abs(dy*cam[unsafe_offset=4])+r*1.6 < d*cam[unsafe_offset=8]-1.34):
                continue
            if d>r*Float64(63 if low else 153)+6.26 and mat!=24:
                continue
            if d>Float64(19 if low else 25) and ni>520 and kind!=14 and r<1.38 and mat!=33:
                continue
            if kind==34 and d>Float64(6 if low else 11):
                continue
            if d>36 and kind>0 and kind!=14 and r<.83 and mat!=24:
                continue
            var moving=mat==15 or mat==25 or mat==27
            if tight and not moving:
                var axial=dx*fx+dz*fz
                var side=abs(dx*fz-dz*fx)
                var margin=1.86*r+.52
                if (not in_view(axial,side,dy,margin+.096*d,cam) and (dy+margin<lift*.5
                        or not in_view(axial,side,lift-dy,margin+.096*(d+abs(lift)),cam))):
                    continue
            var exempt=occlude and (moving or mat==30)
            if distant!=0 and kind!=14:
                var dist=Float64(5.9) if low else Float64(10.8)
                if simplified==0:
                    dist=Float64(4.6) if low else Float64(8.8)
                    var scaled=r*(Float64(11.1) if low else Float64(21.4))
                    if scaled>dist:
                        dist=scaled
                if d>dist:
                    far[unsafe_offset=coarse]=Int32(-j-1 if exempt else j)
                    coarse+=1
                    continue
            if occlude and solid!=0 and blockers[unsafe_offset=j//15]>=0:
                exempt=True
            ids[unsafe_offset=count]=Int32(-j-1 if exempt else j)
            count+=1
    spans[unsafe_offset=0]=Int32(coarse)
    return Int32(count)
